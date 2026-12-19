"""Weight packing for the Volta kernels.

Tensor-core operand B of the wmma m32n8k16 shape (16 k-rows x 8 n-columns) is held by a warp
with a fixed, redundant layout: lane ``L`` owns the rows ``k = (L & 3) + 4 j`` (j = 0..3) and the
columns ``n = 4 (L >> 4) + i`` (i = 0..3), element ``x[4 j + i]``.  Eight distinct lane roles
``u = (L & 3) + 4 (L >> 4)`` exist, so a fragment packs into 8 x 16 halves = 256 bytes and a lane
reads its 32 bytes with two 16-byte loads.  ``load_matrix_sync`` on a row-major matrix is ~2x
slower for the whole GEMM on this GPU.

Fragment order of a packed ``[K][N]`` matrix: ``frag = nc * (K / 16) + kc`` (n-chunk major).
"""
from __future__ import annotations

import numpy as np
import torch

FRAG_HALVES = 128


def pack_b(weight: torch.Tensor) -> torch.Tensor:
    """``[K][N]`` (output = input @ weight) -> packed fragments, float16, 1-D."""
    weight = weight.to(torch.float32)
    k_total, n_total = weight.shape
    if k_total % 16 or n_total % 8:
        raise ValueError(f"pack_b needs K % 16 == 0 and N % 8 == 0, got {tuple(weight.shape)}")
    w = weight.reshape(k_total // 16, 4, 4, n_total // 8, 2, 4)   # kc, j, lane&3, nc, hi, i
    packed = w.permute(3, 0, 4, 2, 1, 5)                           # nc, kc, hi, lane&3, j, i
    return packed.reshape(-1).contiguous().to(torch.float16)


def pad_matrix(weight: torch.Tensor, k_multiple: int = 16, n_multiple: int = 8) -> torch.Tensor:
    """Zero-pad ``[K][N]`` up to the tensor-core granularity."""
    k_total, n_total = weight.shape
    k_pad = (-k_total) % k_multiple
    n_pad = (-n_total) % n_multiple
    if not (k_pad or n_pad):
        return weight
    return torch.nn.functional.pad(weight, (0, n_pad, 0, k_pad))


def pack_diag(vector: torch.Tensor) -> torch.Tensor:
    """Per-channel scale as sparse B fragments: one fragment per n-chunk, to be multiplied with
    the A fragment of k-chunk ``nc >> 1`` (the 16 input channels that contain the 8 outputs)."""
    vector = vector.to(torch.float32).reshape(-1)
    channels = vector.shape[0]
    if channels % 16:
        raise ValueError("pack_diag needs a multiple of 16 channels")
    fragments = []
    for nc in range(channels // 8):
        block = torch.zeros(16, 8, dtype=torch.float32)
        for n in range(8):
            block[(nc & 1) * 8 + n, n] = vector[nc * 8 + n]
        fragments.append(pack_b(block))
    return torch.cat(fragments)


def unpack_b(packed: torch.Tensor, k_total: int, n_total: int) -> torch.Tensor:
    """Inverse of :func:`pack_b` (tests)."""
    p = packed.to(torch.float32).reshape(n_total // 8, k_total // 16, 2, 4, 4, 4)   # nc, kc, hi, lane&3, j, i
    return p.permute(1, 4, 3, 0, 2, 5).reshape(k_total, n_total)


def attention_affine_bias(bias: torch.Tensor) -> torch.Tensor:
    """``[heads][64][64]`` logical bias -> the pre-biased affine the kernels accumulate onto.

    The vendor soft-max works on ``affine = score * 0.044921875 + 1.30078125`` (half); the scale is
    folded into the query, the offset and the bias into the accumulator initial value.
    """
    return (bias.to(torch.float32) * 0.044921875 + 1.30078125).to(torch.float16)


FRAGMENT_SWIZZLE = None


def recover_bias_layout(bias: torch.Tensor) -> torch.Tensor:
    """Undo the vendor mma fragment order of a stored single-head / 16-head ``[heads][64][64]`` bias."""
    global FRAGMENT_SWIZZLE
    if FRAGMENT_SWIZZLE is None:
        indices = []
        for entry in range(64 * 64):
            query, key = divmod(entry, 64)
            qy, qx = divmod(query, 8)
            ky, kx = divmod(key, 8)
            bit = lambda value, position: (value >> position) & 1  # noqa: E731
            indices.append(
                (bit(qy, 2) << 11) | (bit(qx, 2) << 10) | (bit(ky, 2) << 9) | (bit(kx, 2) << 8)
                | (bit(qy, 0) << 7) | (bit(qx, 1) << 6) | (bit(qx, 0) << 5) | (bit(ky, 0) << 4)
                | (bit(kx, 1) << 3) | (bit(ky, 1) << 2) | (bit(qy, 1) << 1) | bit(kx, 0)
            )
        FRAGMENT_SWIZZLE = torch.tensor(indices, dtype=torch.long)
    heads = bias.shape[0]
    return bias.reshape(heads, 64 * 64).index_select(1, FRAGMENT_SWIZZLE.to(bias.device)).reshape(heads, 64, 64)


def to_numpy_f16(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(torch.float16).cpu().numpy()

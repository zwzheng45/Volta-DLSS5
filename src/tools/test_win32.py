"""Teacher-forced check of the fused C32 window kernel against the reference, plus full-res timing."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from vdlss import cuenv, pack
from vdlss.cuenv import cp
from vdlss.refcap import ReferenceCapture, compare


def gpu(tensor: torch.Tensor):
    return cp.asarray(tensor.to(torch.float16).contiguous().cuda())


def prep(weights, index: int):
    p = f"block{index}.layer0."
    dummy = torch.zeros(16 * 128)
    args = dict(
        w_in=dummy,
        w1=pack.pack_b(weights[p + "weight1"]),
        w2=pack.pack_b(weights[p + "weight2"]),
        d_ffn=pack.pack_diag(weights[p + "ffn_cos_skip"]),
        w_qkv=pack.pack_b(weights[p + "qkv_weight"]),
        bias=pack.attention_affine_bias(pack.recover_bias_layout(weights[p + "attn_bias"].cpu()))[0].reshape(-1),
        w_proj=pack.pack_b(weights[p + "projection_weight"]),
        d_attn=pack.pack_diag(weights[p + "attn_cos_skip"]),
        w_out=dummy,
    )
    if p + "input_adapter_weight" in weights:
        args["w_in"] = pack.pack_b(weights[p + "input_adapter_weight"])
    if p + "inp_merge_sin" in weights:
        args["w_in"] = torch.cat([pack.pack_diag(weights[p + "inp_merge_sin"]), pack.pack_diag(weights[p + "inp_merge_cos"])])
        head = torch.cat([weights[p + "out_gain"], weights[p + "out_conv_weight"]], dim=0)   # [32][4]
        args["w_out"] = pack.pack_b(pack.pad_matrix(head))
    scale = float(weights[p + "attn_scale"].reshape(-1)[0]) * 0.044921875
    return {k: gpu(v) for k, v in args.items()}, scale


def launch(fn, in0, in1, out, w, scale, height, width, origin):
    oy, ox = origin
    nwy = (height - oy + 7) // 8
    nwx = (width - ox + 7) // 8
    fn((nwx, nwy), (64,), (in0, in1, out, w["w_in"], w["w1"], w["w2"], w["d_ffn"], w["w_qkv"], w["bias"],
                           w["w_proj"], w["d_attn"], w["w_out"], np.float32(scale),
                           np.int32(height), np.int32(width), np.int32(oy), np.int32(ox)), shared_mem=8192)


def main() -> None:
    width, height = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "640x360").split("x"))
    cap = ReferenceCapture("small", "reference")
    cap.run(width, height)
    weights = cap.weights()
    topo = cap.topology
    modules = {}

    def kernel(in_mode, out_mode):
        key = (in_mode, out_mode)
        if key not in modules:
            modules[key] = cuenv.load_module("win32", defines={"IN_MODE": in_mode, "OUT_MODE": out_mode}).get_function("win32")
        return modules[key]

    print(f"network extent {cap.geometry.network_width}x{cap.geometry.network_height}")
    # block 0: features -> raw output
    w, scale = prep(weights, 0)
    feats = cap.extra["features"][0]
    H, W = feats.shape[:2]
    out = cp.zeros((H, W, 32), cp.float16)
    launch(kernel(1, 0), gpu(feats), gpu(feats), out, w, scale, H, W, topo.window_origin(0))
    z0 = torch.as_tensor(out, device="cuda")
    compare("block 0 (adapter, raw)", z0, cap.blocks[0]["raw"][0])

    # plain C32 blocks, teacher-forced
    for index in (1, 2, 28, 29):
        rec = cap.blocks[index]
        x = rec["in"][0]
        H, W = x.shape[:2]
        w, scale = prep(weights, index)
        out = cp.zeros((H, W, 32), cp.float16)
        launch(kernel(0, 0), gpu(x), gpu(x), out, w, scale, H, W, topo.window_origin(index))
        compare(f"block {index} raw", torch.as_tensor(out, device="cuda"), rec["raw"][0])
        if not torch.equal(rec["out"], rec["raw"]):
            launch(kernel(0, 1), gpu(x), gpu(x), out, w, scale, H, W, topo.window_origin(index))
            compare(f"block {index} published", torch.as_tensor(out, device="cuda"), rec["out"][0])

    # post block: value (/2) + skip (block-0 raw) -> head
    post = topo.post
    w, scale = prep(weights, post)
    skip = cap.blocks[0]["raw"][0]
    value = cap.blocks[post - 1]["out"][0]
    H, W = skip.shape[:2]
    out32 = cp.zeros((H, W, 32), cp.float16)
    launch(kernel(2, 0), gpu(skip), gpu(value), out32, w, scale, H, W, topo.window_origin(post))
    compare(f"block {post} (post, raw)", torch.as_tensor(out32, device="cuda"), cap.blocks[post]["raw"][0])
    out4 = cp.zeros((H, W, 4), cp.float16)
    launch(kernel(2, 2), gpu(skip), gpu(value), out4, w, scale, H, W, topo.window_origin(post))
    compare(f"block {post} head", torch.as_tensor(out4, device="cuda"), cap.extra["head"][0])

    # timing at 1080p network extent
    H, W = 1088, 1920
    x = cp.asarray((torch.randn(H, W, 32, device="cuda") * 0.5).half())
    out = cp.zeros((H, W, 32), cp.float16)
    w, scale = prep(weights, 1)
    for mode in ((0, 0), (0, 1)):
        fn = kernel(*mode)
        launch(fn, x, x, out, w, scale, H, W, (0, 0)); cuenv.sync()
        t0 = time.perf_counter()
        for _ in range(20):
            launch(fn, x, x, out, w, scale, H, W, (-4, -4))
        cuenv.sync()
        print(f"win32 IN{mode[0]} OUT{mode[1]} at {W}x{H}: {(time.perf_counter() - t0) / 20 * 1e3:.3f} ms")


if __name__ == "__main__":
    main()

"""Prototype orchestration of the Volta DLSS-NR kernels (CuPy).  The native runtime mirrors this file."""
from __future__ import annotations

import math

import numpy as np
import torch

from . import cuenv, pack
from .cuenv import cp

SOFTMAX_SCALE = 0.044921875
ENCODER_CHANNELS = (32, 64, 128, 256)
HEADS = {32: 1, 64: 2, 128: 4, 256: 8, 512: 16, 1024: 32}


def _gpu(tensor: torch.Tensor):
    return cp.asarray(tensor.detach().to(torch.float16).contiguous().cuda())


def _ceil8(value: int) -> int:
    return (value + 7) // 8 * 8


class Param:
    """A per-frame scalar kernel argument: launched with its current value, exported as a named slot."""

    def __init__(self, name: str, value):
        self.name, self.value = name, value


GEMM_TUNING_FILE = cuenv.ROOT / "src" / "vdlss" / "gemm_tuning.json"


def load_gemm_tuning() -> dict[tuple[int, int, int], tuple[int, ...]]:
    """Measured kernel and tile shape per (M, K, N), written by tools/tune_gemm.py:
    (BM, BN, BK, WM, WN, KS) for gemm16, (MA, NB, KSPLIT) for gemm."""
    import json
    if not GEMM_TUNING_FILE.exists():
        return {}
    table = json.loads(GEMM_TUNING_FILE.read_text(encoding="utf-8"))
    return {tuple(int(v) for v in key.split(",")): tuple(value) for key, value in table.items()}


class Engine:
    def __init__(self, weights: dict[str, torch.Tensor], topology, *, gemm_tuning: dict | None = None):
        self.topo = topology
        self.raw = {k: v.detach().float().cpu() for k, v in weights.items()}
        self.w: dict[str, object] = {}
        self._kernels: dict[tuple, object] = {}
        self._kernel_keys: dict[int, tuple] = {}
        self._buffers: dict[str, object] = {}
        self._dense: dict[str, torch.Tensor] = {}     # [K][N] weights stored for gemm16: see packed()
        self.recorder = None      # callable(label, kernel key, grid, block, args, shared_mem): see vdlss/export.py
        self.gemm_tuning = dict(load_gemm_tuning() if gemm_tuning is None else gemm_tuning)
        self.gemm_log: list | None = None
        self.profile: dict[str, list[float]] | None = None
        self._prepare()

    def _launch(self, label: str, fn, grid, block, args, **kwargs) -> None:
        """Every kernel launch goes through here; with ``self.profile`` set each one is timed synchronously."""
        if self.recorder is not None:
            self.recorder(label, self._kernel_keys[id(fn)], grid, block, args, kwargs.get("shared_mem", 0))
        args = tuple(a.value if isinstance(a, Param) else a for a in args)
        if self.profile is None:
            fn(grid, block, args, **kwargs)
            return
        import time
        cuenv.sync()
        t0 = time.perf_counter()
        fn(grid, block, args, **kwargs)
        cuenv.sync()
        self.profile.setdefault(label, []).append(time.perf_counter() - t0)

    # ---- kernels ---------------------------------------------------------------------------------
    def fn(self, module: str, name: str, **defines):
        key = (module, name, tuple(sorted(defines.items())))
        if key not in self._kernels:
            self._kernels[key] = cuenv.load_module(module, defines=defines).get_function(name)
            self._kernel_keys[id(self._kernels[key])] = key
        return self._kernels[key]

    def buf(self, name: str, shape, dtype=None) -> object:
        shape = tuple(int(v) for v in shape)
        dtype = cp.dtype(dtype or cp.float16)
        existing = self._buffers.get(name)
        if existing is None or existing.shape != shape or existing.dtype != dtype:
            existing = cp.zeros(shape, dtype)
            self._buffers[name] = existing
        return existing

    def scratch(self, name: str, min_elems: int, dtype=None) -> object:
        dtype = cp.dtype(dtype or cp.float16)
        existing = self._buffers.get(name)
        if existing is None or existing.dtype != dtype or existing.size < min_elems:
            existing = cp.zeros((min_elems,), dtype)
            self._buffers[name] = existing
        return existing

    # ---- weights ---------------------------------------------------------------------------------
    def _put(self, name: str, tensor: torch.Tensor) -> None:
        self.w[name] = _gpu(tensor)

    def _put_gemm(self, name: str, tensor: torch.Tensor) -> None:
        k, n = tensor.shape
        if k % 32 == 0 and n % 64 == 0:
            self._put(name, tensor.t().contiguous())
            self._dense[name] = tensor
        else:
            self._put(name, pack.pack_b(tensor))

    def packed(self, name: str) -> str:
        """Name of the operand-B fragment form of a dense weight, the form gemm reads.  A weight that suits gemm16
        is stored for gemm16; its fragment form is made the first time the tuning table sends its layer to gemm."""
        if name not in self._dense:
            return name
        key = name + ".p"
        if key not in self.w:
            self._put(key, pack.pack_b(self._dense[name]))
        return key

    def _prepare(self) -> None:
        r = self.raw
        for block in self.topo.blocks:
            i, c = block.index, block.channels
            p = f"block{i}.layer0."
            if block.family in ("pre", "window", "downsample", "upsample", "post") and c == 32:
                self._put(f"{i}.w1", pack.pack_b(r[p + "weight1"]))
                self._put(f"{i}.w2", pack.pack_b(r[p + "weight2"]))
                self._put(f"{i}.d_ffn", pack.pack_diag(r[p + "ffn_cos_skip"]))
                self._put(f"{i}.w_qkv", pack.pack_b(r[p + "qkv_weight"]))
                self._put(f"{i}.bias", pack.attention_affine_bias(pack.recover_bias_layout(r[p + "attn_bias"])).reshape(-1))
                self._put(f"{i}.w_proj", pack.pack_b(r[p + "projection_weight"]))
                self._put(f"{i}.d_attn", pack.pack_diag(r[p + "attn_cos_skip"]))
                self.w[f"{i}.q_scale"] = float(r[p + "attn_scale"].reshape(-1)[0]) * SOFTMAX_SCALE
                if block.family == "pre":
                    self._put(f"{i}.w_in", pack.pack_b(r[p + "input_adapter_weight"]))
                if block.family == "post":
                    self._put(f"{i}.w_in", torch.cat([pack.pack_diag(r[p + "inp_merge_sin"]), pack.pack_diag(r[p + "inp_merge_cos"])]))
                    head = torch.cat([r[p + "out_gain"], r[p + "out_conv_weight"]], dim=0)
                    self._put(f"{i}.w_out", pack.pack_b(pack.pad_matrix(head)))
            elif block.family in ("window", "downsample", "upsample"):
                g = c // 32
                expand = r[p + "ffn_expand_weight"]               # [o][b][i][kin][nout]
                branch = r[p + "ffn_branch_projection_weight"]    # [o][b][k][n]
                self._put(f"{i}.w_exp", torch.cat([pack.pack_b(expand[o].permute(1, 2, 0, 3).reshape(c, 128)) for o in range(g)]))
                self._put(f"{i}.w_bp", torch.cat([pack.pack_b(branch[o].reshape(128, 32)) for o in range(g)]))
                self._put_gemm(f"{i}.w_out", r[p + "ffn_output_projection_weight"])
                self._put(f"{i}.d_ffn", r[p + "ffn_cos_skip"].reshape(-1))
                self._put_gemm(f"{i}.w_qkv", r[p + "qkv_weight"])
                bias = r[p + "attn_bias"]
                if block.heads in (1, 16):
                    bias = pack.recover_bias_layout(bias)
                self._put(f"{i}.bias", pack.attention_affine_bias(bias).reshape(-1))
                self.w[f"{i}.q_scale"] = cp.asarray((r[p + "attn_scale"].reshape(-1) * SOFTMAX_SCALE).numpy().astype(np.float32))
                self._put_gemm(f"{i}.w_proj", r[p + "projection_weight"])
                self._put(f"{i}.d_attn", r[p + "attn_cos_skip"].reshape(-1))
            if block.family == "downsample":
                self._put_gemm(f"{i}.w_down", r[p + "weight0"])
            if block.family == "upsample":
                self._put_gemm(f"{i}.w_up", r[p + "weight0"])
                self._put(f"{i}.sin", r[p + "sin"])
            if block.family in ("split", "split_transition"):
                q = f"block{i}."
                self._put_gemm(f"{i}.w_first", r[q + "layer0.first_projection_weight"])
                self._put(f"{i}.w_ge", torch.cat([pack.pack_b(m) for m in r[q + "layer0.group_expand_weight"]]))
                self._put(f"{i}.w_gp", torch.cat([pack.pack_b(m) for m in r[q + "layer0.group_project_weight"]]))
                self._put_gemm(f"{i}.w3", r[q + "layer1.weight3"])
                self._put(f"{i}.d_ffn", r[q + "layer1.ffn_cos_skip"].reshape(-1))
                self._put_gemm(f"{i}.w_qkv", r[q + "layer2.qkv_weight"])
                self._put(f"{i}.bias", pack.attention_affine_bias(pack.recover_bias_layout(r[q + "layer2.attn_bias"])).reshape(-1))
                self.w[f"{i}.q_scale"] = cp.asarray((r[q + "layer2.attn_scale"].reshape(-1) * SOFTMAX_SCALE).numpy().astype(np.float32))
                self._put_gemm(f"{i}.w_proj", r[q + "layer3.projection_weight"])
                self._put(f"{i}.d_attn", r[q + "layer3.attn_cos_skip"].reshape(-1))
                if block.family == "split_transition":
                    self._put_gemm(f"{i}.w_down", r[q + "layer4.weight"])
            if block.family == "global":
                q = f"block{i}."
                self._put_gemm(f"{i}.w0", r[q + "layer0.weight"])
                self._put_gemm(f"{i}.w1", r[q + "layer1.weight"])
                self._put(f"{i}.d_ffn", r[q + "layer1.ffn_cos_skip"].reshape(-1))
                self._put_gemm(f"{i}.w_qkv", r[q + "layer2.qkv_weight"])
                scale = r[q + "layer2.attn_scale"].reshape(-1) * math.sqrt(32.0) * SOFTMAX_SCALE
                self.w[f"{i}.q_scale"] = cp.asarray(scale.numpy().astype(np.float32))
                self._put_gemm(f"{i}.w_proj", r[q + "layer4.projection_weight"])
                self._put(f"{i}.d_attn", r[q + "layer4.attn_cos_skip"].reshape(-1))
            if block.family == "bridge":
                self._put_gemm(f"{i}.w_conv", r[p + "conv_weight"])
                self._put(f"{i}.sin", r[p + "inp_upsample_sin"])
        self._dummy = cp.zeros(4096, cp.float16)

    # ---- primitive launches ------------------------------------------------------------------------
    def gemm_config(self, m: int, k: int, n: int) -> tuple:
        """Measured table first (tools/tune_gemm.py), then a rule of thumb.
        Returns (BM, BN, BK, WM, WN, KS) for gemm16 or (MA, NB, KS) for gemm.  gemm16 needs k%32==0 and n%64==0;
        the rule of thumb takes it whenever it can, the table may send such a layer to gemm as well."""
        key = (m, k, n)
        if k % 32 == 0 and n % 64 == 0:
            cfg = self.gemm_tuning.get(key)
            if cfg is not None and len(cfg) in (3, 6):
                return tuple(cfg)
            if n % 128 == 0:
                bk = 64 if (k >= 512 and k % 64 == 0) else 32
                bm, bn, wm, wn = (128, 128, 2, 4) if m >= 512 else (64, 128, 2, 4)
                tiles = -(-m // bm) * (n // bn)
                ks = 1
                while tiles * ks < 80 and ks < 4 and k % (bk * ks * 2) == 0:
                    ks *= 2
                return (bm, bn, bk, wm, wn, ks)
            bk = 64 if k % 64 == 0 else 32
            return (64, 64, bk, 2, 2, 1)
        cfg = self.gemm_tuning.get(key)
        if cfg is not None and len(cfg) == 3:
            return tuple(cfg)
        ma, nb = 4, 4
        tiles = -(-m // (32 * ma)) * (n // (8 * nb))
        ks = 1
        while tiles * ks < 640 and ks < 4 and (k // 16) // (ks * 2) >= 4:
            ks *= 2
        return ma, nb, ks

    def gemm(self, name: str, a, weight: str, n: int, *, res=None, act: bool = False, rnd: bool = False):
        """a: [..., K] -> [..., N].  res = (R tensor, diag weight name)."""
        lead = a.shape[:-1]
        k = int(a.shape[-1])
        m = int(np.prod(lead))
        if self.gemm_log is not None:
            self.gemm_log.append((name, a, weight, n, res, act, rnd))
        cfg = self.gemm_config(m, k, n)
        out = self.buf(name, lead + (n,))
        r_arr, d_arr = (res[0], self.w[res[1]]) if res is not None else (self._dummy, self._dummy)
        if len(cfg) == 6:
            bm, bn, bk, wm, wn, ks = cfg
            tiles_n = n // bn
            tiles = tiles_n * -(-m // bm)
            block = (wm * wn * 32,)
            if ks == 1:
                fn = self.fn("gemm16", "gemm16", BM=bm, BN=bn, BK=bk, WM=wm, WN=wn, KS=1,
                             GEMM_RES=int(res is not None), GEMM_ACT=int(act), GEMM_ROUND=int(rnd))
                self._launch(f"gemm {name:<10} M{m} K{k} N{n} {bm}x{bn}x{bk}", fn, (tiles, 1), block,
                             (a, self.w[weight], out, r_arr, d_arr, np.int32(m), np.int32(k), np.int32(n), np.int32(tiles_n)))
            else:
                part = self.scratch("gemm16_ks", ks * m * n)
                fn = self.fn("gemm16", "gemm16", BM=bm, BN=bn, BK=bk, WM=wm, WN=wn, KS=ks,
                             GEMM_RES=0, GEMM_ACT=0, GEMM_ROUND=0)
                self._launch(f"gemm {name:<10} M{m} K{k} N{n} {bm}x{bn}x{bk}k{ks}", fn, (tiles, ks), block,
                             (a, self.w[weight], part, r_arr, d_arr, np.int32(m), np.int32(k), np.int32(n), np.int32(tiles_n)))
                rfn = self.fn("gemm16", "gemm16_reduce", BM=bm, BN=bn, BK=bk, WM=wm, WN=wn, KS=ks,
                              GEMM_RES=int(res is not None), GEMM_ACT=int(act), GEMM_ROUND=int(rnd))
                vecs = (m * n) // 8
                self._launch(f"gemm_red {name:<6} M{m} N{n} k{ks}", rfn, (-(-vecs // 256),), (256,),
                             (part, out, r_arr, d_arr, np.int32(m), np.int32(n)))
            return out
        ma, nb, ks = cfg
        tiles_n = (n // 8) // nb
        tiles = tiles_n * -(-m // (32 * ma))
        fn = self.fn("gemm", "gemm", MA=ma, NB=nb, KSPLIT=ks, GEMM_RES=int(res is not None), GEMM_ACT=int(act), GEMM_ROUND=int(rnd))
        if ks == 1:
            grid, block, smem = (-(-tiles // 2),), (64,), 0
        else:
            grid, block, smem = (tiles,), (32 * ks,), ks * ma * nb * 512
        self._launch(f"gemm {name:<10} M{m} K{k} N{n} ma{ma} nb{nb} ks{ks}", fn, grid, block,
                     (a, self.w[self.packed(weight)], out, r_arr, d_arr, np.int32(m), np.int32(k), np.int32(n), np.int32(tiles_n)), shared_mem=smem)
        return out

    def pool(self, name: str, x, ho: int, wo: int, *, rnd: bool = True):
        hi, wi, c = (int(v) for v in x.shape)
        out = self.buf(name, (ho, wo, c))
        threads = ho * wo * (c // 8)
        self._launch(f"pool2 {name} {ho}x{wo}x{c}", self.fn("resample", "pool2", POOL_ROUND=int(rnd)), (-(-threads // 256),), (256,),
            (x, out, np.int32(hi), np.int32(wi), np.int32(ho), np.int32(wo), np.int32(c)))
        return out

    def up_merge(self, name: str, low, skip, scale: str):
        h, w_, c = (int(v) for v in skip.shape)
        out = self.buf(name, (h, w_, c))
        threads = h * w_ * (c // 8)
        self._launch(f"up_merge {name} {h}x{w_}x{c}", self.fn("resample", "up_merge"), (-(-threads // 256),), (256,),
            (low, skip, self.w[scale], out, np.int32(h), np.int32(w_), np.int32(low.shape[1]), np.int32(c)))
        return out

    def _windows(self, h: int, w_: int, index: int):
        oy, ox = self.topo.window_origin(index)
        return (w_ - ox + 7) // 8, (h - oy + 7) // 8, oy, ox

    def win32(self, name: str, index: int, in0, in1, *, in_mode: int, out_mode: int):
        h, w_ = int(in0.shape[0]), int(in0.shape[1])
        out = self.buf(name, (h, w_, 4 if out_mode == 2 else 32))
        nwx, nwy, oy, ox = self._windows(h, w_, index)
        g = lambda key: self.w.get(f"{index}.{key}", self._dummy)  # noqa: E731
        fn = self.fn("win32", "win32", IN_MODE=in_mode, OUT_MODE=out_mode)
        self._launch(f"win32 {name} {h}x{w_} in{in_mode} out{out_mode}", fn, (nwx, nwy), (64,), (in0, in1 if in1 is not None else in0, out, g("w_in"), g("w1"), g("w2"), g("d_ffn"), g("w_qkv"),
                               g("bias"), g("w_proj"), g("d_attn"), g("w_out"), np.float32(self.w[f"{index}.q_scale"]),
                               np.int32(h), np.int32(w_), np.int32(oy), np.int32(ox)), shared_mem=8192)
        return out

    def attn_win(self, name: str, index: int, qkv, heads: int):
        h, w_ = int(qkv.shape[0]), int(qkv.shape[1])
        out = self.buf(name, (h, w_, 32 * heads))
        nwx, nwy, oy, ox = self._windows(h, w_, index)
        fn = self.fn("attn", "attn_win", NH=heads)
        self._launch(f"attn_win {name} {h}x{w_} heads{heads}", fn, (nwx, nwy, heads), (64,), (qkv, out, self.w[f"{index}.bias"], self.w[f"{index}.q_scale"],
                               np.int32(h), np.int32(w_), np.int32(oy), np.int32(ox)), shared_mem=4096)
        return out

    # ---- blocks ------------------------------------------------------------------------------------
    def window_block(self, index: int, x, *, publish: bool, tag: str = ""):
        c = int(x.shape[-1])
        if c == 32:
            return self.win32(f"win{index}{tag}", index, x, None, in_mode=0, out_mode=1 if publish else 0)
        g = c // 32
        tokens = int(x.shape[0]) * int(x.shape[1])
        t = self.buf(f"t{c}", x.shape)
        bwarps = 2 if g == 2 else 4
        self._launch(f"branch_expand C{c} T{tokens}", self.fn("ffn", "branch_expand", GROUPS=g), (-(-tokens // 32), g // bwarps), (32 * bwarps,), (x, t, self.w[f"{index}.w_exp"], self.w[f"{index}.w_bp"], np.int32(tokens)))
        y = self.gemm(f"y{c}", t, f"{index}.w_out", c, res=(x, f"{index}.d_ffn"), rnd=True)
        qkv = self.gemm(f"qkv{c}", y, f"{index}.w_qkv", 3 * c)
        att = self.attn_win(f"att{c}", index, qkv, g)
        return self.gemm(f"win{index}{tag}", att, f"{index}.w_proj", c, res=(y, f"{index}.d_attn"), rnd=publish)

    def split_block(self, index: int, x):
        tokens = int(x.shape[0]) * int(x.shape[1])
        h1 = self.gemm("split_h1", x, f"{index}.w_first", 512, rnd=True)
        u = self.buf("split_u", x.shape)
        self._launch(f"split_group T{tokens}", self.fn("ffn", "split_group"), (-(-tokens // 128), 8), (128,), (h1, u, self.w[f"{index}.w_ge"], self.w[f"{index}.w_gp"], np.int32(tokens)))
        y = self.gemm("split_y", u, f"{index}.w3", 512, res=(x, f"{index}.d_ffn"))
        qkv = self.gemm("split_qkv", y, f"{index}.w_qkv", 1536)
        att = self.attn_win("split_att", index, qkv, 16)
        return self.gemm(f"split{index}", att, f"{index}.w_proj", 512, res=(y, f"{index}.d_attn"), rnd=True)

    def global_block(self, index: int, x):
        n = int(x.shape[0]) * int(x.shape[1])
        nk16 = -(-n // 16)
        hid = self.gemm("g_hid", x, f"{index}.w0", 4096, act=True, rnd=True)
        y = self.gemm("g_y", hid, f"{index}.w1", 1024, res=(x, f"{index}.d_ffn"))
        qkv = self.gemm("g_qkv", y, f"{index}.w_qkv", 3072)
        kt = self.buf("g_kt", (32, 4 * nk16 * 128))
        v = self.buf("g_v", (32, 4 * nk16 * 128))
        self._launch(f"gkv_prep N{n}", self.fn("attn", "gkv_prep"), (-(-n // 32), 8), (128,), (qkv, kt, v, np.int32(n), np.int32(nk16)))
        att = self.buf("g_att", x.shape)
        tasks = -(-n // 32) * 32
        self._launch(f"gattn N{n}", self.fn("attn", "gattn"), (-(-tasks // 4),), (128,), (qkv, kt, v, att, self.w[f"{index}.q_scale"], np.int32(n), np.int32(nk16)))
        return self.gemm(f"global{index}", att, f"{index}.w_proj", 1024, res=(y, f"{index}.d_attn"), rnd=True)

    def downsample(self, index: int, raw, *, pad: bool):
        h, w_, c = (int(v) for v in raw.shape)
        ho, wo = ((_ceil8(h) if pad else h) // 2, (_ceil8(w_) if pad else w_) // 2)
        pooled = self.pool(f"pool{c}", raw, ho, wo, rnd=True)
        return self.gemm(f"down{index}", pooled, f"{index}.w_down", 2 * c, rnd=True)

    def upsample_input(self, index: int, value, skip):
        c = int(skip.shape[-1])
        low = self.gemm(f"uplow{c}", value, f"{index}.w_up", c)
        return self.up_merge(f"upin{index}", low, skip, f"{index}.sin")

    # ---- whole network -----------------------------------------------------------------------------
    def forward(self, features):
        """features: cupy float16 [H][W][16] -> head cupy float16 [H][W][4]."""
        topo = self.topo
        z0 = self.win32("z0", 0, features, None, in_mode=1, out_mode=0)
        h, w_ = int(z0.shape[0]), int(z0.shape[1])
        x = self.pool("x_half", z0, h // 2, w_ // 2, rnd=True)

        skips = []
        for stage in range(4):
            blocks = topo.encoder_stage(stage)
            for index in blocks[:-1]:
                x = self.window_block(index, x, publish=True)
            skips.append(x)
            raw = self.window_block(blocks[-1], x, publish=False)
            x = self.downsample(blocks[-1], raw, pad=blocks[-1] == topo.last_encoder_downsample)

        for index in topo.split_encoder:
            x = self.split_block(index, x)
        split_skip = x
        hs, ws = int(x.shape[0]), int(x.shape[1])
        pooled = self.pool("pool512", x, _ceil8(hs) // 2, _ceil8(ws) // 2, rnd=False)
        x = self.gemm("g_in", pooled, f"{topo.split_encoder[-1]}.w_down", 1024, rnd=True)
        for index in topo.global_stage:
            x = self.global_block(index, x)

        low = self.gemm("bridge_low", x, f"{topo.bridge}.w_conv", 512)
        x = self.up_merge("bridge_out", low, split_skip, f"{topo.bridge}.sin")
        for index in topo.split_decoder:
            x = self.split_block(index, x)

        for stage in reversed(range(4)):
            blocks = topo.decoder_stage(stage)
            x = self.upsample_input(blocks[0], x, skips[stage])
            for index in blocks:
                x = self.window_block(index, x, publish=True, tag="d")

        return self.win32("head", topo.post, z0, x, in_mode=2, out_mode=2)

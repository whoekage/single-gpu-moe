"""Native PyTorch LoRA (Attention+Gate + MoE Experts) for Inkling-2-Mini + 2-second GGUF LoRA export for llama.cpp-next.

Works identically on frozen packed VQCodec (G10/A375) and PackedGGUF (Q4_K_M v1.0/v3.1).
Exports standard `*.lora.gguf` files directly consumable by `llama-server --lora`.

CLI tests:
    .venv/bin/python3 -m lb.ink_lora test-grad
    .venv/bin/python3 -m lb.ink_lora test-attn --model gg/vq_G10.gguf
    .venv/bin/python3 -m lb.ink_lora test-parity --model gg/vq_G10.gguf
"""
import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'llama.cpp-next' / 'gguf-py'))
sys.path.insert(0, str(ROOT / 'lb'))

import ink_model as M

# Internal Inkling key -> (gguf tensor stem, in_features, out_features)
DENSE_SPEC = {
    'wq': ('attn_q', M.D, M.NH * M.HD),          # 2304 -> 3072
    'wk': ('attn_k', M.D, M.NKV * M.HD),         # 2304 -> 1024
    'wv': ('attn_v', M.D, M.NKV * M.HD),         # 2304 -> 1024
    'wo': ('attn_output', M.NH * M.HD, M.D),     # 3072 -> 2304
    'og': ('attn_gate', M.D, M.NH * M.HD),       # 2304 -> 3072
    'wr': ('attn_rel', M.D, M.NH * M.DREL),      # 2304 -> 384
    'sink': ('attn_sink_proj', M.D, M.NH),       # 2304 -> 24
}
DEFAULT_DENSE_TARGETS = ('wq', 'wk', 'wv', 'wo', 'og')


@torch.no_grad()
def base_expert_weights(cd, layer: int, e: int):
    """Return frozen (W13 [D, D], W2 [D, FF]) for expert `e` of `layer` from either VQCodec or PackedGGUF."""
    if hasattr(cd, '_dense') and hasattr(cd, 'd0'):
        # VQCodec / GridCodec
        d13 = cd.d0[f'{layer}_gu'][e] * cd.mul[f'{layer}_gu'][e]
        d2 = cd.d0[f'{layer}_dn'][e] * cd.mul[f'{layer}_dn'][e]
        return cd._dense(layer, 'gu', e, d13), cd._dense(layer, 'dn', e, d2)
    return cd.weights(layer, e)


def _plan_experts(idx: torch.Tensor):
    """Sort token-slot pairs by expert id -> (order, tok, spans[(e, offset, count)])."""
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = order // idx.shape[1]
    cnt = torch.bincount(flat, minlength=M.NE).tolist()
    o, spans = 0, []
    for e, n in enumerate(cnt):
        if n:
            spans.append((e, o, n))
            o += n
    return order, tok, spans


class _LoraMoE(torch.autograd.Function):
    """Memory-efficient MoE forward+backward with frozen packed base weights and O(r) low-rank expert LoRA.

    Does NOT materialize dense [D, D] or [D, FF] gradients; computes exact low-rank dA, dB per active expert.
    """

    @staticmethod
    def forward(ctx, x, w, gu_A, gu_B, dn_A, dn_B, base_cd, layer, idx, scale_moe):
        base_cd.prepare(layer)
        order, tok, spans = _plan_experts(idx)
        ww = w.reshape(-1)[order]
        y = torch.zeros(x.shape[0], M.D, dtype=torch.float32, device=x.device)
        has_lora = gu_A is not None
        for e, o, n in spans:
            t = tok[o:o + n]
            xe = x[t]
            W13, W2 = base_expert_weights(base_cd, layer, e)
            gu = F.linear(xe.to(W13.dtype), W13).float()
            if has_lora:
                h_gu = F.linear(xe.float(), gu_A[e].float())               # [n, r]
                gu = gu + scale_moe * F.linear(h_gu, gu_B[e].float())      # [n, D]
            a = M.situ(gu)
            ye = F.linear(a.to(W2.dtype), W2).float()
            if has_lora:
                h_dn = F.linear(a.float(), dn_A[e].float())                # [n, r]
                ye = ye + scale_moe * F.linear(h_dn, dn_B[e].float())      # [n, D]
            y.index_add_(0, t, ye * ww[o:o + n, None])
        base_cd.release(layer)
        ctx.save_for_backward(x, w, gu_A, gu_B, dn_A, dn_B)
        ctx.misc = (base_cd, layer, idx, scale_moe)
        return y

    @staticmethod
    def backward(ctx, gy):
        x, w, gu_A, gu_B, dn_A, dn_B = ctx.saved_tensors
        base_cd, layer, idx, scale_moe = ctx.misc
        base_cd.prepare(layer)
        order, tok, spans = _plan_experts(idx)
        ww = w.reshape(-1)[order]
        has_lora = gu_A is not None
        need_lora = has_lora and (
            ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or
            ctx.needs_input_grad[4] or ctx.needs_input_grad[5]
        )

        gx = torch.zeros_like(x, dtype=torch.float32)
        gw = torch.zeros(w.numel(), dtype=torch.float32, device=x.device)
        g_gu_A = torch.zeros_like(gu_A, dtype=torch.float32) if need_lora else None
        g_gu_B = torch.zeros_like(gu_B, dtype=torch.float32) if need_lora else None
        g_dn_A = torch.zeros_like(dn_A, dtype=torch.float32) if need_lora else None
        g_dn_B = torch.zeros_like(dn_B, dtype=torch.float32) if need_lora else None

        for e, o, n in spans:
            t = tok[o:o + n]
            xe = x[t].float()
            W13, W2 = base_expert_weights(base_cd, layer, e)
            gu_val = F.linear(xe.to(W13.dtype), W13).float()
            if has_lora:
                a_gu = gu_A[e].float()                                     # [r, D]
                b_gu = gu_B[e].float()                                     # [D, r]
                h_gu = F.linear(xe, a_gu)                                  # [n, r]
                gu_val = gu_val + scale_moe * F.linear(h_gu, b_gu)
            with torch.enable_grad():
                gu_req = gu_val.detach().requires_grad_(True)
                a_req = M.situ(gu_req)
            a_det = a_req.detach().float()
            ye = F.linear(a_det.to(W2.dtype), W2).float()
            if has_lora:
                a_dn = dn_A[e].float()                                     # [r, FF]
                b_dn = dn_B[e].float()                                     # [D, r]
                h_dn = F.linear(a_det, a_dn)                               # [n, r]
                ye = ye + scale_moe * F.linear(h_dn, b_dn)

            ge_raw = gy[t].float()
            gw[order[o:o + n]] = (ge_raw * ye).sum(-1)
            ge = ge_raw * ww[o:o + n, None]                                # [n, D]

            # Backward through down projection (base + LoRA)
            ga = F.linear(ge.to(W2.dtype), W2.t()).float()                 # [n, FF]
            if has_lora:
                ge_b = ge @ b_dn                                           # [n, r]
                ga = ga + scale_moe * (ge_b @ a_dn)                        # [n, FF]
                if need_lora:
                    g_dn_B[e] = scale_moe * (ge.t() @ h_dn)                # [D, r]
                    g_dn_A[e] = scale_moe * (ge_b.t() @ a_det)             # [r, FF]

            # Backward through situ activation
            ggu, = torch.autograd.grad(a_req, gu_req, ga)
            ggu = ggu.float()

            # Backward through gate_up projection (base + LoRA)
            gx_e = F.linear(ggu.to(W13.dtype), W13.t()).float()            # [n, D]
            if has_lora:
                ggu_b = ggu @ b_gu                                         # [n, r]
                gx_e = gx_e + scale_moe * (ggu_b @ a_gu)                   # [n, D]
                if need_lora:
                    g_gu_B[e] = scale_moe * (ggu.t() @ h_gu)               # [D, r]
                    g_gu_A[e] = scale_moe * (ggu_b.t() @ xe)               # [r, D]
            gx.index_add_(0, t, gx_e)

        base_cd.release(layer)
        if need_lora:
            g_gu_A = g_gu_A.to(gu_A.dtype)
            g_gu_B = g_gu_B.to(gu_B.dtype)
            g_dn_A = g_dn_A.to(dn_A.dtype)
            g_dn_B = g_dn_B.to(dn_B.dtype)
        return gx.to(x.dtype), gw.view_as(w).to(w.dtype), g_gu_A, g_gu_B, g_dn_A, g_dn_B, None, None, None, None


class LoraMoECodec(M.ExpertCodec):
    """ExpertCodec wrapper applying InklingLoRA MoE adapters on top of any frozen ExpertCodec."""

    def __init__(self, base_cd, lora: 'InklingLoRA'):
        super().__init__()
        self.base_cd = base_cd
        self.lora = lora

    def forward(self, layer, pass_idx, x, idx, w):
        if self.lora.enabled and str(layer) in self.lora.moe_gu_A:
            k = str(layer)
            return _LoraMoE.apply(
                x, w,
                self.lora.moe_gu_A[k], self.lora.moe_gu_B[k],
                self.lora.moe_dn_A[k], self.lora.moe_dn_B[k],
                self.base_cd, layer, idx, self.lora.scale_moe,
            )
        return _LoraMoE.apply(x, w, None, None, None, None, self.base_cd, layer, idx, 0.0)


class InklingLoRA(nn.Module):
    """Attention+Gate and MoE Expert LoRA parameters for Inkling-2-Mini."""

    def __init__(
        self,
        r_attn: int = 16,
        alpha_attn: float = 32.0,
        dense_targets=DEFAULT_DENSE_TARGETS,
        r_moe: int = 4,
        alpha_moe: float = 8.0,
        layers=range(M.NL),
        moe_layers=None,
        device='cuda',
        dtype=torch.float32,
        moe_dtype=torch.bfloat16,
        seed: int = 42,
    ):
        super().__init__()
        self.r_attn = int(r_attn)
        self.alpha_attn = float(alpha_attn)
        self.scale_attn = (self.alpha_attn / self.r_attn) if self.r_attn > 0 else 0.0
        self.dense_targets = tuple(dense_targets)
        self.r_moe = int(r_moe)
        self.alpha_moe = float(alpha_moe)
        self.scale_moe = (self.alpha_moe / self.r_moe) if self.r_moe > 0 else 0.0
        self.layers = list(layers)
        self.moe_layers = list(layers if moe_layers is None else moe_layers)
        self.enabled = True

        gen = torch.Generator(device='cpu').manual_seed(seed)
        self.dense_A = nn.ParameterDict()
        self.dense_B = nn.ParameterDict()
        if self.r_attn > 0:
            for l in self.layers:
                for tgt in self.dense_targets:
                    _, din, dout = DENSE_SPEC[tgt]
                    k = f'L{l}_{tgt}'
                    a = torch.empty((self.r_attn, din), dtype=torch.float32)
                    nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
                    b = torch.zeros((dout, self.r_attn), dtype=torch.float32)
                    self.dense_A[k] = nn.Parameter(a.to(device=device, dtype=dtype))
                    self.dense_B[k] = nn.Parameter(b.to(device=device, dtype=dtype))

        self.moe_gu_A = nn.ParameterDict()
        self.moe_gu_B = nn.ParameterDict()
        self.moe_dn_A = nn.ParameterDict()
        self.moe_dn_B = nn.ParameterDict()
        if self.r_moe > 0:
            for l in self.moe_layers:
                k = str(l)
                # Kaiming uniform per expert row-wise: bound = sqrt(1 / in_features)
                b_gu = 1.0 / math.sqrt(M.D)
                b_dn = 1.0 / math.sqrt(M.FF)
                a_gu = torch.empty((M.NE, self.r_moe, M.D), dtype=torch.float32).uniform_(-b_gu, b_gu, generator=gen)
                a_dn = torch.empty((M.NE, self.r_moe, M.FF), dtype=torch.float32).uniform_(-b_dn, b_dn, generator=gen)
                self.moe_gu_A[k] = nn.Parameter(a_gu.to(device=device, dtype=moe_dtype))
                self.moe_gu_B[k] = nn.Parameter(torch.zeros((M.NE, M.D, self.r_moe), device=device, dtype=moe_dtype))
                self.moe_dn_A[k] = nn.Parameter(a_dn.to(device=device, dtype=moe_dtype))
                self.moe_dn_B[k] = nn.Parameter(torch.zeros((M.NE, M.D, self.r_moe), device=device, dtype=moe_dtype))

    def dense_delta(self, key: str, x: torch.Tensor):
        if not self.enabled or key not in self.dense_A:
            return None
        A = self.dense_A[key]
        B = self.dense_B[key]
        h = F.linear(x.to(A.dtype), A)
        return self.scale_attn * F.linear(h, B)

    def attn_params(self):
        return list(self.dense_A.parameters()) + list(self.dense_B.parameters())

    def moe_params(self):
        return (
            list(self.moe_gu_A.parameters()) + list(self.moe_gu_B.parameters()) +
            list(self.moe_dn_A.parameters()) + list(self.moe_dn_B.parameters())
        )

    def param_counts(self):
        na = sum(p.numel() for p in self.attn_params())
        nm = sum(p.numel() for p in self.moe_params())
        return {'attn': na, 'moe': nm, 'total': na + nm}

    def config(self):
        return {
            'r_attn': self.r_attn,
            'alpha_attn': self.alpha_attn,
            'dense_targets': list(self.dense_targets),
            'r_moe': self.r_moe,
            'alpha_moe': self.alpha_moe,
            'layers': self.layers,
            'moe_layers': self.moe_layers,
        }


def attach_lora(model: M.Inkling, base_cd: M.ExpertCodec, lora: InklingLoRA) -> LoraMoECodec:
    """Freeze base model/codec parameters and wire `lora` onto both attention and MoE."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in base_cd.parameters():
        p.requires_grad_(False)
    model.lora = lora
    cd_wrap = LoraMoECodec(base_cd, lora)
    model.codec = cd_wrap
    return cd_wrap


def save_lora(lora: InklingLoRA, path: str | Path, extra: dict | None = None):
    payload = {
        'config': lora.config(),
        'state_dict': {k: v.detach().cpu() for k, v in lora.state_dict().items()},
        'extra': extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_lora(path: str | Path, device='cuda', dtype=torch.float32, moe_dtype=torch.bfloat16) -> InklingLoRA:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    cfg = payload['config']
    lora = InklingLoRA(
        r_attn=cfg['r_attn'],
        alpha_attn=cfg['alpha_attn'],
        dense_targets=cfg['dense_targets'],
        r_moe=cfg['r_moe'],
        alpha_moe=cfg['alpha_moe'],
        layers=cfg['layers'],
        moe_layers=cfg['moe_layers'],
        device=device,
        dtype=dtype,
        moe_dtype=moe_dtype,
    )
    lora.load_state_dict(payload['state_dict'], strict=True)
    return lora


@torch.no_grad()
def export_gguf_lora(lora: InklingLoRA, out_path: str | Path, dtype: str = 'f16') -> Path:
    """Export InklingLoRA directly to a native llama.cpp-next `*.lora.gguf` file.

    llama.cpp computes per-tensor scale = `adapter.lora.alpha / rank`.
    To support heterogeneous `(alpha_attn, r_attn)` and `(alpha_moe, r_moe)` exactly under one GGUF alpha,
    we set `alpha_gguf = float(lora.alpha_attn or lora.alpha_moe or 1.0)` and fold `scale_pt / (alpha_gguf / rank)`
    into `B` on export.
    """
    import gguf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np_dt = np.float16 if dtype == 'f16' else np.float32
    alpha_gguf = float(lora.alpha_attn if lora.r_attn > 0 else (lora.alpha_moe if lora.r_moe > 0 else 1.0))

    tmp = out_path.with_suffix(out_path.suffix + '.tmp')
    w = gguf.GGUFWriter(str(tmp), arch='inkling2_loop')
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, 'lora')
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha_gguf)

    # Dense Attention + Gate LoRA tensors
    if lora.r_attn > 0:
        b_mult_attn = lora.scale_attn / (alpha_gguf / lora.r_attn)
        for l in lora.layers:
            for tgt in lora.dense_targets:
                k = f'L{l}_{tgt}'
                if k not in lora.dense_A:
                    continue
                stem, din, dout = DENSE_SPEC[tgt]
                a = lora.dense_A[k].detach().float().cpu().numpy().astype(np_dt)
                b = (lora.dense_B[k].detach().float().cpu().numpy() * b_mult_attn).astype(np_dt)
                assert a.shape == (lora.r_attn, din), (k, a.shape)
                assert b.shape == (dout, lora.r_attn), (k, b.shape)
                w.add_tensor(f'blk.{l}.{stem}.weight.lora_a', a)
                w.add_tensor(f'blk.{l}.{stem}.weight.lora_b', b)

    # MoE Expert LoRA tensors
    if lora.r_moe > 0:
        b_mult_moe = lora.scale_moe / (alpha_gguf / lora.r_moe)
        for l in lora.moe_layers:
            k = str(l)
            if k not in lora.moe_gu_A:
                continue
            gu_a = lora.moe_gu_A[k].detach().float().cpu().numpy().astype(np_dt)
            gu_b = (lora.moe_gu_B[k].detach().float().cpu().numpy() * b_mult_moe).astype(np_dt)
            dn_a = lora.moe_dn_A[k].detach().float().cpu().numpy().astype(np_dt)
            dn_b = (lora.moe_dn_B[k].detach().float().cpu().numpy() * b_mult_moe).astype(np_dt)
            assert gu_a.shape == (M.NE, lora.r_moe, M.D) and gu_b.shape == (M.NE, M.D, lora.r_moe)
            assert dn_a.shape == (M.NE, lora.r_moe, M.FF) and dn_b.shape == (M.NE, M.D, lora.r_moe)
            w.add_tensor(f'blk.{l}.ffn_gate_up_exps.weight.lora_a', gu_a)
            w.add_tensor(f'blk.{l}.ffn_gate_up_exps.weight.lora_b', gu_b)
            w.add_tensor(f'blk.{l}.ffn_down_exps.weight.lora_a', dn_a)
            w.add_tensor(f'blk.{l}.ffn_down_exps.weight.lora_b', dn_b)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, out_path)
    return out_path


# ------------------------------------------------------------------ self-tests

def _cmd_test_grad(_args):
    """CPU unit test comparing analytical _LoraMoE.backward against PyTorch autograd."""
    torch.manual_seed(0)
    old_ne, old_d, old_ff = M.NE, M.D, M.FF
    try:
        M.NE, M.D, M.FF = 6, 32, 16
        N, K, R = 10, 2, 4
        scale = 1.5

        class FakeCodec(M.ExpertCodec):
            def __init__(self):
                super().__init__()
                self.W13 = torch.randn(M.NE, M.D, M.D) * 0.2
                self.W2 = torch.randn(M.NE, M.D, M.FF) * 0.2
            def weights(self, layer, e):
                return self.W13[e], self.W2[e]

        cd = FakeCodec()
        x = torch.randn(N, M.D, requires_grad=True)
        w = torch.softmax(torch.randn(N, K), dim=-1).detach().requires_grad_(True)
        idx = torch.randint(0, M.NE, (N, K))
        gu_A = (torch.randn(M.NE, R, M.D) * 0.1).requires_grad_(True)
        gu_B = (torch.randn(M.NE, M.D, R) * 0.1).requires_grad_(True)
        dn_A = (torch.randn(M.NE, R, M.FF) * 0.1).requires_grad_(True)
        dn_B = (torch.randn(M.NE, M.D, R) * 0.1).requires_grad_(True)
        gy = torch.randn(N, M.D)

        # Custom autograd function
        y1 = _LoraMoE.apply(x, w, gu_A, gu_B, dn_A, dn_B, cd, 0, idx, scale)
        g1 = torch.autograd.grad((y1 * gy).sum(), (x, w, gu_A, gu_B, dn_A, dn_B))

        # Exact reference via standard PyTorch ops
        x2, w2 = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
        gu_A2, gu_B2 = gu_A.detach().requires_grad_(True), gu_B.detach().requires_grad_(True)
        dn_A2, dn_B2 = dn_A.detach().requires_grad_(True), dn_B.detach().requires_grad_(True)
        y2 = torch.zeros_like(y1)
        for n in range(N):
            for k in range(K):
                e = int(idx[n, k])
                W13_eff = cd.W13[e] + scale * (gu_B2[e] @ gu_A2[e])
                W2_eff = cd.W2[e] + scale * (dn_B2[e] @ dn_A2[e])
                a = M.situ(F.linear(x2[n:n + 1], W13_eff))
                y2[n] = y2[n] + w2[n, k] * F.linear(a, W2_eff)[0]
        g2 = torch.autograd.grad((y2 * gy).sum(), (x2, w2, gu_A2, gu_B2, dn_A2, dn_B2))

        fwd_err = (y1 - y2).abs().max().item()
        print(f'forward max_abs_err = {fwd_err:.2e}')
        assert fwd_err < 1e-5, fwd_err
        names = ('x', 'w', 'gu_A', 'gu_B', 'dn_A', 'dn_B')
        for nm, a, b in zip(names, g1, g2):
            err = (a - b).abs().max().item()
            rel = err / max(b.abs().max().item(), 1e-8)
            print(f'  grad {nm:4s}: max_abs={err:.2e}, max_rel={rel:.2e}')
            assert rel < 1e-4, (nm, rel)
        print('PASS test-grad')
    finally:
        M.NE, M.D, M.FF = old_ne, old_d, old_ff


def load_base_for_training(gguf_path: str, vq_pt: str | None = None, device='cuda', dtype=torch.bfloat16, resident='all'):
    """Load Inkling base model + frozen ExpertCodec from either a VQ `.pt` checkpoint or a Q4_K_M GGUF.

    Dense weights (embed, unembed, attention, norms, routers, loop controllers) come directly from `gguf_path`,
    so token IDs ALWAYS match `llama-server -m gguf_path` directly (no vocabmap remapping needed!).
    """
    gguf_p = Path(gguf_path)
    if not vq_pt and gguf_p.stem.startswith('vq_'):
        # Auto-discover matching VQ checkpoint in inkref/
        for cand in (ROOT / 'inkref' / f'{gguf_p.stem}.pt', ROOT / 'inkref' / f'{gguf_p.stem}q.pt'):
            if cand.exists():
                vq_pt = str(cand)
                break
    if vq_pt:
        cd = M.VQCodec(vq_pt, device=device, dtype=torch.float16)
    else:
        cd = M.PackedGGUF(str(gguf_p), device=device, dtype=torch.float16, resident=resident)
    model = M.load('gguf', device=device, dtype=dtype, codec=cd, gguf_path=str(gguf_p))
    model.h16 = True
    model.seq_ckpt = True
    return model, cd


def _cmd_test_attn(args):
    """GPU test: verify chunked attention matches full attention and check 4096-token backward VRAM."""
    dev = 'cuda'
    model, cd = load_base_for_training(args.model, args.vq_pt, device=dev, dtype=torch.bfloat16)
    lora = InklingLoRA(r_attn=16, r_moe=4, device=dev, dtype=torch.float32, moe_dtype=torch.bfloat16)
    attach_lora(model, cd, lora)

    torch.manual_seed(0)
    toks = torch.randint(10, 50000, (1, 1024), device=dev)
    with torch.no_grad():
        model.attn_chunk = 0
        h0 = model.hidden(toks, ckpt=False)
        model.attn_chunk = 256
        h1 = model.hidden(toks, ckpt=False)
    diff = (h0.float() - h1.float()).abs()
    print(f'T=1024 chunk=256 vs full: max_abs={diff.max().item():.2e}, mean_abs={diff.mean().item():.2e}')
    assert diff.max().item() < 1e-2, diff.max().item()

    # Memory test at T=4096 with backward
    torch.cuda.reset_peak_memory_stats()
    model.attn_chunk = 512
    toks4 = torch.randint(10, 50000, (1, args.seq_len), device=dev)
    t0 = time.time()
    h4 = model.hidden(toks4, ckpt=True)
    w = torch.ones((1, args.seq_len - 1), device=dev)
    loss, lp, _, _ = model.ce(h4[:, :-1], toks4[:, 1:], w)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f'T={args.seq_len} fwd+bwd: {time.time() - t0:.1f}s, peak_vram={peak:.2f} GB, loss={loss.item():.4f}')
    assert peak < 23.0, f'peak VRAM too high: {peak:.2f} GB'
    print('PASS test-attn')


def _cmd_test_parity(args):
    """GPU test: verify PyTorch + non-zero InklingLoRA matches llama.cpp-next `llama-server --lora`."""
    import json
    import urllib.request
    os.environ.setdefault('LB_BIN', str(ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin'))
    sys.path.insert(0, str(ROOT / 'eval'))
    import stand as ST
    ST.BIN = Path(os.environ['LB_BIN'])

    dev = 'cuda'
    lora = InklingLoRA(
        r_attn=args.r_attn, alpha_attn=float(args.r_attn),
        r_moe=args.r_moe, alpha_moe=float(args.r_moe) * 2.0,
        device='cpu', dtype=torch.float32, moe_dtype=torch.float32, seed=123,
    )
    # Give B small non-zero random weights so LoRA delta is non-trivial (~0.05-0.3 nats)
    with torch.no_grad():
        gen = torch.Generator(device='cpu').manual_seed(999)
        for p in lora.dense_B.values():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.04)
        for p in lora.moe_gu_B.values():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.04)
        for p in lora.moe_dn_B.values():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.04)

    with tempfile.TemporaryDirectory() as td:
        lora_path = Path(td) / 'test_parity.lora.gguf'
        t0 = time.time()
        export_gguf_lora(lora, lora_path, dtype='f16')
        print(f'exported {lora_path.name}: {lora_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.2f}s')

        prompt = 'def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n'
        # 1. Get token IDs and base/lora logprobs from llama-server (llama.cpp-next)
        os.environ.setdefault('LB_BIN', str(ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin'))

        def server_logprobs(extra_flags):
            srv_log = Path(td) / 'srv.log'
            try:
                with ST.Server(Path(args.model), 99, 2048, 1, srv_log, extra_flags) as srv:
                    tok_req = urllib.request.Request(
                        srv.url + '/tokenize',
                        data=json.dumps({'content': prompt, 'add_special': True}).encode(),
                        headers={'Content-Type': 'application/json'},
                    )
                    toks = json.load(urllib.request.urlopen(tok_req))['tokens']
                    comp_req = urllib.request.Request(
                        srv.url + '/completion',
                        data=json.dumps({'prompt': toks, 'n_predict': 24, 'temperature': 0.0, 'seed': 1, 'n_probs': 1, 'return_tokens': True}).encode(),
                        headers={'Content-Type': 'application/json'},
                    )
                    res = json.load(urllib.request.urlopen(comp_req))
                    probs = [p['logprob'] for p in res.get('completion_probabilities', [])]
                    return toks, res['tokens'], probs
            except Exception:
                if srv_log.exists():
                    tail = '\n'.join(srv_log.read_text(encoding='utf-8', errors='replace').splitlines()[-25:])
                    print(f'[srv.log tail]\n{tail}', flush=True)
                raise

        ptoks, gtoks_base, lp_srv_base = server_logprobs([])
        _, gtoks_lora, lp_srv_lora = server_logprobs(['--lora', str(lora_path)])
        print(f'server base gen ({len(gtoks_base)} tok): {gtoks_base[:8]}  lp[:4]={[round(x, 3) for x in lp_srv_base[:4]]}')
        print(f'server lora gen ({len(gtoks_lora)} tok): {gtoks_lora[:8]}  lp[:4]={[round(x, 3) for x in lp_srv_lora[:4]]}')

        # 2. Load PyTorch base+VQ on GPU strictly AFTER llama-server exits
        model, cd = load_base_for_training(args.model, args.vq_pt, device=dev, dtype=torch.float32)
        lora.to(dev)
        attach_lora(model, cd, lora)
        def pt_logprobs(prompt_ids, gen_ids, lora_on: bool):
            lora.enabled = lora_on
            seq = prompt_ids + gen_ids
            t_in = torch.tensor([seq], dtype=torch.long, device=dev)
            with torch.no_grad():
                hs = model.hidden(t_in, ckpt=False)[0, len(prompt_ids) - 1:-1]
                W = model.p['unembed']
                lps = F.log_softmax(model.logits(hs, W.to(model.dt)), -1)
                tgt = torch.tensor(gen_ids, dtype=torch.long, device=dev)
                return lps.gather(1, tgt[:, None])[:, 0].cpu().tolist()

        pt_base = pt_logprobs(ptoks, gtoks_base, False)
        pt_lora = pt_logprobs(ptoks, gtoks_lora, True)
        pt_lora_on_base = pt_logprobs(ptoks, gtoks_base, True)

        base_gap = float(np.mean(np.abs(np.array(pt_base) - np.array(lp_srv_base))))
        lora_gap = float(np.mean(np.abs(np.array(pt_lora) - np.array(lp_srv_lora))))
        delta_norm = float(np.mean(np.abs(np.array(pt_lora_on_base) - np.array(pt_base))))
        print(f'PT vs llama-server base mean |d_logp| = {base_gap:.4f}')
        print(f'PT vs llama-server LoRA mean |d_logp| = {lora_gap:.4f}')
        print(f'LoRA effect magnitude   mean |delta|  = {delta_norm:.4f}')
        assert delta_norm > 0.02, f'LoRA effect too small to test: {delta_norm}'
        assert lora_gap < base_gap + 0.25 * delta_norm, (base_gap, lora_gap, delta_norm)
        print('PASS test-parity')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('test-grad')
    p_attn = sub.add_parser('test-attn')
    p_attn.add_argument('--model', default=str(ROOT / 'gg' / 'vq_G10.gguf'))
    p_attn.add_argument('--vq-pt', default='')
    p_attn.add_argument('--seq-len', type=int, default=4096)
    p_par = sub.add_parser('test-parity')
    p_par.add_argument('--model', default=str(ROOT / 'gg' / 'vq_G10.gguf'))
    p_par.add_argument('--vq-pt', default='')
    p_par.add_argument('--r-attn', type=int, default=16)
    p_par.add_argument('--r-moe', type=int, default=4)
    args = ap.parse_args()
    if args.cmd == 'test-grad':
        _cmd_test_grad(args)
    elif args.cmd == 'test-attn':
        _cmd_test_attn(args)
    elif args.cmd == 'test-parity':
        _cmd_test_parity(args)


if __name__ == '__main__':
    main()

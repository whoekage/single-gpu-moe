#!/usr/bin/env python3
"""VQ4 MoE Compressor + Optional Dense LoRA Merger for Qwen4-35B-A3B (lb/vq_qwen4.py).

Cognition-First bit allocation on Qwen4-35B-A3B:
  - Cognitive Core UNTOUCHED in Q8_0/Q6_K: all Attention, GatedDeltaNet (SSM),
    Shared Experts, Routers, Embeddings/LM-Head, and blk.40 (MTP draft layer).
  - Engram (`per_layer_token_embd.weight`, 11.52 GB): untouched in shard 2 (CPU RAM, symlinked).
  - Optional 2D LoRA GGUF merged directly into its target Q8_0 dense tensors (zero runtime overhead).
  - 120 Routed MoE Expert tensors (`blk.0..39.ffn_{gate,up,down}_exps.weight`, 16.14 GB -> ~11.1 GB)
    compressed into our compiled CUDA VQ4_12 (3.00 bpw) / VQ4_10 (2.50 bpw) + F32 per-row scales.

Usage:
    python3 lb/vq_qwen4.py \
        --in-gguf /path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
        --out-gguf out/vq_qwen4_35b_v1-00001-of-00002.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
LLAMA_DIR = Path(os.environ.get('LB_LLAMA_DIR', str(ROOT / 'llama.cpp')))
os.environ['LB_LLAMA_DIR'] = str(LLAMA_DIR)
os.environ['LB_GGUF_REPO'] = '1'
sys.path.insert(0, str(LLAMA_DIR / 'gguf-py'))
sys.path.insert(0, str(ROOT / 'lb'))

import gguf  # noqa: E402
import lb_export as X  # noqa: E402


@torch.no_grad()
def vq4_encode_experts_gpu(
    W_cpu: np.ndarray,
    cb_gpu: torch.Tensor,
    cd_iters: int = 2,
    expert_batch: int = 16,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Encode 3D MoE tensor W_cpu [E, R, C] into VQ4 indices [E, R, C//4] and F32 row scales [E, R].

    Uses exact per-row least-squares scaling with `cd_iters` coordinate-descent passes on GPU.
    """
    E, R, C = W_cpu.shape
    dim = cb_gpu.shape[1]
    assert dim == 4 and C % 32 == 0, (dim, C)
    K = cb_gpu.shape[0]
    c2 = cb_gpu.square().sum(1)[None]  # [1, K]
    cb_t = cb_gpu.t().contiguous()     # [dim, K]

    all_idx = np.empty((E, R, C // dim), dtype=np.uint16)
    all_sc = np.empty((E, R), dtype=np.float32)
    tot_err = 0.0
    tot_nrm = 0.0

    for e0 in range(0, E, expert_batch):
        e1 = min(E, e0 + expert_batch)
        W = torch.from_numpy(np.ascontiguousarray(W_cpu[e0:e1])).to(cb_gpu.device, dtype=torch.float32)  # [B, R, C]
        # Initial RMS scale per row
        s = W.square().mean(dim=-1).sqrt().clamp_min(1e-8)  # [B, R]
        a = None
        for _ in range(max(1, cd_iters)):
            Wn = (W / s.unsqueeze(-1)).reshape(-1, dim)  # [B*R*(C/4), 4]
            # Chunked exact nearest codeword search (avoid giant [N, 4096] alloc)
            N = Wn.shape[0]
            a_flat = torch.empty(N, dtype=torch.long, device=W.device)
            chunk = 131072 if K <= 1024 else 32768
            for i in range(0, N, chunk):
                # argmin ||x - c||^2 = argmin (||c||^2 - 2 x @ c^T)
                a_flat[i:i + chunk] = torch.addmm(c2, Wn[i:i + chunk], cb_t, alpha=-2.0).argmin(dim=1)
            a = a_flat.view(e1 - e0, R, C // dim)
            Q = cb_gpu[a_flat].view_as(W)
            # Exact least-squares row scale for chosen codewords
            s = (W * Q).sum(dim=-1) / Q.square().sum(dim=-1).clamp_min(1e-12)

        Q = cb_gpu[a.reshape(-1)].view_as(W)
        diff = W - Q * s.unsqueeze(-1)
        tot_err += float(diff.square().sum().item())
        tot_nrm += float(W.square().sum().item())
        all_idx[e0:e1] = a.cpu().numpy().astype(np.uint16)
        all_sc[e0:e1] = s.cpu().numpy().astype(np.float32)

    return all_idx, all_sc, tot_err, tot_nrm


def choose_vq_type(tensor_name: str, mode: str) -> str | None:
    """Decide VQ4 type for each tensor; return None to keep untouched."""
    m = re.match(r'^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$', tensor_name)
    if not m:
        return None
    layer = int(m.group(1))
    kind = m.group(2)
    # Keep blk.40 (MTP draft layer) untouched so speculative acceptance stays 100% lossless!
    if layer >= 40:
        return None
    if mode == 'all12':
        return 'vq4_12'
    if mode == 'all10':
        return 'vq4_10'
    # Default 'g10' (Cognition-First mixed precision):
    # - All down_exps (residual write) = VQ4_12 (3.00 bpw)
    # - Edge layers 0-3 and 36-39 gate/up = VQ4_12 (3.00 bpw)
    # - Middle layers 4-35 gate/up = VQ4_10 (2.50 bpw)
    if kind == 'down' or layer <= 3 or layer >= 36:
        return 'vq4_12'
    return 'vq4_10'


def load_lora_deltas(lora_gguf: str) -> dict[str, np.ndarray]:
    """Load 2D LoRA adapter GGUF into {base_weight_name: float32 delta [out, in]}."""
    r = gguf.GGUFReader(lora_gguf)
    alpha_f = r.get_field('adapter.lora.alpha')
    alpha = float(alpha_f.contents()) if alpha_f is not None else 0.0
    by_base: dict[str, dict[str, np.ndarray]] = {}
    for t in r.tensors:
        if t.name.endswith('.lora_a'):
            base = t.name[:-len('.lora_a')]
            by_base.setdefault(base, {})['a'] = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        elif t.name.endswith('.lora_b'):
            base = t.name[:-len('.lora_b')]
            by_base.setdefault(base, {})['b'] = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
    deltas = {}
    for base, ab in by_base.items():
        A = ab['a']  # [rank, in]
        B = ab['b']  # [out, rank]
        rank = A.shape[0]
        scale = (alpha / rank) if alpha else 1.0
        deltas[base] = (B @ A) * scale
    return deltas


def copy_metadata_fields(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, new_split_tensor_count: int | None) -> None:
    """Copy all non-GGUF-internal metadata KV fields verbatim, updating split.tensors.count if split."""
    for f in reader.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        if f.name == 'split.tensors.count' and new_split_tensor_count is not None:
            writer.add_key_value('split.tensors.count', int(new_split_tensor_count), f.types[0])
            continue
        vt = f.types[0]
        writer.add_key_value(
            f.name,
            f.contents(),
            vt,
            sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-gguf', required=True, help='Shard 1 of Qwen4-35B-A3B GGUF')
    ap.add_argument('--out-gguf', required=True, help='Output shard 1 GGUF path')
    ap.add_argument('--lora-gguf', default='', help='Optional 2D LoRA adapter GGUF to merge into dense weights')
    ap.add_argument('--mode', default='g10', choices=('g10', 'all12', 'all10'))
    ap.add_argument('--cd-iters', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-layers', type=int, default=999, help='Debug: limit VQ compression to layers < max-layers')
    args = ap.parse_args()

    t_all = time.time()
    in_path = Path(args.in_gguf).resolve()
    out_path = Path(args.out_gguf).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load compiled-in constant VQ4 codebooks (int8 / 32)
    npz_path = LLAMA_DIR / 'gguf-py' / 'gguf' / 'vq_tables.npz'
    z = np.load(npz_path)
    codebooks = {
        name: torch.from_numpy(z[name].astype(np.float32) / 32.0).to(args.device)
        for name in ('vq4_10', 'vq4_12')
    }
    print(f'Loaded VQ4 tables from {npz_path}: { {k: tuple(v.shape) for k, v in codebooks.items()} }', flush=True)

    lora_deltas = load_lora_deltas(args.lora_gguf) if args.lora_gguf else {}
    if lora_deltas:
        print(f'Loaded {len(lora_deltas)} LoRA deltas from {args.lora_gguf}', flush=True)

    reader = gguf.GGUFReader(str(in_path))
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()

    # Pass 1: Plan all tensors & exact byte shapes for zero-RAM streaming write
    plan = []
    n_vq = 0
    for t in reader.tensors:
        vt = choose_vq_type(t.name, args.mode)
        if vt is not None and int(t.name.split('.')[1]) < args.max_layers:
            bits = int(vt.split('_')[1])
            # t.shape is ggml order [C, R, E]; numpy order is (E, R, C)
            C, R, E = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            block_bytes = (32 // 4) * bits // 8  # 10 for VQ4_10, 12 for VQ4_12
            vq_shape = (E, R, (C // 32) * block_bytes)
            raw_dtype = getattr(gguf.GGMLQuantizationType, vt.upper())
            plan.append(('vq', t, vt, vq_shape, raw_dtype))
            plan.append(('scale', t, vt, (E, R), None))
            n_vq += 1
        elif t.name in lora_deltas:
            plan.append(('lora', t, None, t.data.shape, t.tensor_type))
        else:
            plan.append(('copy', t, None, t.data.shape, t.tensor_type))

    split_cnt_f = reader.get_field('split.tensors.count')
    new_split_cnt = (int(split_cnt_f.contents()) + n_vq) if split_cnt_f is not None else None
    print(f'Source: {in_path.name} ({len(reader.tensors)} tensors, arch={arch}); VQ4 target={n_vq} MoE tensors, new split.tensors.count={new_split_cnt}', flush=True)

    writer = gguf.GGUFWriter(str(out_path), arch=arch, endianess=reader.endianess)
    al = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if al is not None:
        writer.data_alignment = al.contents()
    copy_metadata_fields(reader, writer, new_split_cnt)

    for kind, t, vt, sh, tt in plan:
        if kind == 'vq':
            dt = np.dtype(np.uint8)
            writer.add_tensor_info(t.name, sh, dt, int(np.prod(sh)) * dt.itemsize, tt)
        elif kind == 'scale':
            dt = np.dtype(np.float32)
            sname = t.name[:-len('.weight')] + '.scale'
            writer.add_tensor_info(sname, sh, dt, int(np.prod(sh)) * dt.itemsize, None)
        else:
            writer.add_tensor_info(t.name, sh, t.data.dtype, t.data.nbytes, tt)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # Pass 2: Stream tensors to disk one by one (low RAM, full GPU speed!)
    tot_err = 0.0
    tot_nrm = 0.0
    n_merged_lora = 0
    n_encoded = 0
    vq_bytes_before = 0
    vq_bytes_after = 0
    pending_scale: np.ndarray | None = None

    for kind, t, vt, sh, tt in plan:
        if kind == 'vq':
            t0 = time.time()
            vq_bytes_before += t.n_bytes
            W_f32 = gguf.dequantize(t.data, t.tensor_type)  # [E, R, C]
            bits = int(vt.split('_')[1])
            idx, sc, e2, n2 = vq4_encode_experts_gpu(W_f32, codebooks[vt], cd_iters=args.cd_iters)
            E, R = idx.shape[:2]
            packed = np.stack([X.vq_pack(idx[e].astype(np.int64), bits, 4).reshape(R, -1) for e in range(E)])
            assert tuple(packed.shape) == tuple(sh), (t.name, packed.shape, sh)
            writer.write_tensor_data(np.ascontiguousarray(packed))
            pending_scale = np.ascontiguousarray(sc, dtype=np.float32)
            vq_bytes_after += packed.nbytes + pending_scale.nbytes
            tot_err += e2
            tot_nrm += n2
            n_encoded += 1
            if n_encoded % 12 == 0 or n_encoded == n_vq or n_encoded <= 3:
                print(
                    f'  [{n_encoded:3d}/{n_vq}] {t.name:32s} {t.tensor_type.name:6s}->{vt.upper():6s} '
                    f'{t.n_bytes/1e6:5.1f}->{((packed.nbytes+pending_scale.nbytes)/1e6):5.1f}MB '
                    f'rel_err={e2/max(n2,1e-12):.4f} ({time.time()-t0:.1f}s)',
                    flush=True,
                )
        elif kind == 'scale':
            assert pending_scale is not None and tuple(pending_scale.shape) == tuple(sh)
            writer.write_tensor_data(pending_scale)
            pending_scale = None
        elif kind == 'lora':
            W_f32 = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
            delta = lora_deltas[t.name]
            assert W_f32.shape == delta.shape, f'{t.name}: {W_f32.shape} vs {delta.shape}'
            q_new = gguf.quants.quantize(W_f32 + delta, t.tensor_type)
            assert q_new.nbytes == t.data.nbytes, (t.name, q_new.nbytes, t.data.nbytes)
            writer.write_tensor_data(np.ascontiguousarray(q_new))
            n_merged_lora += 1
        else:
            writer.write_tensor_data(np.ascontiguousarray(t.data))

    writer.close()

    # Symlink shard 2 (`per_layer_token_embd.weight` 11.52 GB Engram) next to out_path if split
    if '-00001-of-00002.gguf' in out_path.name and '-00001-of-00002.gguf' in in_path.name:
        src_s2 = in_path.with_name(in_path.name.replace('-00001-of-00002.gguf', '-00002-of-00002.gguf'))
        dst_s2 = out_path.with_name(out_path.name.replace('-00001-of-00002.gguf', '-00002-of-00002.gguf'))
        if src_s2.exists():
            if dst_s2.exists() or dst_s2.is_symlink():
                dst_s2.unlink()
            dst_s2.symlink_to(src_s2)
            print(f'Symlinked shard 2 (Engram CPU RAM): {dst_s2.name} -> {src_s2}', flush=True)

    out_gb = out_path.stat().st_size / 1e9
    in_gb = in_path.stat().st_size / 1e9
    summary = {
        'in_gb': round(in_gb, 2),
        'out_gb': round(out_gb, 2),
        'saved_gb': round(in_gb - out_gb, 2),
        'vq_before_gb': round(vq_bytes_before / 1e9, 2),
        'vq_after_gb': round(vq_bytes_after / 1e9, 2),
        'rel_sq_err': round(tot_err / max(tot_nrm, 1e-12), 5),
        'n_vq_tensors': n_encoded,
        'n_merged_lora': n_merged_lora,
        'mode': args.mode,
        'sec': round(time.time() - t_all, 1),
        'out': str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

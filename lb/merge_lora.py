"""Exact offline merge of dense InklingLoRA adapters into any Inkling GGUF (including VQ4_10/VQ4_12) with 0% speed overhead.

Non-LoRA tensors (VQ4 experts, embed, unembed, norms, routers, etc.) are copied byte-for-byte verbatim.
Dense LoRA-targeted tensors (attn_q, attn_k, attn_v, attn_output, attn_gate, attn_rel, attn_sink_proj) are:
  1. Dequantized to float32 (exact gguf.quants.dequantize),
  2. Merged in float32: W_merged = W_base + scale * (B @ A),
  3. Re-quantized to Q8_0 (preserving original Q8_0 speed & footprint; Q4_K small projections like attn_rel are
     upgraded to Q8_0 for higher merge fidelity at <+12 MB total across 24 layers; F16/F32 tensors stay F16/F32).

CLI:
    .venv/bin/python3 -m lb.merge_lora merge --base gg/vq_G10_v31.gguf --lora adapter.lora.gguf --out gg/merged.gguf
    .venv/bin/python3 -m lb.merge_lora test-parity --base gg/vq_G10_v31.gguf --lora adapter.lora.gguf --merged gg/merged.gguf
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'llama.cpp-next' / 'gguf-py'))
sys.path.insert(0, str(ROOT / 'lb'))

import gguf


def quantize_q8_0(w_f32: np.ndarray) -> np.ndarray:
    """Exact GGML Q8_0 quantization: blocks of 32 values -> (f16 scale, 32 x int8) = 34 bytes/block."""
    assert w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0, f'bad Q8_0 shape {w_f32.shape}'
    rows, cols = w_f32.shape
    nb = cols // 32
    x = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(rows, nb, 32)
    amax = np.max(np.abs(x), axis=-1)                            # [rows, nb]
    d = amax / 127.0                                             # [rows, nb]
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    qs = np.rint(x * inv_d[..., None]).clip(-127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    q_u8 = qs.view(np.uint8)                                     # [rows, nb, 32]
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[..., :2] = d_f16
    out[..., 2:] = q_u8
    return out.reshape(rows, nb * 34)


def dequantize_tensor(t) -> np.ndarray:
    """Dequantize a GGUFReader tensor to float32 in PyTorch [out_features, in_features] layout."""
    # gguf.quants.dequantize returns float32 with shape matching reversed gguf ne = [out_features, in_features]
    arr = gguf.quants.dequantize(t.data, t.tensor_type)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_lora_gguf(path: str | Path, extra_scale: float = 1.0) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Load dense 2D LoRA pairs from a native `*.lora.gguf` file.

    Returns dict: base_tensor_name -> (A [r, in], B [out, r], eff_scale).
    Raises if 3D MoE expert LoRA tensors are present unless explicitly skipped.
    """
    r = gguf.GGUFReader(str(path))
    alpha_f = r.get_field(gguf.Keys.Adapter.LORA_ALPHA)
    alpha = float(alpha_f.contents()) if alpha_f is not None else 1.0
    tmap = {t.name: t for t in r.tensors}
    pairs = {}
    moe_skipped = []
    for name, ta in tmap.items():
        if not name.endswith('.lora_a'):
            continue
        base_name = name[:-len('.lora_a')]
        tb = tmap.get(base_name + '.lora_b')
        assert tb is not None, f'Missing {base_name}.lora_b in {path}'
        a = dequantize_tensor(ta)
        b = dequantize_tensor(tb)
        if a.ndim != 2 or b.ndim != 2:
            moe_skipped.append(base_name)
            continue
        rank = a.shape[0]
        assert b.shape[1] == rank, f'Rank mismatch for {base_name}: A={a.shape}, B={b.shape}'
        eff_scale = (alpha / float(rank)) * float(extra_scale)
        pairs[base_name] = (a, b, eff_scale)
    if moe_skipped:
        raise ValueError(f'Adapter contains {len(moe_skipped)} 3D MoE tensors (cannot merge into VQ4 without re-encoding): {moe_skipped[:3]}')
    return pairs


def merge_gguf(base_path: str | Path, lora_path: str | Path, out_path: str | Path, scale: float = 1.0) -> dict:
    t0 = time.time()
    base_path, lora_path, out_path = Path(base_path), Path(lora_path), Path(out_path)
    pairs = load_lora_gguf(lora_path, extra_scale=scale)
    assert pairs, f'No dense LoRA tensors found in {lora_path}'

    reader = gguf.GGUFReader(str(base_path))
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + '.tmp')
    writer = gguf.GGUFWriter(str(tmp_path), arch=arch, endianess=reader.endianess)
    al = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if al is not None:
        writer.data_alignment = al.contents()

    for f in reader.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        writer.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)

    plan = []
    n_merged = 0
    max_rel_delta = 0.0
    max_quant_err = 0.0
    need = 0

    for t in reader.tensors:
        if t.name in pairs:
            a, b, eff_scale = pairs[t.name]
            w_base = dequantize_tensor(t)                        # [out, in]
            assert w_base.shape == (b.shape[0], a.shape[1]), f'{t.name}: base={w_base.shape}, B={b.shape}, A={a.shape}'
            delta = (eff_scale * (b @ a)).astype(np.float32)
            w_new = w_base + delta
            rel_d = float(np.linalg.norm(delta) / max(np.linalg.norm(w_base), 1e-8))
            max_rel_delta = max(max_rel_delta, rel_d)

            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                out_data = np.ascontiguousarray(w_new, dtype=np.float32)
                out_tt = gguf.GGMLQuantizationType.F32
                out_shape = out_data.shape
            elif t.tensor_type == gguf.GGMLQuantizationType.F16:
                out_data = np.ascontiguousarray(w_new, dtype=np.float16)
                out_tt = gguf.GGMLQuantizationType.F16
                out_shape = out_data.shape
            else:
                # Re-quantize Q8_0 (and small Q4_K like attn_rel) to exact Q8_0 -> 0% speed loss, ~0.002 rel quant err
                out_data = quantize_q8_0(w_new)
                out_tt = gguf.GGMLQuantizationType.Q8_0
                out_shape = out_data.shape
                w_rec = gguf.quants.dequantize(out_data, out_tt)
                qerr = float(np.linalg.norm(w_rec - w_new) / max(np.linalg.norm(w_new), 1e-8))
                max_quant_err = max(max_quant_err, qerr)

            writer.add_tensor_info(t.name, out_shape, out_data.dtype, out_data.nbytes, out_tt)
            plan.append((True, out_data))
            need += out_data.nbytes
            n_merged += 1
        else:
            # Byte-for-byte verbatim copy (preserves VQ4_10, VQ4_12, Q6_K, Q4_K, F32 untouched!)
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            plan.append((False, t))
            need += t.data.nbytes

    free = shutil.disk_usage(out_path.parent).free
    if free - need < 20 * 2 ** 30:
        writer.close()
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f'Not enough disk space: free={free/1e9:.1f} GB, need={need/1e9:.1f} GB (keep >=20 GB free)')

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for is_merged, obj in plan:
        writer.write_tensor_data(obj if is_merged else obj.data)
    writer.close()
    os.replace(tmp_path, out_path)

    return {
        'base': str(base_path),
        'lora': str(lora_path),
        'out': str(out_path),
        'n_merged': n_merged,
        'n_total': len(plan),
        'size_gb': round(out_path.stat().st_size / 1e9, 3),
        'base_gb': round(base_path.stat().st_size / 1e9, 3),
        'max_rel_delta': round(max_rel_delta, 5),
        'max_q8_err': round(max_quant_err, 5),
        'sec': round(time.time() - t0, 1),
    }


def _server_logprobs(model_path: str, prompt: str, extra_args: list[str] | None = None) -> tuple[list[int], list[float]]:
    import json
    import urllib.request
    os.environ['LB_BIN'] = str(ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin')
    sys.path.insert(0, str(ROOT / 'eval'))
    import stand as ST
    ST.BIN = ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin'
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        with ST.Server(Path(model_path), 99, 4096, 1, Path(td) / 'srv.log', list(extra_args or [])) as srv:
            body = json.dumps({
                'prompt': prompt, 'n_predict': 32, 'n_probs': 1, 'return_tokens': True,
                'temperature': 0.0, 'seed': 1, 'cache_prompt': False,
            }).encode('utf-8')
            req = urllib.request.Request(f'{srv.url}/completion', data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=120) as resp:
                r = json.loads(resp.read().decode('utf-8'))
            toks = [int(x) for x in (r.get('tokens') or [])]
            lps = [float(item['logprob']) for item in (r.get('completion_probabilities') or [])]
            return toks, lps


def cmd_test_parity(args):
    prompt = (
        'def longest_increasing_subsequence(nums: list[int]) -> int:\n'
        '    """Return the length of the strictly longest increasing subsequence in O(n log n)."""\n'
    )
    t_b, lp_b = _server_logprobs(args.base, prompt, [])
    t_l, lp_l = _server_logprobs(args.base, prompt, ['--lora', str(args.lora)])
    t_m, lp_m = _server_logprobs(args.merged, prompt, [])
    n_same_lm = sum(1 for a, b in zip(t_l, t_m) if a == b)
    n = min(len(lp_b), len(lp_l), len(lp_m))
    a_b, a_l, a_m = np.array(lp_b[:n]), np.array(lp_l[:n]), np.array(lp_m[:n])
    eff = float(np.mean(np.abs(a_l - a_b)))
    err = float(np.mean(np.abs(a_m - a_l)))
    max_err = float(np.max(np.abs(a_m - a_l)))
    print(f'gen_tokens={n} | exact_token_match(merged vs lora)={n_same_lm}/{n} | lora_effect={eff:.5f} | merged_vs_lora mean_abs={err:.5f}, max_abs={max_err:.5f}')
    assert err < 0.02 and n_same_lm >= n - 1, f'Parity mismatch: err={err}, match={n_same_lm}/{n}'
    print('PASS merge_lora test-parity')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_m = sub.add_parser('merge')
    p_m.add_argument('--base', required=True)
    p_m.add_argument('--lora', required=True)
    p_m.add_argument('--out', required=True)
    p_m.add_argument('--scale', type=float, default=1.0)

    p_t = sub.add_parser('test-parity')
    p_t.add_argument('--base', required=True)
    p_t.add_argument('--lora', required=True)
    p_t.add_argument('--merged', required=True)

    args = ap.parse_args()
    if args.cmd == 'merge':
        import json
        print(json.dumps(merge_gguf(args.base, args.lora, args.out, args.scale), indent=2))
    elif args.cmd == 'test-parity':
        cmd_test_parity(args)


if __name__ == '__main__':
    main()

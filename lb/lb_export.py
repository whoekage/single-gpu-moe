"""Writes a copy of the production GGUF with the MoE experts of one block replaced.

  py lb_export.py --out X.gguf --lb runs/<tag>        LittleBit factors (F16 signs, F32 scales, names as in RUNTIME.md)
  py lb_export.py --out X.gguf --dense u2             dense F16 weights from cache/l{layer}_w13_<kind>.f16.npy / w2
  py lb_export.py --out X.gguf --uniform 0-5,7:2/3    experts of the listed blocks re-rounded to uniform 2 (gate_up) / 3 (down)
                                                      bits per row from the GGUF's own weights, stored exactly as Q4_0
  py lb_export.py --out X.gguf --q4files 7,12:2/3    Q4_0 byte tensors produced by lb_gptq.py; may be combined with --uniform
  py lb_export.py --out X.gguf --copy                 plain copy (to be patched in place by --mask)
  py lb_export.py --mask X.gguf --counts acts/c.counts.i64 --drop 32
                                                      in place: exp_probs_b.bias = -1e9 for the 32 least used experts of every block
All other tensors and the metadata are copied bytewise.
"""
import sys
import io
if (getattr(sys.stdout, 'encoding', None) or '').lower().replace('-', '') != 'utf8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import argparse
import glob
import os
import re

import numpy as np
LLAMA_DIR = os.environ.get('LB_LLAMA_DIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llama.cpp')   # LB_LLAMA_DIR: another tree (a worktree)
if os.environ.get('LB_GGUF_REPO'):   # Q1_0 quantisation exists only in the gguf-py of our llama.cpp tree
    sys.path.insert(0, os.path.join(LLAMA_DIR, 'gguf-py'))
import gguf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'cache')
SRC = os.environ.get('INK_GGUF_REF', os.path.expanduser('~/models/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf'))
NE = 128


def lb_tensors(run_dir, layer, store='f16'):
    """{tensor name: numpy array} for both expert matrices; numpy order = reversed ggml order."""
    files = sorted(glob.glob(os.path.join(run_dir, 'group_*.npz')))
    parts = [np.load(f) for f in files]
    order = np.concatenate([p['experts'] for p in parts])
    assert sorted(order.tolist()) == list(range(NE)), 'the run does not cover all experts'
    inv = np.argsort(order)

    def cat(key):
        return np.concatenate([p[key] for p in parts])[inv]

    out = {}
    for mat, name in (('w13', f'blk.{layer}.ffn_gate_up_exps'), ('w2', f'blk.{layer}.ffn_down_exps')):
        for pi, sfx in ((0, ''), (1, 'r')):
            k = f'{mat}_p{pi}_'
            U = np.unpackbits(cat(k + 'U'), axis=-1)       # [E, n_out, r]  -> ggml [r, n_out, E]
            V = np.unpackbits(cat(k + 'V'), axis=-1)       # [E, r, n_in]   -> ggml [n_in, r, E]
            if store == 'q1_0':   # packed bits, block scale exactly 1 for +-1 rows (needs r % 128 == 0)
                QT = gguf.GGMLQuantizationType.Q1_0
                out[f'{name}.lb_v{sfx}'] = (gguf.quants.quantize(V.astype(np.float32) * 2 - 1, QT), QT)
                out[f'{name}.lb_u{sfx}'] = (gguf.quants.quantize(U.astype(np.float32) * 2 - 1, QT), QT)
            else:
                out[f'{name}.lb_v{sfx}'] = (V.astype(np.float16) * 2 - 1)
                out[f'{name}.lb_u{sfx}'] = (U.astype(np.float16) * 2 - 1)
            out[f'{name}.lb_s_v2{sfx}'] = cat(k + 'v2').astype(np.float32)
            out[f'{name}.lb_s_mid{sfx}'] = cat(k + 'mid').astype(np.float32)
            out[f'{name}.lb_s_u1{sfx}'] = cat(k + 'u1').astype(np.float32)
    return out


def uniform_q4_0(W, bits, threads=4):
    """W [E, rows, cols] float32 -> Q4_0 bytes [E, rows, cols/32*18] of the row-wise uniform mid-rise rounding
    (clip ratio per row by MSE, same quantiser as lb_train.uniform_rowwise). Levels (k+0.5)*step = d*(2k+1), d = step/2."""
    from concurrent.futures import ThreadPoolExecutor
    E, R, C = W.shape
    L = 2 ** bits
    out = np.empty((E, R, C // 32, 18), dtype=np.uint8)

    def one(e):
        w = np.asarray(W[e], dtype=np.float32)
        amax = np.abs(w).max(1, keepdims=True) + 1e-30
        best_k = best_step = best_err = None
        for ratio in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.22):
            step = 2 * amax * ratio / L
            k = np.clip(np.floor(w / step), -L / 2, L / 2 - 1)
            err = ((w - (k + 0.5) * step) ** 2).sum(1, keepdims=True)
            if best_k is None:
                best_k, best_step, best_err = k, step, err
            else:
                m = err < best_err
                best_k, best_step, best_err = np.where(m, k, best_k), np.where(m, step, best_step), np.where(m, err, best_err)
        q = (2 * best_k + 1 + 8).astype(np.uint8).reshape(R, C // 32, 32)       # 4-bit codes, value = d * (q - 8)
        d = (best_step[:, 0] / 2).astype(np.float16)
        o = out[e]
        o[:, :, :2] = d.view(np.uint8).reshape(R, 1, 2)
        o[:, :, 2:] = q[:, :, :16] | (q[:, :, 16:] << 4)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(E)))
    return out.reshape(E, R, C // 32 * 18)


def parse_uniform(spec):
    """'0-5,7:2/3' -> {block: (bits_gate_up, bits_down)}."""
    blocks, _, bits = spec.partition(':')
    bg, _, bd = bits.partition('/')
    out = {}
    for part in blocks.split(','):
        a, _, b = part.partition('-')
        for n in range(int(a), int(b or a) + 1):
            out[n] = (int(bg), int(bd or bg))
    return out


# ---- packed storage types (RUNTIME.md, "Упакованные форматы") --------------------------------------------------------
# kind -> (ggml type name, values per block, bytes per block). Every codec is defined IN the grid of its type, so the
# packed bytes and the Q4_0 container of the same codes dequantise to bit-identical float32 values.
PACKED = {'q1_0': ('Q1_0', 128, 18), 'q2_0': ('Q2_0', 64, 18), 'q2_k': ('Q2_K', 256, 84), 'q3_k': ('Q3_K', 256, 110)}
_RAT = np.linspace(0.15, 1.0, 12, dtype=np.float32)


def _search(x, lo, hi, off, signs=(1,)):
    """x [N, B]: scale per block minimising the MSE of the levels (k + off) * s, k in lo..hi. Returns s [N, 1]."""
    amax = np.abs(x).max(1, keepdims=True) + 1e-30
    lmax = max(abs(lo + off), abs(hi + off))
    be = np.full((x.shape[0], 1), np.inf, np.float32)
    bs = np.zeros_like(amax)
    for sg in signs:
        for r in _RAT:
            sc = sg * amax * r / lmax
            e = ((x - (np.clip(np.round(x / sc - off), lo, hi) + off) * sc) ** 2).sum(1, keepdims=True)
            m = e < be
            be, bs = np.where(m, e, be), np.where(m, sc, bs)
    return bs


def _f16_trunc(v, drop):
    """float -> fp16 with the `drop` lowest mantissa bits zeroed (so that small integer multiples stay exact in fp16)."""
    u = v.astype(np.float16).view(np.uint16).astype(np.uint32)
    u = (u + (1 << (drop - 1))) & ~np.uint32((1 << drop) - 1)
    return u.astype(np.uint16).view(np.float16)


def _b(a16):  # fp16 [N, 1] -> bytes [N, 2]
    return np.ascontiguousarray(a16).view(np.uint8).reshape(-1, 2)


def _q4_0(d16, q):
    """d16 [N, 1] fp16, q [N, 32] codes 0..15 -> Q4_0 blocks [N, 18]; value = d * (q - 8)."""
    q = q.astype(np.uint8)
    return np.concatenate([_b(d16), q[:, :16] | (q[:, 16:] << 4)], axis=1)


def _kpack(c):
    """c [N, 256] 2-bit codes in element order -> qs [N, 64] of the K super-block (element = half*128 + j*32 + h*16 + l,
    byte = half*32 + h*16 + l, shift = 2*j)."""
    c = c.astype(np.uint8).reshape(-1, 2, 4, 2, 16)
    return (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).reshape(-1, 64)


def packed_encode(w, kind):
    """w [R, C] float32 of one expert -> (packed bytes [R, C/blk*bsz], Q4_0 container bytes [R, C/32*18]) of the same weights."""
    R, C = w.shape
    if kind == 'q1_0':                       # sign * d, d = mean|w| of the block of 128
        x = w.reshape(-1, 128)
        d = np.abs(x).mean(1, keepdims=True).astype(np.float16)
        pos = x >= 0
        pk = np.concatenate([_b(d), np.packbits(pos, axis=1, bitorder='little')], axis=1)
        ct = _q4_0(np.repeat(d, 4, 0), np.where(pos, 9, 7).reshape(-1, 32))
    elif kind == 'q2_0':                     # (c - 1) * d, c in 0..3, d (signed fp16) per block of 64
        x = w.reshape(-1, 64)
        d = _search(x, -1, 2, 0.0, (1, -1)).astype(np.float16)
        c = (np.clip(np.round(x / d.astype(np.float32)), -1, 2) + 1).astype(np.uint8)
        q = c.reshape(-1, 16, 4)
        pk = np.concatenate([_b(d), q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)], axis=1)
        ct = _q4_0(np.repeat(d, 2, 0), (c + 7).reshape(-1, 32))
    elif kind == 'q2_k':                     # odd grid s*(2q-3), s = a*d/2 per 32 values, a in 1..15 (4 bits), d per 256
        s = _search(w.reshape(-1, 32), -2, 1, 0.5).reshape(-1, 8) / 2          # half of the step
        d = _f16_trunc(2 * s.max(1, keepdims=True) / 15, 4)                       # 7 significant bits: 15*d and 1.5*d are exact
        a = np.clip(np.round(2 * s / d.astype(np.float32)), 1, 15)               # [N, 8]
        s2 = (a * d.astype(np.float32) / 2).reshape(-1, 1)
        q = np.clip(np.round((w.reshape(-1, 32) / s2 + 3) / 2), 0, 3).astype(np.uint8)
        a8 = np.repeat(a.astype(np.uint8), 2, axis=1)                             # 16 sub-blocks of 16
        dmin = (1.5 * d.astype(np.float32)).astype(np.float16)
        pk = np.concatenate([a8 | (a8 << 4), _kpack(q.reshape(-1, 256)), _b(d), _b(dmin)], axis=1)
        ct = _q4_0(s2.astype(np.float16), 2 * q + 5)
    elif kind == 'q3_k':                     # k * dl, k in -4..3, dl = f*d per 32 values, f in -32..31 (6 bits), d per 256
        dl = _search(w.reshape(-1, 32), -4, 3, 0.0, (1, -1)).reshape(-1, 8)
        d = _f16_trunc(np.abs(dl).max(1, keepdims=True) / 31, 6)                  # 5 significant bits: f*d is exact in fp16
        f = np.clip(np.round(dl / d.astype(np.float32)), -32, 31)
        f = np.where(f == 0, 1, f)
        dl2 = (f * d.astype(np.float32)).reshape(-1, 1)
        c = (np.clip(np.round(w.reshape(-1, 32) / dl2), -4, 3) + 4).astype(np.uint8)   # 3-bit code, k = c - 4
        c = c.reshape(-1, 256)
        hb = (c >> 2).reshape(-1, 2, 4, 2, 16)                                    # [N, half, j, h, l], bit = half*4 + j
        hm = np.zeros((hb.shape[0], 2, 16), np.uint8)
        for half in range(2):
            for j in range(4):
                hm |= hb[:, half, j] << (half * 4 + j)
        sc = np.repeat((f + 32).astype(np.uint8), 2, axis=1)                      # [N, 16]
        sb = np.empty((sc.shape[0], 12), np.uint8)
        sb[:, :8] = (sc[:, :8] & 15) | ((sc[:, 8:] & 15) << 4)
        sb[:, 8:] = (sc[:, 0:4] >> 4) | ((sc[:, 4:8] >> 4) << 2) | ((sc[:, 8:12] >> 4) << 4) | ((sc[:, 12:16] >> 4) << 6)
        pk = np.concatenate([hm.reshape(-1, 32), _kpack(c & 3), sb, _b(d)], axis=1)
        ct = _q4_0(dl2.astype(np.float16), c.reshape(-1, 32) + 4)
    else:
        raise ValueError(kind)
    return pk.reshape(R, -1), ct.reshape(R, -1)


def packed_tensor(W, kind, container, threads=4):
    """W [E, R, C] -> bytes of the packed type (or of its Q4_0 container twin); prints the weight-space error."""
    from concurrent.futures import ThreadPoolExecutor
    E, R, C = W.shape
    _, blk, bsz = PACKED[kind]
    out = np.empty((E, R, C // 32 * 18 if container else C // blk * bsz), np.uint8)
    QT = gguf.GGMLQuantizationType
    err = np.zeros(E)

    def one(e):
        w = np.asarray(W[e], dtype=np.float32)
        pk, ct = packed_encode(w, kind)
        out[e] = ct if container else pk
        if e % 32 == 0:                      # the two encodings must dequantise to the same float32 values, bit for bit
            a = gguf.quants.dequantize(pk, getattr(QT, PACKED[kind][0]))
            b = gguf.quants.dequantize(ct, QT.Q4_0)
            assert np.array_equal(a, b), f'{kind}: packed and container differ, max {np.abs(a - b).max()}'
            err[e] = ((a - w) ** 2).sum() / (w ** 2).sum()

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(E)))
    print(f'  {kind} {"container Q4_0" if container else PACKED[kind][0]}: {out.nbytes / 2**20:.1f} MiB, '
          f'{out.nbytes * 8 / W.size:.4f} bpw, rel.err {err[err > 0].mean():.4f}, packed == container: exact', flush=True)
    return out


def requant(t, kind, chunk=4096):
    """Non-expert 2-D tensor t re-quantised from its own dequantised values: 'q3_k' (codec of packed_encode: scale per 32
    weights, plain MSE - cruder than llama-quantize, so the measured damage is an upper bound) or 'q4_0' (reference rounding)."""
    QT = gguf.GGMLQuantizationType
    out = []
    for i in range(0, t.data.shape[0], chunk):
        w = gguf.quants.dequantize(np.asarray(t.data[i:i + chunk]), t.tensor_type).astype(np.float32)
        out.append(packed_encode(w, 'q3_k')[0] if kind == 'q3_k' else gguf.quants.quantize(w, QT.Q4_0))
    return np.concatenate(out, 0), (QT.Q3_K if kind == 'q3_k' else QT.Q4_0)


# Codebook types (RUNTIME.md, "Тип с общей кодовой книгой"): block = 32 weights = 32 / dim indices of `bits` bits, a little-endian bit
# stream, no scale inside; weight = table[index] / 32 with a constant int8 table per type (compiled into ggml, a copy in gguf-py).
VQ_TYPES = {'vq4_8': (4, 8, 1 << 20), 'vq4_10': (4, 10, 1 << 21), 'vq8_12': (8, 12, 1 << 21), 'vq4_12': (4, 12, 1 << 22),
            'vq4_15': (4, 15, 1 << 23)}   # dim, index bits, k-means sample (vq4_15: the table is a trained one, --vq_table_from)
VQ_FROM_FILE = {'vq4_15'}     # tables of a trained student: embedded from a .npy (--vq_table_from), may be re-embedded; never k-means
VQ_TSCALE = 32.0
VQ_DIR = LLAMA_DIR


def vq_assign(X, cb, chunk=16384):      # nearest codeword of every row of X [N, dim] (torch: numpy needs minutes per pass at K 4096)
    import torch
    X, cb = torch.as_tensor(X), torch.as_tensor(cb)
    out = torch.empty(X.shape[0], dtype=torch.long)
    c2 = cb.square().sum(1)[None]
    for i in range(0, X.shape[0], chunk):
        out[i:i + chunk] = torch.addmm(c2, X[i:i + chunk], cb.t(), alpha=-2).argmin(1)
    return out.numpy()


def vq_tables(only='all', iters=50, seed=20261123, table_from=None):
    """One constant table per type: k-means on N(0, 1) vectors (the normalised expert weights behave like iid Gaussians), rounded to
    int8 / 32. Writes ggml/src/ggml-vq-tables.h (C, C++ and CUDA through GGML_TABLE_BEGIN) and gguf-py/gguf/vq_tables.npz.
    only = a type name: a type added later. Its table is appended, the text of the header and the arrays of the npz that exist stay
    as they are (every GGUF written so far depends on them); 'all' writes both files from scratch.
    table_from = .npy (int8 [K, dim]) with only = a type name of VQ_FROM_FILE: that table is embedded as it is (values and order),
    no k-means - the table of a trained student (vq4_15: inkref/vq4_15_table.npy). The command may be repeated after the .npy
    changed: the block of that type in the header and its npz array are replaced, every other table stays byte for byte."""
    hdr, npz = os.path.join(VQ_DIR, 'ggml', 'src', 'ggml-vq-tables.h'), os.path.join(VQ_DIR, 'gguf-py', 'gguf', 'vq_tables.npz')
    assert table_from is None or only in VQ_FROM_FILE, f'--vq_table_from needs --vq_tables NAME, NAME in {sorted(VQ_FROM_FILE)}'
    assert only == 'all' or table_from or only not in VQ_FROM_FILE, f'{only}: the table comes from a file (--vq_table_from), not from k-means'
    tabs, lines = {}, ['// generated by littlebit-research/lb/lb_export.py --vq_tables: do not edit',
                       '// codeword c of a table = `dim` int8 values, little-endian inside one uint32 / uint64; weight = value / 32', '']
    if only != 'all':
        with np.load(npz) as z:
            tabs = {k: z[k] for k in z.files}
        old = open(hdr, encoding='utf-8', newline='').read()
        assert only in VQ_TYPES, f'{only}: unknown type'
        if table_from and only in VQ_FROM_FILE and only in tabs:      # re-embedding (the .npy changed): cut the old block, append the new
            a = old.index(f'GGML_TABLE_BEGIN(uint32_t, {only}_grid,' if VQ_TYPES[only][0] == 4 else f'GGML_TABLE_BEGIN(uint64_t, {only}_grid,')
            b = old.index('GGML_TABLE_END()', a) + len('GGML_TABLE_END()')
            old = old[:a] + old[b:].lstrip('\n')
            del tabs[only]
            print(f'{only}: the table of the header and of the npz is replaced; the other tables stay byte for byte', flush=True)
        assert only not in tabs and f'{only}_grid' not in old, f'{only}: the table exists (only {sorted(VQ_FROM_FILE)} are replaced, with --vq_table_from)'
        lines = [old.rstrip('\n') + '\n']
    for name, (dim, bits, n) in VQ_TYPES.items():
        if only not in ('all', name):
            continue
        K = 1 << bits
        if table_from:
            t = np.load(table_from)
            assert t.dtype == np.int8 and t.shape == (K, dim), f'{table_from}: {t.dtype} {t.shape}, expected int8 {(K, dim)}'
            if len(np.unique(t, axis=0)) != K:
                print(f'{name}: {K - len(np.unique(t, axis=0))} duplicate codewords in {table_from} (kept as they are)', flush=True)
            print(f'{name}: dim {dim} K {K}: table from {table_from}, max |value| {int(abs(t.astype(np.int32)).max())}', flush=True)
        else:
            t = vq_kmeans_table(name, dim, bits, n, iters, seed)
        tabs[name] = t
        ct = 'uint32_t' if dim == 4 else 'uint64_t'
        v = t.view(np.uint8).astype(np.uint64)
        w = sum(v[:, j] << np.uint64(8 * j) for j in range(dim))
        lines.append(f'GGML_TABLE_BEGIN({ct}, {name}_grid, {K})')
        per = 8 if dim == 4 else 4
        for i in range(0, K, per):
            lines.append('    ' + ' '.join(f'0x{int(x):0{2 * dim}x},' for x in w[i:i + per]))
        lines += ['GGML_TABLE_END()', '']
    open(hdr, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines))
    np.savez(npz, **tabs)


def vq_kmeans_table(name, dim, bits, n, iters, seed):      # the k-means table of one type (int8 [K, dim], fixed order)
    import time
    K, t0 = 1 << bits, time.time()
    rng = np.random.default_rng(seed + dim * 100 + bits)
    X = rng.standard_normal((n, dim), dtype=np.float32)
    cb = X[rng.choice(n, K, replace=False)].copy()
    for it in range(iters):
        a = vq_assign(X, cb)
        cnt = np.bincount(a, minlength=K)
        new = np.stack([np.bincount(a, weights=X[:, j], minlength=K) for j in range(dim)], 1) / np.maximum(cnt, 1)[:, None]
        dead = cnt == 0
        new[dead] = X[rng.choice(n, int(dead.sum()))]
        cb = new.astype(np.float32)
    print(f'{name}: k-means {time.time() - t0:.0f} s', flush=True)
    t = np.clip(np.rint(cb * VQ_TSCALE), -127, 127).astype(np.int8)
    t = t[np.lexsort(t.T[::-1])]                   # fixed order: by the first value, then the second, ...
    assert len(np.unique(t, axis=0)) == K, 'duplicate codewords after rounding'
    T = rng.standard_normal((1 << 19, dim), dtype=np.float32)
    ef = float(((T - cb[vq_assign(T, cb)]) ** 2).mean())
    q = t.astype(np.float32) / VQ_TSCALE
    ei = float(((T - q[vq_assign(T, q)]) ** 2).mean())
    print(f'{name}: dim {dim} K {K}: mse float table {ef:.4f}, int8 table {ei:.4f}, max |value| {int(abs(t).max())}', flush=True)
    return t


def vq_pack(idx, bits, dim=None):
    """idx [..., 32 / dim indices per block ...] flattened in weight order -> bytes of the type (uint8 [n_blocks, block bytes]).
    Without dim the three first types are meant (12 bits = vq8_12); vq4_12 and vq4_15 need dim 4 (vq4_15: 8 x 15 = 120 bits)."""
    per = 32 // dim if dim else {8: 8, 10: 8, 12: 4}[bits]
    assert per * bits <= 128 and per * bits % 8 == 0
    ix = np.ascontiguousarray(idx).reshape(-1, per).astype(np.uint64)
    v = np.zeros((ix.shape[0], 2), dtype=np.uint64)          # 96 bits at most: two words
    for j in range(per):
        lo = j * bits
        if lo < 64:
            v[:, 0] |= ix[:, j] << np.uint64(lo)
            if lo + bits > 64:
                v[:, 1] |= ix[:, j] >> np.uint64(64 - lo)
        else:
            v[:, 1] |= ix[:, j] << np.uint64(lo - 64)
    return v.view(np.uint8).reshape(-1, 16)[:, :per * bits // 8].copy()


def vq_test(out_dir, layer=7, experts=2):
    """Round-trip material for `llama-lb-vdot gguf`: real expert matrices (block `layer`, the first `experts` experts) encoded by the
    PyTorch codec of the student (ink_model.vq_encode: nearest codeword after the row rms normalisation, least-squares row scale)
    with the constant tables, written as vq tensors + '<name>.scale' [R, E]; next to the GGUF the PyTorch dequantised weights
    (table[idx], float32, no scale) as <tensor>.f32 and activations x<n>.f32."""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ink_model as M
    os.makedirs(out_dir, exist_ok=True)
    tabs = np.load(os.path.join(VQ_DIR, 'gguf-py', 'gguf', 'vq_tables.npz'))
    src = {t.name: t for t in gguf.GGUFReader(SRC).tensors}
    writer = gguf.GGUFWriter(os.path.join(out_dir, 'vq_test.gguf'), arch='vqtest')
    rng = np.random.default_rng(0)
    for which in ('ffn_gate_up_exps', 'ffn_down_exps'):
        t = src[f'blk.{layer}.{which}.weight']
        W = torch.from_numpy(gguf.quants.dequantize(np.ascontiguousarray(t.data[:experts]), t.tensor_type))      # [E, R, C]
        E, R, C = W.shape
        rng.standard_normal(C, dtype=np.float32).tofile(os.path.join(out_dir, f'x{C}.f32'))
        for name, (dim, bits, _) in VQ_TYPES.items():
            if name not in tabs.files or not hasattr(gguf.GGMLQuantizationType, name.upper()):
                print(f'{name}: not in this llama.cpp tree ({VQ_DIR}), skipped', flush=True)
                continue
            cb = torch.from_numpy(tabs[name].astype(np.float32) / np.float32(VQ_TSCALE))
            tt = getattr(gguf.GGMLQuantizationType, name.upper())
            raw, ref, sc, se, sn = [], [], [], 0.0, 0.0
            for e in range(E):
                idx, s_row, e2, n2 = M.vq_encode(W[e], cb)
                se, sn = se + e2, sn + n2
                ref.append(cb[idx.flatten()].view(R, C).numpy())
                raw.append(vq_pack(idx.numpy(), bits, dim).reshape(R, -1))
                sc.append(s_row.view(R).float().numpy())
            raw, ref, sc = np.stack(raw), np.stack(ref), np.stack(sc)
            tn = f'blk.{layer}.{which}.{name}'
            back = gguf.quants.dequantize(raw, tt)
            assert back.dtype == np.float32 and np.array_equal(back, ref), 'gguf-py dequantize differs from the PyTorch weights'
            assert np.array_equal(gguf.quants.quantize(ref, tt), raw), 'gguf-py quantize of exact codewords differs'
            writer.add_tensor(tn + '.weight', raw, raw_dtype=tt)
            writer.add_tensor(tn + '.scale', np.ascontiguousarray(sc))
            ref.tofile(os.path.join(out_dir, tn + '.weight.f32'))
            print(f'{tn}: {E} x {R} x {C}, {raw.nbytes * 8 / ref.size:.3f} bpw + scale {32 / C:.4f} (F32), relative squared error {se / sn:.4f}', flush=True)
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    print('written', os.path.join(out_dir, 'vq_test.gguf'))


def parse_packed(spec):
    """'7:q2_k/q2_0;8:q3_k/q1_0' -> {block: (kind_gate_up, kind_down)}."""
    out = {}
    for item in spec.split(';'):
        blocks, _, kinds = item.partition(':')
        kg, _, kd = kinds.partition('/')
        for part in blocks.split(','):
            a, _, b = part.partition('-')
            for n in range(int(a), int(b or a) + 1):
                out[n] = (kg, kd or kg)
    return out


def onebit_q4_k(W):
    """W [E, rows, cols] -> Q4_K bytes of the 1-bit weights sign(w) * mean|w| per row (exact up to fp16 of the scale).
    Super-block of 256: d, dmin (fp16), 12 bytes of 6-bit scales/mins (all 63), 128 bytes of nibbles; value = d*63*q - dmin*63."""
    E, R, C = W.shape
    a = np.abs(W).mean(-1)                                             # [E, R]
    q = np.where(W >= 0, 15, 0).astype(np.uint8).reshape(E, R, C // 256, 4, 2, 32)
    out = np.empty((E, R, C // 256, 144), dtype=np.uint8)
    out[..., 0:2] = (2 * a / (15 * 63)).astype(np.float16).view(np.uint8).reshape(E, R, 1, 2)
    out[..., 2:4] = (a / 63).astype(np.float16).view(np.uint8).reshape(E, R, 1, 2)
    out[..., 4:16] = 255
    out[..., 16:] = (q[..., 0, :] | (q[..., 1, :] << 4)).reshape(E, R, C // 256, 128)
    return out.reshape(E, R, C // 256 * 144)


def onebit_q5_0(W):
    """Same 1-bit weights as Q5_0 bytes: block of 32: d (fp16), qh (32 high bits), 16 bytes of nibbles; value = d * (q - 16)."""
    E, R, C = W.shape
    a = np.abs(W).mean(-1)
    pos = (W >= 0).reshape(E, R, C // 32, 32)
    q = np.where(pos, 31, 1).astype(np.uint8)
    out = np.empty((E, R, C // 32, 22), dtype=np.uint8)
    out[..., 0:2] = (a / 15).astype(np.float16).view(np.uint8).reshape(E, R, 1, 2)
    out[..., 2:6] = np.packbits(pos, axis=-1, bitorder='little')
    out[..., 6:] = (q[..., :16] & 15) | ((q[..., 16:] & 15) << 4)
    return out.reshape(E, R, C // 32 * 22)


def onebit_tensor(t, experts):
    """Bytes of tensor t (Q4_K gate_up or Q5_0 down) with the listed experts replaced by their 1-bit version."""
    data = np.array(t.data)                                            # [E, rows, bytes]
    if experts:
        W = gguf.quants.dequantize(data[experts], t.tensor_type)
        data[experts] = onebit_q4_k(W) if t.tensor_type.name == 'Q4_K' else onebit_q5_0(W)
    return data


def mask(path, counts_file, drop, foreign=None, thr=256, fmin=1.0, save=None):
    assert path is None or os.path.abspath(path).lower() != os.path.abspath(SRC).lower(), 'refusing to patch the production GGUF'
    files = counts_file.split(',')
    dk = drop if isinstance(drop, list) else [drop] * 24     # experts to drop in every block
    per = [np.fromfile(f, dtype=np.int64).reshape(64, 256)[:, :NE].astype(np.float64) for f in files]
    per = [c / np.maximum(c.sum(1, keepdims=True), 1) for c in per]      # share of routed tokens inside the domain
    counts = np.max(per, axis=0)   # several files: an expert counts as rare only if it is rare in every domain
    if len(files) > 1:
        nobody = (counts[:24] < 1 / 256).sum(1)
        print('experts with a share < 1/256 in every domain, per block:', nobody.tolist(), 'total', int(nobody.sum()))
        print('largest domain share of the 16th least used expert, per block:', np.round(np.sort(counts[:24], 1)[:, 15] * NE, 2).tolist(), '(1.0 = uniform)')
    cand = None
    if foreign:
        # "language" experts: used on the foreign text at least as often as a uniform router would (1/128),
        # and below 1/thr in every one of our own domains
        fc = np.fromfile(foreign, dtype=np.int64).reshape(64, 256)[:, :NE].astype(np.float64)
        fs = fc / np.maximum(fc.sum(1, keepdims=True), 1)
        cand = (counts < 1 / thr) & (fs >= fmin / NE)
        n = cand[:24].sum(1)
        cover = (fs[:24] * cand[:24]).sum(1)
        print(f'threshold 1/{thr}: candidates per block {n.tolist()}, total {int(n.sum())} of {24 * NE}')
        print(f'  share of the foreign routing they carry, per block: {np.round(cover, 3).tolist()}, mean {cover.mean():.3f}')
        own = [(c[:24] * cand[:24]).sum(1).mean() for c in per]
        print(f'  share of our own routing they carry (mean over blocks), per domain file: {np.round(own, 4).tolist()}')
        drop = int(n.sum())
        if save:
            import json
            json.dump({str(b): np.nonzero(cand[b])[0].tolist() for b in range(24)}, open(save, 'w'))
    if cand is None and save:
        import json
        json.dump({str(b): sorted(np.argsort(counts[b], kind='stable')[:dk[b]].tolist()) for b in range(24)}, open(save, 'w'))
        print(f'mask k={sorted(set(dk))}: largest domain share of the dropped experts, per block (x128): '
              f'{[round(float(np.sort(counts[b])[dk[b] - 1] * NE), 2) if dk[b] else 0 for b in range(24)]}')
        print(f'  share of the routing the dropped experts carry, mean over blocks, per domain file: '
              f'{[round(float(np.mean([c[b][np.argsort(counts[b], kind="stable")[:dk[b]]].sum() for b in range(24)])), 4) for c in per]}')
    if path is None:
        return
    reader = gguf.GGUFReader(path, 'r+')
    src = {t.name: t for t in gguf.GGUFReader(SRC).tensors if t.name.endswith('.exp_probs_b.bias')}
    nb = 0
    for t in reader.tensors:
        if t.name.endswith('.exp_probs_b.bias'):
            blk = int(t.name.split('.')[1])
            t.data[:] = src[t.name].data          # start from the original bias
            if cand is not None:
                t.data[cand[blk]] = -1e9
            elif dk[blk] > 0:
                t.data[np.argsort(counts[blk], kind='stable')[:dk[blk]]] = -1e9
            nb += 1
    reader.data.flush()
    print(f'masked {drop if foreign else sum(dk)} experts in total in {nb} blocks of {path}')


# ---- hidden units of an expert (row of gate + row of up + column of down) ---------------------------------------------
def down_norms():
    """[24, 128, 1152] norms of the down columns of the reference weights (cached in runs/down_colnorm.npy)."""
    f = os.path.join(ROOT, 'runs', 'down_colnorm.npy')
    if os.path.exists(f):
        return np.load(f)
    norm = np.zeros((24, NE, 1152), dtype=np.float64)
    for t in gguf.GGUFReader(SRC).tensors:
        parts = t.name.split('.')
        if parts[0] == 'blk' and parts[2] == 'ffn_down_exps':
            W = gguf.quants.dequantize(t.data, t.tensor_type)                 # [128, 2304, 1152]
            norm[int(parts[1])] = np.sqrt((W.astype(np.float32) ** 2).sum(1))
            del W
    np.save(f, norm)
    return norm


def unit_importance(prefixes, out):
    """importance[block, expert, unit] = max over the domains of (sum |a_unit| / routed token-visits of the block) * ||down column||.
    prefixes: capture prefixes with .absact.f64 (LB_ABSACT=1) and .counts.i64."""
    A = None
    for p in prefixes.split(','):
        a = np.fromfile(p + '.absact.f64', dtype=np.float64).reshape(32, NE, -1)[:24]
        c = np.fromfile(p + '.counts.i64', dtype=np.int64).reshape(64, 256)[:24, :NE].sum(1) / 8.0      # token-visits per block
        a = a / np.maximum(c, 1)[:, None, None]
        A = a if A is None else np.maximum(A, a)
        print(f'{p}: mean |a| per unit {a.mean():.4f}, units never active {(a == 0).mean():.4f}')
    norm = down_norms()
    imp = (A * norm).astype(np.float32)
    np.save(out, imp)
    s = np.sort(imp, -1)
    cum = np.cumsum(s, -1) / np.maximum(s.sum(-1, keepdims=True), 1e-30)
    H = imp.shape[-1]
    print('share of the summed importance carried by the weakest 25% / 37.5% / 50% of the units (mean over experts): '
          + ' / '.join(f'{cum[..., int(H * f) - 1].mean():.4f}' for f in (0.25, 0.375, 0.5)))
    print('  the same per block group 0-5, 6-17, 18-23 at 50%: '
          + ', '.join(f'{cum[a:b, :, H // 2 - 1].mean():.4f}' for a, b in ((0, 6), (6, 18), (18, 24))))
    print('saved', out, imp.shape)


def zero_columns(data, ttype, cols):
    """data [R, bytes] of one expert (Q8_0 or Q5_0, blocks of 32), cols bool [C]: set these columns to exact zeros in place."""
    R = data.shape[0]
    m = cols.reshape(-1, 32)                                                   # [blocks, 32]
    if ttype == gguf.GGMLQuantizationType.Q8_0:                                # d (2), 32 x int8
        v = data.reshape(R, -1, 34)
        v[:, :, 2:][:, m] = 0
    elif ttype == gguf.GGMLQuantizationType.Q5_0:                              # d (2), qh (4), 16 nibble bytes; value = d * (q - 16)
        v = data.reshape(R, -1, 22)
        am = np.where(m[:, :16], 0x00, 0x0F).astype(np.uint8) | np.where(m[:, 16:], 0x00, 0xF0).astype(np.uint8)
        om = np.packbits(m, axis=1, bitorder='little')                         # q = 16: nibble 0, high bit 1
        v[:, :, 6:] &= am[None]
        v[:, :, 2:6] |= om[None]
    else:
        raise ValueError(f'zero_columns: {ttype.name} is not supported')


def units(path, imp_file, spec, save=None):
    """Emulate the removal of hidden units: zero the down columns of the n least important units of every expert.
    spec '7:288;18-23:576' (block list : units removed per expert); '' restores the original tensors."""
    assert os.path.abspath(path).lower() != os.path.abspath(SRC).lower(), 'refusing to patch the production GGUF'
    import json
    want = {}
    for item in filter(None, spec.split(';')):
        blocks, _, n = item.partition(':')
        for part in blocks.split(','):
            a, _, b = part.partition('-')
            for k in range(int(a), int(b or a) + 1):
                want[k] = int(n)
    side = path + '.units.json'
    dirty = set(json.load(open(side))) if os.path.exists(side) else set()
    imp = np.load(imp_file)
    reader = gguf.GGUFReader(path, 'r+')
    src = {t.name: t for t in gguf.GGUFReader(SRC).tensors if '.ffn_down_exps.' in t.name}
    removed = np.zeros(imp.shape, dtype=bool)
    lost = []
    for t in reader.tensors:
        parts = t.name.split('.')
        if parts[0] != 'blk' or parts[2] != 'ffn_down_exps':
            continue
        b = int(parts[1])
        if b in dirty or b in want:
            t.data[:] = src[t.name].data
        if want.get(b):
            order = np.argsort(imp[b], axis=1, kind='stable')[:, :want[b]]    # [128, n]
            np.put_along_axis(removed[b], order, True, axis=1)
            for e in range(t.data.shape[0]):
                zero_columns(t.data[e], t.tensor_type, removed[b, e])
            W = gguf.quants.dequantize(np.asarray(t.data[5]), t.tensor_type)   # check one expert
            W0 = gguf.quants.dequantize(np.asarray(src[t.name].data[5]), t.tensor_type)
            assert not W[:, removed[b, 5]].any() and np.array_equal(W[:, ~removed[b, 5]], W0[:, ~removed[b, 5]]), t.name
            lost.append(float(np.take_along_axis(imp[b], order, 1).sum() / max(imp[b].sum(), 1e-30)))
    reader.data.flush()
    json.dump(sorted(want), open(side, 'w'))
    if save:
        np.save(save, removed)
    n = sum(want.values())
    print(f'units: removed {n * NE} of {24 * NE * imp.shape[-1]} hidden units ({100 * n / (24 * imp.shape[-1]):.2f}% of all expert weights) '
          f'in blocks {sorted(want)}; importance share lost, mean over these blocks {np.mean(lost) if lost else 0:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--uniform', default=None)
    ap.add_argument('--q4files', default=None, help="'7,12:2/3' -> cache/gptq_b{L}_gu2.npy, gptq_b{L}_dn3.npy (lb_gptq.py)")
    ap.add_argument('--q4tag', default='')
    ap.add_argument('--q2files', default=None, help="'0-23': Q2_0 byte tensors cache/gptq_<q4tag>b{L}_{gu,dn}_q2.npy (lb_gptq.py --grid q2_0)")
    ap.add_argument('--copy', action='store_true')
    ap.add_argument('--mask', default=None)
    ap.add_argument('--counts', default=None)
    ap.add_argument('--drop', default='0', help="experts per block, or 'a/b/c' for the block groups 0-5 / 6-17 / 18-23")
    ap.add_argument('--unit_imp', default=None, help='capture prefixes (absact + counts), comma separated: compute the hidden unit importance')
    ap.add_argument('--imp', default=None, help='importance .npy (output of --unit_imp, input of --units)')
    ap.add_argument('--units', default=None, help="GGUF to patch in place: zero the down columns of the weakest units, spec '7:288;18-23:576'")
    ap.add_argument('--spec', default='')
    ap.add_argument('--save_units', default=None)
    ap.add_argument('--foreign', default=None, help='counts on the unwanted languages: mask the experts used there and not in --counts domains')
    ap.add_argument('--thr', type=int, default=256)
    ap.add_argument('--fmin', type=float, default=1.0, help='minimal foreign share of a candidate, in units of 1/128 (0 = any)')
    ap.add_argument('--save_mask', default=None, help='write {block: [experts]} json (with --foreign)')
    ap.add_argument('--select', action='store_true', help='only select and save the candidates, no GGUF is touched')
    ap.add_argument('--prune', default=None, help='mask json with the same number of experts per block: export a GGUF where they are physically removed')
    ap.add_argument('--onebit', default=None, help='mask json: export a GGUF where these experts are 1-bit instead of masked')
    ap.add_argument('--packed', default=None, help="'7:q2_k/q2_0;8:q3_k/q1_0': experts re-quantised in the grid of a packed type (gate_up/down)")
    ap.add_argument('--requant', default=None, help="'REGEX=q3_k,REGEX=q4_0': non-expert tensors re-quantised to a smaller type (estimate)")
    ap.add_argument('--vq_test', default=None, help='directory: write the round-trip test GGUF of the vq types and its references')
    ap.add_argument('--vq_tables', nargs='?', const='all', default=None, help="generate the constant codebook tables of the vq types; with a type name (vq4_12) only that table is appended, the others stay byte for byte")
    ap.add_argument('--vq_table_from', default=None, help='with --vq_tables NAME: .npy int8 [K, dim] embedded as it is instead of k-means (vq4_15: inkref/vq4_15_table.npy); repeatable, replaces only that table')
    ap.add_argument('--base', default=None, help='copy pipeline: the source GGUF instead of the production file')
    ap.add_argument('--swap', default=None, help="'NAME=file.bin:TYPE,...': replace tensor bytes by a file in the layout of TYPE")
    ap.add_argument('--dump_f32', default=None, help="'NAME=out.f32' with --base: write the dequantised tensor and exit")
    ap.add_argument('--container', action='store_true', help='with --packed: write the same codes into Q4_0 instead (reference twin)')
    ap.add_argument('--layer', type=int, default=7)
    ap.add_argument('--lb', default=None)
    ap.add_argument('--dense', default=None)
    ap.add_argument('--store', choices=['f16', 'q1_0'], default='f16')
    args = ap.parse_args()
    if args.dump_f32:
        nm, f = args.dump_f32.split('=')
        t = [t for t in gguf.GGUFReader(args.base or SRC).tensors if t.name == nm][0]
        W = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        W.tofile(f)
        print(nm, t.tensor_type.name, W.shape, '->', f)
        return
    if args.vq_tables:
        vq_tables(args.vq_tables, table_from=args.vq_table_from)
        return
    if args.vq_test:
        vq_test(args.vq_test, args.layer)
        return

    g = [int(x) for x in str(args.drop).split('/')]
    args.drop = g[0] if len(g) == 1 else [g[0]] * 6 + [g[1]] * 12 + [g[2]] * 6
    if args.unit_imp:
        return unit_importance(args.unit_imp, args.imp)
    if args.units:
        return units(args.units, args.imp, args.spec, args.save_units)
    if args.mask or args.select:
        mask(args.mask, args.counts, args.drop, args.foreign, args.thr, args.fmin, args.save_mask)
        return
    names = [f'blk.{args.layer}.ffn_gate_up_exps.weight', f'blk.{args.layer}.ffn_down_exps.weight']
    uni = parse_uniform(args.uniform) if args.uniform else {}
    q4f = parse_uniform(args.q4files) if args.q4files else {}
    ob = {int(k): v for k, v in __import__('json').load(open(args.onebit)).items()} if args.onebit else {}
    pr = {int(k): v for k, v in __import__('json').load(open(args.prune)).items()} if args.prune else {}
    if pr:
        nk = {len(v) for v in pr.values()}
        assert len(nk) == 1 and len(pr) == 24, 'physical pruning needs the same number of experts in each of the 24 blocks'
    pk = parse_packed(args.packed) if args.packed else {}
    q2f = parse_uniform(args.q2files + ':2') if args.q2files else {}
    rq = [(re.compile(a), b) for a, _, b in (x.partition('=') for x in args.requant.split(','))] if args.requant else []
    if uni or args.copy or q4f or ob or pr or pk or q2f or rq:
        names, new = [], {}
    elif args.lb:
        new = lb_tensors(args.lb, args.layer, args.store)
    else:
        new = {names[0]: np.load(os.path.join(CACHE, f'l{args.layer}_w13_{args.dense}.f16.npy'), mmap_mode='r'),
               names[1]: np.load(os.path.join(CACHE, f'l{args.layer}_w2_{args.dense}.f16.npy'), mmap_mode='r')}
    new = {k: (v if isinstance(v, tuple) else (v, None)) for k, v in new.items()}
    for k, (v, tt) in new.items():
        print(f'{k:40s} {v.dtype} {v.shape} {tt.name if tt else ""}')

    reader = gguf.GGUFReader(args.base or SRC)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = gguf.GGUFWriter(args.out, arch=arch, endianess=reader.endianess)
    al = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if al is not None:
        writer.data_alignment = al.contents()
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if pr and field.name.endswith('.expert_count'):
            val = NE - len(pr[0])
        writer.add_key_value(field.name, val, vt, sub_type=st)

    plan = []
    Q4_0 = gguf.GGMLQuantizationType.Q4_0
    for t in reader.tensors:
        parts = t.name.split('.')
        if pr and parts[0] == 'blk' and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps', 'ffn_gate_inp', 'exp_probs_b'):
            keep = np.setdiff1d(np.arange(NE), pr[int(parts[1])])
            # numpy order: the expert axis is the first one for every one of these tensors
            plan.append((t.name, np.ascontiguousarray(np.asarray(t.data).reshape(NE, *t.data.shape[1:])[keep]) if t.data.ndim > 1 else np.asarray(t.data)[keep],
                         t.tensor_type if parts[2].endswith('_exps') else None))
        elif ob and parts[0] == 'blk' and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps') and ob.get(int(parts[1])):
            plan.append((t.name, onebit_tensor(t, ob[int(parts[1])]), t.tensor_type))
        elif rq and '_exps' not in t.name and any(r.search(t.name) for r, _ in rq):
            data, tt = requant(t, next(k for r, k in rq if r.search(t.name)))
            plan.append((t.name, data, tt))
        elif q2f and parts[0] == 'blk' and int(parts[1]) in q2f and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps'):
            f = os.path.join(CACHE, f'gptq_{args.q4tag}b{parts[1]}_{"gu" if parts[2] == "ffn_gate_up_exps" else "dn"}_q2.npy')
            plan.append((t.name, np.load(f, mmap_mode='r'), gguf.GGMLQuantizationType.Q2_0))
        elif q4f and parts[0] == 'blk' and int(parts[1]) in q4f and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps'):
            gu = parts[2] == 'ffn_gate_up_exps'
            f = os.path.join(CACHE, f'gptq_{args.q4tag}b{parts[1]}_{"gu" if gu else "dn"}{q4f[int(parts[1])][0 if gu else 1]}.npy')
            plan.append((t.name, np.load(f, mmap_mode='r'), Q4_0))
        elif pk and parts[0] == 'blk' and int(parts[1]) in pk and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps'):
            kind = pk[int(parts[1])][0 if parts[2] == 'ffn_gate_up_exps' else 1]
            assert int(t.shape[0]) % PACKED[kind][1] == 0, f'{t.name}: row {t.shape[0]} is not a multiple of the {kind} block'
            plan.append((t.name, ('packed', t, kind), Q4_0 if args.container else getattr(gguf.GGMLQuantizationType, PACKED[kind][0])))
        elif uni and parts[0] == 'blk' and int(parts[1]) in uni and parts[2] in ('ffn_gate_up_exps', 'ffn_down_exps'):
            bits = uni[int(parts[1])][0 if parts[2] == 'ffn_gate_up_exps' else 1]
            plan.append((t.name, ('uniform', t, bits), Q4_0))
        elif t.name in names:
            if args.lb:
                for k, (v, tt) in new.items():
                    if k.startswith(t.name[:-len('.weight')] + '.'):
                        plan.append((k, v, tt))
            else:
                plan.append((t.name, new[t.name][0], None))
        else:
            plan.append((t.name, t.data, t.tensor_type))
    def lazy_shape(t, kind=None):   # byte shape of the Q4_0 (or packed) re-encoding of tensor t
        sh = [int(x) for x in reversed(t.shape)]
        blk, bsz = (32, 18) if kind is None or args.container else PACKED[kind][1:]
        return (sh[0], sh[1], sh[2] // blk * bsz)

    if args.swap:          # 'NAME=file.bin:TYPE': the tensor bytes come from a file (e.g. llama-lb-vdot quant), rows as in the source
        for part in args.swap.split(','):
            nm, rest = part.split('=')
            f, ty = rest.rsplit(':', 1)
            i = [k for k, (n_, _, _) in enumerate(plan) if n_ == nm]
            assert len(i) == 1, nm
            raw = np.fromfile(f, dtype=np.uint8)
            rows = int(np.prod(plan[i[0]][1].shape[:-1]))
            plan[i[0]] = (nm, raw.reshape(*plan[i[0]][1].shape[:-1], raw.size // rows), getattr(gguf.GGMLQuantizationType, ty.upper()))
            print(f'{nm}: {plan[i[0]][1].shape} bytes as {ty}', flush=True)
    for name, data, tt in plan:
        if isinstance(data, tuple):
            sh = lazy_shape(data[1], data[2] if data[0] == 'packed' else None)
            writer.add_tensor_info(name, sh, np.dtype(np.uint8), int(np.prod(sh)), tt)
        else:
            writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, tt)
    import shutil
    need = sum(int(np.prod(lazy_shape(d[1], d[2] if d[0] == 'packed' else None))) if isinstance(d, tuple) else d.nbytes for _, d, _ in plan)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(args.out))).free
    if free - need < 15 * 2 ** 30:
        writer.close()
        os.remove(args.out)
        sys.exit(f'DISK error: {free / 2**30:.1f} GiB free, the file needs {need / 2**30:.1f} GiB and 15 GiB must stay free')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, data, tt in plan:
        if isinstance(data, tuple):
            _, t, bits = data
            W = gguf.quants.dequantize(t.data, t.tensor_type)
            data = packed_tensor(W, bits, args.container) if _ == 'packed' else uniform_q4_0(W, bits)
            del W
        writer.write_tensor_data(np.ascontiguousarray(data))
    writer.close()
    print('written', args.out, f'{os.path.getsize(args.out) / 2 ** 30:.2f} GiB')


if __name__ == '__main__':
    main()

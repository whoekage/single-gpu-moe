# Differentiable PyTorch forward of Inkling 2 Mini (inkling2_loop, text path only) with packed experts and pluggable expert codecs.
# References: llama.cpp src/models/inkling2*.cpp, conversion/inkling2.py; transformers 5.24.0 modeling_inkling2_loop.py.
# Canonical layouts: W13 [2304 out = 1152 gate rows then 1152 up rows, 2304 in], W2 [2304 out, 1152 in] (same as GGUF / cache/*.npy).
import sys, io, os, json, math, struct
if not isinstance(sys.stdout, io.TextIOWrapper) or (sys.stdout.encoding or '').lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get('INK_RAW_DIR', os.path.join(ROOT, 'weights', 'Inkling-2-Mini'))
GGUF_REF = os.environ.get('INK_GGUF_REF', os.path.expanduser('~/models/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf'))      # reference Q4_K_M GGUF; set INK_GGUF_REF to override

D, NL, NE, TOPK, FF = 2304, 24, 128, 8, 1152
NH, NKV, HD, DREL, EXT, WIN, KC = 24, 8, 128, 16, 1024, 1024, 4
VOCAB = 200058
QK_CLIP, REL_CLIP = 22.627416997969522, 8.0
LOG_FLOOR, LOG_ALPHA, EPS = 8192, 0.1, 1e-6
CORE0, CORE1, NPASS, BLOCK = 6, 18, 3, 6
ROUTE_SCALE, SOFTCAP = 8.0, 30.0
SWA = [i % 6 != 5 for i in range(NL)]
# the 48 layer visits: (physical layer, loop pass)
SCHED = [(i, 0) for i in range(CORE0)] + [(i, p) for p in range(NPASS) for i in range(CORE0, CORE1)] + [(i, 0) for i in range(CORE1, NL)]


def e4m3_table():
    c = np.arange(256, dtype=np.uint8)
    e = ((c & 0x7F) >> 3).astype(np.int32); m = (c & 7).astype(np.float32)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1 + m / 8, e - 7))
    v = np.where(c & 0x80, -v, v)
    v[(c & 0x7F) == 0x7F] = 0.0
    return v.astype(np.float32)


E4M3 = e4m3_table()
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


# ------------------------------------------------------------------ weight sources
class RawCkpt:
    """Memory-mapped view of the original safetensors checkpoint."""
    _DT = {'BF16': np.uint16, 'F32': np.float32, 'F8_E4M3': np.uint8, 'U8': np.uint8, 'F16': np.float16}

    def __init__(self, d=RAW):
        self.path = os.path.join(d, 'model-00001-of-00001.safetensors')
        with open(self.path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.h.pop('__metadata__', None)
        self.base = 8 + n
        self.mm = np.memmap(self.path, dtype=np.uint8, mode='r')

    def np(self, name):
        i = self.h[name]; a, b = i['data_offsets']
        return np.frombuffer(self.mm, dtype=self._DT[i['dtype']], count=int(np.prod(i['shape'])), offset=self.base + a).reshape(i['shape'])

    def f32(self, name):
        a = self.np(name)
        if self.h[name]['dtype'] == 'BF16':
            a = (a.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.array(a, dtype=np.float32))


def dense_from_raw(ck):
    """Non-expert tensors in canonical form (float32 CPU tensors)."""
    P = {'embed': ck.f32('model.llm.embed.weight'), 'embed_norm': ck.f32('model.llm.embed_norm.weight'),
         'norm': ck.f32('model.llm.norm.weight'), 'unembed': ck.f32('model.llm.unembed.weight'),
         'out_q': ck.f32('model.llm.attn_res.output_query').view(1, D)}
    qq, kv = ck.f32('model.llm.middle_cycle_cross_pass_queries'), ck.f32('model.llm.middle_cycle_cross_pass_kv_queries')
    for i in range(NL):
        p = f'model.llm.layers.{i}.'
        g = lambda s: ck.f32(p + s)
        L = {'wq': g('attn.wq_du.weight'), 'wk': g('attn.wk_dv.weight'), 'wv': g('attn.wv_dv.weight'), 'wo': g('attn.wo_ud.weight'),
             'wr': g('attn.wr_du.weight'), 'og': g('attn.gate_attn.weight'), 'sink': g('attn.attn_sink_proj.weight'),
             'q_clip': g('attn.q_l2_clip.scale'), 'r_clip': g('attn.rel_l2_clip.scale'), 'rel_bias': g('attn.rel_logits_proj.proj'),
             'a_conv': g('attn_sconv.weight').squeeze(1), 'm_conv': g('mlp_sconv.weight').squeeze(1),
             'mlp_norm': g('mlp_norm.weight'), 'gate_w': g('mlp.gate.weight'), 'gate_b': g('mlp.gate.bias'),
             'mlp_q': ck.f32(f'model.llm.attn_res.mlp_queries.{i}').view(1, D)}
        if SWA[i]:
            L['attn_norm'] = g('attn_norm.weight')
            L['k_conv'], L['v_conv'] = g('attn.k_sconv.weight').squeeze(1), g('attn.v_sconv.weight').squeeze(1)
        else:
            L['qn'], L['kn'], L['vn'] = g('q_input_norm.weight'), g('k_input_norm.weight'), g('v_input_norm.weight')
            # static_w is indexed by lag (row 0 = current token); canonical conv order has the current token last
            L['k_conv'], L['v_conv'] = g('attn.k_sconv.static_w').flip(0).T.contiguous(), g('attn.v_sconv.static_w').flip(0).T.contiguous()
            L['k_dyn'], L['v_dyn'] = g('attn.k_sconv.weight_proj'), g('attn.v_sconv.weight_proj')
        if i > 0:
            L['attn_q'] = ck.f32(f'model.llm.attn_res.attn_queries.{i - 1}').view(-1, D)
        if CORE0 <= i < CORE1:
            j = i - CORE0
            L['msg_q'] = torch.stack([qq[2 * j], kv[2 * j], kv[2 * j + 1], qq[2 * j + 1]])
            for c, rc in (('q', 'attn'), ('k', 'k'), ('v', 'v'), ('m', 'mlp')):
                for w in ('down', 'gain', 'forget'):
                    L[f'c{c}_{w}'] = g(f'controllers.{rc}.{w}_weight')
        for k, v in L.items():
            P[f'L{i}.{k}'] = v
    return P


class GGUFSrc:
    def __init__(self, path=GGUF_REF):
        sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
        import gguf
        self.gguf = gguf
        self.t = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def f32(self, name):
        t = self.t[name]
        a = self.gguf.quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.array(a, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)]))


def dense_from_gguf(src):
    """Same canonical dict, but dequantized from a GGUF (for bit-level comparison with llama.cpp)."""
    g0 = src.f32
    P = {'embed': g0('token_embd.weight'), 'embed_norm': g0('token_embd_norm.weight'), 'norm': g0('output_norm.weight'),
         'unembed': g0('output.weight'), 'out_q': g0('output_res_query.weight').view(1, D)}
    m = {'wq': 'attn_q', 'wk': 'attn_k', 'wv': 'attn_v', 'wo': 'attn_output', 'wr': 'attn_rel', 'og': 'attn_gate', 'sink': 'attn_sink_proj',
         'q_clip': 'attn_q_clip', 'r_clip': 'attn_rel_clip', 'a_conv': 'attn_post_conv', 'm_conv': 'ffn_post_conv', 'mlp_norm': 'ffn_norm',
         'gate_w': 'ffn_gate_inp', 'k_conv': 'attn_k_conv', 'v_conv': 'attn_v_conv'}
    for i in range(NL):
        g = lambda s, suf='.weight': g0(f'blk.{i}.{s}{suf}')
        L = {k: g(v) for k, v in m.items()}
        L['rel_bias'] = g('attn_rel_bias').T.contiguous()          # GGUF stores [extent, d_rel]
        L['gate_b'] = g('exp_probs_b', '.bias')
        L['mlp_q'] = g('ffn_res_query').view(1, D)
        if SWA[i]:
            L['attn_norm'] = g('attn_norm')
        else:
            L['qn'], L['kn'], L['vn'] = g('attn_q_inp_norm'), g('attn_k_inp_norm'), g('attn_v_inp_norm')
            L['k_dyn'], L['v_dyn'] = g('attn_k_conv_proj'), g('attn_v_conv_proj')
        if i > 0:
            L['attn_q'] = g('attn_res_query').view(-1, D)
        if CORE0 <= i < CORE1:
            L['msg_q'] = g('loop_msg_query').view(4, D)
            for c, rc in (('q', 'q'), ('k', 'k'), ('v', 'v'), ('m', 'ffn')):
                L[f'c{c}_down'] = g(f'loop_{rc}_ctrl_down'); L[f'c{c}_gain'] = g(f'loop_{rc}_ctrl_gain'); L[f'c{c}_forget'] = g(f'loop_{rc}_ctrl_forget')
        for k, v in L.items():
            P[f'L{i}.{k}'] = v
    return P


# ------------------------------------------------------------------ expert codecs
def situ(gu):
    g, u = gu[..., :FF].float(), gu[..., FF:].float()
    return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)


class ExpertCodec(nn.Module):
    """Computes the weighted sum of the selected experts. Subclasses give `weights(layer, e)` or override `forward`.
    forward(layer, pass_idx, x [N, D], idx [N, k] long, w [N, k]) -> y [N, D] float32"""
    chunk = 4096

    def weights(self, layer, e):
        raise NotImplementedError

    def prepare(self, layer):   # hook: called once per layer visit before the experts are used
        pass

    def release(self, layer):
        pass

    def expert(self, layer, pass_idx, e, x):
        W13, W2 = self.weights(layer, e)
        a = situ(F.linear(x.to(W13.dtype), W13))
        return F.linear(a.to(W2.dtype), W2).float()

    def post(self, layer, pass_idx, x, y):
        return y

    def forward(self, layer, pass_idx, x, idx, w):
        self.prepare(layer)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = (order // idx.shape[1])
        ww = w.reshape(-1)[order]
        cnt = torch.bincount(flat, minlength=NE).tolist()
        o, parts = 0, []
        for e in range(NE):
            n = cnt[e]
            if n == 0:
                continue
            parts.append(self.expert(layer, pass_idx, e, x[tok[o:o + n]]))
            o += n
        y = torch.zeros(x.shape[0], D, dtype=torch.float32, device=x.device).index_add(0, tok, torch.cat(parts) * ww[:, None].float())
        self.release(layer)
        return self.post(layer, pass_idx, x, y)


class PackedTeacher(ExpertCodec):
    """Exact experts of the released checkpoint, kept packed (NVFP4 layers 0-19, MXFP8 layers 20-23) and unpacked per expert.
    resident: layers whose packed bytes live on `device`; the others stay in pinned host memory and are streamed per visit."""

    def __init__(self, ck, device='cpu', dtype=torch.float32, resident='all', layers=range(NL)):
        super().__init__()
        self.dev, self.dt = torch.device(device), dtype
        self.resident = set(range(NL)) if resident == 'all' else set(resident or [])
        self.store, self.live = {}, {}
        cuda = self.dev.type == 'cuda'
        if not cuda:
            self.resident = set()
        for i in layers:
            p = f'model.llm.layers.{i}.mlp.experts.'
            nv = (p + 'w13_weight_amax') in ck.h
            d = {'nv': nv}
            for w in ('w13', 'w2'):
                d[w], d[w + 's'] = ck.np(p + w + '_weight'), ck.np(p + w + '_weight_scale')      # views of the file mapping
                if nv:
                    d[w + 'm'] = (torch.from_numpy(np.array(ck.np(p + w + '_weight_amax'))) / float(ck.np(p + w + '_weight_outer_scale_denominator')[0])).to(self.dev)
            self.store[i] = self._dev(d) if i in self.resident else d
        self.register_buffer('lut4', torch.from_numpy(E2M1.copy()), persistent=False)
        self.register_buffer('lut8', torch.from_numpy(E4M3.copy()), persistent=False)
        self.register_buffer('perm', torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)]), persistent=False)
        self.to(self.dev)

    def _dev(self, d):
        return {k: (torch.from_numpy(np.array(v)).to(self.dev) if isinstance(v, np.ndarray) else v) for k, v in d.items()}

    def prepare(self, layer):
        if layer not in self.resident and self.dev.type == 'cuda':
            self.live[layer] = self._dev(self.store[layer])

    def release(self, layer):
        self.live.pop(layer, None)

    def _deq(self, d, w, e):
        p, s = d[w][e], d[w + 's'][e]
        if not torch.is_tensor(p):
            p, s = torch.from_numpy(np.array(p)), torch.from_numpy(np.array(s))
        p, s = p.to(self.dev), s.to(self.dev)
        if d['nv']:
            pi = p.long()
            v = torch.stack([self.lut4[pi & 15], self.lut4[pi >> 4]], -1).view(p.shape[0], -1)
            v = (v.view(p.shape[0], -1, 16) * (self.lut8[s.long()] * d[w + 'm'][e].to(self.dev))[..., None]).view(p.shape[0], -1)
        else:
            v = self.lut8[p.long()]
            v = (v.view(p.shape[0], -1, 32) * torch.exp2(s.float() - 127)[..., None]).view(p.shape[0], -1)
        return v.to(self.dt)

    @torch.no_grad()
    def weights(self, layer, e):
        d = self.live.get(layer, self.store[layer])
        return self._deq(d, 'w13', e).index_select(0, self.perm), self._deq(d, 'w2', e)


class DenseCodec(ExpertCodec):
    """Experts from arbitrary dense arrays: provider(layer) -> (W13 [128, 2304, 2304], W2 [128, 2304, 1152]) numpy/torch (mmap is fine).
    Layers without a provider entry fall back to `fallback` (e.g. the packed teacher)."""

    def __init__(self, arrays, fallback=None, device='cpu', dtype=torch.float32):
        super().__init__()
        self.arr, self.fallback, self.dev, self.dt = arrays, fallback, torch.device(device), dtype

    def weights(self, layer, e):
        if layer not in self.arr:
            return self.fallback.weights(layer, e)
        a, b = self.arr[layer]
        cv = lambda m: (m[e] if torch.is_tensor(m) else torch.from_numpy(np.array(m[e]))).to(self.dev, self.dt)
        return cv(a), cv(b)

    def prepare(self, layer):
        if layer not in self.arr and self.fallback is not None:
            self.fallback.prepare(layer)

    def release(self, layer):
        if layer not in self.arr and self.fallback is not None:
            self.fallback.release(layer)


def _f16(b):
    return b.contiguous().view(torch.float16).float()


def deq_q4_0(raw):      # [R, nb, 18]: fp16 d, 16 bytes of nibbles (low nibbles = first 16 weights); w = d * (q - 8)
    q = raw[..., 2:].to(torch.int16)
    return ((torch.cat([q & 15, q >> 4], -1) - 8).float() * _f16(raw[..., :2])).flatten(1)


def deq_q8_0(raw):      # [R, nb, 34]: fp16 d, 32 int8
    return (raw[..., 2:].contiguous().view(torch.int8).float() * _f16(raw[..., :2])).flatten(1)


def deq_q5_0(raw):      # [R, nb, 22]: fp16 d, 32 high bits, 16 bytes of nibbles; w = d * (q - 16)
    qh = (raw[..., 2:6].to(torch.int16).unsqueeze(-1) >> torch.arange(8, device=raw.device, dtype=torch.int16)) & 1
    q = raw[..., 6:].to(torch.int16)
    return ((torch.cat([q & 15, q >> 4], -1) | (qh.flatten(-2) << 4)) - 16).float().mul(_f16(raw[..., :2])).flatten(1)


def deq_q4_k(raw):      # [R, nb, 144]: fp16 d, fp16 dmin, 12 bytes of 6-bit scales / mins, 128 bytes of nibbles (8 sub-blocks of 32)
    sc = raw[..., 4:16].to(torch.int16).unflatten(-1, (3, 4))
    d_, m_, md = sc[..., 0, :], sc[..., 1, :], sc[..., 2, :]
    scale = torch.cat([d_ & 63, (md & 15) | ((d_ >> 2) & 48)], -1).float() * _f16(raw[..., 0:2])       # [R, nb, 8]
    mn = torch.cat([m_ & 63, (md >> 4) | ((m_ >> 2) & 48)], -1).float() * _f16(raw[..., 2:4])
    q = raw[..., 16:].to(torch.int16).unflatten(-1, (4, 1, 32))
    q = torch.cat([q & 15, q >> 4], -2).flatten(-3, -2).float()                                          # [R, nb, 8, 32]
    return (q * scale.unsqueeze(-1) - mn.unsqueeze(-1)).flatten(1)


def deq_f16(raw):
    return _f16(raw).flatten(1)


GGML_DEQ = {'Q4_0': (deq_q4_0, 18), 'Q8_0': (deq_q8_0, 34), 'Q5_0': (deq_q5_0, 22), 'Q4_K': (deq_q4_k, 144), 'F16': (deq_f16, 2)}


class PackedGGUF(ExpertCodec):
    """Experts of any GGUF kept as the raw ggml blocks (Q4_0, Q4_K, Q5_0, Q8_0, F16) and decoded on the device per selected expert;
    the decoders reproduce gguf-py. Used for the Q4_K_M teacher and for Q4_0 students written by lb_export.py / lb_gptq.py.
    resident: layers whose bytes live on the device; the others stay in the file mapping and are copied per layer visit."""

    def __init__(self, path=GGUF_REF, layers=range(NL), device='cpu', dtype=torch.float32, resident='all', fallback=None, types=None):
        super().__init__()
        sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
        import gguf
        self.dev, self.dt, self.fallback = torch.device(device), dtype, fallback
        ts = {t.name: t for t in gguf.GGUFReader(path).tensors}
        self.store, self.live = {}, {}
        for l in layers:
            ent = []
            for nm in ('ffn_gate_up_exps', 'ffn_down_exps'):
                t = ts[f'blk.{l}.{nm}.weight']
                ty = t.tensor_type.name
                if ty not in GGML_DEQ or (types and ty not in types):
                    ent = None
                    break
                ent.append((np.asarray(t.data).view(np.uint8).reshape(NE, D, -1), ty))
            if ent:
                self.store[l] = ent
        cuda = self.dev.type == 'cuda'
        self.resident = (set(self.store) if resident == 'all' else set(resident or []) & set(self.store)) if cuda else set()
        for l in self.resident:
            self.store[l] = [(torch.from_numpy(np.array(r)).to(self.dev), ty) for r, ty in self.store[l]]

    def prepare(self, layer):
        if layer not in self.store:
            if self.fallback is not None:
                self.fallback.prepare(layer)
        elif layer not in self.resident and self.dev.type == 'cuda':
            self.live[layer] = [(torch.from_numpy(np.array(r)).to(self.dev), ty) for r, ty in self.store[layer]]

    def release(self, layer):
        self.live.pop(layer, None)
        if layer not in self.store and self.fallback is not None:
            self.fallback.release(layer)

    def _deq(self, ent, e):
        raw, ty = ent
        raw = raw[e]
        if not torch.is_tensor(raw):
            raw = torch.from_numpy(np.array(raw))
        fn, nbytes = GGML_DEQ[ty]
        return fn(raw.to(self.dev).unflatten(-1, (-1, nbytes))).to(self.dt)

    @torch.no_grad()
    def weights(self, layer, e):
        if layer not in self.store:
            return self.fallback.weights(layer, e)
        a, b = self.live.get(layer, self.store[layer])
        return self._deq(a, e), self._deq(b, e)


def uniform_rowwise_codes(W, bits):
    """The quantiser of lb_export.uniform_q4_0 / lb_train.uniform_rowwise: per row a mid-rise uniform grid with the clip ratio chosen by
    MSE. W [R, C] -> (k + L/2 as uint8 [R, C], d fp32 [R]) with W ~ d * (2k + 1), k in [-L/2, L/2 - 1]."""
    L = 2 ** bits
    W = W.float()
    amax = W.abs().amax(-1, keepdim=True) + 1e-30
    best_k = best_step = best_err = None
    for ratio in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.22):
        step = 2 * amax * ratio / L
        k = torch.clamp(torch.floor(W / step), -L / 2, L / 2 - 1)
        err = ((W - (k + 0.5) * step) ** 2).sum(-1, keepdim=True)
        if best_k is None:
            best_k, best_step, best_err = k, step, err
        else:
            m = err < best_err
            best_k, best_step, best_err = torch.where(m, k, best_k), torch.where(m, step, best_step), torch.where(m, err, best_err)
    return (best_k + L / 2).to(torch.uint8), best_step[:, 0] / 2


class PackedCodes(ExpertCodec):
    """Student in the ggml Q4_0 geometry, stored compactly on the device: per tensor the integer codes at 2 or 4 bits per weight
    plus one fp16 scale per (row, block of 32 inputs). Two code kinds:
      odd  (bits b <= 3): w = d * (2k + 1), k in [-2^(b-1), 2^(b-1) - 1]   - the grid of `lb_export.py --uniform` and lb_gptq.py
      raw  (4 bits):      w = d * (q - 8)                                   - any Q4_0 tensor
    Sources: uniform rounding of a source codec (build), Q4_0 byte arrays / files / GGUF tensors (add_q4). Bits may differ per
    layer and per matrix. 24 layers at 2 (gate_up) / 3 (down) bits take 9.7 GB."""

    def __init__(self, device='cpu', dtype=torch.float32):
        super().__init__()
        self.dev, self.dt, self.store = torch.device(device), dtype, {}      # store[layer] = {'gu' | 'dn': (codes, d, bits, odd)}

    @property
    def bits(self):         # (gate_up, down) bits of the first stored layer; used in file names
        e = self.store[min(self.store)]
        return e['gu'][2], e['dn'][2]

    @staticmethod
    def _pack(codes, bits):                 # [R, C] values < 2^bits -> [R, C * sb / 8] bytes, first weight in the low bits
        sb = 2 if bits <= 2 else 4
        c = codes.view(codes.shape[0], -1, 8 // sb).to(torch.int16)
        sh = torch.arange(0, 8, sb, device=codes.device, dtype=torch.int16)
        return (c << sh).sum(-1).to(torch.uint8)

    @staticmethod
    def _unpack(raw, bits):                 # -> integer codes [R, C]
        sb = 2 if bits <= 2 else 4
        sh = torch.arange(0, 8, sb, device=raw.device, dtype=torch.int16)
        return ((raw.to(torch.int16).unsqueeze(-1) >> sh) & (2 ** sb - 1)).flatten(1)

    @torch.no_grad()
    def build(self, source, bits13=2, bits2=3, layers=range(NL), log=None):
        """Row-wise uniform rounding of the source codec's weights (identical to `lb_export.py --uniform`)."""
        for l in layers:
            source.prepare(l)
            acc = {'gu': ([], []), 'dn': ([], [])}
            for e in range(NE):
                for which, W, bits in zip(('gu', 'dn'), source.weights(l, e), (bits13, bits2)):
                    k, d = uniform_rowwise_codes(W, bits)
                    acc[which][0].append(self._pack(k, bits)); acc[which][1].append(d.half()[:, None].expand(-1, W.shape[1] // 32).contiguous())
            source.release(l)
            self.store[l] = {w: (torch.stack(acc[w][0]).to(self.dev), torch.stack(acc[w][1]).to(self.dev), b, True) for w, b in (('gu', bits13), ('dn', bits2))}
            if log:
                log(l)
        return self

    @torch.no_grad()
    def add_q4(self, layer, which, raw, bits=None):
        """One tensor from ggml Q4_0 bytes [128, 2304, nb * 18] (numpy / memmap). bits: 1..3 = the codes are known to lie on the odd
        grid of that many bits; None = detect (the smallest odd grid that holds every code, else raw 4 bits)."""
        codes, ds, mx, odd = [], [], 0, True
        for e in range(NE):
            r = torch.from_numpy(np.array(raw[e])).view(D, -1, 18)
            q = r[..., 2:].to(torch.int16)
            v = torch.cat([q & 15, q >> 4], -1) - 8                      # [R, nb, 32]
            odd = odd and bool((v & 1).all())
            mx = max(mx, int(v.abs().max()))
            codes.append(v.flatten(1).to(torch.int8)); ds.append(r[..., :2].contiguous().view(torch.float16).squeeze(-1).clone())
        need = 1 if mx <= 1 else 2 if mx <= 3 else 3
        if odd and mx <= 7 and (bits is None or bits >= need):
            bits = bits or need
            pk = [self._pack(((c.to(torch.int16) - 1) // 2 + 2 ** (bits - 1)).to(torch.uint8), bits) for c in codes]
        else:
            bits, odd = 4, False
            pk = [self._pack((c.to(torch.int16) + 8).to(torch.uint8), 4) for c in codes]
        self.store.setdefault(layer, {})[which] = (torch.stack(pk).to(self.dev), torch.stack(ds).to(self.dev), bits, odd)

    @staticmethod
    def from_q4(spec, layers=range(NL), device='cpu', dtype=torch.float32, cache_dir=None, bits=None, log=None):
        """spec: a GGUF path (its Q4_0 expert tensors) or the tag T of files gptq_{T}b{L}_gu{bits}.npy / gptq_{T}b{L}_dn{bits}.npy that
        exist in cache_dir (lb_gptq.py / export_q4 output; any bit suffix). bits: optional {layer: (bits_gu, bits_dn)} to force the grid."""
        c = PackedCodes(device, dtype)
        ts = None
        if spec.lower().endswith('.gguf'):
            sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
            import gguf
            ts = {t.name: t for t in gguf.GGUFReader(spec).tensors}
        import glob
        for l in layers:
            for j, (which, nm) in enumerate((('gu', 'ffn_gate_up_exps'), ('dn', 'ffn_down_exps'))):
                if ts is not None:
                    t = ts[f'blk.{l}.{nm}.weight']
                    if t.tensor_type.name != 'Q4_0':
                        continue
                    raw = np.asarray(t.data).view(np.uint8).reshape(NE, D, -1)
                else:
                    f = sorted(glob.glob(os.path.join(cache_dir or os.path.join(ROOT, 'cache'), f'gptq_{spec}b{l}_{which}[0-9].npy')))
                    if not f:
                        continue
                    raw = np.load(f[0], mmap_mode='r')
                c.add_q4(l, which, raw, bits[l][j] if bits and l in bits else None)
            if l in c.store and len(c.store[l]) < 2:
                del c.store[l]
            if log and l in c.store:
                log(l, c.store[l]['gu'][2:], c.store[l]['dn'][2:])
        return c

    def save(self, path):
        torch.save({'store': {l: {w: (v[0].cpu(), v[1].cpu(), v[2], v[3]) for w, v in e.items()} for l, e in self.store.items()}}, path)

    @staticmethod
    def load(path, device='cpu', dtype=torch.float32):
        z = torch.load(path, mmap=True, weights_only=False)
        c = PackedCodes(device, dtype)
        if 'bits' in z:      # first cache format: [c13, d13 per row, c2, d2 per row]
            b13, b2 = z['bits']
            for l, (c13, d13, c2, d2) in z['store'].items():
                c.store[l] = {'gu': (c13.to(c.dev), d13.to(c.dev)[..., None].expand(-1, -1, D // 32).contiguous(), b13, True),
                              'dn': (c2.to(c.dev), d2.to(c.dev)[..., None].expand(-1, -1, FF // 32).contiguous(), b2, True)}
        else:
            c.store = {l: {w: (v[0].to(c.dev), v[1].to(c.dev), v[2], v[3]) for w, v in e.items()} for l, e in z['store'].items()}
        return c

    def _values(self, codes, bits, odd):       # integer grid values [R, C] (int16)
        k = self._unpack(codes, bits)
        return 2 * (k - 2 ** (bits - 1)) + 1 if odd else k - 8

    def _deq(self, ent, e):
        codes, d, bits, odd = ent
        v = self._values(codes[e], bits, odd).float().view(D, -1, 32)
        return (v * d[e].float()[..., None]).flatten(1).to(self.dt)

    @torch.no_grad()
    def weights(self, layer, e):
        ent = self.store[layer]
        return self._deq(ent['gu'], e), self._deq(ent['dn'], e)

    @torch.no_grad()
    def q4_bytes(self, layer, which, row_scale=None, col_scale=None):
        """ggml Q4_0 bytes [128, 2304, nb * 18] of one tensor ('gu' or 'dn'); optional scales per row [128, 2304] and per block of
        32 input columns [128, nb] are folded into the block scales (exact up to fp16 rounding). Layout of `lb_export.py --q4files`."""
        codes, d, bits, odd = self.store[layer][which]
        out = []
        for e in range(NE):
            q = (self._values(codes[e], bits, odd) + 8).to(torch.uint8).view(D, -1, 32)
            dd = d[e].float()
            if row_scale is not None:
                dd = dd * row_scale[e].float()[:, None]
            if col_scale is not None:
                dd = dd * col_scale[e].float()[None, :]
            o = torch.empty(D, q.shape[1], 18, dtype=torch.uint8, device=q.device)
            o[:, :, :2] = dd.half().unsqueeze(-1).contiguous().view(torch.uint8).view(D, -1, 2)
            o[:, :, 2:] = q[:, :, :16] | (q[:, :, 16:] << 4)
            out.append(o.flatten(1).cpu())
        return torch.stack(out).numpy()


PackedUniform = PackedCodes


class UniformCodec(ExpertCodec):
    """Crude student for experiments: the base weights re-quantized on the fly to `bits` per weight (symmetric uniform grid
    per row block of 32, like ggml Q4_0 with fewer levels). Layers outside `layers` pass through unchanged."""

    def __init__(self, base, bits=2, layers=range(NL)):
        super().__init__()
        self.base, self.bits, self.layers = base, bits, set(layers)

    def prepare(self, layer):
        self.base.prepare(layer)

    def release(self, layer):
        self.base.release(layer)

    def _q(self, W):
        half = 2 ** (self.bits - 1)
        b = W.float().view(W.shape[0], -1, 32)
        d = b.abs().amax(-1, keepdim=True) / half
        return (torch.round(b / (d + 1e-30)).clamp(-half, half - 1) * d).view_as(W).to(W.dtype)

    @torch.no_grad()
    def weights(self, layer, e):
        W13, W2 = self.base.weights(layer, e)
        return (self._q(W13), self._q(W2)) if layer in self.layers else (W13, W2)


class GGUFCodec(ExpertCodec):
    """Experts dequantized lazily from a GGUF (exact llama.cpp weights; slow, for verification)."""

    def __init__(self, src, device='cpu', dtype=torch.float32):
        super().__init__()
        self.src, self.dev, self.dt, self.cache = src, torch.device(device), dtype, {}

    def _one(self, name, e, rows, cols):
        t = self.src.t[name]
        n = t.data.shape[0] // NE if t.data.ndim == 1 else None
        raw = t.data.reshape(NE, -1)[e] if n is not None else t.data[e]
        a = self.src.gguf.quants.dequantize(np.ascontiguousarray(raw), t.tensor_type)
        return torch.from_numpy(np.array(a, dtype=np.float32).reshape(rows, cols)).to(self.dev, self.dt)

    def weights(self, layer, e):
        return self._one(f'blk.{layer}.ffn_gate_up_exps.weight', e, D, D), self._one(f'blk.{layer}.ffn_down_exps.weight', e, D, FF)


class TrainableCodec(ExpertCodec):
    """Frozen discrete experts from `base` + small trainable parameters (per trained layer L, expert E):
      out13 [L, E, 2304], out2 [L, E, 2304]: row scales of W13 / W2 (fold into the weights or the Q4_0 block scales at export)
      in13 [L, E, 2304], in2 [L, E, 1152]: column scales of W13 / W2 (per-expert input vectors; extra tensors in a Q4_0 export)
      heal_a [L, r, D], heal_b [L, D, r]: one low-rank corrector per layer on the MoE output (extra tensors)
      pass_gain [L, 3, D]: per loop-pass gain on the MoE output of the looped layers (extra tensors)
    sub_ckpt: checkpoint every expert separately, so its dense weights exist only while that expert is differentiated."""

    def __init__(self, base, layers=range(NL), rows=True, cols='block', heal_rank=0, pass_gain=False, device='cpu', sub_ckpt=True):
        # cols: 'block' = one scale per block of 32 input columns (folds exactly into the Q4_0 block scales), 'full' = one per column, None
        super().__init__()
        self.base, self.layers, self.sub_ckpt = base, list(layers), sub_ckpt
        self.cols = {True: 'full', False: None}.get(cols, cols)
        self.ix = {l: j for j, l in enumerate(self.layers)}
        n = len(self.layers)
        one = lambda *sh: nn.Parameter(torch.ones(*sh))
        self.out13, self.out2 = (one(n, NE, D), one(n, NE, D)) if rows else (None, None)
        k = 32 if self.cols == 'block' else 1
        self.in13, self.in2 = (one(n, NE, D // k), one(n, NE, FF // k)) if self.cols else (None, None)
        self.heal_rank = heal_rank
        if heal_rank:
            self.heal_a = nn.Parameter(torch.randn(n, heal_rank, D) / math.sqrt(D)); self.heal_b = nn.Parameter(torch.zeros(n, D, heal_rank))
        self.pass_gain = nn.Parameter(torch.ones(n, NPASS, D)) if pass_gain else None
        self.to(device)

    def prepare(self, layer):
        self.base.prepare(layer)

    def release(self, layer):
        self.base.release(layer)

    def _scales(self, layer, e):
        j = self.ix.get(layer)
        return [None if (j is None or p is None) else p[j, e] for p in (self.in13, self.out13, self.in2, self.out2)]

    def _wide(self, t):     # block column scales -> one value per column
        return t.repeat_interleave(32) if (t is not None and self.cols == 'block') else t

    def _expert(self, layer, e, x, i13, o13, i2, o2):
        with torch.no_grad():
            W13, W2 = self.base.weights(layer, e)
        x = x.float() if i13 is None else x.float() * self._wide(i13)
        g = F.linear(x.to(W13.dtype), W13).float()
        a = situ(g if o13 is None else g * o13)
        y = F.linear((a if i2 is None else a * self._wide(i2)).to(W2.dtype), W2).float()
        return y if o2 is None else y * o2

    def expert(self, layer, pass_idx, e, x):
        sc = self._scales(layer, e)
        if self.sub_ckpt and torch.is_grad_enabled() and (x.requires_grad or any(t is not None and t.requires_grad for t in sc)):
            live = [t for t in sc if t is not None]

            def fn(x_, *ts):
                it = iter(ts)
                return self._expert(layer, e, x_, *[None if t is None else next(it) for t in sc])
            return checkpoint(fn, x, *live, use_reentrant=False)
        return self._expert(layer, e, x, *sc)

    def post(self, layer, pass_idx, x, y):
        j = self.ix.get(layer)
        if j is None:
            return y
        if self.heal_rank:
            y = y + F.linear(F.linear(x.float(), self.heal_a[j]), self.heal_b[j])
        if self.pass_gain is not None and CORE0 <= layer < CORE1:
            y = y * self.pass_gain[j, pass_idx]
        return y

    @torch.no_grad()
    def fold(self, layer, e):
        """Dense expert weights with all four scales folded in (canonical layout, float32)."""
        W13, W2 = self.base.weights(layer, e)
        W13, W2 = W13.float(), W2.float()
        i13, o13, i2, o2 = self._scales(layer, e)
        if i13 is not None:
            W13 = W13 * self._wide(i13)[None, :]
        if o13 is not None:
            W13 = W13 * o13[:, None]
        if i2 is not None:
            W2 = W2 * self._wide(i2)[None, :]
        if o2 is not None:
            W2 = W2 * o2[:, None]
        return W13, W2

    def _extras(self, routers=None, cols=False):
        extra = {}
        for l in self.layers:
            j = self.ix[l]
            if self.heal_rank:
                extra[f'blk.{l}.ffn_heal_a.weight'] = self.heal_a[j]; extra[f'blk.{l}.ffn_heal_b.weight'] = self.heal_b[j]
            if self.pass_gain is not None and CORE0 <= l < CORE1:
                extra[f'blk.{l}.ffn_pass_gain.weight'] = self.pass_gain[j]
            if cols and self.in13 is not None:
                extra[f'blk.{l}.ffn_gate_up_exps.col_scale'] = self.in13[j]; extra[f'blk.{l}.ffn_down_exps.col_scale'] = self.in2[j]
            if routers is not None:
                extra[f'blk.{l}.ffn_gate_inp.weight'] = routers[l].weight
        return {k: v.detach().float().cpu().numpy() for k, v in extra.items()}

    @torch.no_grad()
    def export(self, out_dir, tag, routers=None):
        """Dense export: l{L}_w13_{tag}.f16.npy / l{L}_w2_{tag}.f16.npy with every scale folded in (what `lb_export.py --dense` reads)
        and extras_{tag}.npz with what cannot be folded (healer, per-pass gains, router weights). Returns the written files."""
        os.makedirs(out_dir, exist_ok=True)
        files = []
        for l in self.layers:
            self.base.prepare(l)
            a = np.lib.format.open_memmap(os.path.join(out_dir, f'l{l}_w13_{tag}.f16.npy'), mode='w+', dtype=np.float16, shape=(NE, D, D))
            b = np.lib.format.open_memmap(os.path.join(out_dir, f'l{l}_w2_{tag}.f16.npy'), mode='w+', dtype=np.float16, shape=(NE, D, FF))
            for e in range(NE):
                W13, W2 = self.fold(l, e)
                a[e] = W13.cpu().numpy().astype(np.float16); b[e] = W2.cpu().numpy().astype(np.float16)
            a.flush(); b.flush(); files += [a.filename, b.filename]
            del a, b
            self.base.release(l)
        extra = self._extras(routers)
        if extra:
            p = os.path.join(out_dir, f'extras_{tag}.npz'); np.savez(p, **extra); files.append(p)
        return files

    @torch.no_grad()
    def export_q4(self, out_dir, tag, routers=None):
        """Packed export for a PackedCodes base: gptq_{tag}b{L}_gu{bits}.npy / _dn{bits}.npy = ggml Q4_0 bytes with the row scales and the
        block column scales folded into the block scales (read by `lb_export.py --q4files L:b/b --q4tag {tag}`), and extras_{tag}.npz
        with router weights (plain GGUF tensors) and whatever needs runtime support (full column scales, per-pass gains, healer)."""
        os.makedirs(out_dir, exist_ok=True)
        files = []
        blk = self.cols == 'block'
        for l in self.layers:
            j = self.ix[l]
            for which, r, c in (('gu', self.out13, self.in13), ('dn', self.out2, self.in2)):
                p = os.path.join(out_dir, f'gptq_{tag}b{l}_{which}{self.base.store[l][which][2]}.npy')
                np.save(p, self.base.q4_bytes(l, which, None if r is None else r[j], c[j] if (blk and c is not None) else None)); files.append(p)
        extra = self._extras(routers, cols=self.cols == 'full')
        if extra:
            p = os.path.join(out_dir, f'extras_{tag}.npz'); np.savez(p, **extra); files.append(p)
        return files


GRID = {'Q1_0': (128, 1, -1, 1), 'Q2_0': (64, 2, -1, 2)}     # ggml type -> (weights per block, bits per code, lowest, highest grid value)


class _GridLinear(torch.autograd.Function):
    """y = x @ (V * d)^T for one expert matrix of a GridCodec. Nothing dense is kept for the backward pass (V is decoded again there).
    Gives the gradient of the block scales d and, for the layer whose codes are trained, hands dL/dW to the codec."""

    @staticmethod
    def forward(ctx, x, d, cd, layer, which, e):
        ctx.save_for_backward(x, d)
        ctx.key = (cd, layer, which, e)
        W = cd._dense(layer, which, e, d)
        return F.linear(x.to(W.dtype), W).float()

    @staticmethod
    def backward(ctx, g):
        x, d = ctx.saved_tensors
        cd, layer, which, e = ctx.key
        V = cd._vals(layer, which, e)                    # [R, nb, blk] float32
        g, d = g.float(), d.half().float()               # the forward pass used the fp16 value of the scale (as the file will)
        gx = gd = None
        if ctx.needs_input_grad[0]:
            gx = g @ (V * d[..., None]).flatten(1)
        act = cd.active == layer and cd.code_lr > 0
        if ctx.needs_input_grad[1] or act:
            G = (g.t() @ x.float()).view_as(V)           # dL/dW
            if ctx.needs_input_grad[1]:
                gd = (G * V).sum(-1)
            if act:
                cd._latent_grad(which, e, G, d)
        return gx, gd, None, None, None, None


class _GridMoE(torch.autograd.Function):
    """The whole MoE of one layer visit for a packed student codec (anything with _plan / _fwd / _scale_grad / _blocks /
    _code_grad: the Function itself only sees dense decoded weights and dense dL/dW, not the scalar grid): y [N, D] = sum over the selected experts of w * expert(x). Only x and the
    routing weights are saved; the backward pass decodes every used expert again and recomputes its activations, so the memory of a
    visit does not grow with the number of experts and stays small for batches of many sequences."""

    @staticmethod
    def forward(ctx, x, w, d_gu, d_dn, cd, layer, idx):
        order, tok, spans = cd._plan(idx)
        ww = w.reshape(-1)[order]
        y = torch.zeros(x.shape[0], D, dtype=torch.float32, device=x.device)
        for e, o, n in spans:
            t = tok[o:o + n]
            cd._tok = t                      # token rows of this expert (collectors with per-token weights)
            _, a, _, W2 = cd._fwd(layer, e, x[t], d_gu[e], d_dn[e])
            y.index_add_(0, t, F.linear(a.to(W2.dtype), W2).float() * ww[o:o + n, None])
        ctx.save_for_backward(x, w, d_gu, d_dn)
        ctx.misc = (cd, layer, idx, getattr(cd, '_pass', 0))
        return y

    @staticmethod
    def backward(ctx, gy):
        x, w, d_gu, d_dn = ctx.saved_tensors
        cd, layer, idx, ps = ctx.misc
        order, tok, spans = cd._plan(idx)
        ww = w.reshape(-1)[order]
        need_d = ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or getattr(cd, 'dense_grad', False)
        gs = (getattr(cd, 'gsum', None) or {}).get(layer)
        rec = getattr(cd, 'wrec', None)      # {(layer, pass): (experts [N, k], |dL/d pre-activation|^2, |dL/d expert output|^2)} per token and slot
        if rec is not None:
            rg, rd = torch.zeros(w.numel(), device=x.device), torch.zeros(w.numel(), device=x.device)
        hook = cd.active == layer and (cd.gacc is not None or cd.code_lr > 0)
        gx = torch.zeros_like(x, dtype=torch.float32)
        gw = torch.zeros(w.numel(), dtype=torch.float32, device=x.device)
        g13 = torch.zeros_like(d_gu) if need_d else None
        g2 = torch.zeros_like(d_dn) if need_d else None
        for e, o, n in spans:
            t = tok[o:o + n]
            xe = x[t]
            with torch.enable_grad():
                gu, a, W13, W2 = cd._fwd(layer, e, xe, d_gu[e], d_dn[e], grad=True)
            ye = F.linear(a.detach().to(W2.dtype), W2).float()
            ge = gy[t].float()
            gw[order[o:o + n]] = (ge * ye).sum(-1)
            ge = ge * ww[o:o + n, None]
            ga = F.linear(ge.to(W2.dtype), W2.t()).float()
            ggu, = torch.autograd.grad(a, gu, ga)
            gx.index_add_(0, t, F.linear(ggu.to(W13.dtype), W13.t()).float())
            if rec is not None:
                rg[order[o:o + n]] = ggu.square().sum(-1); rd[order[o:o + n]] = ge.square().sum(-1)
            if gs is not None:      # running sum of the dense dL/dW of this block (host memory)
                gs['gu'][e] += (ggu.t() @ xe.float()).cpu(); gs['dn'][e] += (ge.t() @ a.detach().float()).cpu()
            if need_d or hook:      # dense dL/dW of the two matrices; what the codec's parameters get from them is the codec's business
                G13, G2 = ggu.t() @ xe.float(), ge.t() @ a.detach().float()
                if need_d:
                    g13[e], g2[e] = cd._scale_grad(layer, 'gu', e, G13), cd._scale_grad(layer, 'dn', e, G2)
                if hook:
                    cd._code_grad('gu', e, cd._blocks(layer, 'gu', G13), d_gu[e].half().float())
                    cd._code_grad('dn', e, cd._blocks(layer, 'dn', G2), d_dn[e].half().float())
        if rec is not None:
            rec[(layer, ps)] = (idx.detach(), rg.view_as(w), rd.view_as(w))
        return gx, gw.view_as(w), g13, g2, None, None, None


class GridCodec(ExpertCodec):
    """Student stored in real packed ggml types, exactly as the file holds it (RUNTIME.md, section on packed formats):
      Q1_0: blocks of 128 weights, w = +-d;  Q2_0: blocks of 64 weights, w = (c - 1) * d, c = 0..3;  d = one fp16 per block.
    Device memory = the file bytes (codes) + the scales. Trainable:
      mul[f'{layer}_{gu|dn}'] [E, R, nb]: multiplier of every block scale (d = d0 * mul) - the scale of the type itself, lossless export;
      the codes of ONE active layer at a time: fp32 latents u = W / d, plain SGD on u with the straight-through gradient of the
      global loss (step normalised by the running rms of the gradient), codes = nearest grid value of u (activate / step_codes).
    Layers of other types go to `fallback`."""

    def __init__(self, path=None, layers=range(NL), device='cpu', dtype=torch.float32, fallback=None, tensors=None):
        super().__init__()
        self.dev, self.dt, self.fallback = torch.device(device), dtype, fallback
        self.codes, self.d0, self.mul = {}, {}, nn.ParameterDict()
        self.active, self.code_lr, self.latent, self.ms, self.dirty, self._d, self.units = None, 0.0, {}, {}, set(), {}, {}
        self.ternary, self.tie = False, 1
        self.gacc, self.gscale, self.gn, self.hess = None, {}, 0, None      # averaged-gradient / Hessian accumulators of the active layer
        if tensors is None:
            sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
            import gguf
            tensors = {t.name: (t.tensor_type.name, t.data) for t in gguf.GGUFReader(path).tensors if '_exps' in t.name}
        for l in layers:
            ent = {}
            for which, nm in (('gu', 'ffn_gate_up_exps'), ('dn', 'ffn_down_exps')):
                ty, data = tensors.get(f'blk.{l}.{nm}.weight', (None, None))
                if ty in GRID:
                    ent[which] = (ty, np.asarray(data).view(np.uint8).reshape(-1))
            if len(ent) < 2:
                continue
            self.codes[l] = {}
            for which, (ty, raw) in ent.items():
                raw = raw.reshape(-1, D, (D if which == 'gu' else FF) // GRID[ty][0], 18)
                self.codes[l][which] = (torch.from_numpy(np.ascontiguousarray(raw[..., 2:])).to(self.dev), ty)
                d = torch.from_numpy(np.ascontiguousarray(raw[..., :2]).view(np.float16).squeeze(-1).copy())
                self.d0[f'{l}_{which}'] = d.to(self.dev)
                self.mul[f'{l}_{which}'] = nn.Parameter(torch.ones(d.shape, device=self.dev))
        self.layers = sorted(self.codes)
        self.ix = {l: j for j, l in enumerate(self.layers)}

    # ---- decoding
    @staticmethod
    def _unpack(c, ty):         # uint8 [..., 16] -> integer grid values [..., blk] (int8)
        if ty == 'Q1_0':
            b = (c.unsqueeze(-1) >> torch.arange(8, device=c.device, dtype=torch.uint8)) & 1
            return b.flatten(-2).to(torch.int8) * 2 - 1
        q = (c.unsqueeze(-1) >> torch.arange(0, 8, 2, device=c.device, dtype=torch.uint8)) & 3
        return q.flatten(-2).to(torch.int8) - 1

    @staticmethod
    def _pack(v, ty):           # integer grid values [..., blk] -> uint8 [..., 16]
        if ty == 'Q1_0':
            b = (v > 0).to(torch.uint8).unflatten(-1, (16, 8))
            return (b << torch.arange(8, device=v.device, dtype=torch.uint8)).sum(-1, dtype=torch.uint8)
        q = (v + 1).to(torch.uint8).unflatten(-1, (16, 4))
        return (q << torch.arange(0, 8, 2, device=v.device, dtype=torch.uint8)).sum(-1, dtype=torch.uint8)

    def _lim(self, ty):         # lowest and highest grid value (ternary: the level +2 of Q2_0 is not used)
        lo, hi = GRID[ty][2:]
        return lo, (1 if (self.ternary and ty == 'Q2_0') else hi)

    def _round(self, u, ty):    # latent -> grid value
        if ty == 'Q1_0':
            return torch.where(u >= 0, 1.0, -1.0)
        return u.round().clamp_(*self._lim(ty))

    def set_ternary(self, tie=6):
        """Emulation of a ternary type inside Q2_0: codes restricted to {-1, 0, +1} * d and one scale per `tie` neighbouring blocks
        of 64 weights (tie 6 = 384 weights, the block of the planned 1.646 bpw type). The scale multipliers become [E, R, nb / tie]."""
        self.ternary, self.tie = True, tie
        for k in list(self.mul.keys()):
            sh = self.mul[k].shape
            assert sh[-1] % tie == 0, k
            self.mul[k] = nn.Parameter(torch.ones(sh[0], sh[1], sh[2] // tie, device=self.dev))

    @torch.no_grad()
    def ternarize(self, source, log=None):
        """Ternary re-quantisation of every Q2_0 layer from the weights of `source`: per group of 64 * tie weights of a row the pair
        (d, codes) minimising the weight error (alternating: code = nearest of {-d, 0, d}, d = mean |w| of the non-zero codes)."""
        for l in self.layers:
            source.prepare(l)
            err = []
            for j, which in enumerate(('gu', 'dn')):
                c, ty = self.codes[l][which]
                assert ty == 'Q2_0', 'ternary emulation needs Q2_0 tensors'
                for e in range(c.shape[0]):
                    W = source.weights(l, e)[j].float().view(D, -1, 64 * self.tie)
                    a = W.abs()
                    d = 1.4 * a.mean(-1, keepdim=True)
                    for _ in range(8):
                        nz = a > d / 2
                        d = (a * nz).sum(-1, keepdim=True) / nz.sum(-1, keepdim=True).clamp_(min=1)
                    d = d.half().float()
                    V = torch.sign(W) * (a > d / 2)
                    c[e] = self._pack(V.reshape(D, -1, 64), ty)
                    self.d0[f'{l}_{which}'][e] = d.half().expand(-1, -1, self.tie).reshape(D, -1)
                    if e % 32 == 0:
                        err.append(float(((V * d - W).square().sum() / W.square().sum()).sqrt()))
            source.release(l)
            if log:
                log(l, sum(err) / len(err))

    def _vals(self, layer, which, e):
        c, ty = self.codes[layer][which]
        return self._unpack(c[e], ty).float()

    def _dense(self, layer, which, e, d):
        return (self._vals(layer, which, e).to(self.dt) * d.to(self.dt)[..., None]).flatten(1)

    def scale(self, layer, which):      # effective block scales [E, R, nb] (float32, with the graph of the multipliers)
        k = f'{layer}_{which}'
        m = self.mul[k]
        return self.d0[k].float() * (m.repeat_interleave(self.tie, -1) if self.tie > 1 else m)

    def prepare(self, layer):
        if layer in self.codes:
            self._d = {w: self.scale(layer, w).unbind(0) for w in ('gu', 'dn')}
        elif self.fallback is not None:
            self.fallback.prepare(layer)

    def release(self, layer):
        self._d = {}
        if layer not in self.codes and self.fallback is not None:
            self.fallback.release(layer)

    @torch.no_grad()
    def weights(self, layer, e):
        if layer not in self.codes:
            return self.fallback.weights(layer, e)
        return tuple(self._dense(layer, w, e, self.scale(layer, w)[e]) for w in ('gu', 'dn'))

    @staticmethod
    def _plan(idx):             # tokens grouped by expert: order of the flat (token, slot) pairs, their tokens, [(expert, offset, count)]
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=NE).tolist()
        spans, o = [], 0
        for e in range(NE):
            if cnt[e]:
                spans.append((e, o, cnt[e]))
            o += cnt[e]
        return order, order // idx.shape[1], spans

    def _fwd(self, layer, e, xe, d13, d2, grad=False):
        """One expert up to its hidden activation: (gate/up pre-activation, activation a, dense down weights)."""
        W13 = self._dense(layer, 'gu', e, d13)
        gu = F.linear(xe.to(W13.dtype), W13).float()
        if grad:
            gu = gu.detach().requires_grad_(True)
        a = situ(gu)
        if layer in self.units:
            a = a * self.units[layer][e]
        if self.hess is not None and self.active == layer and not grad:      # input covariances of the two matrices (Hessians of the rounding)
            xf, af = xe.float(), a.float()
            self.hess['gu'][e].addmm_(xf.t(), xf); self.hess['dn'][e].addmm_(af.t(), af); self.hess['n'][e] += xe.shape[0]
        return gu, a, W13, self._dense(layer, 'dn', e, d2)

    def _blocks(self, layer, which, G):     # dense [R, C] -> [R, nb, blk] of the tensor's grid
        return G.view(G.shape[0], -1, GRID[self.codes[layer][which][1]][0])

    def _scale_grad(self, layer, which, e, G):      # dL/d(block scales) from the dense dL/dW
        return (self._blocks(layer, which, G) * self._vals(layer, which, e)).sum(-1)

    def forward(self, layer, pass_idx, x, idx, w):
        if layer not in self.codes:
            return super().forward(layer, pass_idx, x, idx, w)
        self._pass = pass_idx
        return _GridMoE.apply(x.float(), w.float(), self.scale(layer, 'gu'), self.scale(layer, 'dn'), self, layer, idx)

    def expert(self, layer, pass_idx, e, x):
        if layer not in self.codes:
            return self.fallback.expert(layer, pass_idx, e, x)
        a = situ(_GridLinear.apply(x, self._d['gu'][e], self, layer, 'gu', e))
        if layer in self.units:                          # removed hidden units of this expert
            a = a * self.units[layer][e]
        return _GridLinear.apply(a, self._d['dn'][e], self, layer, 'dn', e)

    def set_units(self, removed):
        """removed: {layer: bool array [E, FF], True = hidden unit removed}. Their activations are zeroed, so the rest of the
        model is trained to do without them; the weights themselves stay in place until the physical removal at export."""
        self.units = {int(l): (~torch.as_tensor(np.asarray(m), dtype=torch.bool)).float().to(self.dev) for l, m in removed.items()}

    # ---- training of the codes of one layer
    @torch.no_grad()
    def park(self, store):
        """Writes the latents of the active layer to `store` as int8 (1 byte per weight: the offset from the code for Q2_0, the
        clamped latent for Q1_0), so that the next visit of this layer continues from them."""
        if self.active is None or not self.latent or not store:
            return
        os.makedirs(store, exist_ok=True)
        for which, lat in self.latent.items():
            ty = self.codes[self.active][which][1]
            out = np.lib.format.open_memmap(os.path.join(store, f'L{self.active}_{which}.npy.tmp'), mode='w+', dtype=np.int8, shape=tuple(lat.shape))
            for e in range(lat.shape[0]):
                V = self._vals(self.active, which, e).view_as(lat[e])
                if ty == 'Q1_0':                         # at least one step away from zero on the side of the code
                    r = (lat[e] * (127 / 1.49)).abs().round().clamp_(1, 127) * V
                else:
                    r = ((lat[e] - V) * 254).round().clamp_(-126, 126)
                out[e] = r.to(torch.int8).cpu().numpy()
            out.flush(); del out
            os.replace(os.path.join(store, f'L{self.active}_{which}.npy.tmp'), os.path.join(store, f'L{self.active}_{which}.npy'))

    @torch.no_grad()
    def activate(self, layer, source=None, lr=0.02, store=None):
        """Makes `layer` the one whose codes are trained. Latents: parked ones from `store` if present, else u = W_source / d where
        that rounds to the current code (so the distance to the rounding threshold is the real one), else the current grid value.
        The latents of the previous active layer are parked in `store`. None switches code training off."""
        self.park(store)
        for k in getattr(self, '_thaw', []):             # scales of the previous active layer back to frozen
            self.mul[k].requires_grad_(False); self.mul[k].grad = None
        self.latent, self.ms, self.active, self.code_lr, self._thaw = {}, {}, layer, lr, []
        if layer is None:
            return
        self.dirty.add(layer)
        for w in ('gu', 'dn'):                           # the graph must reach the active layer even when no scale is trained
            if not self.mul[f'{layer}_{w}'].requires_grad:
                self.mul[f'{layer}_{w}'].requires_grad_(True); self._thaw.append(f'{layer}_{w}')
        fresh = not (store and os.path.exists(os.path.join(store, f'L{layer}_dn.npy')))
        source = source if fresh else None
        if source is not None:
            source.prepare(layer)
        for j, which in enumerate(('gu', 'dn')):
            c, ty = self.codes[layer][which]
            lo, hi = self._lim(ty)
            lat = torch.empty(c.shape[0], D, c.shape[2], GRID[ty][0], device=self.dev)
            d = self.scale(layer, which).half().float()
            f = os.path.join(store, f'L{layer}_{which}.npy') if store else None
            parked = np.load(f, mmap_mode='r') if (f and os.path.exists(f)) else None
            for e in range(c.shape[0]):
                V = self._vals(layer, which, e)
                if parked is not None:
                    r = torch.from_numpy(np.array(parked[e])).to(self.dev).float()
                    u = (r - 0.5 * V) * (1.49 / 127) if ty == 'Q1_0' else V + r / 254      # Q1_0: mid-point of the int8 cell, never zero
                    V = torch.where(self._round(u, ty) == V, u, V)
                elif source is not None:
                    u = source.weights(layer, e)[j].float().view_as(V) / d[e][..., None]
                    u = torch.where(torch.isfinite(u), u, V).clamp_(lo - 0.49, hi + 0.49)
                    V = torch.where(self._round(u, ty) == V, u, V)
                lat[e] = V
            self.latent[which] = lat
        if source is not None:
            source.release(layer)

    def _code_grad(self, which, e, G, d):
        if self.gacc is None:
            return self._latent_grad(which, e, G, d)
        if which not in self.gscale:                     # fp16 accumulators: fixed scale from the first gradient seen
            self.gscale[which] = 0.05 / (float(G.square().mean().sqrt()) + 1e-30)
        self.gacc[self.gn % 2][which][e].add_((G * self.gscale[which]).clamp_(-3e4, 3e4).half())

    # ---- re-rounding of the active layer from an averaged global gradient and the local input Hessians
    @torch.no_grad()
    def begin_hess(self, layer):
        """Accumulate, during no-grad forwards, the input covariance of every expert matrix of `layer` (sum over its tokens)."""
        self.active, self.code_lr, self.latent = layer, 0.0, {}
        self.hess = {'gu': torch.zeros(NE, D, D, device=self.dev), 'dn': torch.zeros(NE, FF, FF, device=self.dev), 'n': torch.zeros(NE, device=self.dev)}

    @torch.no_grad()
    def end_hess(self):         # -> {'gu': [E, D, D], 'dn': [E, FF, FF], 'n': [E]} on the CPU
        h, self.hess = {k: v.cpu() for k, v in self.hess.items()}, None
        return h

    @torch.no_grad()
    def begin_grad(self, layer):
        """Accumulate dL/dW of `layer` at fixed codes over the following backward passes (two fp16 halves: even and odd calls of
        next_grad(), so that their agreement measures the signal-to-noise ratio of the gradient)."""
        for k in getattr(self, '_thaw', []):
            self.mul[k].requires_grad_(False); self.mul[k].grad = None
        self.active, self.code_lr, self.latent, self._thaw, self.gscale, self.gn = layer, 0.0, {}, [], {}, 0
        for w in ('gu', 'dn'):
            if not self.mul[f'{layer}_{w}'].requires_grad:
                self.mul[f'{layer}_{w}'].requires_grad_(True); self._thaw.append(f'{layer}_{w}')
        sh = {w: tuple(self.codes[layer][w][0].shape[:3]) + (GRID[self.codes[layer][w][1]][0],) for w in ('gu', 'dn')}
        self.gacc = [{w: torch.zeros(sh[w], dtype=torch.float16, device=self.dev) for w in sh} for _ in range(2)]

    def next_grad(self):        # call after every backward pass of the accumulation
        self.gn += 1
        for k in self._thaw:
            self.mul[k].grad = None

    @torch.no_grad()
    def end_grad(self):
        """-> (G {'gu' | 'dn': fp16 [E, R, nb, blk]} = sum of the two halves in units of gscale, stats {which: correlation of the
        halves}). The correlation rho of two half-sums gives the signal-to-noise ratio of the full sum: SNR^2 = 2 rho / (1 - rho)."""
        a, b = self.gacc
        stats = {}
        for w in a:
            x, y = a[w].float().flatten(), b[w].float().flatten()
            ix = torch.randint(0, x.numel(), (4_000_000,), device=x.device)
            x, y = x[ix], y[ix]
            stats[w] = float((x * y).mean() / (x.square().mean().sqrt() * y.square().mean().sqrt() + 1e-30))
            a[w].add_(b[w])
        G, self.gacc = a, None
        del b
        for k in self._thaw:
            self.mul[k].requires_grad_(False); self.mul[k].grad = None
        self._thaw = []
        return G, stats

    @torch.no_grad()
    def _newton(self, layer, which, e, G, H, damp):
        """(grid values V, block scales d, direction -G H^-1 [R, C], upper Cholesky factor of H^-1) of one expert matrix; None if unused."""
        Hm = H[which][e].to(self.dev).double()
        if float(H['n'][e]) < 8 or float(Hm.diagonal().mean()) <= 0:
            return None
        Hm = Hm + damp * Hm.diagonal().mean() * torch.eye(Hm.shape[0], device=self.dev, dtype=Hm.dtype)
        L = torch.linalg.cholesky(Hm)
        V = self._vals(layer, which, e)
        Dl = -torch.cholesky_solve((G[which][e].float().flatten(1) / self.gscale[which]).t().double(), L).t().float()
        U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()
        return V, self.scale(layer, which)[e].half().float(), Dl, U

    @torch.no_grad()
    def propose(self, layer, G, H, step, damp=0.01, source=None, fid=0.0, gptq=True, experts=None):
        """New codes of `layer`: every expert matrix is re-rounded to the grid (scales fixed) towards
            W* = Wq - step * G H^-1 (+ fid * (W_source - Wq)),
        the minimiser of the model  g.dW + 1/(2 step) dW H dW  around the current quantised weights Wq (global averaged gradient,
        local curvature), with the GPTQ error feedback under H. Returns ({which: codes uint8 [E, R, nb, 16]}, share of changed codes)."""
        out, changed, total = {}, 0, 0
        if source is not None and fid:
            source.prepare(layer)
        for j, which in enumerate(('gu', 'dn')):
            c, ty = self.codes[layer][which]
            lo, hi = self._lim(ty)
            blk = GRID[ty][0]
            new = c.clone()
            for e in (range(c.shape[0]) if experts is None else experts):
                r = self._newton(layer, which, e, G, H, damp)
                if r is None:
                    continue
                V, d, Dl, U = r
                dd = d.repeat_interleave(blk, 1)
                W = V.flatten(1) * dd + step * Dl
                if source is not None and fid:
                    W = W + fid * (source.weights(layer, e)[j].float() - V.flatten(1) * dd)
                if gptq:
                    K = torch.empty_like(W)
                    C = W.shape[1]
                    for i in range(0, C, 128):
                        jj = min(i + 128, C)
                        E = torch.empty(W.shape[0], jj - i, device=W.device)
                        for col in range(i, jj):
                            wc, dc = W[:, col], dd[:, col]
                            k = (torch.where(wc / dc >= 0, 1.0, -1.0) if ty == 'Q1_0' else torch.clamp(torch.round(wc / dc), lo, hi))
                            K[:, col] = k
                            err = (wc - k * dc) / U[col, col]
                            E[:, col - i] = err
                            W[:, col + 1:jj] -= err[:, None] * U[col, col + 1:jj][None]
                        W[:, jj:] -= E @ U[i:jj, jj:]
                else:
                    K = torch.where(W / dd >= 0, 1.0, -1.0) if ty == 'Q1_0' else torch.clamp(torch.round(W / dd), lo, hi)
                K = K.view_as(V)
                changed += int((K != V).sum()); total += V.numel()
                new[e] = self._pack(K, ty)
            out[which] = new
        if source is not None and fid:
            source.release(layer)
        return out, changed / max(total, 1)

    @torch.no_grad()
    def find_step(self, layer, G, H, target, damp=0.01, sample=6):
        """Step of propose() at which plain rounding changes about `target` of the codes (bisection on a few experts)."""
        used = [e for e in torch.argsort(H['n'], descending=True).tolist() if float(H['n'][e]) >= 8]
        ex = used[::max(1, len(used) // sample)][:sample]
        pre = [self._newton(layer, w, e, G, H, damp) for w in ('gu', 'dn') for e in ex]
        tys = [self.codes[layer][w][1] for w in ('gu', 'dn') for e in ex]

        def frac(step):
            ch = tot = 0
            for (V, d, Dl, U), ty in zip(pre, tys):
                lo, hi = self._lim(ty)
                u = V + step * Dl.view_as(V) / d[..., None]
                K = torch.where(u >= 0, 1.0, -1.0) if ty == 'Q1_0' else torch.clamp(torch.round(u), lo, hi)
                ch += int((K != V).sum()); tot += V.numel()
            return ch / tot
        st = 1.0
        if frac(st) < target:
            while frac(st) < target and st < 1e30:
                st *= 8
            lo_s, hi_s = st / 8, st
        else:
            while frac(st) >= target and st > 1e-30:
                st /= 8
            lo_s, hi_s = st, st * 8
        for _ in range(12):      # geometric bisection
            mid = math.sqrt(lo_s * hi_s)
            lo_s, hi_s = (mid, hi_s) if frac(mid) < target else (lo_s, mid)
        return hi_s

    def swap_codes(self, layer, new):       # install codes, return the previous ones
        old = {w: self.codes[layer][w][0] for w in new}
        for w in new:
            self.codes[layer][w] = (new[w], self.codes[layer][w][1])
        self.dirty.add(layer)
        return old

    def _latent_grad(self, which, e, G, d):
        g = G * d[..., None]                             # dL/du (straight-through)
        ms = float(g.square().mean())
        self.ms[which] = ms if which not in self.ms else 0.98 * self.ms[which] + 0.02 * ms
        self.latent[which][e].add_(g, alpha=-self.code_lr / (math.sqrt(self.ms[which]) + 1e-30))

    @torch.no_grad()
    def step_codes(self, target=0.0):
        """After the optimizer step: re-rounds the latents of the active layer. Returns the share of codes that changed (gate_up, down).
        target > 0: the latent step is steered so that about this share of the layer's codes changes per step."""
        if self.active is None:
            return None
        for k in self._thaw:
            self.mul[k].grad = None
        out = []
        for which in ('gu', 'dn'):
            c, ty = self.codes[self.active][which]
            lo, hi = self._lim(ty)
            n = 0
            for e in range(c.shape[0]):
                u = self.latent[which][e].clamp_(lo - 0.49, hi + 0.49)
                new = self._pack(self._round(u, ty), ty)
                n += int((self._unpack(new, ty) != self._unpack(c[e], ty)).sum())
                c[e] = new
            out.append(n / (c.numel() * 8 / GRID[ty][1]))
            if n:
                self.dirty.add(self.active)
        if target > 0:
            self.code_lr *= min(2.0, max(0.5, target / max(sum(out) / 2, target / 100)))
        return out

    @torch.no_grad()
    def snapshot(self):         # codes of the active layer before a re-rounding
        return {w: self.codes[self.active][w][0].clone() for w in ('gu', 'dn')}

    @torch.no_grad()
    def revert(self, snap):
        """Undoes a re-rounding that made things worse: the old codes come back and the latents that had crossed a threshold are
        put back just inside their old cell (they keep the direction, so a consistent gradient can still carry them over later)."""
        for w in ('gu', 'dn'):
            c, ty = self.codes[self.active][w]
            for e in range(c.shape[0]):
                old, lat = self._unpack(snap[w][e], ty).float(), self.latent[w][e]
                m = self._unpack(c[e], ty).float() != old
                back = old * 0.1 if ty == 'Q1_0' else old + 0.4 * torch.sign(lat - old)
                lat[m] = back[m]
                c[e] = snap[w][e]

    # ---- state and export
    def extra_state(self):      # codes and scale multipliers of the layers that were active (they differ from the loaded file)
        return {l: {**{w: self.codes[l][w][0].cpu() for w in ('gu', 'dn')}, **{'mul_' + w: self.mul[f'{l}_{w}'].detach().cpu() for w in ('gu', 'dn')}}
                for l in sorted(self.dirty)}

    def load_extra(self, st):
        for l, e in (st or {}).items():
            for w, c in e.items():
                if w.startswith('mul_'):
                    self.mul[f'{l}_{w[4:]}'].data.copy_(c.to(self.dev))
                else:
                    self.codes[l][w][0].copy_(c.to(self.dev))
            self.dirty.add(l)

    @torch.no_grad()
    def packed_bytes(self, layer, which):
        """Bytes of the tensor in its ggml type [E, R, nb * 18]: the trained scale (fp16) + the codes."""
        c, ty = self.codes[layer][which]
        d = self.scale(layer, which).half().unsqueeze(-1).contiguous().view(torch.uint8).view(*c.shape[:3], 2)
        return torch.cat([d, c], -1).flatten(2).cpu().numpy()

    @torch.no_grad()
    def write_gguf(self, path):
        """Writes scales and codes of every grid layer into a GGUF with the same tensor types, in place (e.g. the RTN export)."""
        assert os.path.abspath(path).lower() != os.path.abspath(GGUF_REF).lower(), 'refusing to patch the production GGUF'
        sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
        import gguf
        rd = gguf.GGUFReader(path, 'r+')
        ts = {t.name: t for t in rd.tensors}
        n = 0
        for l in self.layers:
            for which, nm in (('gu', 'ffn_gate_up_exps'), ('dn', 'ffn_down_exps')):
                t = ts[f'blk.{l}.{nm}.weight']
                assert t.tensor_type.name == self.codes[l][which][1], t.name
                b = self.packed_bytes(l, which)
                assert t.data.size == b.size, t.name
                np.asarray(t.data).view(np.uint8).reshape(-1)[:] = b.reshape(-1); n += 1
        rd.data.flush()
        return n


def vq_assign(X, cb, mem=1 << 28):
    """Index of the nearest codeword (squared error) for every row of X [N, dim] -> long [N]. The distance matrix exists only for
    chunks of mem / K rows (1 GB of float32 by default)."""
    out = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    c2, step = cb.square().sum(1), max(1, mem // cb.shape[0])
    for o in range(0, X.shape[0], step):
        out[o:o + step] = torch.addmm(c2[None], X[o:o + step], cb.t(), alpha=-2).argmin(1)
    return out


def vq_kmeans(X, K, iters=20, seed=0):
    """Plain k-means of the rows of X [N, dim] -> codebook [K, dim]; empty clusters are re-seeded from the data."""
    g = torch.Generator().manual_seed(seed)
    cb = X[torch.randperm(X.shape[0], generator=g)[:K].to(X.device)].clone()
    for _ in range(iters):
        a = vq_assign(X, cb)
        n = torch.bincount(a, minlength=K).float()
        cb = torch.zeros_like(cb).index_add_(0, a, X) / n.clamp_min(1)[:, None]
        dead = (n == 0).nonzero()[:, 0]
        if len(dead):
            cb[dead] = X[torch.randint(0, X.shape[0], (len(dead),), generator=g).to(X.device)]
    return cb


def vq_vectors(W, dim, blk=0):
    """W [R, C] -> (vectors [R * C / dim, dim] of consecutive weights along the last axis divided by the rms of their scale group,
    rms [R, nb]); scale group = the whole row (blk 0) or blk consecutive weights."""
    Wb = W.float().view(W.shape[0], -1, blk or W.shape[1])
    s = Wb.square().mean(-1).sqrt().clamp_min(1e-12)
    return (Wb / s[..., None]).reshape(-1, dim), s


def vq_encode(W, cb, blk=0):
    """W [R, C] -> (indices long [R, C / dim], scales [R, nb], squared error, squared norm). The scale of a group is the least-squares
    one for the chosen codewords (not the rms used for the normalisation)."""
    X, s = vq_vectors(W, cb.shape[1], blk)
    a = vq_assign(X, cb)
    Wb = W.float().view(W.shape[0], s.shape[1], -1)
    Q = cb[a].view_as(Wb)
    s = (Wb * Q).sum(-1) / Q.square().sum(-1).clamp_min(1e-12)
    return a.view(W.shape[0], -1), s, float((Wb - Q * s[..., None]).square().sum()), float(Wb.square().sum())


class VQCodec(GridCodec):
    """Codebook student (not a ggml type yet): every expert matrix is  W[r, block of dim weights] = s[r, group] * cb[idx],
    cb [K, dim] one table per tensor (or shared: state['key'] maps f'{layer}_{gu|dn}' to a table name), idx fixed.
    Trainable: mul (multipliers of the scales, [E, R, nb]) and the tables themselves - both small and highly shared.
    Runs through the same _GridMoE function as the packed grids (hooks _fwd / _scale_grad / _blocks); the table gradient is
    accumulated into cb[...].grad inside _scale_grad from the dense dL/dW of every used expert.
    dim and K belong to the table, so tensors of one student may use different ones (more bits for the looped blocks).
    state / file (torch.save): {'blk', 'key', 'cb': {name: [K, dim]}, 'idx': {key: int [E, R, C/dim]}, 's': {key: [E, R, nb]}}."""
    dense_grad = True       # _GridMoE: always form the dense dL/dW (the tables need it even with frozen scales)

    def __init__(self, path=None, layers=range(NL), device='cpu', dtype=torch.float32, state=None, train_tables=False):
        ExpertCodec.__init__(self)
        st = state if state is not None else torch.load(path, weights_only=False)
        self.dev, self.dt, self.fallback = torch.device(device), dtype, None
        self.blk, self.key = st['blk'], dict(st['key'])
        self.active, self.code_lr, self.latent, self.ms, self.dirty, self._d, self.units = None, 0.0, {}, {}, set(), {}, {}
        self.ternary, self.tie = False, 1
        self.gacc, self.gscale, self.gn, self.hess = None, {}, 0, None
        self.layers = sorted(l for l in layers if f'{l}_gu' in st['idx'] and f'{l}_dn' in st['idx'])
        self.codes = {l: True for l in self.layers}       # membership only (GridCodec.forward)
        self.idx, self.d0, self.mul, self.cb = {}, {}, nn.ParameterDict(), nn.ParameterDict()
        for l in self.layers:
            for w in ('gu', 'dn'):
                k = f'{l}_{w}'
                self.idx[k] = st['idx'][k].to(torch.uint8 if st['cb'][self.key[k]].shape[0] <= 256 else torch.int16).to(self.dev)
                self.d0[k] = st['s'][k].float().to(self.dev)
                # scales per block of the row (FP4-grid students, hyp_st1_lattice.py): one multiplier per row is enough and saves the memory
                self.mul[k] = nn.Parameter(torch.ones_like(self.d0[k][..., :1]))
                if self.key[k] not in self.cb:
                    self.cb[self.key[k]] = nn.Parameter(st['cb'][self.key[k]].float().to(self.dev), requires_grad=train_tables)

    def _vals(self, layer, which, e):       # codewords of one expert matrix [R, nb, group size]; with the graph of the table if grad is on
        k = f'{layer}_{which}'
        ix = self.idx[k][e].long() & 0xFFFF
        return self.cb[self.key[k]][ix.flatten()].view(ix.shape[0], self.d0[k].shape[-1], -1)

    def _dense(self, layer, which, e, d):
        return (self._vals(layer, which, e) * d[..., None]).flatten(1).to(self.dt)

    def _fwd(self, layer, e, xe, d13, d2, grad=False):
        with torch.no_grad():
            return self._fwd_plain(layer, e, xe, d13, d2, grad)

    def _fwd_plain(self, layer, e, xe, d13, d2, grad):
        W13 = self._dense(layer, 'gu', e, d13)
        gu = F.linear(xe.to(W13.dtype), W13).float()
        if grad:
            with torch.enable_grad():
                gu = gu.detach().requires_grad_(True)
                a = situ(gu)
                if layer in self.units:
                    a = a * self.units[layer][e]
        else:
            a = situ(gu)
            if layer in self.units:
                a = a * self.units[layer][e]
            if self.hess is not None and self.active == layer:
                xf, af = xe.float(), a.float()
                es = self.hess.setdefault('top', torch.zeros(4, dtype=torch.float64))     # energy of the top 1% of an expert's tokens / all: gate_up, down
                if xf.shape[0] >= 100:
                    for q, z in ((0, xf), (2, af)):
                        en = z.square().sum(1)
                        es[q] += float(en.topk(max(1, en.shape[0] // 100)).values.sum()); es[q + 1] += float(en.sum())
                if getattr(self, 'hnorm', False):     # every token divided by its own rms: no token dominates the metric
                    xf = xf / xf.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
                    af = af / af.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
                wu = getattr(self, 'wuse', None)     # {(layer, pass): (weights of gate_up [N, NE], of down [N, NE])}: loss-weighted Hessians
                if wu is not None:
                    og, od = wu[(layer, self._pass)]
                    xf, af = xf * og[self._tok, e].sqrt()[:, None], af * od[self._tok, e].sqrt()[:, None]
                self.hess['gu'][e].addmm_(xf.t(), xf); self.hess['dn'][e].addmm_(af.t(), af); self.hess['n'][e] += xe.shape[0]
                if 'mgu' not in self.hess:           # sums of the inputs: the centred covariance is H - m m^T / n
                    self.hess['mgu'], self.hess['mdn'] = torch.zeros(NE, D, device=self.dev), torch.zeros(NE, FF, device=self.dev)
                self.hess['mgu'][e] += xf.sum(0); self.hess['mdn'][e] += af.sum(0)
        return gu, a, W13, self._dense(layer, 'dn', e, d2)

    def _blocks(self, layer, which, G):
        return G.view(G.shape[0], self.d0[f'{layer}_{which}'].shape[-1], -1)

    @torch.no_grad()
    def _scale_grad(self, layer, which, e, G):
        k = f'{layer}_{which}'
        Gb, V = self._blocks(layer, which, G), self._vals(layer, which, e)
        cb = self.cb[self.key[k]]
        if cb.requires_grad:                 # dL/d(table): every dense weight gradient goes to its codeword, times the scale
            if cb.grad is None:
                cb.grad = torch.zeros_like(cb)
            d = (self.d0[k][e] * self.mul[k][e])[..., None]
            cb.grad.index_add_(0, self.idx[k][e].long().flatten() & 0xFFFF, (Gb * d).reshape(-1, cb.shape[1]))
        return (Gb * V).sum(-1)

    def scale(self, layer, which):
        k = f'{layer}_{which}'
        return self.d0[k] * self.mul[k]

    def expert(self, layer, pass_idx, e, x):     # reference path: plain autograd through the tables and the scales
        W13 = self._dense(layer, 'gu', e, self._d['gu'][e])
        a = situ(F.linear(x.to(W13.dtype), W13).float())
        if layer in self.units:
            a = a * self.units[layer][e]
        W2 = self._dense(layer, 'dn', e, self._d['dn'][e])
        return F.linear(a.to(W2.dtype), W2).float()

    @staticmethod
    @torch.no_grad()
    def _gptvq(T, cb, U, bs=128):
        """GPTQ with vector rounding. T [R, C]: target rows in units of their scale, cb [K, dim], U: upper Cholesky factor of the
        inverse input Hessian. Columns are taken in groups of dim; the codeword of a group minimises the error in the metric of the
        remaining inverse Hessian (|| (t - c) U_gg^-1 ||^2), the residual is pushed to the columns not yet rounded.
        Returns indices long [R, C / dim]."""
        T = T.clone()
        Rr, C = T.shape
        d = cb.shape[1]
        out = torch.empty(Rr, C // d, dtype=torch.long, device=T.device)
        for i in range(0, C, bs):
            j = min(i + bs, C)
            Err = torch.empty(Rr, j - i, device=T.device)
            Ui = torch.linalg.inv(U[i:j, i:j].view((j - i) // d, d, (j - i) // d, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1))      # [groups, d, d]
            for g, c in enumerate(range(i, j, d)):
                tg = T[:, c:c + d]
                a = vq_assign(tg @ Ui[g], cb @ Ui[g])
                out[:, c // d] = a
                er = (tg - cb[a]) @ Ui[g]
                Err[:, c - i:c - i + d] = er
                T[:, c + d:j] -= er @ U[c:c + d, c + d:j]
            T[:, j:] -= Err @ U[i:j, j:]
        return out

    @torch.no_grad()
    @torch.no_grad()
    def herr(self, layer, source, H, experts=None):
        """{which: Hessian-weighted relative error tr((W - Wq) H (W - Wq)^T) / tr(W H W^T)} of the current indices and scales
        against the teacher weights, summed over the experts with tokens in H (use an H of tokens the assignment has not seen)."""
        source.prepare(layer)
        res = {}
        for j, which in enumerate(('gu', 'dn')):
            num = den = 0.0
            for e in (range(NE) if experts is None else experts):
                if float(H['n'][e]) < 1:
                    continue
                Hf = H[which][e].to(self.dev)
                W = source.weights(layer, e)[j].float().to(self.dev)
                E = W - self._dense(layer, which, e, self.scale(layer, which)[e]).float()
                num += float(((E @ Hf) * E).sum()); den += float(((W @ Hf) * W).sum())
            res[which] = num / max(den, 1e-30)
        source.release(layer)
        return res

    def reassign(self, layer, source, H, damp=0.01, alt=1, experts=None, min_tokens=512, weak_damp=0.1, keep_ratio=False, center=False, shrink=0.0):
        """New indices and row scales of `layer` from the teacher weights of `source` and the input Hessians H of the collector
        (begin_hess / end_hess: {'gu': [E, D, D], 'dn': [E, FF, FF], 'n': [E]}): _gptvq on W / s, then the least-squares row scale
        under H, `alt` times. The tables are not touched; the multipliers are folded (d0 = new scale, mul = 1).
        Returns {which: (H-weighted relative error before, after, share of changed indices)}; experts with < min_tokens tokens are left alone."""
        source.prepare(layer)
        res = {}
        for j, which in enumerate(('gu', 'dn')):
            k = f'{layer}_{which}'
            assert self.d0[k].shape[-1] == 1, 'reassign: row scales only'
            cb = self.cb[self.key[k]].detach().float()
            e0 = e1 = nrm = wse = wn = 0.0
            changed = total = 0
            prior = None
            if shrink > 0:                  # pseudo-count of `shrink` tokens: layer-mean second moment (gate_up) or identity (down)
                ntot = float(H['n'].sum())
                if which == 'gu':
                    prior = (H[which].sum(0).to(self.dev).double() / max(ntot, 1.0)) * shrink
                else:
                    prior = torch.eye(H[which].shape[-1], device=self.dev, dtype=torch.float64) * (float(H[which].diagonal(dim1=1, dim2=2).sum()) / H[which].shape[-1] / max(ntot, 1.0) * shrink)
            for e in (range(NE) if experts is None else experts):
                Hm = H[which][e].to(self.dev).double()
                mean = float(Hm.diagonal().mean())
                if float(H['n'][e]) < min_tokens or mean <= 0:
                    continue
                dmp = damp if (float(H['n'][e]) >= 2 * Hm.shape[0] or prior is not None) else max(damp, weak_damp)      # few tokens: the Hessian is rank-starved
                Hraw = Hm.float()
                if prior is not None:
                    Hm = Hm + prior
                if center:                  # centred covariance: the common component of the input does not dominate the metric
                    mv = H['m' + which][e].to(self.dev).double()
                    Hm = Hm - torch.outer(mv, mv) / float(H['n'][e])
                    mean = float(Hm.diagonal().mean())
                U = None
                for jit in (0.0, 1e-6, 1e-4, 1e-2):
                    try:
                        U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(
                            Hm + max(dmp, jit) * mean * torch.eye(Hm.shape[0], device=self.dev, dtype=Hm.dtype))), upper=True).float()
                        if bool(torch.isfinite(U).all()):
                            break
                    except RuntimeError:
                        pass
                    U = None
                if U is None:
                    continue
                Hf = Hm.float() if prior is not None else Hraw      # errors and the scale refit: the plain second moment (with the pseudo-count when it is on)
                W = source.weights(layer, e)[j].float().to(self.dev)
                s = self.d0[k][e] * self.mul[k][e].detach()                          # [R, 1]
                old = self.idx[k][e].long() & 0xFFFF
                herr = lambda Q, s_: float((((W - Q * s_) @ Hf) * (W - Q * s_)).sum())
                e0 += herr(cb[old.flatten()].view_as(W), s)
                nrm += float(((W @ Hf) * W).sum())
                ratio = None
                if keep_ratio:              # trained scale relative to the least-squares one of the old indices: carried over to the new ones
                    Q0 = cb[old.flatten()].view_as(W)
                    Q0H = Q0 @ Hf
                    s_ls = ((W * Q0H).sum(1) / (Q0 * Q0H).sum(1).clamp_min(1e-20))[:, None]
                    ratio = torch.where(s_ls.abs() > 1e-12, s / s_ls, torch.ones_like(s)).clamp(0.5, 2.0)
                for _ in range(alt):
                    safe = torch.where(s.abs() < 1e-12, torch.full_like(s, 1e-12), s)
                    ix = self._gptvq(W / safe, cb, U)
                    Q = cb[ix.flatten()].view_as(W)
                    QH = Q @ Hf
                    s = ((W * QH).sum(1) / (Q * QH).sum(1).clamp_min(1e-20))[:, None]
                if ratio is not None:
                    s = s * ratio
                e1 += herr(Q, s)
                wse += float((W - Q * s).square().sum()); wn += float(W.square().sum())
                changed += int((ix != old).sum()); total += ix.numel()
                self.idx[k][e] = ix.to(self.idx[k].dtype)
                self.d0[k][e] = s
                self.mul[k].data[e] = 1.0
            res[which] = (e0 / max(nrm, 1e-30), e1 / max(nrm, 1e-30), changed / max(total, 1), wse / max(wn, 1e-30))
        source.release(layer)
        return res

    # ---- refinement of the indices by the gradient of the global loss
    def begin_gsum(self, layers):
        """Sum dL/dW (dense, float32, host memory: 3.1 GB per block) of the listed blocks over the following backward passes."""
        self.gsum = {l: {'gu': torch.zeros(NE, D, D), 'dn': torch.zeros(NE, D, FF)} for l in layers}

    def end_gsum(self):
        g, self.gsum = self.gsum, None
        return g

    @torch.no_grad()
    def _shifted(self, layer, which, j, e, source_w, G, step):
        """Indices of one expert matrix for the target  W_teacher - step * G  (scales fixed): at step 0 the plain nearest
        codewords; a small step moves only the groups whose target is close to a boundary between codewords, in the
        direction that lowers the loss to first order."""
        k = f'{layer}_{which}'
        cb = self.cb[self.key[k]].detach().float()
        s = self.d0[k][e] * self.mul[k][e].detach()
        s = torch.where(s.abs() < 1e-12, torch.full_like(s, 1e-12), s)
        s = s.repeat_interleave(source_w.shape[1] // s.shape[1], 1)
        T = (source_w.float().to(self.dev) / s).reshape(-1, cb.shape[1])
        dl = (step * G.to(self.dev) / s).reshape(-1, cb.shape[1])
        clip = getattr(self, 'rclip', 0.0)      # largest shift of one group, in units of the row scale (0 = no limit)
        if clip > 0:
            dl = dl * (clip / dl.norm(dim=1, keepdim=True).clamp_min(1e-20)).clamp_max(1.0)
        return vq_assign(T - dl, cb).view(source_w.shape[0], -1)

    @torch.no_grad()
    def refine(self, layer, source, G, share, sample=6):
        """New indices of `layer` from the summed gradient G = {'gu': [E, R, C], 'dn': ...}: the step is found (bisection on a
        few experts, per tensor) so that about `share` of the indices differ from the plain nearest-codeword ones.
        Returns ({key: indices [E, R, C / dim] in the storage dtype}, share of indices that differ from the current ones)."""
        source.prepare(layer)
        out, changed, total = {}, 0, 0
        for j, which in enumerate(('gu', 'dn')):
            k = f'{layer}_{which}'
            used = [e for e in range(NE) if float(G[which][e].abs().sum()) > 0]
            ex = used[::max(1, len(used) // sample)][:sample]
            Ws = {e: source.weights(layer, e)[j] for e in ex}
            base = {e: self._shifted(layer, which, j, e, Ws[e], G[which][e], 0.0) for e in ex}

            def frac(step):
                return sum(int((self._shifted(layer, which, j, e, Ws[e], G[which][e], step) != base[e]).sum()) for e in ex) / sum(b.numel() for b in base.values())
            st = 1.0
            if frac(st) < share:
                while frac(st) < share and st < 1e30:
                    st *= 8
                lo, hi = st / 8, st
            else:
                while frac(st) >= share and st > 1e-30:
                    st /= 8
                lo, hi = st, st * 8
            for _ in range(10):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if frac(mid) < share else (lo, mid)
            new = self.idx[k].clone()
            for e in used:
                ix = self._shifted(layer, which, j, e, source.weights(layer, e)[j], G[which][e], hi)
                changed += int((ix != (self.idx[k][e].long() & 0xFFFF)).sum()); total += ix.numel()
                new[e] = ix.to(new.dtype)
            out[k] = new
        source.release(layer)
        return out, changed / max(total, 1)

    def swap_idx(self, new):                # install indices {key: tensor}, return the previous ones
        old = {k: self.idx[k] for k in new}
        self.idx.update(new)
        return old

    def bits(self):         # bits per weight of the expert tensors: indices + scales (fp16) + tables (fp16)
        n = sum(v.numel() * self.cb[self.key[k]].shape[1] for k, v in self.idx.items())
        return (sum(v.numel() * math.log2(self.cb[self.key[k]].shape[0]) for k, v in self.idx.items()) + 16 * sum(v.numel() for v in self.d0.values())
                + 16 * sum(v.numel() for v in self.cb.values())) / n

    def state(self):        # the file contents with the trained scales and tables folded in
        return {'blk': self.blk, 'key': self.key, 'cb': {k: v.detach().cpu() for k, v in self.cb.items()},
                'idx': {k: v.cpu() for k, v in self.idx.items()}, 's': {k: (self.d0[k] * self.mul[k]).detach().cpu() for k in self.d0}}


# ------------------------------------------------------------------ model
class Router(nn.Module):
    """Top-k sigmoid router. `mask` (-1e9 for removed experts) only affects the selection, like gate.bias."""

    def __init__(self, w, b):
        super().__init__()
        self.weight = nn.Parameter(w.float().clone(), requires_grad=False)
        self.bias = nn.Parameter(b.float().clone(), requires_grad=False)
        self.register_buffer('mask', torch.zeros(NE))

    def forward(self, x, idx=None):          # idx: forced selection (measurements with the routing of the teacher)
        s = torch.sigmoid(F.linear(x.float(), self.weight))
        if idx is None:
            idx = torch.topk(s.detach() + self.bias + self.mask, TOPK, dim=-1, sorted=True).indices
        w = s.gather(1, idx)
        return idx, w / (w.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE


def urms(x, eps=EPS):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def l2clip(x, thr):
    return x * (thr / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)


class State:
    """Everything that flows between layer visits."""
    __slots__ = ('h', 'bs', 'pre_h', 'pre_bs', 'bank', 'bank_out')

    def __init__(self, h):
        self.h, self.bs = h, h.new_zeros(*h.shape[:-1], 0, h.shape[-1])
        self.pre_h = self.pre_bs = self.bank = self.bank_out = None

    def detach(self):
        s = State.__new__(State)
        for k in self.__slots__:
            v = getattr(self, k)
            setattr(s, k, v.detach() if torch.is_tensor(v) else v)
        return s


class Inkling(nn.Module):
    def __init__(self, P, codec, device='cpu', dtype=torch.float32, store=None):
        # dtype: compute dtype of the matmuls; store: storage dtype of the large matrices (bf16 is exact for the released checkpoint)
        store = store or dtype
        super().__init__()
        self.dev, self.dt = torch.device(device), dtype
        big = ('embed', 'unembed', 'wq', 'wk', 'wv', 'wo', 'wr', 'og', 'sink', 'k_dyn', 'v_dyn')
        self.p = nn.ParameterDict()
        for k, v in P.items():
            leaf = k.split('.')[-1]
            if leaf in ('gate_w', 'gate_b'):
                continue
            self.p[k.replace('.', '_')] = nn.Parameter(v.to(self.dev, store if leaf in big else torch.float32), requires_grad=False)
        self.routers = nn.ModuleList([Router(P[f'L{i}.gate_w'], P[f'L{i}.gate_b']) for i in range(NL)]).to(self.dev)
        self.codec = codec
        self.force = None      # optional dict: visit index -> router idx [tokens, TOPK] used instead of the own selection
        self.record = None     # optional dict: visit index -> (router idx, router weights, MoE input)
        self.steer0 = None     # original values of the steering parameters once steer() was called
        self.smul = nn.ParameterDict()      # log-scales of the trained norm weights
        self.seq_ckpt = True   # batches: checkpoint the attention half of a layer per sequence
        self.h16 = False       # training: boundary states of the checkpointed visits in fp16 (every consumer converts to float32)
        self.kv = None         # optional hook of the global attention (ink_diag kv): (layer, pass, q, k, v) -> (bank keys, bank values) or Nones
        self.ps = 0            # loop pass of the visit being run (for the hook)
        self.lora = None       # optional InklingLoRA adapter (lb/ink_lora.py)
        self.attn_chunk = 512  # query chunk size for memory-efficient attention (enables 4K-8K training on 24 GB)

    def val(self, key):     # parameter value; the trained norm scales are the original ones times exp(log-scale)
        v = self.p[key]
        return v * torch.exp(self.smul[key]) if key in self.smul else v

    def g(self, i, k):
        return self.val(f'L{i}_{k}')

    def lin(self, x, w, key=None):
        y = F.linear(x.to(self.dt), w.to(self.dt))
        if key is not None and self.lora is not None:
            d = self.lora.dense_delta(key, x)
            if d is not None:
                y = y + d.to(y.dtype)
        return y

    # depth attention over the block states and the current stream; q [nq, D] -> [B, T, nq, D]
    def mix(self, bs, cur, q):
        st = urms(torch.cat([bs.float(), cur.float().unsqueeze(-2)], -2))
        a = torch.softmax(torch.einsum('qd,btnd->btqn', q.float(), st) * D ** -0.5, -1)
        return torch.einsum('btqn,btnd->btqd', a, st)

    def gate(self, i, c, h, m):
        h, m = h.float(), m.float()
        z = F.linear(torch.cat([urms(h), urms(m)], -1), self.g(i, f'c{c}_down').float())
        return (1 - torch.tanh(F.linear(z, self.g(i, f'c{c}_forget').float()))) * h + torch.tanh(F.linear(z, self.g(i, f'c{c}_gain').float())) * m

    def norm(self, x, w):
        return urms(x) * w

    def conv(self, x, w, dyn=None, heads=1):
        x = x.float(); B, T, C = x.shape
        xp = F.pad(x.transpose(1, 2), (KC - 1, 0))                                   # [B, C, T + 3]
        out = F.conv1d(xp, w.float().unsqueeze(1), groups=C).transpose(1, 2)         # tap j weights the token KC-1-j steps back
        if dyn is not None:
            win = xp.unfold(-1, KC, 1).flip(-1).permute(0, 2, 1, 3)                  # [B, T, C, KC], last index = lag
            out = out + (win.reshape(B, T, heads, C // heads, KC) * dyn.float().view(B, T, heads, 1, KC)).sum(-1).reshape(B, T, C)
        return (x + out) / math.sqrt((2 if dyn is not None else 1) * KC + 1)

    def attention(self, i, xq, xk, xv, pos):
        B, T, _ = xq.shape
        swa = SWA[i]
        tau = None if swa else (1.0 + LOG_ALPHA * torch.log(((pos + 1).float() / LOG_FLOOR).clamp(min=1.0)))[None, :, None, None]
        q = l2clip(self.lin(xq, self.g(i, 'wq'), f'L{i}_wq').float().view(B, T, NH, HD) * self.g(i, 'q_clip'), QK_CLIP)
        r = l2clip(self.lin(xq, self.g(i, 'wr'), f'L{i}_wr').float().view(B, T, NH, DREL) * self.g(i, 'r_clip'), REL_CLIP)
        if tau is not None:
            q, r = q * tau, r * tau
        k = self.conv(self.lin(xk, self.g(i, 'wk'), f'L{i}_wk'), self.g(i, 'k_conv'), None if swa else self.lin(xk, self.g(i, 'k_dyn')), NKV)
        v = self.conv(self.lin(xv, self.g(i, 'wv'), f'L{i}_wv'), self.g(i, 'v_conv'), None if swa else self.lin(xv, self.g(i, 'v_dyn')), NKV)
        k, v = l2clip(k.view(B, T, NKV, HD), QK_CLIP), urms(v.view(B, T, NKV, HD))                       # what the KV cache stores
        k2, v2 = self.kv(i, self.ps, q, k, v) if (self.kv is not None and not swa) else (None, None)
        wide = lambda x: x.transpose(1, 2).repeat_interleave(NH // NKV, 1)                                # [B, NH, T, HD]
        k, v = wide(k), wide(v)
        q = q.transpose(1, 2)
        sink_all = self.lin(xq, self.g(i, 'sink'), f'L{i}_sink').float().transpose(1, 2).unsqueeze(-1)    # [B, NH, T, 1]
        rel_w = self.g(i, 'rel_bias')
        ext = rel_w.shape[-1]
        chunk = self.attn_chunk
        if self.kv is None and chunk and T > chunk:
            contig = bool(T <= 1 or (pos[0] == 0 and pos[-1] == T - 1 and bool((pos[1:] == pos[:-1] + 1).all())))
            k_dt, v_dt = k.to(self.dt), v.to(self.dt)
            outs = []
            for q0 in range(0, T, chunk):
                q1 = min(T, q0 + chunk)
                k0 = (max(0, q0 - WIN + 1) if swa else 0) if contig else 0
                k1 = q1 if contig else T
                dist = pos[q0:q1, None] - pos[None, k0:k1]                                                # [Qc, Kc]
                ok = (dist >= 0) & (dist < WIN) if swa else (dist >= 0)
                s = torch.matmul(q[:, :, q0:q1].to(self.dt), k_dt[:, :, k0:k1].transpose(2, 3)).float() * HD ** -0.5
                rel = torch.matmul(r[:, q0:q1], rel_w).transpose(1, 2)                                    # [B, NH, Qc, EXT]
                inb = (dist >= 0) & (dist < ext)
                bias = rel.gather(-1, dist.clamp(0, ext - 1).expand(B, NH, q1 - q0, k1 - k0)).masked_fill(~inb, 0.0)
                s = (s + bias).masked_fill(~ok, float('-inf'))
                a = torch.softmax(torch.cat([s, sink_all[:, :, q0:q1]], -1), -1)[..., :-1]
                outs.append(torch.matmul(a.to(self.dt), v_dt[:, :, k0:k1]))
            o = torch.cat(outs, 2)
        else:
            dist = pos[:, None] - pos[None, :]                                                            # [T, T] query - key
            ok = (dist >= 0) & (dist < WIN) if swa else (dist >= 0)
            s = torch.matmul(q.to(self.dt), k.to(self.dt).transpose(2, 3)).float() * HD ** -0.5
            kvw = getattr(self.kv, 'window', 0) if self.kv is not None else 0     # kv_refit G3: the last `window` tokens are read exactly too
            if k2 is not None:      # earlier tokens are read from the bank, the token itself keeps its own key (it is not in the cache yet)
                s = torch.where((dist == 0) if not kvw else ((dist >= 0) & (dist <= kvw)), s,
                                torch.matmul(q.to(self.dt), wide(k2).to(self.dt).transpose(2, 3)).float() * HD ** -0.5)
            rel = torch.matmul(r, rel_w).transpose(1, 2)                                                  # [B, NH, T, EXT]
            inb = (dist >= 0) & (dist < ext)
            bias = rel.gather(-1, dist.clamp(0, ext - 1).expand(B, NH, T, T)).masked_fill(~inb, 0.0)
            s = (s + bias).masked_fill(~ok, float('-inf'))
            a = torch.softmax(torch.cat([s, sink_all], -1), -1)[..., :-1]
            if self.kv is not None and not swa and getattr(self.kv, 'keep_q', False):
                self.kv.seen(i, self.ps, a)
            o = torch.matmul(a.to(self.dt), v.to(self.dt))
            if v2 is not None and kvw:
                near = ((dist >= 0) & (dist <= kvw)).to(a.dtype)
                o = torch.matmul((a * (1 - near)).to(self.dt), wide(v2).to(self.dt)) + torch.matmul((a * near).to(self.dt), v.to(self.dt))
            elif v2 is not None:
                v2 = wide(v2).to(self.dt)
                o = torch.matmul(a.to(self.dt), v2) + a.diagonal(dim1=-2, dim2=-1).unsqueeze(-1).to(self.dt) * (v.to(self.dt) - v2)
        o = o.transpose(1, 2).reshape(B, T, NH * HD).float()
        o = o * torch.sigmoid(self.lin(xq, self.g(i, 'og'), f'L{i}_og').float())
        return self.lin(o, self.g(i, 'wo'), f'L{i}_wo').float()

    def layer(self, i, ps, h, bs, msg, pos, codec, visit=None):
        if h.shape[0] > 1 and self.seq_ckpt:
            return self.layer_batch(i, ps, h, bs, msg, pos, codec, visit)
        r, m, _ = self.pre(i, h, bs, msg, pos)
        return self.post(i, ps, r, m, codec, visit)

    def layer_batch(self, i, ps, h, bs, msg, pos, codec, visit=None):
        """Several sequences: everything before the MoE runs per sequence under its own checkpoint (one attention graph alive at a
        time), the MoE once on the tokens of all sequences, the closing convolution per sequence again."""
        rs, ms = [], []
        for b in range(h.shape[0]):
            args = [h[b:b + 1], bs[b:b + 1]] + ([] if msg is None else [msg[b:b + 1]])
            fn = (lambda h_, bs_, msg_=None: self.pre(i, h_, bs_, msg_, pos)[:2])
            r, m = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
            rs.append(r); ms.append(m)
        return self.post(i, ps, torch.cat(rs), torch.cat(ms), codec, visit)

    def pre(self, i, h, bs, msg, pos):
        """Attention half of a layer: (residual stream after attention, normed MoE input, block states)."""
        h = h.float()
        if i > 0:
            mixed = self.mix(bs, h, self.g(i, 'attn_q'))
            xq, xk, xv = (mixed[..., 0, :],) * 3 if SWA[i] else mixed.unbind(-2)
        else:
            xq = xk = xv = h
        if msg is not None:
            xq, xk, xv = self.gate(i, 'q', xq, msg[..., 0, :]), self.gate(i, 'k', xk, msg[..., 1, :]), self.gate(i, 'v', xv, msg[..., 2, :])
        if SWA[i]:
            w = self.g(i, 'attn_norm')
            xq, xk, xv = self.norm(xq, w), self.norm(xk, w), self.norm(xv, w)
        else:
            xq, xk, xv = self.norm(xq, self.g(i, 'qn')), self.norm(xk, self.g(i, 'kn')), self.norm(xv, self.g(i, 'vn'))
        a = self.conv(self.attention(i, xq, xk, xv, pos), self.g(i, 'a_conv'))
        if i % BLOCK == 0:
            bs, r = torch.cat([bs.float(), h.unsqueeze(-2)], -2), a
        else:
            r = h + a
        m = self.mix(bs, r, self.g(i, 'mlp_q'))[..., 0, :]
        if msg is not None:
            m = self.gate(i, 'm', m, msg[..., 3, :])
        m = self.norm(m, self.g(i, 'mlp_norm'))
        return r, m, bs

    def post(self, i, ps, r, m, codec, visit=None):
        B, T, _ = m.shape
        flat = m.reshape(B * T, D)
        rin = flat
        if f'L{i}_mlp_norm' in self.smul:      # router input compensated for the trained norm scale
            rin = flat * torch.exp(-self.smul[f'L{i}_mlp_norm']).detach()
        forced = self.force[visit].to(rin.device).long() if (self.force is not None and visit is not None) else None
        idx, w = self.routers[i](rin, forced)         # selection is discrete; the weights keep their gradient (input and, if enabled, router)
        if self.record is not None and visit is not None:
            self.record[visit] = (idx.detach(), w.detach(), flat.detach())
        y = codec(i, ps, flat, idx, w).view(B, T, D)
        return r + self.conv(y, self.g(i, 'm_conv'))

    def embed(self, tokens):
        return self.norm(F.embedding(tokens, self.p['embed']), self.val('embed_norm'))

    def begin(self, tokens):
        return State(self.embed(tokens))

    def step(self, st, v, pos, codec=None, ckpt=False):
        """Runs visit v of SCHED on state st (in place) and returns the layer output."""
        i, ps = SCHED[v]
        codec = codec or self.codec
        self.ps = ps
        if i == CORE0 and ps == 0:
            st.pre_h, st.pre_bs = st.h, st.bs
        if i == CORE0 and ps > 0:
            st.bank, st.bank_out = st.bs[..., st.pre_bs.shape[-2] + 1:, :], st.h
            st.h, st.bs = st.pre_h, st.pre_bs
        def fn(h, bs, bank, bank_out, _d=None):   # the cross-pass messages are computed inside, so their graph is not kept per visit
            msg = self.mix(bank, bank_out, self.g(i, 'msg_q')) if ps > 0 else None
            return self.layer(i, ps, h, bs, msg, pos, codec, v)
        bank, bank_out = (st.bank, st.bank_out) if ps > 0 else (None, None)
        if ckpt and torch.is_grad_enabled():
            dummy = torch.zeros((), device=st.h.device, requires_grad=True)   # lets a checkpointed visit get gradients for its own parameters
            new = checkpoint(fn, st.h, st.bs, bank, bank_out, dummy, use_reentrant=False)
            if self.h16:                    # the states kept between checkpointed visits in 16 bits: half the memory of a batch
                new = new.half()
        else:
            new = fn(st.h, st.bs, bank, bank_out)
        if i % BLOCK == 0:
            st.bs = torch.cat([st.bs.float(), st.h.float().unsqueeze(-2)], -2)
            if self.h16 and ckpt and torch.is_grad_enabled():
                st.bs = st.bs.half()
        st.h = new
        return new

    def final_hidden(self, st):
        return self.norm(self.mix(st.bs, st.h, self.p['out_q'])[..., 0, :], self.val('norm'))

    def logits(self, h, W=None):
        W = self.p['unembed'][:VOCAB].to(self.dt) if W is None else W
        return SOFTCAP * torch.tanh(F.linear(h.to(W.dtype), W).float() / SOFTCAP)

    def head(self, st):
        return self.logits(self.final_hidden(st))

    STEER = {'attn_norm': 'attn_norm', 'qn': 'attn_q_inp_norm', 'kn': 'attn_k_inp_norm', 'vn': 'attn_v_inp_norm', 'mlp_norm': 'ffn_norm',
             **{f'c{c}_{w}': f'loop_{g}_ctrl_{w}' for c, g in (('q', 'q'), ('k', 'k'), ('v', 'v'), ('m', 'ffn')) for w in ('down', 'gain', 'forget')}}

    def steer(self, norms=True, ctrl=True):
        """Makes the 'steering' set trainable: RMSNorm scales (as log-multipliers of the original values, so small scales cannot
        change sign) and the loop controllers (the architecture's own per-pass corrections). All are plain F32 tensors of the GGUF.
        The router sees its input with the original mlp_norm scale (compensation), so training the scale does not move the routing
        by itself; steer_tensors() folds that into the exported router weights."""
        ps, self.steer0 = [], {}
        for k, v in self.p.items():
            leaf = k.split('_', 1)[1] if k.startswith('L') else k
            if norms and (leaf in ('attn_norm', 'qn', 'kn', 'vn', 'mlp_norm') or k in ('embed_norm', 'norm')):
                self.steer0[k] = v.detach().clone()
                self.smul[k] = nn.Parameter(torch.zeros_like(v)); ps.append(self.smul[k])
            elif ctrl and leaf in self.STEER and leaf.startswith('c'):
                self.steer0[k] = v.detach().clone()
                v.requires_grad_(True); ps.append(v)
        return ps

    @torch.no_grad()
    def steer_tensors(self):
        """{GGUF tensor name: float32 array} of everything steer() / router training changed (shapes as stored in the GGUF)."""
        out = {}
        for k in (self.steer0 or {}):
            name = {'embed_norm': 'token_embd_norm.weight', 'norm': 'output_norm.weight'}.get(k)
            if name is None:
                l, leaf = k[1:].split('_', 1)
                name = f'blk.{l}.{self.STEER[leaf]}.weight'
            out[name] = self.val(k).detach().float().cpu().numpy()
        for i, r in enumerate(self.routers):
            w = r.weight.detach().float()
            if f'L{i}_mlp_norm' in self.smul:
                w = w * torch.exp(-self.smul[f'L{i}_mlp_norm']).float()[None, :]
            out[f'blk.{i}.ffn_gate_inp.weight'] = w.cpu().numpy()
        return out

    def set_vocab(self, new_id):
        """Vocabulary pruning: new_id[old_id] >= 0 for kept tokens, < 0 for removed ones (array of length >= 200058).
        kl() then compares the kept tokens plus one tail class holding the total probability of the removed tokens."""
        m = torch.as_tensor(np.asarray(new_id)[:VOCAB] >= 0)
        self.keep, self.drop = m.nonzero()[:, 0].to(self.dev), (~m).nonzero()[:, 0].to(self.dev)

    def set_mask(self, masked):
        """masked: {layer: [expert ids]} switched off in the router (score -1e9): never selected, never trained."""
        for l, ids in masked.items():
            self.routers[int(l)].mask[torch.as_tensor(list(ids), dtype=torch.long)] = -1e9

    def kl(self, h_student, h_teacher, chunk=256, weight=None, stop=None):
        """Mean KL(teacher || student) over tokens from the final hidden states, computed in token chunks so that the
        [T, vocab] logits never exist at once. Returns (kl with graph, top-1 agreement).
        With set_vocab(): the student has only the kept rows of the unembedding, the teacher is renormalised on the kept tokens,
        KL = KL(p_kept_renorm || q). The student-independent price of the removal, -log(1 - p_tail), is tail_cost().
        H1 (off by default): weight = float [positions], the mean becomes a weighted mean; stop = (original id of a token, lam) adds
        lam * kl(Bernoulli(p_token) || Bernoulli(q_token)), i.e. by the chain rule KL = kl_bin + (1 - p_token) KL_rest the binary
        decision "this token or any other" gets the weight 1 + lam while the rest of the distribution keeps the weight 1."""
        keep = getattr(self, 'keep', None)
        W = self.p['unembed'][:VOCAB] if keep is None else self.p['unembed'].index_select(0, keep)
        W = W.to(self.dt)
        hs, ht = h_student.reshape(-1, D), h_teacher.reshape(-1, D).detach()

        def part(a, b):
            lt, ls = F.log_softmax(self.logits(b, W), -1), F.log_softmax(self.logits(a, W), -1)
            return (lt.exp() * (lt - ls)).sum(), (lt.argmax(-1) == ls.argmax(-1)).sum()
        if weight is not None or stop is not None:
            e, lam = (None, 0.0) if stop is None else (int(stop[0]) if keep is None else int((keep == int(stop[0])).nonzero()[0, 0]), float(stop[1]))
            wt = torch.ones(hs.shape[0], device=hs.device) if weight is None else weight.to(hs.device).float()

            def part_w(a, b, w):
                lt, ls = F.log_softmax(self.logits(b, W), -1), F.log_softmax(self.logits(a, W), -1)
                k = (lt.exp() * (lt - ls)).sum(-1)
                if e is not None:
                    pt, ps = lt[:, e].exp().clamp(1e-9, 1 - 1e-6), ls[:, e].exp().clamp(1e-9, 1 - 1e-6)
                    k = k + lam * (pt * (pt.log() - ps.log()) + (1 - pt) * (torch.log1p(-pt) - torch.log1p(-ps)))
                return (k * w).sum(), (lt.argmax(-1) == ls.argmax(-1)).sum()
            tot, hit = 0.0, 0
            for o in range(0, hs.shape[0], chunk):
                a, b, w = hs[o:o + chunk], ht[o:o + chunk], wt[o:o + chunk]
                k, h = checkpoint(part_w, a, b, w, use_reentrant=False) if a.requires_grad else part_w(a, b, w)
                tot, hit = tot + k, hit + int(h)
            return tot / wt.sum(), hit / hs.shape[0]
        tot, hit = 0.0, 0
        for o in range(0, hs.shape[0], chunk):
            a, b = hs[o:o + chunk], ht[o:o + chunk]
            k, h = checkpoint(part, a, b, use_reentrant=False) if a.requires_grad else part(a, b)
            tot, hit = tot + k, hit + int(h)
        return tot / hs.shape[0], hit / hs.shape[0]

    def ce(self, h_student, targets, weight, chunk=256):
        """Hard-label loss on sampled tokens (reward-filtered fine-tuning / policy gradient): sum_t w_t * (-log q_t(target_t)) / sum_t |w_t|.
        h_student [N, D] predicts targets [N]; weight [N] is 0 where there is no loss (prompt, padding) and may be negative (advantage of
        the sample). With set_vocab() a target outside the kept vocabulary gets no loss. Chunks without a loss position are skipped.
        Returns (loss with graph, mean log-probability of the targets with w > 0, the same for w < 0, number of loss positions)."""
        keep = getattr(self, 'keep', None)
        W = (self.p['unembed'][:VOCAB] if keep is None else self.p['unembed'].index_select(0, keep)).to(self.dt)
        hs, tg, wt = h_student.reshape(-1, D), targets.reshape(-1).long(), weight.reshape(-1).float().to(h_student.device)
        if keep is not None:
            if getattr(self, '_keep_inv', None) is None:
                self._keep_inv = torch.full((VOCAB,), -1, dtype=torch.long, device=keep.device)
                self._keep_inv[keep] = torch.arange(keep.numel(), device=keep.device)
            tg = self._keep_inv[tg]
            wt = wt * (tg >= 0)
            tg = tg.clamp_min(0)

        def part(a, t, w):
            lp = F.log_softmax(self.logits(a, W), -1).gather(1, t[:, None])[:, 0]
            return -(lp * w).sum(), (lp * (w > 0)).sum().detach(), (lp * (w < 0)).sum().detach()
        tot, pos, neg = None, 0.0, 0.0
        for o in range(0, hs.shape[0], chunk):
            a, t, w = hs[o:o + chunk], tg[o:o + chunk], wt[o:o + chunk]
            if not bool((w != 0).any()):
                continue
            k, lp, ln = checkpoint(part, a, t, w, use_reentrant=False) if a.requires_grad else part(a, t, w)
            tot = k if tot is None else tot + k
            pos, neg = pos + float(lp), neg + float(ln)
        npos, nneg = int((wt > 0).sum()), int((wt < 0).sum())
        if tot is None:
            return hs.sum() * 0.0, 0.0, 0.0, 0
        return tot / wt.abs().sum().clamp_min(1e-9), pos / max(npos, 1), neg / max(nneg, 1), npos + nneg

    @torch.no_grad()
    def tail_cost(self, h_teacher, chunk=256):
        """Mean -log(1 - p_tail): the teacher's probability mass on the removed tokens, as a KL term."""
        W = self.p['unembed'][:VOCAB].to(self.dt)
        ht, tot = h_teacher.reshape(-1, D), 0.0
        for o in range(0, ht.shape[0], chunk):
            l = F.log_softmax(self.logits(ht[o:o + chunk], W), -1)
            tot += -l.index_select(1, self.keep).logsumexp(-1).sum().item()
        return tot / ht.shape[0]

    def hidden(self, tokens, codec=None, ckpt=False, pos=None):
        """tokens [B, T] -> final normed hidden state [B, T, D] (input of the unembedding)."""
        pos = torch.arange(tokens.shape[1], device=tokens.device) if pos is None else pos
        st = self.begin(tokens)
        for v in range(len(SCHED)):
            self.step(st, v, pos, codec, ckpt)
        return self.final_hidden(st)

    def forward(self, tokens, codec=None, ckpt=False, pos=None):
        """tokens [B, T] -> logits [B, T, 200058] (float32)."""
        pos = torch.arange(tokens.shape[1], device=tokens.device) if pos is None else pos
        st = self.begin(tokens)
        for v in range(len(SCHED)):
            self.step(st, v, pos, codec, ckpt)
        return self.head(st)


def load(source='raw', device='cpu', dtype=torch.float32, resident='all', codec='teacher', gguf_path=GGUF_REF):
    """source 'raw': released checkpoint (exact NVFP4 / MXFP8 experts). source 'gguf': dense part dequantized from a GGUF; experts are
    codec='teacher' -> PackedGGUF of the same file (falls back to the slow GGUFCodec for types without a device decoder) or any codec object.
    dtype is the compute dtype (float32 = exact, bfloat16 = faster and noisier). On CUDA the big matrices are stored in 16 bits:
    bf16 for the checkpoint (exact), fp16 for GGUF values (relative rounding 2.4e-4)."""
    cuda = torch.device(device).type == 'cuda'
    if source == 'gguf':
        src = GGUFSrc(gguf_path)
        if codec == 'teacher':
            codec = PackedGGUF(gguf_path, device=device, dtype=dtype, resident=resident, fallback=GGUFCodec(src, device, dtype))
        return Inkling(dense_from_gguf(src), codec, device, dtype, store=torch.float16 if cuda else torch.float32)
    ck = RawCkpt()
    cd = PackedTeacher(ck, device, dtype, resident) if codec == 'teacher' else codec
    return Inkling(dense_from_raw(ck), cd, device, dtype, store=torch.bfloat16 if cuda else torch.float32)

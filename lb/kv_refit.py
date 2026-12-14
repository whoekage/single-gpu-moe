"""Shared K/V bank of the three loop passes: read maps fitted to what the attention actually reads.
Hypotheses G0-G10 of papers/hyp/KV1_sources.md, section 8; statements checked in proofs/Proofs/KVBank.lean and KVRead.lean.
The bank itself (stacked passes -> r numbers per KV head and token -> three decoded passes) is the one of `ink_diag.py kv`;
only the encoder and the read maps change, so the memory is the same.

  dump   clean run of the reference on TRAIN sequences -> per sequence Q / K / V and the attention rows of the six loop slots
         (blocks 11 and 17, three passes)                                                              [CPU works, GPU is faster]
  fit    offline, from the dump (no model): the PCA bank of ink_diag.kv_fit as the start, then
           values (G1)  reduced-rank regression of the attention output on the attention-averaged stacked values
           keys   (G2)  the exact KL of the attention rows, log(sum a exp(e)) - sum a e, minimised over the encoder and the read maps
           bits   (G4)  all 384 components kept, each with its own number of bits under a budget (--bits): the bank as a transform code;
                        controls with the same bits: every pass coded on its own (`sep`), no transform (`raw`)
           escape (G5)  the tokens whose bank entry is the worst (--esc, per mille) keep their exact slots; the quantisers are fitted without them
           head   (G6)  the first --head tokens of the context (the attention sinks) keep their exact slots
           passes (G7)  the passes weighted by what their error costs (--pass-w rho: weights rho, 1, 1 / rho; forms tw<rho>): the same
                        error is cheapest in the last pass, where the fewest layers are left to amplify it
           metric (G8)  the bank in the metric of the routers (--metric, the file of `sens`): forms rt (passes weighted by the
                        measured cost) and rm<reg> (the measured cost of every direction); same memory, another basis and bits
           output (G9)  the same with the metric of the output with the experts held (`sens --what out`; forms ot, om<reg>) and
                        with half of it plus lam times the metric of the routers (--mix lam; forms cm<lam>)
           heads  (G10) one bank for the eight KV heads of a layer instead of one per head (--joint; forms jt, and jc<lam> in
                        the mixed metric of G9): the heads share about half of what they store; the read gets longer
         and the proxies on validation sequences of train (never held): KL of the attention rows, relative error of the
         attention output, with and without a window of exact recent tokens (G3)
  eval   KL of the model to the clean reference on HELD sequences with the fitted maps          [GPU; the caller holds gpu.busy]
         (--split train: the same on validation sequences of train, for the choices that the proxies cannot make)
  noise  the floor of any lossy history, on TRAIN sequences: margins of the expert selection, KL against the relative amplitude
         of Gaussian noise on the history K / V with the selection free and forced to the clean one, share of changed selections
  sens   G8, on TRAIN sequences: second moment of the gradient of the router gaps (score of the last selected expert minus the
         best one left out, every later visit and token) with respect to the stored K / V of every slot = the metric of the bank

  .venv/bin/python lb/kv_refit.py dump --tag t1024 --n 1024 --seqs 12 --device cpu
  .venv/bin/python lb/kv_refit.py fit  --tag t1024 --ranks 128,192,256
  .venv/bin/python lb/kv_refit.py eval --tag t1024 --maps inkref/kvmaps_t1024.pt --variants ...

Held sequences (calib/heldout.txt) are read only by `eval` without --split train: the fit and every choice between variants use
train sequences."""
import sys, os, json, time, argparse, types, math
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_model as M
import ink_train as T
import ink_diag as DG

NP, NKV, NH, HD = M.NPASS, M.NKV, M.NH, M.HD
GH = NH // NKV                      # query heads per KV head
FULL = NP * HD


class DumpBank(DG.KVBank):
    """Keeps the whole attention of the clean visits of blocks 11 and 17 (the base class keeps only its marginals)."""

    def __init__(self):
        super().__init__()
        self.att = {}

    def seen(self, i, ps, a):
        if i in DG.KV_LAYERS:
            self.att[(i, ps)] = a[0].to(torch.float16).cpu()             # [NH, T, T], row = query, column = key


def load_model(a):
    src = M.GGUFSrc(a.gguf)
    cpu = a.device == 'cpu'
    cd = DG.CachedTeacher(a.gguf, device=a.device, dtype=torch.float32, resident=[], fallback=M.GGUFCodec(src, a.device, torch.float32))
    tm = M.Inkling(M.dense_from_gguf(src), cd, a.device, torch.float32, store=torch.float32 if cpu else torch.float16)
    tm.seq_ckpt = False
    return tm, cd


def dump_dir(tag):
    return os.path.join(T.WORK, f'kvdump_{tag}')


def now(dev):
    """wall clock after the queued GPU work is done (otherwise the time lands on a later stage)"""
    if str(dev).startswith('cuda'):
        torch.cuda.synchronize()
    return time.time()


def cmd_dump(a):
    torch.set_num_threads(a.threads)
    d, t0 = dump_dir(a.tag), time.time()
    os.makedirs(d, exist_ok=True)
    tm, cd = load_model(a)
    hook = DumpBank()
    tm.kv, hook.keep_q = hook, True
    S = T.seqs(types.SimpleNamespace(n=2048), 'train')
    ids = sorted(set(np.linspace(0, len(S) - 1, a.seqs).round().astype(int).tolist()))
    json.dump({'ids': ids, 'att': ids[::a.att_every], 'n': a.n}, open(os.path.join(d, 'manifest.json'), 'w'))
    print(f'loaded {time.time() - t0:.0f}s; {len(ids)} train sequences x {a.n} tokens ({len(ids[::a.att_every])} with the attention) -> {d}', flush=True)
    for sid in ids:
        p = os.path.join(d, f'train_{sid}.pt')
        if os.path.exists(p):
            continue
        hook.new, hook.q, hook.att = {}, {}, {}
        t1 = time.time()
        DG.kv_run(tm, cd, S[[sid], :a.n].to(a.device), end=DG.KV_END)
        out = {}
        for i in DG.KV_LAYERS:
            for ps in range(NP):
                k, v = hook.new[(i, ps)]
                out[(i, ps)] = {'q': hook.q[(i, ps)][0].to(torch.float16).cpu(), 'k': k[0].to(torch.float16).cpu(), 'v': v[0].to(torch.float16).cpu()}
                if ids.index(sid) % a.att_every == 0:                     # the attention is 9/10 of the file: only where the refits need it
                    out[(i, ps)]['a'] = hook.att[(i, ps)]
        torch.save(out, p + '.tmp'); os.replace(p + '.tmp', p)
        print(f'train {sid}: {time.time() - t1:.0f}s', flush=True)
    print('DUMP_DONE', d, f'{(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------ offline fit from the dump
def dump_ids(tag):
    return sorted(int(f[6:-3]) for f in os.listdir(dump_dir(tag)) if f.startswith('train_') and f.endswith('.pt'))


def att_ids(tag):
    """dumped sequences that carry the attention (all of them when the dump has no manifest)"""
    p, ids = os.path.join(dump_dir(tag), 'manifest.json'), dump_ids(tag)
    return [s_ for s_ in json.load(open(p))['att'] if s_ in ids] if os.path.exists(p) else ids


def load_seq(tag, sid, att=True):
    d = torch.load(os.path.join(dump_dir(tag), f'train_{sid}.pt'))
    if not att:
        for v in d.values():
            v.pop('a', None)
    return d


def load_dump(tag):
    return {sid: load_seq(tag, sid) for sid in dump_ids(tag)}


def hist(a):
    """attention rows without the token itself: [.., T, T] -> the strictly lower triangle (float32)"""
    return torch.tril(a.float(), -1)


def basis_maps(f, B, w=None):
    """a bank with the orthonormal basis B [NKV, 384, r] of the stacked passes (in the metric of the fit) in the generic form:
    code = xc @ enc [NKV, 384, r], pass p = code @ dec[p] [NKV, r, HD] + mu[p]. w: weights of the passes (G7): the basis is the one
    of the stack with pass p times sqrt(w[p]), so the squared error of the code is the weighted error of the passes
    (`weighted_stack_error`)."""
    B, S, Si = B.double(), f['S'].double(), f['Si'].double()                           # S, Si: [NP, NKV, HD, HD]
    w = [1.0] * NP if w is None else w
    enc = torch.cat([w[p] ** 0.5 * S[p] @ B[:, p * HD:(p + 1) * HD] for p in range(NP)], 1)          # row blocks: sqrt(w_p) S_p @ B_p
    dec = torch.stack([B[:, p * HD:(p + 1) * HD].transpose(1, 2) @ Si[p] / w[p] ** 0.5 for p in range(NP)])
    return {'mu': f['mu'].double(), 'enc': enc, 'dec': dec}


def pass_weights(rho):
    """G7: weights of the passes rho, ..., 1 / rho (geometric, the middle pass 1)"""
    return [rho ** (1 - 2 * p / (NP - 1)) for p in range(NP)]


def pca_maps(f, r):
    """the bank of ink_diag.kv_fit / kv_code: the first r principal directions of the three passes together"""
    return basis_maps(f, f['U'][..., :r])


# ------------------------------------------------------------------ G4: bits per component instead of a cut of the rank
QSTEP = (0.0, 1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308, 0.0165, 0.0088, 0.0047, 0.0025)      # best step of a uniform
                                                                                       # quantiser of a unit Gaussian, by bits (0..12)


def quant(c, bits, step):
    """uniform mid-rise quantiser of the bank entries [..., r]: 2^bits levels of width step around zero; 0 bits = the component is dropped"""
    half = torch.pow(2.0, bits.to(c.dtype) - 1)
    q = (torch.minimum(torch.maximum(torch.floor(c / step), -half), half - 1) + 0.5) * step
    return torch.where(bits > 0, q, torch.zeros_like(q))


def q_table(c, qmax=8):
    """c [N, r]: the components of one KV head on the fit sequences -> step [qmax + 1, r], distortion [qmax + 1, r] (mean squared error;
    row 0: the component is dropped; qmax: most bits of one component). The step of every component and bit count is the best of a
    grid around the Gaussian one."""
    sd = c.square().mean(0).sqrt().clamp(min=1e-12)
    step, dist = [torch.ones_like(sd)], [c.square().mean(0)]
    for b in range(1, qmax + 1):
        bb, best_d, best_s = torch.full_like(sd, b), None, None
        for m in (0.7, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.6, 3.2, 4.0):
            s = sd * QSTEP[b] * m
            d = (quant(c, bb, s) - c).square().mean(0)
            up = None if best_d is None else d < best_d
            best_d, best_s = (d, s) if up is None else (torch.where(up, d, best_d), torch.where(up, s, best_s))
        step.append(best_s); dist.append(best_d)
    return torch.stack(step).cpu(), torch.stack(dist).cpu()


def q_alloc(dist, budget, cap=0):
    """bits per component under a budget of bits per token: every next bit goes where it removes the most distortion. Optimal when the
    distortion of each component is convex in its bits (`allocation_certificate`). dist [qmax + 1, r] -> bits [r].
    cap > 0: only the first `cap` components may get bits (a shorter dot product when the bank is read)."""
    gain = (dist[:-1] - dist[1:]).double().numpy()                                    # gain[b, j]: bit number b + 1 of component j
    bits = np.zeros(gain.shape[1], dtype=np.int64)
    nxt = gain[0].copy()
    if cap:
        nxt[cap:] = -np.inf
    for _ in range(budget):
        j = int(nxt.argmax())
        if not nxt[j] > 0:                                                             # nothing left that a bit improves
            break
        bits[j] += 1
        nxt[j] = gain[bits[j], j] if bits[j] < gain.shape[0] else -np.inf
    return torch.from_numpy(bits)


def tc_forms(f, Xc, rhos=(), mets=None):
    """the codes compared under the same bits: 'tc' the principal directions of the three passes together (the bank), 'sep' the principal
    directions of every pass on its own (three separate slots, nothing shared), 'raw' no transform (a plain quantised cache),
    'tw<rho>' the bank of the passes weighted rho, 1, 1 / rho (G7), and the bank in every metric of mets {name: S} (G8, `metric_forms`).
    Xc [N, NKV, 384]: centred stacks of the fit sequences."""
    S = f['S'].double()
    sep = torch.zeros(NKV, FULL, FULL, dtype=torch.float64)
    for p in range(NP):
        Y = torch.einsum('nga,gab->gnb', Xc[..., p * HD:(p + 1) * HD].double(), S[p])
        sep[:, p * HD:(p + 1) * HD, p * HD:(p + 1) * HD] = torch.linalg.eigh(Y.transpose(1, 2) @ Y)[1].flip(-1)
    eye = torch.eye(FULL, dtype=torch.float64)
    raw = {'mu': f['mu'].double(), 'enc': eye.expand(NKV, FULL, FULL).clone(),
           'dec': torch.stack([eye[:, p * HD:(p + 1) * HD].expand(NKV, FULL, HD).clone() for p in range(NP)])}
    out = {'tc': basis_maps(f, f['U']), 'sep': basis_maps(f, sep), 'raw': raw}
    C = (f['U'].double() * f['ev'].double()[:, None, :]) @ f['U'].double().transpose(1, 2)      # second moment of the stack in the metric of the fit
    for rho in rhos:
        w = pass_weights(rho)
        d = torch.cat([torch.full((HD,), w[p] ** 0.5, dtype=torch.float64) for p in range(NP)])
        out[f'tw{rho:g}'] = basis_maps(f, torch.linalg.eigh(d[None, :, None] * C * d[None, None, :])[1].flip(-1), w)
    for name, Sn in (mets or {}).items():                 # the stack in the new metric is the stack of the fit times a block-diagonal matrix
        Tm = torch.zeros(NKV, FULL, FULL, dtype=torch.float64)
        for p in range(NP):
            Tm[:, p * HD:(p + 1) * HD, p * HD:(p + 1) * HD] = f['Si'][p].double() @ Sn[p].double()
        out[name] = basis_maps({'mu': f['mu'], 'S': Sn, 'Si': torch.linalg.inv(Sn.double())}, torch.linalg.eigh(Tm.transpose(1, 2) @ C @ Tm)[1].flip(-1))
    return out


def joint_maps(Xc, mu, Sn, dev='cpu'):
    """G10. One bank for the NKV heads of a layer: the principal directions of the stacks of all heads together, the stack of
    every head in its own metric Sn [NP, NKV, HD, HD]. No orthonormal basis of the same space has a smaller product of the
    variances of the components, the bases of the separate heads included (`principal_basis_least_product`).
    Xc [N, NKV, 384]: centred stacks of the fit. -> enc [NKV * 384, R], dec [NP, NKV, R, HD], R = NKV * 384: the entry of a
    token is its flattened stacks @ enc, pass p of head g reads entry @ dec[p, g]."""
    Sn = Sn.double()
    Si = torch.linalg.inv(Sn)
    R_ = NKV * FULL
    Tm = torch.zeros(R_, R_, dtype=torch.float64)                 # the stacks of all heads -> the same in the metric
    for g in range(NKV):
        for p in range(NP):
            o = g * FULL + p * HD
            Tm[o:o + HD, o:o + HD] = Sn[p, g]
    C, Td = torch.zeros(R_, R_, dtype=torch.float64, device=dev), Tm.to(dev)
    for ch in Xc.flatten(1).split(8192):
        y = ch.to(dev).double() @ Td
        C += y.T @ y
    U = torch.linalg.eigh(C.cpu() / Xc.shape[0])[1].flip(-1)                                            # [R, R], the widest first
    dec = torch.stack([torch.stack([U[g * FULL + p * HD:g * FULL + (p + 1) * HD].T @ Si[p, g] for g in range(NKV)]) for p in range(NP)])
    return {'mu': mu.double(), 'enc': Tm @ U, 'dec': dec}


def metric_forms(f, Mm, regs, pre='r'):
    """G8, G9. Mm [NP, NKV, HD, HD]: the cost of a stored error e of a token is e Mm e' (`sens`: the second moment of the gradient of
    the router gaps, pre 'r'; of the log-probability of sampled tokens, pre 'o'; a mix of the two, pre 'c').
    -> {name: S [NP, NKV, HD, HD]}, the stack of pass p being x_p @ S[p]:
    '<pre>t'       the metric of the fit, every pass scaled by the mean cost of a unit error (the weights of G7, measured per head);
    '<pre>m<reg>'  the metric itself plus reg times the metric of the fit at the same mean cost (the weak directions of Mm
                   are estimated with noise, and they are not free)."""
    S0, Si0 = f['S'].double(), f['Si'].double()
    G = Si0 @ Mm.double() @ Si0.transpose(-1, -2)                        # the cost in the coordinates of the fit: e_y G e_y'
    w = G.diagonal(dim1=-2, dim2=-1).mean(-1)                            # [NP, NKV]
    out = {pre + 't': S0 * w.sqrt()[..., None, None]}
    for reg in regs:
        lam, e = torch.linalg.eigh(G + reg * w[..., None, None] * torch.eye(HD, dtype=torch.float64))
        out[f'{pre}m{reg:g}'] = S0 @ ((e * lam.clamp(min=0).sqrt()[..., None, :]) @ e.transpose(-1, -2))
    return out


def met_err(seqs, i, kind, m, Mm, head=0):
    """G8 proxy: what the bank costs the routers to the first order, mean over the history tokens of the sum over the passes and
    KV heads of e Mm e' (e = read from the bank minus exact; escaped tokens and the first `head` tokens are exact)"""
    tot, n = 0.0, 0
    for d in seqs:
        Xc = stack([d[(i, p)][kind] for p in range(NP)], m['mu'].double()).float()                       # [T, NKV, 384]
        c, esc = code(Xc, m)
        for p in range(NP):
            e = decode(c, m, p) - Xc[..., p * HD:(p + 1) * HD]
            if esc is not None:
                e = e * (~esc)[..., None]
            tot += float(torch.einsum('tga,gab,tgb->', e[head:].double(), Mm[p].double(), e[head:].double()))
        n += Xc.shape[0] - head
    return tot / n


def code(Xc, m):
    """the bank entries of the centred stacks Xc [..., NKV, 384], quantised when the maps carry bits -> entries, and for maps with
    'esc' the mask [..., NKV] of the tokens whose entry is too far from the stack: those keep their exact slots (G5)"""
    if m['enc'].dim() == 2:                              # G10: one bank for all KV heads, entries [..., R]
        c = Xc.flatten(-2) @ m['enc']
        return (quant(c, m['bits'], m['step']) if 'bits' in m else c), None
    c = torch.einsum('...gc,gcr->...gr', Xc, m['enc'])
    if 'bits' not in m:
        return c, None
    q = quant(c, m['bits'], m['step'])
    return q, ((q - c).square().sum(-1) > m['esc'] if 'esc' in m else None)


def decode(c, m, p):
    """pass p read from the bank entries, without the mean: entries per KV head [..., NKV, r], or [..., R] of a joint bank (G10)
    -> [..., NKV, HD]"""
    return torch.einsum('...r,grd->...gd' if m['enc'].dim() == 2 else '...gr,grd->...gd', c, m['dec'][p])


def stack(xs, mu):
    """three passes [T, NKV, HD] -> centred stack [T, NKV, 384]"""
    return torch.cat([x.double() - mu[p] for p, x in enumerate(xs)], -1)


def v_stats(seqs, i, mu):
    """C[g, p] = sum over query heads of the group, tokens and sequences of ybar^T ybar, ybar = (attention on the history) @ (centred stacked
    values): by `value_bank_error` the error of the attention output of the pass is (P - enc dec) applied to ybar, nothing else enters.
    W[g, p]: the same tokens one by one, weighted by the attention they received (what a fit on the tokens minimises)."""
    C = torch.zeros(NKV, NP, FULL, FULL, dtype=torch.float64)
    W = torch.zeros_like(C)
    for d in seqs:
        X = stack([d[(i, p)]['v'] for p in range(NP)], mu)                              # [T, NKV, 384]
        for p in range(NP):
            A = hist(d[(i, p)]['a']).double().view(NKV, GH, *d[(i, p)]['a'].shape[1:])   # [NKV, GH, T, T]
            Y = torch.einsum('ghtj,jgc->ghtc', A, X)
            C[:, p] += torch.einsum('ghtc,ghtd->gcd', Y, Y)
            W[:, p] += torch.einsum('gj,jgc,jgd->gcd', A.sum((1, 2)), X, X)
    return C, W


def v_err(C, enc, dec):
    """relative error of the attention output, summed over the passes: sum_p tr((P_p - enc dec_p)^T C_p (P_p - enc dec_p)) / sum_p tr(C_p[pp])"""
    num = den = 0.0
    for p in range(NP):
        R = enc @ dec[p]
        R[p * HD:(p + 1) * HD] -= torch.eye(HD, dtype=R.dtype)
        num += float((R * (C[p] @ R)).sum()); den += float(torch.diagonal(C[p][p * HD:(p + 1) * HD, p * HD:(p + 1) * HD]).sum())
    return num, den


def v_dec(C, enc, ridge=1e-8):
    """the read maps of the passes for a given encoder: least squares on the attention-averaged values"""
    out = []
    for p in range(NP):
        G = enc.T @ C[p] @ enc
        G = G + ridge * torch.diagonal(G).mean() * torch.eye(G.shape[0], dtype=G.dtype)
        out.append(torch.linalg.solve(G, enc.T @ C[p][:, p * HD:(p + 1) * HD]))
    return torch.stack(out)


def v_refit(C, enc0, iters=200):
    """G1: encoder by L-BFGS on the error of the attention output with the read maps in closed form (variable projection)"""
    enc = enc0.clone().requires_grad_(True)
    den = sum(float(torch.diagonal(C[p][p * HD:(p + 1) * HD, p * HD:(p + 1) * HD]).sum()) for p in range(NP))
    opt = torch.optim.LBFGS([enc], lr=1.0, max_iter=iters, history_size=30, line_search_fn='strong_wolfe', tolerance_grad=1e-10, tolerance_change=1e-12)

    def loss_fn():
        tot = 0.0
        for p in range(NP):
            G = enc.T @ C[p] @ enc
            G = G + 1e-8 * torch.diagonal(G).mean() * torch.eye(G.shape[0], dtype=G.dtype)
            H = enc.T @ C[p][:, p * HD:(p + 1) * HD]
            tot = tot - (H * torch.linalg.solve(G, H)).sum()
        return 1.0 + tot / den

    def closure():
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    opt.step(closure)
    enc = enc.detach()
    q, _ = torch.linalg.qr(enc)                      # the span is what matters; an orthonormal basis keeps the numbers tame
    return q, v_dec(C, q)


def k_rows(seqs, i, g, mu, dtype=torch.float32, dev='cpu'):
    """per sequence the tensors of one KV head: X [T, 384], and per pass the queries of the group [GH, T, HD] and the history attention [GH, T, T]"""
    out = []
    for d in seqs:
        X = stack([d[(i, p)]['k'][:, g] for p in range(NP)], mu[:, g].cpu()).to(dtype).to(dev)
        Q = [d[(i, p)]['q'][:, g * GH:(g + 1) * GH].transpose(0, 1).to(dtype).to(dev) for p in range(NP)]
        A = [torch.tril(d[(i, p)]['a'][g * GH:(g + 1) * GH], -1).to(dev) for p in range(NP)]         # float16, strictly lower
        out.append((X, Q, A))
    return out


def k_loss(rows, enc, dec, window=0, detail=False, q=None, head=0, passes=None):
    """mean over readers and tokens of the exact KL of the attention row: log(sum a exp(e) + rest) - sum a e, e = q.(khat - k) / sqrt(HD)
    on the history (`attention_kl_exact`); rest = the attention on the token itself and on the sink, which the bank does not touch.
    window > 0: the last `window` tokens are read exactly (G3). q = (bits, step[, esc]): the bank entries are quantised (G4) and the
    tokens with an entry error above esc are read exactly (G5). head > 0: the first `head` tokens are read exactly (G6)."""
    tot, n, sl_num, sl_den = 0.0, 0, 0.0, 0.0
    for X, Q, A in rows:
        C, ok = X @ enc, None
        if q is not None:
            Cq = quant(C, q[0], q[1])
            ok = None if len(q) < 3 or q[2] is None else ((Cq - C).square().sum(-1) <= q[2]).to(X.dtype)[:, None]
            C = Cq
        T_ = X.shape[0]
        far = None if not window else torch.tril(torch.ones(T_, T_, dtype=X.dtype, device=X.device), -window - 1)
        for p in (range(NP) if passes is None else passes):
            diff = C @ dec[p] - X[:, p * HD:(p + 1) * HD]                              # khat - k of the pass, [T, HD]
            if ok is not None:
                diff = diff * ok
            if head:
                diff = diff * (torch.arange(T_, device=X.device) >= head).to(X.dtype)[:, None]
            e = torch.matmul(Q[p], diff.T) * HD ** -0.5                                # [GH, T, T]
            a = A[p].to(X.dtype)
            if far is not None:
                e = e * far
            rest = (1.0 - a.sum(-1)).clamp(min=1e-6)
            kl = torch.log((a * torch.exp(e.clamp(max=30.0))).sum(-1) + rest) - (a * e).sum(-1)
            tot = tot + kl[:, 1:].sum(); n += kl[:, 1:].numel()
            if detail:                              # slope of the exact content logits on the bank logits inside the row (1 = no shrinkage)
                with torch.no_grad():
                    s = torch.matmul(Q[p], X[:, p * HD:(p + 1) * HD].T) * HD ** -0.5
                    sh = s + e
                    m = a.sum(-1, keepdim=True).clamp(min=1e-6)
                    cs, ch = s - (a * s).sum(-1, keepdim=True) / m, sh - (a * sh).sum(-1, keepdim=True) / m
                    sl_num += float((a * cs * ch).sum()); sl_den += float((a * ch * ch).sum())
    return (tot / n, sl_num / max(sl_den, 1e-30)) if detail else tot / n


def k_refit(rows, enc0, dec0, iters=120, dec_only=False):
    """G2: minimise the exact attention-row KL over the read maps (convex for fixed bank entries, `rowKL_convex_read_map`) and, unless
    dec_only, over the encoder too (convex in it for fixed read maps: block coordinate descent would be monotone; L-BFGS on both)."""
    enc = enc0.clone().requires_grad_(not dec_only)
    dec = dec0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([dec] if dec_only else [enc, dec], lr=1.0, max_iter=iters, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l = k_loss(rows, enc, dec)
        l.backward()
        return l
    opt.step(closure)
    return enc.detach(), dec.detach()


def out_err(seqs, i, mk, mv, window=0, dev='cpu', head=0):
    """relative squared error of the attention output of the six loop slots when the history is read from the bank (keys mk, values mv;
    None = exact): the exact effect of the bank inside the layer, before the gate and the output matrix. head: the first tokens are exact."""
    num = den = 0.0
    on = lambda m: None if m is None else {k_: t.float().to(dev) for k_, t in m.items()}
    mk, mv = on(mk), on(mv)
    for d in seqs:
        T_ = d[(i, 0)]['k'].shape[0]
        hist_m = torch.tril(torch.ones(T_, T_, device=dev), -1)
        far = torch.tril(torch.ones(T_, T_, device=dev), -window - 1) if window else hist_m
        cen = lambda key, m: torch.cat([d[(i, p)][key].float().to(dev) - m['mu'][p] for p in range(NP)], -1)       # [T, NKV, 384]
        Xk = cen('k', mk) if mk else None
        (Ck, Ek), (Cv, Ev) = (code(Xk, mk) if mk else (None, None)), (code(cen('v', mv), mv) if mv else (None, None))   # entries [T, NKV, r]
        for p in range(NP):
            a = d[(i, p)]['a'].to(dev).float().view(NKV, GH, T_, T_)                       # with the diagonal
            v = d[(i, p)]['v'].to(dev).float().transpose(0, 1)                             # [NKV, T, HD]
            o = torch.einsum('ghtj,gjc->ghtc', a, v)
            ah, ad = a * hist_m, torch.diagonal(a, dim1=-2, dim2=-1)                       # history, the token itself
            if mk:
                q = d[(i, p)]['q'].to(dev).float().view(T_, NKV, GH, HD).permute(1, 2, 0, 3)       # [NKV, GH, T, HD]
                diff = torch.einsum('tgr,grd->gtd', Ck, mk['dec'][p]) - Xk[..., p * HD:(p + 1) * HD].transpose(0, 1)
                if Ek is not None:
                    diff = diff * (~Ek).T[..., None]
                diff[:, :head] = 0
                e = torch.einsum('ghtc,gjc->ghtj', q, diff) * HD ** -0.5 * far
                w = ah * torch.exp(e.clamp(max=30.0))
                z = w.sum(-1) + (1.0 - ah.sum(-1)).clamp(min=1e-6)
                ah2, ad2 = w / z[..., None], ad / z
            else:
                ah2, ad2 = ah, ad
            if mv:
                vh = torch.einsum('tgr,grd->gtd', Cv, mv['dec'][p]) + mv['mu'][p][:, None, :]
                if Ev is not None:
                    vh = torch.where(Ev.T[..., None], v, vh)
                vh[:, :head] = v[:, :head]
                o2 = torch.einsum('ghtj,gjc->ghtc', ah2 * far, vh) + torch.einsum('ghtj,gjc->ghtc', ah2 * (hist_m - far), v) + ad2[..., None] * v[:, None]
            else:
                o2 = torch.einsum('ghtj,gjc->ghtc', ah2, v) + ad2[..., None] * v[:, None]
            num += float((o2 - o).square().sum()); den += float(o.square().sum())
    return num / den


def cmd_fit(a):
    torch.set_num_threads(a.threads)
    t0, dtag, dev = time.time(), a.dump or a.tag, a.device
    ids = dump_ids(dtag)
    with_att = att_ids(dtag)
    val = [int(x) for x in a.val_ids.split(',')] if a.val_ids else [with_att[j] for j in np.linspace(1, len(with_att) - 2, 4).round().astype(int)]
    fit = [s_ for s_ in ids if s_ not in val]
    if a.fit_seqs and a.fit_seqs < len(fit):                      # an even spread over the dumped sequences
        fit = [fit[j] for j in sorted(set(np.linspace(0, len(fit) - 1, a.fit_seqs).round().astype(int).tolist()))]
    ranks = [int(x) for x in a.ranks.split(',')]
    res = {'args': vars(a), 'fit_ids': fit, 'val_ids': val, 'layers': {}}
    maps = {}
    out_json, out_pt = os.path.join(T.WORK, f'kvfit_{a.tag}.json'), os.path.join(T.WORK, f'kvmaps_{a.tag}.pt')
    # ---- pass 1: Q / K / V of every fit sequence (no attention) -> the PCA bank of ink_diag.kv_fit
    acc = {(i, p, key): [] for i in DG.KV_LAYERS for p in range(NP) for key in 'qkv'}
    for sid in fit:
        d = load_seq(dtag, sid, att=False)
        for (i, p, key), lst in acc.items():
            lst.append(d[(i, p)][key])
    fk = {i: DG.kv_fit([torch.cat(acc[(i, p, 'k')]).float() for p in range(NP)], [torch.cat(acc[(i, p, 'q')]).float() for p in range(NP)]) for i in DG.KV_LAYERS}
    fv = {i: DG.kv_fit([torch.cat(acc[(i, p, 'v')]).float() for p in range(NP)]) for i in DG.KV_LAYERS}
    ntok = sum(x.shape[0] for x in acc[(DG.KV_LAYERS[0], 0, 'k')])
    tm_ = {'pca': time.time() - t0}                               # seconds by stage (reading the dump is inside 'pca' and 'stats')
    # ---- G4: bits per component. Quantiser tables and the greedy allocation per KV head, on the fit sequences
    budgets, caps, tcinfo = ([int(x) for x in a.bits.split(',')] if a.bits else []), ([int(x) for x in a.caps.split(',')] if a.caps else []), {}
    escs = [int(x) for x in a.esc.split(',')] if a.esc else []
    rhos = [float(x) for x in a.pass_w.split(',')] if a.pass_w else []
    mets = {d_['args'].get('what', 'gaps'): d_['M'] for d_ in (torch.load(fn) for fn in (a.metric.split(',') if a.metric else []))}
    sens, outm = mets.get('gaps'), mets.get('out')                # G8: the cost of a stored error for the routers; G9: for the output
    regs = [float(x) for x in a.metric_reg.split(',')] if a.metric else []
    mixes = [float(x) for x in a.mix.split(',')] if a.mix else []
    assert not mixes or (sens and outm and regs), '--mix needs both metrics: --metric <file of sens>,<file of sens --what out>'
    only = set(a.forms.split(',')) if a.forms else None

    def met_forms(i, kind, f):
        """the metrics of `sens` for this layer and kind -> {form: S} for tc_forms"""
        out = {}
        if sens:
            out.update(metric_forms(f, sens[(i, kind)], regs, 'r'))
        if outm:
            out.update(metric_forms(f, outm[(i, kind)], regs, 'o'))
        for lam in mixes:                                         # G9: half the output metric plus lam times the router metric
            out[f'cm{lam:g}'] = metric_forms(f, 0.5 * outm[(i, kind)] + lam * sens[(i, kind)], regs[:1], 'c')[f'cm{regs[0]:g}']
        return out or None
    for i in (DG.KV_LAYERS if budgets else []):
        for kind, f in (('k', fk[i]), ('v', fv[i])):
            Xc = torch.cat([torch.cat(acc[(i, p, kind)]).float() - f['mu'][p] for p in range(NP)], -1)           # [N, NKV, 384]
            for bn, m in tc_forms(f, Xc, rhos, met_forms(i, kind, f)).items():
                if only and bn != 'tc' and bn not in only:
                    continue
                m = {k_: t.float() for k_, t in m.items()}
                tabs = [q_table(Xc[:, g].to(dev) @ m['enc'][g].to(dev), a.qmax) for g in range(NKV)]
                for B_, cap in [(B_, cap) for B_ in budgets for cap in ([0] + caps if bn == 'tc' else [0])]:
                    bits = torch.stack([q_alloc(d_, B_, cap) for _, d_ in tabs])                               # [NKV, 384]
                    pick = lambda t, g: t.gather(0, bits[g][None])[0]
                    step = torch.stack([pick(s_, g) for g, (s_, _) in enumerate(tabs)])
                    left = sum(float(pick(d_, g).sum()) for g, (_, d_) in enumerate(tabs)) / sum(float(d_[0].sum()) for _, d_ in tabs)
                    nm = (B_, f'c{cap}' if cap else bn)
                    maps[(i, kind, *nm)] = {**m, 'bits': bits.float(), 'step': step.float()}
                    tcinfo[(i, kind, *nm)] = {'fit_dist': round(left, 6), 'kept': round(float((bits > 0).sum(1).float().mean()), 1),
                                              'used': round(float(bits.sum(1).float().mean()), 1),
                                              'bits_count': [int((bits == b).sum()) // NKV for b in range(a.qmax + 1)]}
                for pm, B_ in [(pm, B_) for pm in (escs if bn == 'tc' else []) for B_ in budgets]:      # G5: the worst pm / 1000 of the tokens escape
                    m0, bits, step, thr, left, tot = maps[(i, kind, B_, 'tc')], [], [], [], 0.0, 0.0
                    for g in range(NKV):
                        c = Xc[:, g].to(dev) @ m['enc'][g].to(dev)
                        e0 = (quant(c, m0['bits'][g].to(dev), m0['step'][g].to(dev)) - c).square().sum(-1)
                        s_, d_ = q_table(c[e0 <= e0.kthvalue(int(len(e0) * (1 - pm / 1000))).values], a.qmax)       # tables without the escaping tokens
                        b_ = q_alloc(d_, B_)
                        st = s_.gather(0, b_[None])[0]
                        e1 = (quant(c, b_.to(dev), st.to(dev)) - c).square().sum(-1)
                        t_ = e1.kthvalue(int(len(e1) * (1 - pm / 1000))).values
                        bits.append(b_); step.append(st); thr.append(t_.cpu())
                        left += float(e1[e1 <= t_].sum()) / len(e1); tot += float(c.square().sum(-1).mean())
                    bits = torch.stack(bits)
                    maps[(i, kind, B_, f'e{pm}')] = {**m, 'bits': bits.float(), 'step': torch.stack(step).float(), 'esc': torch.stack(thr).float()}
                    tcinfo[(i, kind, B_, f'e{pm}')] = {'fit_dist': round(left / tot, 6), 'kept': round(float((bits > 0).sum(1).float().mean()), 1),
                                                       'used': round(float(bits.sum(1).float().mean()), 1),
                                                       'bits_count': [int((bits == b).sum()) // NKV for b in range(a.qmax + 1)]}
            jmet = {'jt': f['S']} if a.joint else {}             # G10: one bank for the NKV heads of the layer
            if a.joint:
                jmet.update({'jc' + nm_[2:]: S_ for nm_, S_ in (met_forms(i, kind, f) or {}).items() if nm_.startswith('cm')})
            for bn, Sn in jmet.items():
                if only and bn not in only:
                    continue
                m = {k_: t.float() for k_, t in joint_maps(Xc, f['mu'], Sn, dev).items()}
                step_, dist_ = q_table(Xc.flatten(1).to(dev) @ m['enc'].to(dev), a.qmax)
                for B_ in budgets:
                    bits = q_alloc(dist_, NKV * B_)                # one budget for the eight heads
                    maps[(i, kind, B_, bn)] = {**m, 'bits': bits.float(), 'step': step_.gather(0, bits[None])[0].float()}
                    tcinfo[(i, kind, B_, bn)] = {'fit_dist': round(float(dist_.gather(0, bits[None]).sum() / dist_[0].sum()), 6),
                                                 'kept': round(float((bits > 0).sum()) / NKV, 1), 'used': round(float(bits.sum()) / NKV, 1),
                                                 'bits_count': [int((bits == b).sum()) // NKV for b in range(a.qmax + 1)]}
            del Xc
        print(f'bits per component, layer {i}: tables and allocations for {budgets} bits; {(time.time() - t0) / 60:.1f} min', flush=True)
    del acc
    tm_['tables'] = time.time() - t0 - tm_['pca']
    # ---- pass 2: the sequences with attention: statistics of the attention-averaged values (all of them), tensors of the key refit (the first --k-seqs)
    Vs = [load_seq(dtag, sid) for sid in val]
    assert all('a' in d[(DG.KV_LAYERS[0], 0)] for d in Vs), 'validation sequences need the attention in the dump'
    Cf = {i: None for i in DG.KV_LAYERS}
    Ks, nstat = [], 0
    for sid in fit:
        d = load_seq(dtag, sid)
        if 'a' not in d[(DG.KV_LAYERS[0], 0)] or (a.stat_seqs and nstat >= a.stat_seqs):
            continue
        nstat += 1
        for i in DG.KV_LAYERS:
            C, _ = v_stats([d], i, fv[i]['mu'].double())
            Cf[i] = C if Cf[i] is None else Cf[i] + C
        if len(Ks) < a.k_seqs:
            Ks.append(d)
    print(f'dump {dtag}: PCA on {len(fit)} train sequences ({ntok} tokens), value statistics on {nstat}, key refit on {len(Ks)}, proxies on {len(val)} other train '
          f'sequences {val}; ranks {ranks}; {(time.time() - t0) / 60:.1f} min', flush=True)
    res.update({'fit_tokens': ntok, 'stat_seqs': nstat, 'k_seqs': len(Ks)})
    tm_['stats'] = time.time() - t0 - sum(tm_.values())
    for i in DG.KV_LAYERS:
        row, tl = {}, time.time()
        # ---- attention on the history by distance (G3)
        mass, tot = {w: 0.0 for w in (16, 64, 128, 256, 512)}, 0.0
        for d in Vs:
            for p in range(NP):
                ah = hist(d[(i, p)]['a'])
                tot += float(ah.sum())
                for w in mass:
                    mass[w] += float((ah - torch.tril(ah, -w - 1)).sum())
        row['history_mass_within'] = {w: round(m / tot, 4) for w, m in mass.items()}
        print(json.dumps({'layer': i, 'history_mass_within': row['history_mass_within']}), flush=True)
        # ---- values (G1)
        Cv, Wv = v_stats(Vs, i, fv[i]['mu'].double())
        for r in ranks:
            pv = pca_maps(fv[i], r)
            mv = {nm: {'mu': pv['mu'], 'enc': pv['enc'].clone(), 'dec': pv['dec'].clone()} for nm in ('pca', 'reg', 'fit')}
            sums, raw = {nm: [0.0, 0.0] for nm in mv}, [0.0, 0.0]
            for g in range(NKV):
                mv['reg']['dec'][:, g] = v_dec(Cf[i][g], pv['enc'][g])
                mv['fit']['enc'][g], mv['fit']['dec'][:, g] = v_refit(Cf[i][g], pv['enc'][g], a.v_iters)
                for nm in mv:
                    n_, d_ = v_err(Cv[g], mv[nm]['enc'][g], mv[nm]['dec'][:, g])
                    sums[nm][0] += n_; sums[nm][1] += d_
                n_, d_ = v_err(Wv[g], pv['enc'][g], pv['dec'][:, g])           # the PCA bank judged token by token
                raw[0] += n_; raw[1] += d_
            row[f'v{r}'] = {'out_err_' + nm: round(s_[0] / s_[1], 5) for nm, s_ in sums.items()}
            row[f'v{r}']['token_err_pca'] = round(raw[0] / raw[1], 5)
            for nm in mv:
                maps[(i, 'v', r, nm)] = {k_: t.float() for k_, t in mv[nm].items()}
            print(json.dumps({'layer': i, 'values_rank': r, **row[f'v{r}'], 'min': round((time.time() - t0) / 60, 1)}), flush=True)
        # ---- keys (G2)
        for r in ranks:
            pk = pca_maps(fk[i], r)
            mk = {nm: {'mu': pk['mu'], 'enc': pk['enc'].clone(), 'dec': pk['dec'].clone()} for nm in ('pca', 'reg', 'fit')}
            acc2, slope = {nm: [0.0, 0.0] for nm in mk}, 0.0
            for g in range(NKV):
                rows_f, rows_v = k_rows(Ks, i, g, pk['mu'].float(), dev=dev), k_rows(Vs, i, g, pk['mu'].float(), dev=dev)
                e0, d0 = pk['enc'][g].float().to(dev), pk['dec'][:, g].float().to(dev)
                if a.k_iters:
                    _, d1 = k_refit(rows_f, e0, d0, a.k_iters, dec_only=True)
                    e2, d2 = k_refit(rows_f, e0, d1, a.k_iters)
                else:
                    d1, e2, d2 = d0, e0, d0
                mk['reg']['dec'][:, g] = d1.double().cpu()
                mk['fit']['enc'][g], mk['fit']['dec'][:, g] = e2.double().cpu(), d2.double().cpu()
                with torch.no_grad():
                    for nm, (e_, d_) in (('pca', (e0, d0)), ('reg', (e0, d1)), ('fit', (e2, d2))):
                        kl, sl = k_loss(rows_v, e_, d_, detail=True)
                        acc2[nm][0] += float(kl)
                        slope += sl if nm == 'pca' else 0.0
                        acc2[nm][1] += float(k_loss(rows_v, e_, d_, window=a.window))
                del rows_f, rows_v
            row[f'k{r}'] = {'row_kl_' + nm: round(acc2[nm][0] / NKV, 6) for nm in acc2}
            row[f'k{r}'].update({f'row_kl_w{a.window}_' + nm: round(acc2[nm][1] / NKV, 6) for nm in acc2})
            row[f'k{r}']['logit_slope_pca'] = round(slope / NKV, 4)
            for nm in mk:
                maps[(i, 'k', r, nm)] = {k_: t.float() for k_, t in mk[nm].items()}
            print(json.dumps({'layer': i, 'keys_rank': r, **row[f'k{r}'], 'min': round((time.time() - t0) / 60, 1)}), flush=True)
            torch.save(maps, out_pt + '.tmp'); os.replace(out_pt + '.tmp', out_pt)
        # ---- the attention output of the layer with both banks
        if not a.no_out:
            for r in ranks:
                rv = max(ranks)
                o = {f'k_{kn}+v_{vn}': round(out_err(Vs, i, maps[(i, 'k', r, kn)], maps[(i, 'v', rv, vn)], dev=dev), 5) for kn in ('pca', 'fit') for vn in ('pca', 'fit')}
                o['k_pca_only'] = round(out_err(Vs, i, maps[(i, 'k', r, 'pca')], None, dev=dev), 5)
                o['k_fit_only'] = round(out_err(Vs, i, maps[(i, 'k', r, 'fit')], None, dev=dev), 5)
                o['v_pca_only'] = round(out_err(Vs, i, None, maps[(i, 'v', r, 'pca')], dev=dev), 5)
                o['v_fit_only'] = round(out_err(Vs, i, None, maps[(i, 'v', r, 'fit')], dev=dev), 5)
                o[f'k_pca+v_pca_w{a.window}'] = round(out_err(Vs, i, maps[(i, 'k', r, 'pca')], maps[(i, 'v', rv, 'pca')], a.window, dev=dev), 5)
                row[f'out_K{r}V{rv}'] = o
                print(json.dumps({'layer': i, 'output_K': r, 'V': rv, **o, 'min': round((time.time() - t0) / 60, 1)}), flush=True)
        # ---- bits per component (G4): the same proxies under a budget of bits per token and KV head (1088 = one q8_0 slot)
        if budgets:
            forms_ = ['tc', 'sep', 'raw'] + [f'c{c}' for c in caps] + [f'e{pm}' for pm in escs] + [f'tw{r_:g}' for r_ in rhos]
            forms_ += [pre + x for pre, on in (('r', sens), ('o', outm)) if on for x in ['t'] + [f'm{r_:g}' for r_ in regs]] + [f'cm{l_:g}' for l_ in mixes]
            names = [(B_, bn) for B_ in budgets for bn in forms_ if (i, 'k', B_, bn) in maps]
            jn = [(B_, bn) for B_ in budgets for bn in ['jt'] + [f'jc{l_:g}' for l_ in mixes] if (i, 'k', B_, bn) in maps]
            by_pass = lambda bn: bool(rhos or mets) and (bn == 'tc' or bn[:2] in ('tw', 'rt', 'rm', 'ot', 'om', 'cm'))        # where the weights moved the error
            kl = {nm: [0.0, 0.0, 0.0] + [0.0] * NP for nm in names}
            for g in range(NKV):
                rows_v = k_rows(Vs, i, g, fk[i]['mu'], dev=dev)
                with torch.no_grad():
                    for nm in names:
                        m = maps[(i, 'k', *nm)]
                        e_, d_ = m['enc'][g].to(dev), m['dec'][:, g].to(dev)
                        q_ = (m['bits'][g].to(dev), m['step'][g].to(dev), m['esc'][g].to(dev) if 'esc' in m else None)
                        kl[nm][0] += float(k_loss(rows_v, e_, d_, q=q_)); kl[nm][1] += float(k_loss(rows_v, e_, d_, window=a.window, q=q_))
                        if a.head:
                            kl[nm][2] += float(k_loss(rows_v, e_, d_, q=q_, head=a.head))
                        if by_pass(nm[1]):
                            for p in range(NP):
                                kl[nm][3 + p] += float(k_loss(rows_v, e_, d_, q=q_, passes=(p,)))
                del rows_v
            for nm in names + jn:
                mk_, mv_ = maps[(i, 'k', *nm)], maps[(i, 'v', *nm)]
                o = {'k': tcinfo[(i, 'k', *nm)], 'v': tcinfo[(i, 'v', *nm)]}
                if nm in kl:
                    o.update({'row_kl': round(kl[nm][0] / NKV, 6), f'row_kl_w{a.window}': round(kl[nm][1] / NKV, 6)})
                if nm in kl and not a.no_out:
                    o.update({'out_k_only': round(out_err(Vs, i, mk_, None, dev=dev), 5), 'out_v_only': round(out_err(Vs, i, None, mv_, dev=dev), 5),
                              'out_kv': round(out_err(Vs, i, mk_, mv_, dev=dev), 5)})
                if nm in kl and by_pass(nm[1]):
                    o['row_kl_by_pass'] = [round(x / NKV, 6) for x in kl[nm][3:]]
                if sens:                             # G8: the cost of the bank error for the routers, to the first order
                    o['gap_k'], o['gap_v'] = (float(f'{met_err(Vs, i, kind, maps[(i, kind, *nm)], sens[(i, kind)], a.head):.4e}') for kind in 'kv')
                if outm:                             # G9: the KL the bank error adds with the experts held, to the second order
                    o['dkl_k'], o['dkl_v'] = (float(f'{0.5 * met_err(Vs, i, kind, maps[(i, kind, *nm)], outm[(i, kind)], a.head):.4e}') for kind in 'kv')
                if a.head and nm in kl:
                    o[f'row_kl_h{a.head}'] = round(kl[nm][2] / NKV, 6)
                    if not a.no_out:
                        o[f'out_kv_h{a.head}'] = round(out_err(Vs, i, mk_, mv_, dev=dev, head=a.head), 5)
                row[f'{nm[1]}{nm[0]}'] = o
                print(json.dumps({'layer': i, 'code': nm[1], 'bits': nm[0], **o, 'min': round((time.time() - t0) / 60, 1)}), flush=True)
        res['layers'][f'L{i}'] = row
        tm_[f'refits and proxies L{i}'] = time.time() - tl
        res['time_sec'] = {k_: round(v_, 1) for k_, v_ in {**tm_, 'total': time.time() - t0}.items()}
        json.dump(res, open(out_json + '.tmp', 'w')); os.replace(out_json + '.tmp', out_json)
    torch.save(maps, out_pt + '.tmp'); os.replace(out_pt + '.tmp', out_pt)
    print('time by stage, s:', json.dumps(res['time_sec']), flush=True)
    print('FIT_DONE', out_json, out_pt, f'{(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------ KL of the model with the fitted maps
class RefitBank(DG.KVBank):
    """Variants `m:<K>:<V>[:w<W>]`, read through the maps of `fit`: <K> = K<rank><pca|reg|fit> or Kx (separate slots), the same for V;
    w<W>: the last W tokens are read exactly (G3); h<H>: the first H tokens of the context are read exactly (G6).
    <K> = K<bits><form>: bits per token and head, form tc / sep / raw / c<N> / e<permille> of `fit --bits` (G4, G5).
    Other names go to ink_diag.KVBank."""

    def __init__(self, maps, dev):
        super().__init__()
        memo = {}                                  # the budgets of one form share enc / dec: one copy on the device

        def put(t):
            key = (t.data_ptr(), tuple(t.shape))
            if key not in memo:
                memo[key] = t.to(dev)
            return memo[key]
        self.maps, self.window, self.head = {k_: {n_: put(t) for n_, t in m.items()} for k_, m in maps.items()}, 0, 0
        self.cnt = {'k': [0, 0], 'v': [0, 0]}                         # escaped tokens, tokens read (per KV head)

    def set(self, spec):
        super().set(spec)
        opts = [x for v in self.plan.values() if v.startswith('m:') for x in v.split(':')[3:]]
        ws, hs = {int(x[1:]) for x in opts if x.startswith('w')}, {int(x[1:]) for x in opts if x.startswith('h')}
        assert len(ws) <= 1 and len(hs) <= 1, 'one window and one head per variant'
        self.window, self.head = (ws.pop() if ws else 0), (hs.pop() if hs else 0)

    @staticmethod
    def key(i, kind, name):         # 'K1088tc' of layer 11 -> (11, 'k', 1088, 'tc')
        nm = name.lstrip('KV0123456789')
        return i, kind, int(name[1:len(name) - len(nm)]), nm

    def check(self, spec):
        """every map a variant reads must be there: a wrong name has to stop the run before the model, not an hour into it"""
        self.set(spec)
        for i, var in self.plan.items():
            if not var.startswith('m:'):
                assert var in ('last', 'first', 'last23', 'mean'), f'{spec}: unknown variant {var}'
                continue
            for kind, name in zip('kv', var.split(':')[1:3]):
                assert name[1:] == 'x' or self.key(i, kind, name) in self.maps, f'{spec}: no map {name} for layer {i}'
        self.set('')

    def read(self, i, kind, name, X, ps):
        if name[1:] == 'x':
            return None
        m = self.maps[self.key(i, kind, name)]
        Xc = torch.cat([x.float() - m['mu'][p] for p, x in enumerate(X)], -1)                 # [B, T, NKV, 384]
        c, esc = code(Xc, m)
        out = decode(c, m, ps) + m['mu'][ps]
        if esc is not None:
            self.cnt[kind][0] += int(esc.sum()); self.cnt[kind][1] += esc.numel()
            out = torch.where(esc[..., None], X[ps].float(), out)
        if self.head:
            out[:, :self.head] = X[ps][:, :self.head].float()
        return out

    def __call__(self, i, ps, q, k, v):
        var = self.plan.get(i) or ''
        if not var.startswith('m:'):
            return super().__call__(i, ps, q, k, v)
        self.new[(i, ps)] = (k, v)
        parts = var.split(':')
        K, V = ([self.old[(i, p)][j] for p in range(NP)] for j in (0, 1))
        return self.read(i, 'k', parts[1], K, ps), self.read(i, 'v', parts[2], V, ps)


def eval_seqs(n, split, held):
    """Sequences of an eval. `held` indexes consecutive pieces of max(n, 2048) tokens of the split: 2048 is the protocol of section 7,
    a longer piece is several sequences of 2048 in a row (a longer context). The domain of a held piece is the domain of its
    sequences, 'mixed' when they differ."""
    cn = max(n, 2048)
    assert cn % 2048 == 0, 'a piece longer than 2048 tokens has to be a multiple of 2048'
    S = T.seqs(types.SimpleNamespace(n=cn), split)
    ids = [int(x) for x in held.split(',')]

    def dom_of(i):
        ds = {next(d for d, lo, hi in T.HELD_DOM if lo <= j < hi) for j in range(i * cn // 2048, (i + 1) * cn // 2048)}
        return ds.pop() if len(ds) == 1 else 'mixed'
    return S, ids, ([dom_of(i) for i in ids] if split == 'held' else ['train'] * len(ids))


def cmd_eval(a):
    torch.set_num_threads(a.threads)
    out_path = os.path.join(T.WORK, f'kvrefit_{a.tag}.json')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    t0 = time.time()
    tm, cd = load_model(a)
    hook = RefitBank(torch.load(a.maps), a.device)
    tm.kv = hook
    S_he, ids, dom = eval_seqs(a.n, a.split, a.held)
    variants = a.variants.split(',')
    assert len(set(variants)) == len(variants), 'a variant is listed twice'
    for nm in variants:
        hook.check(nm)
    res = {'args': vars(a), 'domains': dom, 'eval': {}}
    print(f'loaded {time.time() - t0:.0f}s; maps {a.maps}; KL on {len(ids)} {a.split} sequences x {a.n} tokens; {len(variants)} variants', flush=True)
    kl = {(nm, it): [] for nm in variants for it in range(a.iters)}
    t1 = {key: [] for key in kl}
    klf, flips = {key: [] for key in kl}, {key: [] for key in kl}       # --forced: KL with the clean selection; share of changed selections
    esc = {key: {'k': [0, 0], 'v': [0, 0]} for key in kl}
    sec = {'load': now(a.device) - t0, 'clean runs': 0.0, 'variants': {nm: 0.0 for nm in variants}}
    for o in range(len(ids)):
        toks = S_he[[ids[o]], :a.n].to(a.device)
        hook.set(''); hook.new = {}
        tc = now(a.device)
        if a.forced:
            hT, s11, idx0, _ = rec_run(tm, cd, toks)
            sets0 = {v: torch.sort(ix, -1).values for v, ix in idx0.items() if v >= DG.KV_FIRST}
        else:
            hT, s11 = DG.kv_run(tm, cd, toks)
        sec['clean runs'] += now(a.device) - tc
        clean = dict(hook.new)
        for nm in variants:
            hook.set(nm); hook.old = clean
            tc = now(a.device)
            for it in range(a.iters):
                hook.new, hook.cnt = {}, {'k': [0, 0], 'v': [0, 0]}
                if a.forced:
                    h, _, idx, _ = rec_run(tm, cd, toks, s11)
                    flips[(nm, it)].append(float(torch.stack([(torch.sort(idx[v], -1).values != sets0[v]).any(-1) for v in sets0]).double().mean()))
                else:
                    h = DG.kv_run(tm, cd, toks, s11)[0]
                k, t = DG.klvec(tm, h, hT)
                for kind in 'kv':
                    esc[(nm, it)][kind] = [x + y for x, y in zip(esc[(nm, it)][kind], hook.cnt[kind])]
                kl[(nm, it)].append(k.reshape(1, -1)); t1[(nm, it)].append(t.reshape(1, -1))
                hook.old = dict(hook.new)
            if a.forced:                                 # the same iterations with the experts of the clean run: the part of the KL that does not go through the routers
                hook.old = clean
                for it in range(a.iters):
                    hook.new, hook.cnt = {}, {'k': [0, 0], 'v': [0, 0]}
                    klf[(nm, it)].append(DG.klvec(tm, rec_run(tm, cd, toks, s11, force=idx0)[0], hT)[0].reshape(1, -1))
                    hook.old = dict(hook.new)
            sec['variants'][nm] += now(a.device) - tc
        hook.set('')
        print(f'{a.split} {o + 1} of {len(ids)}: {(time.time() - t0) / 60:.1f} min', flush=True)
    for nm in variants:
        for it in range(a.iters):
            k, t = np.concatenate(kl[(nm, it)]), np.concatenate(t1[(nm, it)])
            per = k.mean(1)
            r = {'kl': round(float(k.mean()), 5), 'kl_se_seq': round(float(per.std(ddof=1) / np.sqrt(len(per))), 5) if len(per) > 1 else None,
                 'top1_agree': round(float(t.mean()), 4),
                 'kl_dom': {d: round(float(np.mean([per[j] for j in range(len(dom)) if dom[j] == d])), 5) for d in dict.fromkeys(dom)}}
            r.update({'esc_' + kind: round(n_ / tot_, 5) for kind, (n_, tot_) in esc[(nm, it)].items() if tot_})
            if a.forced:
                r.update({'kl_forced': float(f'{np.concatenate(klf[(nm, it)]).mean():.4e}'), 'changed_selections': round(float(np.mean(flips[(nm, it)])), 5)})
            res['eval'][f'{nm}/it{it + 1}'] = r
            print(json.dumps({'cfg': f'{nm}/it{it + 1}', **r}), flush=True)
    sec['total'] = time.time() - t0
    res['time_sec'] = {'load': round(sec['load'], 1), 'clean runs': round(sec['clean runs'], 1), 'variants': round(sum(sec['variants'].values()), 1),
                       'total': round(sec['total'], 1), 'per variant': {nm: round(v, 1) for nm, v in sec['variants'].items()},
                       'forwards': len(ids) * (1 + len(variants) * a.iters * (2 if a.forced else 1)), 'tokens per forward': a.n}
    json.dump(res, open(out_path, 'w'))
    np.savez_compressed(out_path.replace('.json', '.kl.npz'), **{f'{nm}_it{it + 1}': np.concatenate(v) for (nm, it), v in kl.items()})
    print('time by stage, s:', json.dumps({k_: v for k_, v in res['time_sec'].items() if k_ != 'per variant'}), flush=True)
    print('EVAL_DONE', out_path, f'{(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------ the floor: what any lossy history costs
class NoiseBank(DG.KVBank):
    """The history K / V of the loop slots of blocks 11 and 17 with Gaussian noise: per token and KV head, `amp` times the RMS of
    its vector. amp = (keys, values); None = the clean run; (0, 0) = the exact history through the bank path. only: the slots
    (layer, pass) that carry the noise (all of them when empty)."""
    amp, only = None, ()

    def __call__(self, i, ps, q, k, v):
        if i not in DG.KV_LAYERS:
            return None, None
        self.new[(i, ps)] = (k, v)
        if self.amp is None or (self.only and (i, ps) not in self.only):
            return None, None
        K, V = self.old[(i, ps)]

        def noisy(x, amp, salt):
            g = torch.Generator().manual_seed(7919 * i + 31 * ps + salt)
            return x.float() + torch.randn(x.shape, generator=g).to(x.device) * x.float().square().mean(-1, keepdim=True).sqrt() * amp
        return noisy(K, self.amp[0], 1), noisy(V, self.amp[1], 2)


@torch.no_grad()
def rec_run(tm, cd, toks, st0=None, force=None):
    """kv_run that keeps the selection of the experts of every visit -> final hidden, state before the first bank visit, {visit: idx};
    for the clean run (st0 is None) also the margins of the selection: score of the last selected expert minus the best one left out"""
    pos = torch.arange(toks.shape[1], device=toks.device)
    st, s11 = (DG.snap(st0), st0) if st0 is not None else (tm.begin(toks), None)
    idx, mar = {}, []
    for v in range(DG.KV_FIRST if st0 is not None else 0, DG.NV):
        if v == DG.KV_FIRST and st0 is None:
            s11 = DG.snap(st)
        tm.force, tm.record = force, {}
        tm.step(st, v, pos, cd)
        ix, _, flat = tm.record[v]
        idx[v] = ix
        if st0 is None and v >= DG.KV_FIRST:
            r = tm.routers[M.SCHED[v][0]]
            top = torch.topk(torch.sigmoid(torch.nn.functional.linear(flat.float(), r.weight)) + r.bias + r.mask, M.TOPK + 1, dim=-1).values
            mar.append((top[:, M.TOPK - 1] - top[:, M.TOPK]).cpu())
    tm.force = tm.record = None
    return tm.final_hidden(st), s11, idx, (torch.cat(mar).double() if mar else None)


def cmd_noise(a):
    """TRAIN sequences only. Per sequence: margins of the selection in the clean run; then KL to the clean run with noise of a
    relative amplitude on the history keys, values or both (the history of the clean run, first iteration), the selection free
    and (for both) forced to the clean one; and the same noise in one slot (layer, pass) at a time."""
    torch.set_num_threads(a.threads)
    out_path = os.path.join(T.WORK, f'kvnoise_{a.tag}.json')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    t0, dev = time.time(), a.device
    tm, cd = load_model(a)
    hook = NoiseBank(); tm.kv = hook
    S = T.seqs(types.SimpleNamespace(n=2048), 'train')
    ids = [int(x) for x in (a.val_ids or '155,85').split(',')]
    amps = [float(x) for x in a.amps.split(',')]
    sec = {'load': now(dev) - t0, 'clean runs': 0.0, 'noisy runs': 0.0}
    res = {'args': vars(a), 'rows': [], 'margins': []}
    print(f'loaded {sec["load"]:.0f}s; {len(ids)} train sequences x {a.n} tokens; amplitudes {amps}', flush=True)
    nrun = 0
    for sid in ids:
        toks = S[[sid], :a.n].to(dev)
        hook.amp, hook.only, hook.new = None, (), {}
        tc = now(dev)
        hT, s11, idx0, mar = rec_run(tm, cd, toks)
        sec['clean runs'] += now(dev) - tc
        hook.old = dict(hook.new)
        sets0 = {v: torch.sort(ix, -1).values for v, ix in idx0.items() if v >= DG.KV_FIRST}
        m = {'seq': sid, 'pairs': len(mar), 'median': round(float(mar.median()), 5),
             'share_below': {f'{t:g}': round(float((mar < t).double().mean()), 6) for t in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)}}
        res['margins'].append(m); print(json.dumps({'margins': m}), flush=True)

        def one(kind, amp, forced=False, only=()):
            nonlocal nrun
            hook.amp, hook.only, hook.new = (amp if 'k' in kind else 0.0, amp if 'v' in kind else 0.0), only, {}
            tc = now(dev)
            h, _, idx, _ = rec_run(tm, cd, toks, s11, force=idx0 if forced else None)
            kl, top1 = DG.klvec(tm, h, hT)
            sec['noisy runs'] += now(dev) - tc; nrun += 1
            fl = torch.stack([(torch.sort(idx[v], -1).values != sets0[v]).any(-1) for v in sets0])           # [visits, tokens]
            srt = np.sort(kl)
            row = {'seq': sid, 'noise_on': kind, 'amp': amp, 'forced': forced, 'slot': list(only[0]) if only else None,
                   'kl': float(f'{kl.mean():.4e}'), 'kl_median': float(f'{np.median(kl):.3e}'),
                   'kl_without_top1pc': float(f'{srt[:-max(1, len(srt) // 100)].sum() / len(srt):.4e}'), 'top1_agree': round(float(top1.mean()), 4),
                   'changed_selections': float(f'{fl.double().mean():.3e}'), 'positions_with_a_change': round(float(fl.any(0).double().mean()), 4)}
            res['rows'].append(row); print(json.dumps(row), flush=True)

        one('kv', 0.0)                                                       # the bank path itself: must be exactly zero
        for kind in ('kv', 'k', 'v'):
            for amp in amps:
                one(kind, amp)
                if kind == 'kv':
                    one(kind, amp, forced=True)
        for amp in [float(x) for x in a.slot_amp.split(',')]:                # where the noise hurts: one slot at a time
            for slot in [(i, p) for i in DG.KV_LAYERS for p in range(NP)]:
                one('kv', amp, only=(slot,))
        res['time_sec'] = {**{k_: round(v, 1) for k_, v in sec.items()}, 'total': round(time.time() - t0, 1), 'noisy forwards': nrun, 'tokens per forward': a.n}
        json.dump(res, open(out_path + '.tmp', 'w')); os.replace(out_path + '.tmp', out_path)
    print('time by stage, s:', json.dumps(res['time_sec']), flush=True)
    print('NOISE_DONE', out_path, f'{(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------ G8: what a stored error costs the routers
class LeafBank(DG.KVBank):
    """The clean history plus a leaf per loop slot of blocks 11 and 17 (zero in the run that is differentiated): the gradient with
    respect to the leaf is the gradient with respect to the K / V that later tokens read from the cache. When a checkpoint
    recomputes a visit the model no longer knows its pass and another leaf of the layer is added: the same numbers while the
    leaves are zero, and the graph of the recomputation is not the one that is differentiated."""

    def __init__(self):
        super().__init__()
        self.leaf, self.rms = {}, {}

    def __call__(self, i, ps, q, k, v):
        if i not in DG.KV_LAYERS:
            return None, None
        if (i, ps) not in self.leaf:
            self.leaf[(i, ps)] = (torch.zeros_like(k, requires_grad=True), torch.zeros_like(v, requires_grad=True))
            self.rms[(i, ps)] = (float(k.detach().float().square().mean().sqrt()), float(v.detach().float().square().mean().sqrt()))
        ek, ev = self.leaf[(i, ps)]
        return k + ek, v + ev


def cmd_sens(a):
    """TRAIN sequences only. The gap of a router is the score of the last selected expert minus the best one left out; a selection
    changes when its gap moves by its own size (`flip_needs_gap_shift`). Loss: the gaps of every visit from the first bank visit
    on and every token, with random signs. Its gradient with respect to the stored K / V of a slot, squared and averaged over the
    probes and tokens, is M [NP, NKV, HD, HD] per layer and kind: a stored error e of a token moves the gaps by e M e' in total, to
    the first order (`gap_energy_quadratic`, `probe_cross_moment`). The first --head tokens are left out of M (G6 keeps them exact).
    The first probe of every sequence is checked against a finite difference with the selection held.
    --what out (G9): the loss is the log-probability of one token per position sampled from the clean output distribution. The
    selection does not move under a gradient, so M is the Fisher metric of the output with the experts held: half of e M e' is
    the KL a stored error adds without any change of the experts (`score_mean_zero`, `score_second_moment`, `independent_scores_add`)."""
    torch.set_num_threads(a.threads)
    out_path = os.path.join(T.WORK, f'kvsens_{a.tag}.pt')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    t0, dev = time.time(), a.device
    tm, cd = load_model(a)
    hook = LeafBank(); tm.kv = hook
    S = T.seqs(types.SimpleNamespace(n=2048), 'train')
    ids = [int(x) for x in a.val_ids.split(',')]
    keep, gaps, sel = [True], [], []

    def gap_hook(r, inp, out):                       # the same operations in the forward run and when a checkpoint recomputes the visit
        top = torch.topk(torch.sigmoid(torch.nn.functional.linear(inp[0].float(), r.weight)) + r.bias + r.mask, M.TOPK + 1, dim=-1).values
        gap = top[:, M.TOPK - 1] - top[:, M.TOPK]
        if keep[0]:                                  # a recomputation must not keep its graph alive
            gaps.append(gap); sel.append(out[0].detach())
    handles = [r.register_forward_hook(gap_hook) for r in tm.routers]
    slots = [(i, p) for i in DG.KV_LAYERS for p in range(NP)]
    Mm = {(i, kind): torch.zeros(NP, NKV, HD, HD, dtype=torch.float64) for i in DG.KV_LAYERS for kind in 'kv'}
    prof = {(i, kind): torch.zeros(NP, a.n, dtype=torch.float64) for i in DG.KV_LAYERS for kind in 'kv'}
    sec = {'load': now(dev) - t0, 'forward': 0.0, 'backward': 0.0, 'check': 0.0}
    gen = torch.Generator().manual_seed(a.seed)
    pos = torch.arange(a.n, device=dev)
    nb, checks = 0, []
    print(f'loaded {sec["load"]:.0f}s; {len(ids)} train sequences x {a.n} tokens, {a.probes} probes each', flush=True)

    def tail(st, force=None):                        # visits from the first bank visit on -> the gaps of these visits
        n0 = len(gaps)
        tm.force = force
        for v in range(DG.KV_FIRST, DG.NV):
            tm.step(st, v, pos, cd, ckpt=True)
        tm.force = None
        return gaps[n0:], {DG.KV_FIRST + j: ix for j, ix in enumerate(sel[n0:])}

    def logp(st):                                    # [T, VOCAB] log-probabilities of the next token (--what out)
        return torch.log_softmax(tm.logits(tm.final_hidden(st)).reshape(-1, M.VOCAB), -1) if a.what == 'out' else None

    def scal(vis_, lp_):                             # the scalar of the current probe: signed gaps, or the log-probability of the sampled tokens
        return sum((s_ * g).sum() for s_, g in zip(sg, vis_)) if a.what == 'gaps' else lp_.gather(1, y).sum()

    for sid in ids:
        toks = S[[sid], :a.n].to(dev)
        hook.leaf, hook.rms = {}, {}
        gaps.clear(); sel.clear(); keep[0] = True
        tc = now(dev)
        st = tm.begin(toks)
        with torch.no_grad():
            for v in range(DG.KV_FIRST):
                tm.step(st, v, pos, cd)
        s11 = DG.snap(st)
        with torch.enable_grad():
            vis, idx0 = tail(st)
            lp = logp(st)
        keep[0] = False
        sec['forward'] += now(dev) - tc
        leaves = [t for s_ in slots for t in hook.leaf[s_]]
        for pr in range(a.probes):
            tc = now(dev)
            if a.what == 'gaps':
                sg = [(torch.randint(0, 2, g.shape, generator=gen) * 2 - 1).to(g) for g in vis]
            else:
                y = torch.multinomial(lp.detach().exp().cpu(), 1, generator=gen).to(dev)
            gr = torch.autograd.grad(scal(vis, lp), leaves, retain_graph=pr + 1 < a.probes)
            sec['backward'] += now(dev) - tc; nb += 1
            for j, (i, p) in enumerate(slots):
                for kind, g in (('k', gr[2 * j]), ('v', gr[2 * j + 1])):
                    g = g[0].double().cpu()                                                    # [T, NKV, HD]
                    prof[(i, kind)][p] += g.square().sum((1, 2))
                    Mm[(i, kind)][p] += torch.einsum('tga,tgb->gab', g[a.head:], g[a.head:])
        del vis, st, lp
        # ---- the last gradient against a central difference: relative step 1e-3 in every slot, the selection held
        tc = now(dev)
        dl = [torch.randn(t.shape, generator=gen).to(t) * 1e-3 * hook.rms[slots[j // 2]][j % 2] for j, t in enumerate(leaves)]
        pred, fd = float(sum((g * d_).sum() for g, d_ in zip(gr, dl))), 0.0
        with torch.no_grad():
            for sign in (1.0, -1.0):
                for t, d_ in zip(leaves, dl):
                    t.copy_(sign * d_)
                gaps.clear(); sel.clear(); keep[0] = True
                st2 = DG.snap(s11)
                vis2, _ = tail(st2, force=idx0)
                keep[0] = False
                fd += sign * float(scal(vis2, logp(st2))) / 2
        checks.append({'seq': sid, 'gradient': float(f'{pred:.4e}'), 'finite_difference': float(f'{fd:.4e}')})
        print(json.dumps(checks[-1]), flush=True)
        sec['check'] += now(dev) - tc
        del leaves, gr, s11, vis2, st2
        print(f'sequence {sid}: {(time.time() - t0) / 60:.1f} min', flush=True)
    for h_ in handles:
        h_.remove()
    cnt = nb * (a.n - a.head)
    out = {'M': {k_: v / cnt for k_, v in Mm.items()}, 'prof': {k_: v / nb for k_, v in prof.items()}, 'tokens': cnt, 'checks': checks, 'args': vars(a)}
    for (i, kind), v in out['M'].items():
        ev = torch.linalg.eigvalsh(v).flip(-1).clamp(min=0)                                     # [NP, NKV, HD]
        row = {'layer': i, 'kind': kind,
               'trace_by_pass': [float(f'{float(ev[p].sum(-1).mean()):.3e}') for p in range(NP)],          # mean over the KV heads
               'top8_share': [round(float((ev[p, :, :8].sum(-1) / ev[p].sum(-1)).mean()), 3) for p in range(NP)],
               'top32_share': [round(float((ev[p, :, :32].sum(-1) / ev[p].sum(-1)).mean()), 3) for p in range(NP)],
               'first_tokens_share': [round(float(out['prof'][(i, kind)][p, :a.head].sum() / out['prof'][(i, kind)][p].sum()), 3) for p in range(NP)]}
        print(json.dumps(row), flush=True)
    out['time_sec'] = {**{k_: round(v, 1) for k_, v in sec.items()}, 'total': round(time.time() - t0, 1), 'backward runs': nb, 'tokens per run': a.n}
    torch.save(out, out_path + '.tmp'); os.replace(out_path + '.tmp', out_path)
    print('time by stage, s:', json.dumps(out['time_sec']), flush=True)
    print('SENS_DONE', out_path, f'{(time.time() - t0) / 60:.1f} min', flush=True)


def main():
    ap = argparse.ArgumentParser(prog='kv_refit.py')
    ap.add_argument('cmd', choices=['dump', 'fit', 'eval', 'noise', 'sens'])
    ap.add_argument('--tag', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--gguf', default=M.GGUF_REF)
    ap.add_argument('--n', type=int, default=1024, help='tokens per sequence'); ap.add_argument('--seqs', type=int, default=12, help='train sequences of the dump')
    ap.add_argument('--att-every', type=int, default=1, help='dump: keep the attention of every N-th sequence only')
    ap.add_argument('--dump', default='', help='fit: tag of the dump (default: --tag)'); ap.add_argument('--val-ids', default='', help='fit: train sequences of the proxies')
    ap.add_argument('--fit-seqs', type=int, default=0, help='fit: number of dumped sequences of the PCA (0 = all but the validation ones)')
    ap.add_argument('--stat-seqs', type=int, default=0, help='fit: sequences of the value statistics (0 = all with attention)')
    ap.add_argument('--k-seqs', type=int, default=12, help='fit: sequences of the key refit'); ap.add_argument('--no-out', action='store_true')
    ap.add_argument('--ranks', default='128,256'); ap.add_argument('--v-iters', type=int, default=60); ap.add_argument('--k-iters', type=int, default=40)
    ap.add_argument('--window', type=int, default=128, help='G3: the last W tokens are read exactly (proxies)')
    ap.add_argument('--bits', default='', help='fit, G4: budgets of bits per token and KV head, e.g. 544,1088,2176 (1088 = one q8_0 slot)')
    ap.add_argument('--qmax', type=int, default=8, help='fit, G4: most bits of one component (up to 12)')
    ap.add_argument('--caps', default='', help='fit, G4: also allocations over the first N components only, e.g. 192,256 (forms c192, c256)')
    ap.add_argument('--esc', default='', help='fit, G5: per mille of the tokens that keep exact slots (the worst entries), e.g. 5,20 (forms e5, e20)')
    ap.add_argument('--head', type=int, default=0, help='fit, G6: proxies also with the first N tokens read exactly (eval: option h<N> of a variant)')
    ap.add_argument('--amps', default='1e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1', help='noise: relative amplitudes')
    ap.add_argument('--slot-amp', default='0.03', help='noise: amplitudes of the runs with one noisy slot (layer, pass)')
    ap.add_argument('--pass-w', default='', help='fit, G7: weights rho, 1, 1 / rho of the passes, e.g. 2,4,8,16 (forms tw2, tw4, ...)')
    ap.add_argument('--metric', default='', help='fit, G8 / G9: files of `sens` (one of the gaps, one of --what out, or both, comma-separated); '
                    'forms rt, rm<reg> (router metric) and ot, om<reg> (output metric)')
    ap.add_argument('--mix', default='', help='fit, G9: forms cm<lam> in the metric (output metric) / 2 + lam (router metric), e.g. 0.14,0.42')
    ap.add_argument('--metric-reg', default='0.03,0.3', help='fit, G8: share of the metric of the fit mixed into the router metric (forms rm0.03, rm0.3)')
    ap.add_argument('--joint', action='store_true', help='fit, G10: also one bank for all KV heads of a layer: forms jt (the metric of the fit) '
                    'and jc<lam> (the mixed metric of G9, with --mix); in --forms they are listed by name')
    ap.add_argument('--forms', default='', help='fit: only these codes get tables and proxies, e.g. tc,rt,rm0.3 (default: all)')
    ap.add_argument('--probes', type=int, default=2, help='sens: random-sign sums of the router gaps per sequence'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--what', default='gaps', choices=['gaps', 'out'], help='sens: the metric of the router gaps (G8) or of the output with the experts held (G9)')
    ap.add_argument('--split', default='held', choices=['held', 'train'], help='eval: held (the measurement) or train sequences (choices between variants)')
    ap.add_argument('--maps', default='', help='eval: file of the fit'); ap.add_argument('--variants', default='m:K128pca:V128pca,m:K256pca:V256pca')
    ap.add_argument('--forced', action='store_true', help='eval: each variant also with the experts of the clean run (kl_forced: the part of the KL '
                    'that does not go through the routers) and the share of changed selections')
    ap.add_argument('--held', default='1,4,7,10,13,15,18,20,22', help='eval: sequences of the split (held: en 0-8, code 9-16, ru 17-22; with --n 4096 pieces of two: en 0-3, code 5-7, ru 9-10)'); ap.add_argument('--iters', type=int, default=2)
    a = ap.parse_args()
    {'dump': cmd_dump, 'fit': cmd_fit, 'eval': cmd_eval, 'noise': cmd_noise, 'sens': cmd_sens}[a.cmd](a)


if __name__ == '__main__':
    main()

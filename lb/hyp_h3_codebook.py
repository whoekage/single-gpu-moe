# H3 (papers/hyp/H3_codebook_geometry.md): geometry of the expert codebooks at a fixed rate.
#   measure  CPU only, reads the teacher GGUF and the runtime tables, writes JSON lines (--out). Nothing in the project is modified.
#   build    writes a NEW codebook-student state (never the --vq-from file itself) where the tensors of --spec are encoded anew with
#            a sign-folded table (8 sign bits + abs-table index per 8 weights) or a bitshift trellis; the file goes through the
#            existing VQCodec, so `ink_train.py vq --vq-from NEW --vq-spec ... --vq-held` and `e2e --student-vq NEW` work unchanged.
# Threads: --threads (default 8). Row scale is the least-squares one, as in ink_model.vq_encode.
import os, sys, json, math, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_model as M

ROOT = M.ROOT
CONST = os.path.join(ROOT, 'llama.cpp', 'gguf-py', 'gguf', 'vq_tables.npz')


def say(fh, **kw):
    s = json.dumps(kw, ensure_ascii=False)
    print(s, flush=True)
    if fh:
        fh.write(s + '\n'); fh.flush()


def db(x):
    return round(10 * math.log10(x), 3)


# ---------------------------------------------------------------- data
def rows_sample(src, picks, nrows, rng):
    """picks: [(block, expert)] -> list of (name, row-normalised rows [nrows, C]); both matrices of every expert."""
    out = []
    for l in sorted({p[0] for p in picks}):
        src.prepare(l)
        for e in [p[1] for p in picks if p[0] == l]:
            for w, W in zip(('gu', 'dn'), src.weights(l, e)):
                r = torch.from_numpy(np.sort(rng.choice(W.shape[0], size=min(nrows, W.shape[0]), replace=False)))
                X = W[r].float()
                out.append((f'{l}_{e}_{w}', X / X.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)))
        src.release(l)
    return out


def ls_err(X, Q):
    """Rows X, reproductions Q (same shape) -> (squared error with the least-squares row scale, squared norm)."""
    s = (X * Q).sum(1) / Q.square().sum(1).clamp_min(1e-12)
    return float((X - Q * s[:, None]).square().sum()), float(X.square().sum())


def table_q(X, cb):
    d = cb.shape[1]
    return cb[M.vq_assign(X.reshape(-1, d), cb)].view_as(X)


def fold_q(X, cb):                    # sign-folded table: nearest of {sign pattern * cb[i]} = sign(x) * nearest(|x|, cb), cb >= 0
    d = cb.shape[1]
    V = X.reshape(-1, d)
    return (cb[M.vq_assign(V.abs(), cb)] * torch.where(V < 0, -1.0, 1.0)).view_as(X)


def eval_set(mats, fn):
    se = sn = 0.0
    for _, X in mats:
        a, b = ls_err(X, fn(X)); se += a; sn += b
    return se / sn


def kmeans(X, K, iters, seed=0, log=None):
    g = torch.Generator().manual_seed(seed)
    cb = X[torch.randperm(X.shape[0], generator=g)[:K]].clone()
    for it in range(iters):
        a = M.vq_assign(X, cb)
        n = torch.bincount(a, minlength=K).float()
        cb = torch.zeros_like(cb).index_add_(0, a, X) / n.clamp_min(1)[:, None]
        dead = (n == 0).nonzero()[:, 0]
        if len(dead):
            cb[dead] = X[torch.randint(0, X.shape[0], (len(dead),), generator=g)]
        if log and (it % 5 == 4 or it == iters - 1):
            log(it + 1, float((X - cb[M.vq_assign(X, cb)]).square().mean()))
    return cb


# ---------------------------------------------------------------- lattices, formulas
def lattice_ball(n, maxnorm2, half):
    """Points of Z^n (half False) or (Z + 1/2)^n (half True) with squared norm <= maxnorm2, as int8 in units of 1/2."""
    vals = np.arange(-2 * int(math.isqrt(maxnorm2)) - 2, 2 * int(math.isqrt(maxnorm2)) + 3)
    vals = vals[(vals % 2 == (1 if half else 0))]
    pts, nrm = np.zeros((1, 0), np.int8), np.zeros(1, np.int32)
    for _ in range(n):
        p2 = np.repeat(pts, len(vals), 0); v = np.tile(vals, len(pts)); q = np.repeat(nrm, len(vals)) + v * v
        keep = q <= 4 * maxnorm2
        pts, nrm = np.concatenate([p2[keep], v[keep, None].astype(np.int8)], 1), q[keep]
    return pts, nrm


def dn_ball(n, K, e8=False):
    """K points of smallest norm of D_n (even coordinate sum) or of E8 = D8 u (D8 + 1/2); float, unit = lattice unit; ties cut at random."""
    m = 2
    while True:
        P, q = lattice_ball(n, m, False)
        keep = (P.astype(np.int32).sum(1) // 2) % 2 == 0
        P, q = P[keep], q[keep]
        if e8:
            H, qh = lattice_ball(n, m, True)
            keep = (H.astype(np.int32).sum(1) // 2) % 2 == 0
            P, q = np.concatenate([P, H[keep]]), np.concatenate([q, qh[keep]])
        if len(P) >= K and (q <= 4 * (m - 2)).sum() >= K:      # every shell below the cut is complete
            break
        m += 2
    o = np.lexsort((np.random.default_rng(0).random(len(q)), q))[:K]
    return torch.from_numpy(P[o].astype(np.float32) / 2)


def best_scale(mats, cb, grid):
    best = (9.0, 0.0)
    for a in grid:
        e = eval_set(mats, lambda X: table_q(X, cb * a))
        best = min(best, (e, a))
    return best


def G_sphere(n):
    return math.gamma(n / 2 + 1) ** (2 / n) / ((n + 2) * math.pi)


def zador(n, G, R):                   # fixed-rate optimal VQ of an iid unit Gaussian, high-resolution: D = G 2 pi ((n+2)/n)^((n+2)/2) 2^-2R
    return G * 2 * math.pi * ((n + 2) / n) ** ((n + 2) / 2) * 4.0 ** (-R)


# ---------------------------------------------------------------- bitshift trellis (QTIP, arXiv:2406.11235, section 3)
def trellis_lut(L, V, seed=1, std=1.0, int8=True):
    g = torch.Generator().manual_seed(seed)
    lut = torch.randn(1 << L, V, generator=g) * std
    return (lut * 32).round().clamp(-127, 127) / 32 if int8 else lut


@torch.no_grad()
def trellis_q(X, lut, L, s, bs=32, tail=0):
    """Viterbi over the bitshift trellis: state = L bits, every step shifts in s new bits and emits lut[state] (V weights).
    X [B, T] rows, T divisible by V. The start state is free (L bits for the first step), no tail-biting: rate = (L + s (T/V - 1)) / T.
    tail = T_blk > 0: every T_blk consecutive weights are a tail-biting sequence of their own (QTIP algorithm 4: Viterbi on the
    sequence rotated by half, the L - s bits it uses at the seam become the start / end overlap), rate = s / V exactly.
    Returns the reproductions [B, T]."""
    if tail:
        Xb = X.reshape(-1, tail)
        h = (tail // lut.shape[1] // 2) * lut.shape[1]
        _, st = _viterbi(Xb.roll(h, 1), lut, L, s, bs * (X.shape[1] // tail))
        ov = st[:, h // lut.shape[1]] >> s                      # the L - s bits that precede original position 0
        return _viterbi(Xb, lut, L, s, bs * (X.shape[1] // tail), ov)[0].view_as(X)
    return _viterbi(X, lut, L, s, bs)[0]


@torch.no_grad()
def _viterbi(X, lut, L, s, bs, ov=None):
    """-> (reproductions [B, T], states long [B, T / V]). ov [B]: the first state must have these top L - s bits and the last
    state these low L - s bits (tail-biting)."""
    N, V = lut.shape
    low = N >> s
    l2 = lut.square().sum(1)
    dv = X.device
    out, sts = torch.empty_like(X), torch.empty(X.shape[0], X.shape[1] // V, dtype=torch.long, device=dv)
    ar = torch.arange(N, device=dv)
    for o in range(0, X.shape[0], bs):
        x = X[o:o + bs].reshape(-1, X.shape[1] // V, V)
        B, T = x.shape[:2]
        bp = torch.empty(T, B, low, dtype=torch.uint8 if s <= 8 else torch.int16, device=dv)
        cost = None
        for t in range(T):
            d = l2[None] - 2 * (x[:, t] @ lut.t())
            if cost is not None:                      # predecessors of state' are (h << (L - s)) | (state' >> s), h = 0 .. 2^s - 1
                m, bp[t] = cost.view(B, 1 << s, low).min(1)
                d += m.repeat_interleave(1 << s, 1)
            elif ov is not None:
                d = d.masked_fill((ar >> s)[None] != ov[o:o + bs, None], float('inf'))
            cost = d
        if ov is not None:
            cost = cost.masked_fill((ar & (low - 1))[None] != ov[o:o + bs, None], float('inf'))
        st = cost.argmin(1)
        q = torch.empty(B, T, V, device=dv)
        for t in range(T - 1, -1, -1):
            q[:, t] = lut[st]; sts[o:o + bs, t] = st
            if t:
                lo = st >> s
                st = ((bp[t].gather(1, lo[:, None])[:, 0].long() & 0xFFFF) << (L - s)) | lo
        out[o:o + bs] = q.view(B, -1)
    return out, sts


# ---------------------------------------------------------------- measure
def measure(args):
    torch.set_num_threads(args.threads)
    fh = open(args.out, 'a', encoding='utf-8') if args.out else None
    rng = np.random.default_rng(args.seed)
    only = set(args.only.split(',')) if args.only else None
    want = lambda k: only is None or k in only
    src = M.PackedGGUF(args.gguf, layers=range(M.NL), device='cpu', dtype=torch.float32, resident=[])
    test = rows_sample(src, [(1, 5), (9, 40), (9, 77), (14, 100), (21, 13), (21, 90)], args.test_rows, rng)
    tw = sum(X.numel() for _, X in test)
    say(fh, part='sample', test_matrices=len(test), test_weights=tw, gguf=os.path.basename(args.gguf))
    z = np.load(CONST)
    const = {k: torch.from_numpy(z[k].astype(np.float32) / 32) for k in z.files}
    shannon = lambda R: 4.0 ** (-R)

    if want('source'):                # shape of the source: is the row-normalised weight an iid unit Gaussian?
        Xa = torch.cat([X.flatten() for _, X in test])
        kurt = float((Xa ** 4).mean() / Xa.square().mean() ** 2)
        lag = float((torch.cat([(X[:, 1:] * X[:, :-1]).flatten() for _, X in test])).mean())
        r8 = torch.cat([X.reshape(-1, 8).square().sum(1) for _, X in test])
        say(fh, part='source', kurtosis=round(kurt, 4), lag1_corr=round(lag, 5), frac_abs_gt3=round(float((Xa.abs() > 3).float().mean()), 5),
            gauss_frac_abs_gt3=0.0027, r2_8d_var=round(float(r8.var()), 3), gauss_r2_8d_var=16.0,
            distinct_values_per_row_median=int(np.median([len(torch.unique(X[i])) for _, X in test[:4] for i in range(8)])))
        for l, e in ((3, 17), (12, 60), (20, 99)):      # column structure of whole matrices (AM / GM of the column variances after the row scale)
            src.prepare(l)
            for w, W in zip(('gu', 'dn'), src.weights(l, e)):
                Wn = W.float() / W.float().square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
                v = Wn.square().mean(0)
                rv = W.float().square().mean(1)
                Wc = Wn / v.sqrt()[None]
                Wc = Wc / Wc.square().mean(1, keepdim=True).sqrt()
                e0 = ls_err(Wn[:256], table_q(Wn[:256], const['vq4_8']))
                Qc = table_q(Wc[:256], const['vq4_8'])
                sc = (Wc[:256] * Qc).sum(1) / Qc.square().sum(1)
                e1 = float(((Wc[:256] - Qc * sc[:, None]) * v.sqrt()[None]).square().sum()) / float((Wc[:256] * v.sqrt()[None]).square().sum())
                say(fh, part='columns', tensor=f'{l}_{e}_{w}', col_var_am_gm=round(float(v.mean() / v.log().mean().exp()), 4),
                    col_var_p1_p99=[round(float(v.kthvalue(max(1, len(v) // 100)).values), 3), round(float(v.kthvalue(len(v) - len(v) // 100).values), 3)],
                    row_var_am_gm=round(float(rv.mean() / rv.log().mean().exp()), 4),
                    vq4_8_err_row_scale=round(e0[0] / e0[1], 5), vq4_8_err_row_col_scale=round(e1, 5))
            src.release(l)

    if want('current'):               # the runtime tables on the real weights and on Gaussian noise; gaps; error distribution
        gen = torch.Generator().manual_seed(5)
        for name, cb in const.items():
            n, K = cb.shape[1], cb.shape[0]
            R = math.log2(K) / n
            D = eval_set(test, lambda X: table_q(X, cb))
            Gs = torch.randn(1 << 19, n, generator=gen)
            Dg = float((Gs - cb[M.vq_assign(Gs, cb)]).square().mean())
            per = {}
            for nm, X in test:
                a, b = ls_err(X, table_q(X, cb)); per.setdefault(nm.split('_')[2], []).append(a / b)
            # error anatomy on the pooled vectors (table scale, no row scale: the centroid condition holds for the table itself)
            V = torch.cat([X.reshape(-1, n) for _, X in test])[:2_000_000]
            E = V - cb[M.vq_assign(V, cb)]
            r2, e2 = V.square().sum(1), E.square().sum(1)
            o = r2.argsort(); dec = [round(float(c.sum() / e2.sum()), 4) for c in e2[o].chunk(10)]
            say(fh, part='current', table=name, dim=n, K=K, rate=R, mse_real=round(D, 5), mse_gauss=round(Dg, 5), shannon=shannon(R),
                gap_db_real=db(D / shannon(R)), gap_db_gauss=db(Dg / shannon(R)),
                zador_best_lattice=round(zador(n, {4: 0.076603, 8: 0.071682}[n], R), 5), zador_sphere_bound=round(zador(n, G_sphere(n), R), 5),
                G_eff=round(D / (2 * math.pi * ((n + 2) / n) ** ((n + 2) / 2) * shannon(R)), 5), G_lattice={4: 0.076603, 8: 0.071682}[n], G_sphere=round(G_sphere(n), 5),
                mse_gu=round(float(np.mean(per['gu'])), 5), mse_dn=round(float(np.mean(per['dn'])), 5),
                err_kurtosis=round(float((E ** 4).mean() / E.square().mean() ** 2), 3), err_weight_corr=round(float((E * V).sum() / (E.norm() * V.norm())), 4),
                vec_err_quantiles_50_90_99_999=[round(float(torch.quantile(e2[:1_000_000] / n, q)), 4) for q in (0.5, 0.9, 0.99, 0.999)],
                mse_share_by_radius_decile=dec, top_decile_mean_r2=round(float(r2[o][-len(o) // 10:].mean()), 2))

    if want('ref'):                   # references at the same rates: scalar, lattices cut by a ball, formulas for 16 and 24 dimensions
        Xa = torch.cat([X.flatten() for _, X in test])[:4_000_000, None]
        for K in (3, 4, 6, 8):
            cb = kmeans(Xa[:1_000_000], K, 40)
            say(fh, part='ref', code=f'scalar Lloyd-Max K {K}', dim=1, rate=round(math.log2(K), 3), mse_real=round(eval_set(test, lambda X: table_q(X, cb)), 5),
                gap_db=db(eval_set(test, lambda X: table_q(X, cb)) / shannon(math.log2(K))))
        sub = [(nm, X[:max(8, args.test_rows // 4)]) for nm, X in test]
        for n, K, e8 in ((4, 256, False), (4, 1024, False), (8, 4096, True), (8, 65536, True), (8, 1 << 20, True)):
            t0 = time.time()
            cb = dn_ball(n, K, e8)
            r0 = math.sqrt(n) / cb.norm(dim=1).max()
            use = sub if K > 65536 else test
            D, a = best_scale(use[:4], cb, [float(r0 * f) for f in np.linspace(1.0, 2.2, 13)])
            D = eval_set(use, lambda X: table_q(X, cb * a))
            R = math.log2(K) / n
            say(fh, part='ref', code=('E8' if e8 else f'D{n}') + ' ball cut', dim=n, K=K, rate=R, mse_real=round(D, 5), gap_db=db(D / shannon(R)), sec=round(time.time() - t0))
        for n, G, nm in ((16, 0.068298, 'Barnes-Wall 16'), (24, 0.065771, 'Leech 24')):      # not measured here: the high-resolution formula only
            say(fh, part='ref', code=nm + ' (Zador formula, not measured)', dim=n, zador_gap_db=db(zador(n, G, 2.0) * 16), zador_sphere_gap_db=db(zador(n, G_sphere(n), 2.0) * 16))

    if want('trellis'):
        rows = torch.cat([X[:args.trellis_rows] for nm, X in test if nm.endswith('gu')][:4])
        jobs = [(12, 1, 2, 0), (16, 1, 2, 0), (16, 2, 5, 0), (16, 4, 9, 0), (16, 2, 3, 0), (16, 1, 3, 0)]
        if args.jobs:
            jobs = [tuple(int(x) for x in (j + '.0').split('.')[:4]) for j in args.jobs.split(',')]
        for L, V, s, tail in jobs:
            t0 = time.time()
            R = s / V
            lut = trellis_lut(L, V, std=math.sqrt(1 - shannon(R)))
            Q = trellis_q(rows, lut, L, s, bs=args.trellis_bs, tail=tail)
            a, b = ls_err(rows, Q)
            Er = rows - Q * ((rows * Q).sum(1) / Q.square().sum(1))[:, None]
            T = rows.shape[1]
            Rt = (L + s * (T // V - 1)) / T
            say(fh, part='trellis', L=L, V=V, bits_per_step=s, tail_biting_block=tail, rate_nominal=R, rate_open_row=round(Rt, 4), rate_tail_256=round((L - s + s * 256 / V) / 256, 4),
                weights=rows.numel(), mse_real=round(a / b, 5), err_kurtosis=round(float((Er ** 4).mean() / Er.square().mean() ** 2), 3),
                err_abs_gt_1=round(float((Er.abs() > 1).float().mean()), 6), gap_db=db(a / b / shannon(R)), gap_db_at_open_rate=db(a / b / shannon(Rt)),
                sec=round(time.time() - t0), viterbi_weights_per_sec=round(rows.numel() / (time.time() - t0)))

    if want('kmeans'):                # tables that a lookup runtime can hold: more dimensions at the same rate
        train = rows_sample(src, [(3, 9), (3, 70), (7, 3), (7, 111), (12, 30), (12, 64), (16, 8), (16, 120), (19, 50), (19, 99), (23, 1), (23, 77)], args.train_rows, rng)
        say(fh, part='kmeans', train_weights=sum(X.numel() for _, X in train))
        jobs = [('table', 4, 256, 2.0), ('table', 4, 1024, 2.5), ('table', 8, 4096, 1.5), ('fold', 8, 16, 1.5), ('fold', 8, 256, 2.0), ('fold', 8, 1024, 2.25),
                ('fold', 8, 4096, 2.5), ('fold', 8, 65536, 3.0), ('table', 8, 65536, 2.0), ('fold', 16, 256, 1.5), ('fold', 16, 4096, 1.75), ('fold', 16, 65536, 2.0)]
        if args.jobs:
            jobs = [j for j in jobs if f'{j[0]}{j[1]}x{j[2]}' in args.jobs.split(',')]
        for kind, n, K, R in jobs:
            t0 = time.time()
            V = torch.cat([X.reshape(-1, n) for _, X in train])
            if kind == 'fold':
                V = V.abs()
            V = V[torch.randperm(V.shape[0], generator=torch.Generator().manual_seed(1))[:max(200_000, min(V.shape[0], args.per_k * K))]]
            cb = kmeans(V, K, args.iters, log=None if K >= 65536 else lambda it, m: print(f'  {kind} {n}x{K} it {it} train mse {m:.5f} {time.time() - t0:.0f}s', flush=True))
            cb8 = (cb * 32).round().clamp(-127, 127) / 32
            fn = fold_q if kind == 'fold' else table_q
            D, D8 = eval_set(test, lambda X: fn(X, cb)), eval_set(test, lambda X: fn(X, cb8))
            say(fh, part='kmeans', code=('8 signs+' if kind == 'fold' and n == 8 else '16 signs+' if kind == 'fold' else '') + f'table {n}x{K}', kind=kind, dim=n, K=K, rate=R,
                table_bytes=K * n, mse_real=round(D, 5), mse_real_int8=round(D8, 5), gap_db=db(D8 / shannon(R)), train_vectors=V.shape[0], sec=round(time.time() - t0))
            if args.save_tables:
                os.makedirs(args.save_tables, exist_ok=True)
                torch.save(cb8, os.path.join(args.save_tables, f'{kind}{n}x{K}.pt'))


# ---------------------------------------------------------------- build (GPU experiment; the lock gpu.busy is the caller's job)
def build(args):
    torch.set_num_threads(args.threads)
    assert args.out and os.path.abspath(args.out) != os.path.abspath(args.vq_from) and not os.path.exists(args.out), 'refuse to overwrite: give a new --out'
    dev = args.device
    st = torch.load(args.vq_from, weights_only=False)
    layers, which = M_range(args.spec.split(':')[0].rstrip('gd')), ('gu',) if args.spec.split(':')[0].endswith('g') else ('dn',) if args.spec.split(':')[0].endswith('d') else ('gu', 'dn')
    code = args.spec.split(':')[1]
    src = M.PackedGGUF(args.gguf, layers=layers, device=dev, dtype=torch.float32, resident=[])
    if code.startswith('fold'):       # fold8x256 = 8 signs + 256 abs patterns: explicit table of 65536 words for VQCodec
        cb = torch.load(args.table).float()
        n, Ka = cb.shape[1], cb.shape[0]
        assert n == 8 and Ka * 256 <= 65536, 'VQCodec holds 16-bit indices: 8 signs + at most 256 abs patterns (wider ones need a codec of their own)'
        sg = torch.tensor([[1.0 if (i >> j) & 1 == 0 else -1.0 for j in range(n)] for i in range(256)])
        name, tab = 'h3_' + code.replace('.', '_'), (sg[:, None] * cb[None]).reshape(-1, n)          # index = sign bits * Ka + abs index
    else:                             # trellisL.V.s: the dense reproduction takes values of an int8 LUT -> a dim-1 table of its distinct values
        L, V, s, tail = (int(x) for x in (code[len('trellis'):] + '.0').split('.')[:4])
        lut = trellis_lut(L, V, std=math.sqrt(1 - 4.0 ** (-s / V))).to(dev)
        vals = torch.unique(lut)
        assert len(vals) <= 256
        name, tab = 'h3_' + code.replace('.', '_'), vals[:, None].cpu()
    st['cb'][name] = tab
    tot_e = tot_n = 0.0
    for l in layers:
        t0 = time.time()
        src.prepare(l)
        for j, w in enumerate(('gu', 'dn')):
            if w not in which:
                continue
            ix, sc = [], []
            for e in range(args.experts or M.NE):          # --experts < 128: self-test only, the file is not a full student
                W = src.weights(l, e)[j].to(dev)
                if code.startswith('fold'):
                    a, s_, e2, n2 = M.vq_encode(W, tab.to(dev))
                else:
                    X, _ = M.vq_vectors(W, W.shape[1])
                    Q = trellis_q(X.view_as(W), lut, L, s, bs=args.trellis_bs, tail=tail)
                    a = torch.bucketize(Q, vals.to(dev))
                    s_ = ((W * Q).sum(1) / Q.square().sum(1).clamp_min(1e-12))[:, None]
                    e2, n2 = float((W - Q * s_).square().sum()), float(W.square().sum())
                ix.append(a.to(torch.uint8 if len(tab) <= 256 else torch.int16).cpu()); sc.append(s_.cpu()); tot_e += e2; tot_n += n2
            k = f'{l}_{w}'
            st['idx'][k], st['s'][k], st['key'][k] = torch.stack(ix), torch.stack(sc), name
            st.setdefault('type', {})[k] = name
        src.release(l)
        print(json.dumps({'layer': l, 'code': code, 'rel_err_so_far': round(tot_e / tot_n, 5), 'sec': round(time.time() - t0)}), flush=True)
    torch.save(st, args.out + '.tmp'); os.replace(args.out + '.tmp', args.out)
    print(json.dumps({'out': args.out, 'rel_err': round(tot_e / tot_n, 5)}), flush=True)


def M_range(s):
    a, _, b = s.partition('-')
    return list(range(int(a), int(b or a) + 1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['measure', 'build'])
    ap.add_argument('--gguf', default=M.GGUF_REF); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--out', default=''); ap.add_argument('--only', default='', help='measure: source,current,ref,kmeans,trellis')
    ap.add_argument('--jobs', default='', help='measure: e.g. fold8x256,table8x65536 or 16.1.2 / 12.1.2.128 (L.V.s[.tail-biting block])')
    ap.add_argument('--test-rows', type=int, default=192); ap.add_argument('--train-rows', type=int, default=768); ap.add_argument('--iters', type=int, default=25); ap.add_argument('--per-k', type=int, default=48, help='measure kmeans: training vectors per codeword')
    ap.add_argument('--trellis-rows', type=int, default=16); ap.add_argument('--trellis-bs', type=int, default=32)
    ap.add_argument('--save-tables', default='', help='measure kmeans: directory for the int8-rounded tables (new files)')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--vq-from', default=''); ap.add_argument('--table', default='')
    ap.add_argument('--experts', type=int, default=0, help='build: self-test on the first N experts')
    ap.add_argument('--spec', default='', help="build: '4-5:fold8x256' or '4-5g:trellis12.1.2.128' (L.V.s[.tail-biting block])")
    a = ap.parse_args()
    {'measure': measure, 'build': build}[a.cmd](a)

# H2 (papers/hyp/H2_bit_allocation.md): bit allocation of the expert tensors under the 8.0 GB budget of 2026-11-24 (current size bound: GOAL.md). CPU only, numpy only.
#   python3 lb/ink_alloc.py prior                      # fits of the saved held measurements, bounds, predictions of the probes
#   python3 lb/ink_alloc.py probes [inkref/slot4_probe.log] [--units 112] [--dom max]
#                                                      # measured probes -> sensitivity per MiB -> knapsack -> --vq-spec of the candidate
#   python3 lb/ink_alloc.py ladder [inkref/slot4_probe.log] [--gb 9,10] [--menu now,vq3,vq35,trellis] [--outq4 0,1]
#                                                      # H2 section 11: budgets above 8 GB, types above 2.5 bpw (measured D on the real weights),
#                                                      # exact knapsack per tensor, predicted held / stand KL and bit-equivalents
# Model: KL = phi(sum_b A_b * Dbar_b), Dbar_b = mean over the tensors of band b of share_m * D(R); D(R) = relative squared weight
# error of the codec at R bits per weight (measured, RUNTIME.md). Cost unit = one down tensor moved by 0.5 bpw = 21 233 664 bytes;
# a gate_up tensor costs 2 units. V2 (0-5: 2.0, 6-17: 2.5, 18-23: 2.0) = 108 units above "all 1.5".
import sys, json, re, itertools, math
import numpy as np

D = {1.5: 0.171, 2.0: 0.098, 2.5: 0.0505, 3.0: 0.0278}       # VQ8_12, VQ4_8, VQ4_10 (RUNTIME.md), 4x4096 k-means (from the P1 row: 0.0987 * 24 - 6 * 0.171 - 12 * 0.098) / 6
KIND = {1.5: '8x4096', 2.0: '4x256', 2.5: '4x1024', 3.0: '4x4096'}
RATE = {v: k for k, v in KIND.items()}
BANDS = (('0-5', range(0, 6)), ('6-17', range(6, 18)), ('18-23', range(18, 24)))
UNIT = 128 * 2304 * 1152 // 16                                # bytes of 0.5 bpw of one down tensor
N_EXP = 24 * 128 * 2304 * 3456                                # expert weights
FILE_V2, EXP_V2 = 7_987_340_384, 6_879_535_104               # gg/vq_V2c.gguf, bytes of its 48 expert tensors (gguf-py)
# held KL of the untrained codebook students, PyTorch, 9 x 2048 (RUNTIME.md, table "Замеры кодовых студентов"): rates of the bands, mean, en, code, ru
HELD = {'V1': ((2.0, 2.0, 2.0), 0.1508, 0.170, 0.075, 0.207), 'V2': ((2.0, 2.5, 2.0), 0.0987, 0.111, 0.050, 0.135),
        'V3': ((1.5, 2.5, 2.0), 0.1329, 0.146, 0.060, 0.193), "V3'": ((2.0, 2.5, 1.5), 0.1652, 0.185, 0.075, 0.235),
        'P1': ((1.5, 2.0, 3.0), 0.1439, 0.159, 0.069, 0.204), 'P2': ((1.5, (2.0, 2.5), 2.5), 0.1289, 0.145, 0.056, 0.185),
        'A15': ((1.5, 1.5, 1.5), 0.4624, 0.488, 0.220, 0.679),
        # probes of 2026-11-24 06:27 (inkref/slot4_probe.log; base reproduced V2: 0.09867)
        'T25': ((2.0, 2.5, 2.5), 0.06845, 0.07674, 0.03713, 0.09148), 'D25': ((2.5, 2.5, 2.5), 0.05961, 0.06707, 0.03379, 0.07797)}
STAND_V2C = {'code': 0.0722, 'ru': 0.1004, 'en': 0.0874}      # eval/FRONTIER.md, vq-V2c-linux
COL = {'all': 1, 'en': 2, 'code': 3, 'ru': 4}


def dbar(r):
    return float(np.mean([D[x] for x in r])) if isinstance(r, tuple) else D[r]


def nnls3(X, y):
    best = None
    for mask in itertools.product((0, 1), repeat=X.shape[1]):
        idx = [i for i, m in enumerate(mask) if m]
        a = np.zeros(X.shape[1])
        if idx:
            a[idx] = np.linalg.lstsq(X[:, idx], y, rcond=None)[0]
        if (a >= 0).all():
            r = float(((X @ a - y) ** 2).sum())
            if best is None or r < best[0]:
                best = (r, a)
    return best


def fit(dom, names, model):
    """model: 'lin' KL = sum A_b D_b; 'sep' KL = sum A_b D_b^p; 'glob' KL = (sum A_b D_b)^p. Returns (A[3], p, rms)."""
    X = np.array([[dbar(r) for r in HELD[n][0]] for n in names]); y = np.array([HELD[n][COL[dom]] for n in names])
    best = None
    for p in ([1.0] if model == 'lin' else np.arange(1.0, 3.01, 0.05)):
        if model == 'glob':
            r, a = nnls3(X, y ** (1 / p)); pred = (X @ a) ** p
        else:
            r, a = nnls3(X ** p, y); pred = (X ** p) @ a
        rms = float(np.sqrt(((pred - y) ** 2).mean()))
        if best is None or rms < best[2]:
            best = (a, float(p), rms)
    return best


def predict(m, model, db):
    a, p, _ = m
    db = np.asarray(db)
    return float((a @ db) ** p) if model == 'glob' else float(a @ db ** p)


def band_tables(share_dn, rates):
    """For every band: best[cost] = (min band D, composition) over all assignments of rates to its gate_up and down tensors."""
    out = []
    r0 = rates[0]
    for _, ls in BANDS:
        n = len(ls)
        comps = [c for c in itertools.product(range(n + 1), repeat=len(rates)) if sum(c) == n]
        best = {}
        for cg in comps:
            dg = sum(k * D[r] for k, r in zip(cg, rates)) / n; ug = sum(2 * k * round((r - r0) * 2) for k, r in zip(cg, rates))
            for cd in comps:
                dd = sum(k * D[r] for k, r in zip(cd, rates)) / n; ud = sum(k * round((r - r0) * 2) for k, r in zip(cd, rates))
                d = (1 - share_dn) * dg + share_dn * dd
                if ug + ud not in best or d < best[ug + ud][0]:
                    best[ug + ud] = (d, cg, cd)
        out.append(best)
    return out


def knap(m, model, share_dn, units, rates=(1.5, 2.0, 2.5)):
    """Exact optimum over 'how many tensors of every (band, matrix) at every rate' for a budget of `units` above all-1.5."""
    tb = band_tables(share_dn, rates)
    best = None
    for c0, v0 in tb[0].items():
        for c1, v1 in tb[1].items():
            if c0 + c1 > units:
                continue
            for c2, v2 in tb[2].items():
                if c0 + c1 + c2 <= units:
                    k = predict(m, model, (v0[0], v1[0], v2[0]))
                    if best is None or k < best[0] - 1e-12:
                        best = (k, c0 + c1 + c2, (v0, v1, v2))
    return best


def show(sol, rates):
    return '; '.join(f"{b[0]}: gu {dict((r, k) for r, k in zip(rates, v[1]) if k)} dn {dict((r, k) for r, k in zip(rates, v[2]) if k)}" for b, v in zip(BANDS, sol))


def shannon(m, model, share_dn, rbar, c=1.0):
    """Continuous reverse water-filling for an ideal codec D = c * 4^-R, 6 groups (band x matrix), mean rate rbar; pairwise exchange."""
    nfrac = np.array([w * s for w in (0.25, 0.5, 0.25) for s in (2 / 3, 1 / 3)])
    R = np.full(6, rbar)

    def kl(R):
        d = c * 4.0 ** (-R)
        return predict(m, model, [(1 - share_dn) * d[2 * b] + share_dn * d[2 * b + 1] for b in range(3)])
    step = 0.25
    while step > 1e-4:
        moved = False
        for i in range(6):
            for j in range(6):
                if i == j:
                    continue
                T = R.copy(); T[i] += step / nfrac[i]; T[j] -= step / nfrac[j]
                if T.min() > 0 and kl(T) < kl(R) - 1e-12:
                    R, moved = T, True
        if not moved:
            step /= 2
    return kl(R), R


def prior():
    op = ['V1', 'V2', 'V3', "V3'", 'P1', 'P2', 'T25', 'D25']                 # the region 1.5-3.0 bpw around V2; A15 (everything at 1.5) is far off
    print('== fits (held, untrained students). rms in KL units; A = weights of the bands 0-5 / 6-17 / 18-23')
    fits = {}
    for model, names in (('lin', op), ('sep', op + ['A15']), ('glob', op + ['A15'])):
        for dom in COL:
            a, p, rms = fits[model, dom] = fit(dom, names, model)
            loo = []
            for n in names:
                mm = fit(dom, [x for x in names if x != n], model)
                loo.append(predict(mm, model, [dbar(r) for r in HELD[n][0]]) - HELD[n][COL[dom]])
            print(f"{model:5s} {dom:4s} A = {np.round(a, 3)} p = {p:.2f} rms {rms:.4f} leave-one-out rms {np.sqrt(np.mean(np.square(loo))):.4f}"
                  f"  per block: {a[0] / 6:.3f} {a[1] / 12:.3f} {a[2] / 6:.3f}")
    v2 = (D[2.0], D[2.5], D[2.0])
    print('\n== finite differences at V2 (direct): per whole band and per MiB')
    for nm, a, b, dd, mib in (('loop 2.5->2.0 (V1-V2)', 'V1', 'V2', 1, 729), ('head 2.0->1.5 (V3-V2)', 'V3', 'V2', 1, 364.5), ("tail 2.0->1.5 (V3'-V2)", "V3'", 'V2', 1, 364.5),
                              ('tail 2.0->2.5 with half of the loop 2.5->2.0 (P2-V3), same size', 'P2', 'V3', 1, 0), ('tail 2.0->3.0 with loop 2.5->2.0 (P1-V3), same size', 'P1', 'V3', 1, 0)):
        d = [HELD[a][i] - HELD[b][i] for i in range(1, 5)]
        print(f"{nm:70s} dKL all/en/code/ru = {' '.join(f'{x:+.4f}' for x in d)}" + (f"   {d[0] / mib * 1e4:.2f}e-4 per MiB" if mib else ''))
    print('\n== scenarios: ratio of predicted held KL to V2 (the same ratio is applied to the stand numbers of vq-V2c)')
    U_V2 = 108
    extra = (FILE_V2 - EXP_V2)
    print(f"non-expert bytes {extra / 1e6:.1f} MB, free under 8.0e9: {(8_000_000_000 - FILE_V2) / 1e6:.1f} MB, unit {UNIT / 1e6:.2f} MB")
    rows = []
    for model in ('lin', 'sep', 'glob'):
        for sd in (1 / 3, 1 / 2):
            for dom in ('all', 'ru'):
                m = fits[model, dom]; base = predict(m, model, v2)
                r = {}
                r['S1 tail 2.5, loop half 2.0'] = predict(m, model, (D[2.0], (D[2.0] + D[2.5]) / 2, D[2.5])) / base
                dn25 = (1 - sd) * D[2.0] + sd * D[2.5]
                r['S2 down 2.5 / gate_up 2.0 everywhere (96 units)'] = predict(m, model, (dn25, dn25, dn25)) / base
                for u in (108, 112, 113):
                    k = knap(m, model, sd, u)
                    r[f'K{u} knapsack, types 1.5/2.0/2.5'] = k[0] / base
                    if dom == 'all' and u == 112:
                        r[f'K{u} knapsack, types 1.5/2.0/2.5'] = (k[0] / base, show(k[2], (1.5, 2.0, 2.5)))
                k = knap(m, model, sd, 112, (1.5, 2.0, 2.5, 3.0)); r['K112 with a 3.0 bpw type'] = k[0] / base
                r['all 2.5 (8.93 GB, dominates every <= 2.5 layout)'] = predict(m, model, (D[2.5],) * 3) / base
                for rb, nm in ((2.25, '2.25'), (2.32, '2.32')):
                    r[f'Shannon codec, water-filling, {nm} bpw'] = shannon(m, model, sd, rb)[0] / base
                rows.append((model, sd, dom, r))
    keys = list(rows[0][3])
    for k in keys:
        print(f"\n{k}")
        for model, sd, dom, r in rows:
            v = r[k]
            txt = f"{v[0]:.3f}   [{v[1]}]" if isinstance(v, tuple) else f"{v:.3f}"
            print(f"   {model:5s} share_down {sd:.2f} {dom:4s} x{txt}")
    print('\n== what the dispersion of the per-tensor sensitivity would have to be (linear model, 48 tensors, f = exp(sigma z), 0.5-bit steps)')
    rng = np.random.default_rng(0)
    for sigma in (0.0, 0.3, 0.5, 0.7, 1.0, 1.5):
        res = []
        for _ in range(200):
            f = np.exp(sigma * rng.standard_normal(48)); w = np.array([2, 1] * 24)          # per-weight sensitivity, units of a step
            cur = np.array([2.0 if l < 6 or l >= 18 else 2.5 for l in range(24) for _ in (0, 1)])
            e_cur = float((f * w * np.array([D[x] for x in cur])).sum())
            rate = np.full(48, 1.5); left = 112                 # greedy by benefit per unit; D is convex in R, so greedy is near-exact
            while True:
                gain = np.array([(D[r] - D[r + 0.5]) * f[i] if r < 2.5 and w[i] <= left else -1 for i, r in enumerate(rate)])
                i = int(gain.argmax())
                if gain[i] <= 0:
                    break
                rate[i] += 0.5; left -= w[i]
            res.append(float((f * w * np.array([D[x] for x in rate])).sum()) / e_cur)
        print(f"sigma {sigma:.1f}: best layout / V2 = {np.mean(res):.3f} (min {np.min(res):.3f}) when the sensitivities are known exactly and V2 is uninformed")
    print('\n== needed: stand KL of vq-V2c', STAND_V2C, '-> 0.03 means factors', {k: round(0.03 / v, 3) for k, v in STAND_V2C.items()})


def probes(path, units, dom):
    """slot4_probe.log: '== name spec time' then the JSON lines of the probe. Every probe that changes tensors against V2 gives
    dKL per unit; additive knapsack over the measured one-step moves; prints the --vq-spec of the candidate (relative to vq_V2.pt)."""
    cur = {(l, w): (2.5 if 6 <= l < 18 else 2.0) for l in range(24) for w in 'gd'}
    runs, name = {}, None
    for line in open(path):
        m = re.match(r'== (\S+) (\S+) \d', line)
        if m:
            name = m.group(1); runs[name] = {'spec': m.group(2)}
        elif name and '"held_kl"' in line:
            j = json.loads(line[line.index('{'):line.rindex('}') + 1]) if line.rstrip().endswith('}') else {k: float(v) for k, v in re.findall(r'"(held_kl|en|code|ru)": ([0-9.]+)', line)}
            runs[name].update(j)
    if 'base' not in runs or 'held_kl' not in runs['base']:
        sys.exit('no base probe in the log')
    key = (lambda j: max(j['en'], j['code'], j['ru'])) if dom == 'max' else (lambda j: j['held_kl']) if dom == 'all' else (lambda j: j[dom])
    k0 = key(runs['base'])
    moves = []
    print(f"base {k0:.5f} ({dom})")
    for n, j in runs.items():
        if n == 'base' or 'held_kl' not in j:
            continue
        ts, du = {}, 0
        for part in j['spec'].split(','):
            ls, dk = part.split(':')
            ws = 'g' if ls.endswith('g') else 'd' if ls.endswith('d') else 'gd'
            for seg in ls.rstrip('gd').split('+'):
                a, b = (seg.split('-') + [seg])[:2] if '-' in seg else (seg, seg)
                for l in range(int(a), int(b) + 1):
                    for w in ws:
                        ts[l, w] = RATE[dk]; du += round((RATE[dk] - cur[l, w]) * 2) * (2 if w == 'g' else 1)
        dk_ = key(j) - k0
        print(f"{n:10s} {j['spec']:28s} units {du:+4d} ({du * UNIT / 2**20:+7.1f} MiB)  dKL {dk_:+.5f}  per unit {dk_ / du if du else float('nan'):+.6f}   en/code/ru {j.get('en')}/{j.get('code')}/{j.get('ru')}")
        if du and len({v for v in ts.values()}) == 1:
            moves.append((n, ts, du, dk_))
    # greedy exchange: take the downgrades with the smallest loss per unit and the upgrades with the largest gain per unit until the budget is met
    budget = units - 108
    ups = sorted([m for m in moves if m[2] > 0], key=lambda m: m[3] / m[2]); downs = sorted([m for m in moves if m[2] < 0], key=lambda m: m[3] / -m[2])
    chosen, used, tot = [], set(), 0.0
    free = budget
    for u in ups:
        if u[3] >= 0 or used & set(u[1]):
            continue
        need = u[2] - free; pay, cost = [], 0.0
        for d in downs:
            if need <= 0:
                break
            if used & set(d[1]) or set(d[1]) & set(u[1]) or any(set(d[1]) & set(x[1]) for x in pay):
                continue
            pay.append(d); need += d[2]; cost += d[3]
        if need <= 0 and u[3] + cost < -1e-4:
            chosen += [u] + pay; tot += u[3] + cost; free = -need
            for x in [u] + pay:
                used |= set(x[1])
    if not chosen:
        print('no exchange improves on V2 under the additive model: the marginal benefits are equal within the noise (H2 refuted at this granularity)')
        return
    spec = ','.join(runs[c[0]]['spec'] for c in chosen)
    print(f"\ncandidate (additive prediction {k0:.5f} -> {k0 + tot:.5f}, x{(k0 + tot) / k0:.3f}; {free} units left of {units}):\n  --vq-spec '{spec}'")
    print('  moves:', ', '.join(c[0] for c in chosen), '\n  check it with ONE probe (ink_probe.sh cand=<spec>) before export: the probes do not have to add up')


# ---- H2 section 11: 9 and 10 GB. D of every available type on the real expert weights (CPU, 6 blocks x 2 experts x 192 rows, 2026-11-24):
# ggml reference quantiser without imatrix (llama-lb-vdot quant) and Gaussian k-means tables in the runtime form (int8 / 32, least-squares row scale).
# name: (bpw, D gate_up, D down, kind). None = not usable for that matrix (K- and IQ-types need rows of 256 k weights: down has rows of 1152).
TYPES = {'vq4_8': (2.0, 0.0978, 0.0990, 'have'), 'vq4_10': (2.5, 0.0505, 0.0513, 'have'),
         'iq3_xxs': (3.0625, 0.0458, None, 'std'), 'q3_k': (3.4375, 0.0228, None, 'std'), 'iq4_xs': (4.25, 0.0055, None, 'std'),
         'q4_k': (4.5, 0.0, None, 'std'),            # gate_up of the reference is Q4_K: a byte copy is exact
         'iq4_nl': (4.5, 0.0054, 0.0055, 'std'), 'q4_0': (4.5, 0.0075, 0.0093, 'std'),
         'ref': (None, None, 0.0, 'std'),            # down of the reference: Q5_0 (5.5 bpw) or Q8_0 (8.5 bpw), byte copy, exact
         'vq4_12': (3.0, 0.0268, 0.0273, 'vq3'), 'vq4_14': (3.5, 0.0142, 0.0146, 'vq35'),
         # bitshift trellis (H3: -1.46 / -1.52 dB at 2.0 / 2.5 bpw, block 128, L = 16; 3.0 bpw extrapolated with the same gain) [hypothesis for 3.0]
         'tr2.5': (2.5, 0.0357, 0.0362, 'trellis'), 'tr3.0': (3.0, 0.0189, 0.0193, 'trellis')}
MENUS = {'now': ('have', 'std'), 'vq3': ('have', 'std', 'vq3'), 'vq35': ('have', 'std', 'vq3', 'vq35'), 'trellis': ('have', 'std', 'vq3', 'vq35', 'trellis'),
         'vqonly': ('have', 'vq3', 'vq35')}
DN_Q8 = None                                                   # blocks whose reference down tensor is Q8_0 (the others are Q5_0); read from the reference GGUF if present
NONEXP_G9 = 8_751_752_268 - N_EXP * 5 // 16                   # everything but the expert tensors in a file of the G9 layout (output Q6_K, 48 scale tensors)
OUT_Q4 = 81_928_044                                            # bytes freed by output.weight Q6_K -> Q4_K; costs +0.0016...0.0019 KL (RUNTIME.md, CPU pair)
STAND = {'m': {'code': 1.60, 'ru': 1.01, 'en': 1.00}, 'S': (0.82, 0.85), 'c': {'code': 0.30, 'ru': 0.40, 'en': 0.415}}       # THEORY.md 7 and 1.3


def read_probes(path):
    runs, name = {}, None
    for line in open(path):
        m = re.match(r'== (\S+) (\S+) \d', line)
        if m:
            name = m.group(1); runs[name] = {'spec': m.group(2)}
        elif name and '"held_kl"' in line:
            runs[name].update({('all' if k == 'held_kl' else k): float(v) for k, v in re.findall(r'"(held_kl|en|code|ru)": ([0-9.]+)', line)})
    return runs


def chord(p, a, b):
    return (a ** p - b ** p) / (a - b)


def solve(f, lo, hi):
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def sens(runs, dom, variant):
    """Per-tensor model KL = sum_t k_t D_t^p_t from the probes around V2. Chord slopes over D(2.0) -> D(2.5):
    tail gate_up / down: tg25, td25; head: dom25 - tail25 (split 2 : 1 by weights); loop gate_up by triples: p68..p1517 - tail25; loop down: pdn - tail25.
    variant 'A': one exponent p for all, solved so that the model reproduces dom25 (all experts at 2.5 bpw).
    variant 'B': tail p from its three points (1.5 / 2.0 / 2.5: V3', base, tail25), one p for head and loop solved from dom25."""
    d2, d25 = D[2.0], D[2.5]
    g = lambda n: runs[n][dom]
    A = {}
    for l in range(18, 24):
        A[l, 'g'] = (g('base') - g('tg25')) / 6 / (d2 - d25); A[l, 'd'] = (g('base') - g('td25')) / 6 / (d2 - d25)
    for l in range(0, 6):
        h = (g('tail25') - g('dom25')) / 6 / (d2 - d25)
        A[l, 'g'] = h * 2 / 3; A[l, 'd'] = h / 3
    for n, ls in (('p68', (6, 7, 8)), ('p911', (9, 10, 11)), ('p1214', (12, 13, 14)), ('p1517', (15, 16, 17))):
        for l in ls:
            A[l, 'g'] = max(g(n) - g('tail25'), 1e-4) / 3 / (d2 - d25); A[l, 'd'] = (g('pdn') - g('tail25')) / 12 / (d2 - d25)
    tail = [t for t in A if t[0] >= 18]
    if variant == 'A':
        p = solve(lambda p: sum(A.values()) * d25 ** p / chord(p, d2, d25) - g('dom25'), 1.0, 3.0)
        P = {t: p for t in A}
    else:
        v3 = HELD["V3'"][COL[dom]]
        pt = solve(lambda p: (v3 - g('base')) / (g('base') - g('tail25')) - (D[1.5] ** p - d2 ** p) / (d2 ** p - d25 ** p), 1.0, 3.0)
        kt = sum(A[t] for t in tail) * d25 ** pt / chord(pt, d2, d25)
        rest = sum(v for t, v in A.items() if t not in tail)
        pr = solve(lambda p: kt + rest * d25 ** p / chord(p, d2, d25) - g('dom25'), 0.5, 3.0)
        P = {t: (pt if t in tail else pr) for t in A}
    return {t: (A[t] / chord(P[t], d2, d25), P[t]) for t in A}


def ladder(path, gbs, menus, outq4s):
    global DN_Q8
    runs = read_probes(path)
    try:
        sys.path.insert(0, 'llama.cpp/gguf-py'); import gguf, os
        ts = {t.name: t.tensor_type.name for t in gguf.GGUFReader('gg/ref_vocab_enru.gguf').tensors}
        DN_Q8 = {l for l in range(24) if ts[f'blk.{l}.ffn_down_exps.weight'] == 'Q8_0'}
    except Exception as e:
        DN_Q8 = {0, 1, 2, 3, 4, 5, 14, 23}; print('reference GGUF not read, guessed Q8_0 down blocks:', e)
    print('reference down tensors in Q8_0 (8.5 bpw), blocks', sorted(DN_Q8), '; the other blocks Q5_0 (5.5 bpw)')
    TICK = UNIT // 8                                           # 1/16 bpw of a down tensor
    models = {(v, d): sens(runs, d, v) for v in 'AB' for d in ('all', 'ru', 'en', 'code')}
    for v in 'AB':
        print(f"model {v}: exponents (tail / rest) " + ', '.join(f"{d} {models[v, d][23, 'g'][1]:.2f} / {models[v, d][8, 'g'][1]:.2f}" for d in ('all', 'ru', 'en', 'code')))

    def options(t, kinds):
        l, w = t
        out = []
        for nm, (bpw, dg, dd, kind) in TYPES.items():
            dv = dg if w == 'g' else dd
            if kind not in kinds or dv is None:
                continue
            if nm == 'ref':
                bpw = 8.5 if l in DN_Q8 else 5.5
            out.append((round(bpw * 16) * (2 if w == 'g' else 1), dv, nm))
        return out

    def kl(m, alloc):
        return sum(m[t][0] * alloc[t][1] ** m[t][1] for t in alloc)

    def best(m, kinds, ticks):
        INF = float('inf')
        cur = [0.0] + [INF] * ticks; back = []
        for t in sorted(m):
            nxt = [INF] * (ticks + 1); bk = [None] * (ticks + 1)
            for c, dv, nm in options(t, kinds):
                val = m[t][0] * dv ** m[t][1]
                for b in range(c, ticks + 1):
                    if cur[b - c] + val < nxt[b]:
                        nxt[b] = cur[b - c] + val; bk[b] = (c, dv, nm)
            for b in range(1, ticks + 1):                      # monotone in the budget
                if nxt[b - 1] < nxt[b]:
                    nxt[b] = nxt[b - 1]; bk[b] = ('skip',)
            cur = nxt; back.append(bk)
        alloc, b = {}, ticks
        for t, bk in zip(reversed(sorted(m)), reversed(back)):
            while bk[b] == ('skip',):
                b -= 1
            alloc[t] = bk[b]; b -= bk[b][0]
        return alloc

    def spec(alloc):
        by = {}
        for (l, w), (_, _, nm) in sorted(alloc.items()):
            by.setdefault((w, nm), []).append(l)
        parts = []
        for (w, nm), ls in sorted(by.items(), key=lambda x: (x[0][1], x[0][0])):
            rs, a = [], ls[0]
            for i, l in enumerate(ls):
                if i + 1 == len(ls) or ls[i + 1] != l + 1:
                    rs.append(f'{a}-{l}' if a != l else f'{a}'); a = ls[i + 1] if i + 1 < len(ls) else None
            parts.append(f"{nm}:{'+'.join(rs)}{w}")
        return ' '.join(parts)

    def geo(R):                                                # D of a hypothetical uniform VQ4 type at R bpw (geometric interpolation of the measured ladder)
        pts = [(2.0, D[2.0]), (2.5, D[2.5]), (3.0, 0.0270), (3.5, 0.0144), (4.0, 0.0075)]
        for (r0, d0), (r1, d1) in zip(pts, pts[1:]):
            if R <= r1:
                return d0 * (d1 / d0) ** ((R - r0) / (r1 - r0))
        return pts[-1][1]

    g9 = {t: (0, D[2.5], 'vq4_10') for t in models['A', 'all']}
    # every probe of the log whose spec is made of table kinds: model against the measurement (the probes named in sens() are the fit itself;
    # c1def and the 4x4096 probes tail30 / loop30 / head30 / all30 / g10 / g9a are tests of the model: 4x4096 = vq4_12, D measured 0.027)
    vd = {'4x256': 'vq4_8', '4x1024': 'vq4_10', '4x4096': 'vq4_12', '4x16384': 'vq4_14'}
    print('\nprobe            measured all / ru     model A all / ru    model B all / ru')
    for n, j in runs.items():
        if 'all' not in j or not all(part.split(':')[1] in vd for part in j['spec'].split(',')):
            continue
        al = {(l, w): ('vq4_10' if 6 <= l < 18 else 'vq4_8') for l in range(24) for w in 'gd'}
        for part in j['spec'].split(','):
            ls, dk = part.split(':')
            for seg in ls.rstrip('gd').split('+'):
                a, b = (seg.split('-') + [seg])[:2]
                for l in range(int(a), int(b) + 1):
                    for w in ('g' if ls.endswith('g') else 'd' if ls.endswith('d') else 'gd'):
                        al[l, w] = vd[dk]
        pr = [sum(models[v, d][t][0] * TYPES[al[t]][1 if t[1] == 'g' else 2] ** models[v, d][t][1] for t in al) for v in 'AB' for d in ('all', 'ru')]
        print(f"{n:16s} {j['all']:.4f} / {j['ru']:.4f}       {pr[0]:.4f} / {pr[1]:.4f}     {pr[2]:.4f} / {pr[3]:.4f}")
    for gb in gbs:
        for oq in outq4s:
            nonexp = NONEXP_G9 - (OUT_Q4 if oq else 0)
            ticks = int((gb * 1e9 - nonexp) // TICK)
            R = ticks * TICK * 8 / N_EXP
            print(f"\n==== budget {gb} GB, output {'Q4_K (+0.0018 KL, not in the numbers below)' if oq else 'Q6_K'}: experts {ticks * TICK / 1e9:.3f} GB = {R:.3f} bpw mean; left over all-2.5: {(gb * 1e9 - nonexp - N_EXP * 5 // 16) / UNIT:.1f} units")
            for mn in menus:
                for v in 'AB':
                    m = models[v, 'ru']                        # optimise the worst domain
                    al = best(m, MENUS[mn], ticks)
                    used = sum(a[0] for a in al.values()) * TICK
                    row = {}
                    for d in ('all', 'code', 'ru', 'en'):
                        md = models[v, d]
                        k = kl(md, al); k25 = kl(md, g9)
                        ku = sum(md[t][0] * geo(R) ** md[t][1] for t in md)
                        pm = sum(md[t][0] * md[t][1] for t in md) / sum(md[t][0] for t in md)
                        row[d] = (k, k / k25, 0.5 * math.log2(ku / k) / pm)
                    st = {d: [STAND['m'][d] * s * runs['dom25'][d] * row[d][1] + (0.0018 if oq else 0) for s in STAND['S']] for d in ('code', 'ru', 'en')}
                    print(f"menu {mn:7s} model {v}: file {(nonexp + used) / 1e9:.4f} GB  held untrained all {row['all'][0]:.4f} (x{row['all'][1]:.2f} to all-2.5) ru {row['ru'][0]:.4f} (x{row['ru'][1]:.2f})"
                          f"  bit-eq. to uniform {R:.2f} bpw: {row['ru'][2]:+.2f}\n      stand after S code/ru/en: " + ' / '.join(f"{st[d][0]:.3f}-{st[d][1]:.3f}" for d in ('code', 'ru', 'en'))
                          + '  top-1: ' + ' / '.join(f"{100 - 100 * STAND['c'][d] * st[d][1] ** 0.5:.1f}-{100 - 100 * STAND['c'][d] * st[d][0] ** 0.5:.1f}" for d in ('code', 'ru', 'en'))
                          + f"\n      {spec(al)}")


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] == 'prior':
        prior()
    elif a[0] == 'probes':
        pos = [x for i, x in enumerate(a[1:]) if not x.startswith('--') and not a[i].startswith('--')]
        opt = dict(zip(a[1:], a[2:]))
        probes(pos[0] if pos else 'inkref/slot4_probe.log', int(opt.get('--units', 112)), opt.get('--dom', 'max'))
    elif a[0] == 'ladder':
        pos = [x for i, x in enumerate(a[1:]) if not x.startswith('--') and not a[i].startswith('--')]
        opt = dict(zip(a[1:], a[2:]))
        ladder(pos[0] if pos else 'inkref/slot4_probe.log', [float(x) for x in opt.get('--gb', '9,10').split(',')], opt.get('--menu', 'now,vq3,vq35,trellis').split(','),
               [int(x) for x in opt.get('--outq4', '0,1').split(',')])
    else:
        sys.exit(__doc__ or 'prior | probes | ladder')

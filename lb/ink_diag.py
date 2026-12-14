# H4 diagnostic: where the KL of a compressed student is born (papers/hyp/H4_error_propagation.md).
# Forward passes only, nothing is trained or written except one JSON (inkref/diag_h4_<tag>.json, refuses to overwrite).
#   trace   teacher and student run freely on the same tokens; per visit: relative error of the stream, norm ratio, expert overlap,
#           and the local split of the MoE output error at the student's input: weights / router parameters / flips caused by the
#           input drift / smooth input propagation
#   groups  leave-one-in (teacher model, student experts in one group of visits) and leave-one-out (student model, teacher experts
#           in one group), free routing and the routing forced to the clean teacher's
#   gain    student with every MoE output multiplied by a constant (--gains)
#   gainv   the same with one multiplier per block taken from a saved trace (--gain-from): least-squares and unbiased gains
#   noise   teacher model, white noise of relative size --eps added to the stream after one visit: gain to the output (KL, error at
#           later visits), free and forced routing
# Groups of visits: A = blocks 0-5, P1 / P2 / P3 = the three passes of blocks 6-17, Z = blocks 18-23.
# CPU: --device cpu --threads 8 (the default); GPU: --device cuda (needs gpu.busy; teacher experts are copied per visit).
#   .venv/bin/python lb/ink_diag.py --what trace,groups,noise --student-vq inkref/vq_V2.pt --init V2_c_s100 --tag V2c
# A1 (tracing of analytic tasks: routing, stream, lens, probes) is the second command of this file: `lb/ink_diag.py a1 <step>`, see the A1 section below.
# KV (one K/V bank for the three passes of the looped global blocks) is the third: `lb/ink_diag.py kv ...`, see the KV section below.
import sys, os, json, time, argparse, types
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_model as M
import ink_train as T

NV = len(M.SCHED)
GROUPS = {'A': range(0, 6), 'P1': range(6, 18), 'P2': range(18, 30), 'P3': range(30, 42), 'Z': range(42, 48)}


class Tap(M.ExpertCodec):
    """Wraps a codec: keeps the MoE output of every visit (.out[(layer, pass)]) when .on."""

    def __init__(self, cd):
        super().__init__()
        self.cd, self.on, self.out = cd, False, {}

    def forward(self, layer, pass_idx, x, idx, w):
        y = self.cd(layer, pass_idx, x, idx, w)
        if self.on:
            self.out[(layer, pass_idx)] = y.detach()
        return y


class CachedTeacher(M.PackedGGUF):
    """Decoded teacher experts of the current layer are kept in fp16 while .keep (several calls per visit in `trace`): 2 GB."""
    keep = False

    def weights(self, layer, e):
        if not self.keep:
            return super().weights(layer, e)
        if getattr(self, '_cl', None) != layer:
            self._cl, self._cw = layer, {}
        if e not in self._cw:
            self._cw[e] = tuple(w.half() for w in super().weights(layer, e))
        return tuple(w.float() for w in self._cw[e])


class Gain(M.ExpertCodec):
    """MoE output of `cd` times a constant (test of the norm shrinkage of a quantised expert)."""

    def __init__(self, cd, c):
        super().__init__()
        self.cd, self.c = cd, c

    def forward(self, layer, pass_idx, x, idx, w):
        return self.cd(layer, pass_idx, x, idx, w) * (self.c[layer] if isinstance(self.c, dict) else self.c)


class Mix(M.ExpertCodec):
    """Codec `b` at the visits of `use_b` (set of (layer, pass)), codec `a` elsewhere. mul_b: {layer: [D]} multiplier of the MoE
    input for `b` (the trained mlp_norm scale of the student travels with its experts)."""

    def __init__(self, a, b, use_b, mul_b=None):
        super().__init__()
        self.a, self.b, self.use_b, self.mul_b = a, b, set(use_b), mul_b or {}

    def forward(self, layer, pass_idx, x, idx, w):
        if (layer, pass_idx) in self.use_b:
            if layer in self.mul_b:
                x = x * self.mul_b[layer]
            return self.b(layer, pass_idx, x, idx, w)
        return self.a(layer, pass_idx, x, idx, w)


def snap(st):
    s = M.State.__new__(M.State)
    for k in s.__slots__:
        setattr(s, k, getattr(st, k))
    return s


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@torch.no_grad()
def run(model, codec, toks, start=0, snaps=None, force=None, noise=None, ref=None, keep=False, record=False):
    """Visits start..47 (the state before `start` comes from snaps). Returns final hidden, {visit: rel. error of the stream to
    ref[visit]}, the states before every visit (keep), the stream after every visit (keep), the router record."""
    pos = torch.arange(toks.shape[1], device=toks.device)
    st = snap(snaps[start]) if start else model.begin(toks)
    model.force, model.record = force, ({} if record else None)
    err, before, after = {}, {}, {}
    for v in range(start, NV):
        if keep:
            before[v] = snap(st)
        h = model.step(st, v, pos, codec)
        if noise is not None and noise[0] == v:
            g = torch.Generator(device='cpu').manual_seed(1000 + v)
            st.h = h + noise[1] * h.float().square().mean(-1, keepdim=True).sqrt() * torch.randn(h.shape, generator=g).to(h.device)
        if ref is not None:
            err[v] = round(rel(st.h, ref[v]), 5)
        if keep:
            after[v] = st.h
    hid = model.final_hidden(st)
    rec, model.force, model.record = model.record, None, None
    return hid, err, before, after, rec


@torch.no_grad()
def klvec(model, hs, ht, chunk=256):
    """Per-token KL(teacher || student) and top-1 agreement from the final hidden states (full vocabulary, shared unembedding)."""
    W = model.p['unembed'][:M.VOCAB].to(model.dt)
    hs, ht, k, a = hs.reshape(-1, M.D), ht.reshape(-1, M.D), [], []
    for o in range(0, hs.shape[0], chunk):
        lt, ls = F.log_softmax(model.logits(ht[o:o + chunk], W), -1), F.log_softmax(model.logits(hs[o:o + chunk], W), -1)
        k.append((lt.exp() * (lt - ls)).sum(-1)); a.append((lt.argmax(-1) == ls.argmax(-1)).float())
    return torch.cat(k).cpu().numpy(), torch.cat(a).cpu().numpy()


# ================================================================ A1: tracing of analytic tasks (papers/hyp/A1_analytics_tracing.md)
#   .venv/bin/python lb/ink_diag.py a1 tasks                         reasoning-gym dev / test tasks -> inkref/a1/tasks_{dev,test}.jsonl (CPU, never overwritten)
#   ... a1 run --split dev --name ref_dev_g [--temp 0.8 --seed 2]    llama-server (stand flags, 8 slots) -> gen_<name>.jsonl + score_<name>.json (GPU: the caller holds gpu.busy)
#   ... a1 score --name ref_dev_g                                    accuracy / thinking length / unclosed share by family (CPU)
#   ... a1 trace --names ref_dev_g,ref_dev_s --device cuda           PyTorch pass of the reference over the generated tokens -> trace_<name>.npz
#   ... a1 probe --names ref_dev_g,ref_dev_s --tag ref --freeze      probes, controls, expert x family information, lens, policies -> probe_<tag>.json, frozen_<tag>.npz (CPU)
#   ... a1 apply --names ref_test_g,ref_test_s --tag ref             the frozen probes and thresholds on the test traces -> apply_<tag>.json (CPU)
# The test split is generated together with dev but `run --split test` refuses to start until frozen_<tag>.npz exists.
A1 = os.path.join(T.WORK, 'a1')
# family -> (group, config of the base level, config of the hard level or None); reasoning-gym defaults unless given
A1_FAM = {
    'syllogism': ('logic', {}, None),
    'knights_knaves': ('logic', {}, dict(n_people=4, depth_constraint=3, width_constraint=3)),
    'aiw': ('logic', {}, None),
    'zebra_puzzles': ('logic', {}, dict(num_people=5, num_characteristics=5)),
    'number_sequence': ('pattern', {}, dict(min_terms=5, max_terms=8, max_complexity=4)),
    'list_functions': ('pattern', {}, None),
    'arc_1d': ('pattern', {}, dict(min_size=20, max_size=40, num_train=2)),
    'acre': ('pattern', {}, None),
    'basic_arithmetic': ('math', {}, dict(min_terms=5, max_terms=8, min_digits=3, max_digits=5)),
    'simple_equations': ('math', {}, dict(min_terms=4, max_terms=6, max_value=1000)),
    'prime_factorization': ('math', {}, dict(min_value=10000, max_value=1000000)),
    'base_conversion': ('math', {}, dict(min_value=1000, max_value=1000000)),
}
A1_SEED = {'dev': 2611240, 'test': 9011240}
A1_VIS = (5, 17, 29, 41, 47)            # stream sites: after blocks 0-5, after each pass of the loop 6-17, after the tail 18-23
A1_SITES = [f'h{v}' for v in A1_VIS] + ['final']
A1_CUM = (16, 32, 64, 128, 256, 512, 1024)
A1_WIN = ['prompt', 'think0'] + [f'cum{k}' for k in A1_CUM] + ['q1', 'q2', 'q3', 'q4', 'think_end', 'ans']
A1_FREEZE = ('think0', 'cum128', 'think_end', 'ans')     # before thinking / early / before the answer / after the answer


def a1p(*x):
    return os.path.join(A1, *x)


def a1_tasks(a):
    """dev and test tasks with fixed seeds; a question that already occurred (same split or dev) is skipped, so test never repeats dev."""
    import reasoning_gym as rg
    os.makedirs(A1, exist_ok=True)
    seen = set()
    for split in ('dev', 'test'):
        path = a1p(f'tasks_{split}.jsonl')
        if os.path.exists(path):
            seen |= {json.loads(l)['question'] for l in open(path, encoding='utf-8')}
            print(path, 'exists, kept'); continue
        rows = []
        for fi, (fam, (grp, base, hard)) in enumerate(A1_FAM.items()):
            nh = a.per_family // 2 if hard is not None else 0
            for li, (lev, cfg, cnt) in enumerate((('base', base, a.per_family - nh), ('hard', hard, nh))):
                if not cnt:
                    continue
                seed, size = A1_SEED[split] + 100 * fi + li, cnt * 4
                ds, ds2, k = rg.create_dataset(fam, seed=seed, size=size, **cfg), rg.create_dataset(fam, seed=seed, size=size, **cfg), 0
                for j in range(size):
                    it, it2 = ds[j], ds2[size - 1 - j] and ds2[j]
                    if it['question'] in seen or (it2['question'], it2['answer']) != (it['question'], it['answer']):      # repeats; items that a fresh generator does not reproduce
                        continue
                    seen.add(it['question'])
                    rows.append({'id': f'{split}-{fam}-{lev}-{k:02d}', 'split': split, 'family': fam, 'group': grp, 'level': lev, 'seed': seed, 'size': size,
                                 'index': j, 'config': cfg, 'question': it['question'], 'answer': it['answer']})
                    k += 1
                    if k == cnt:
                        break
                assert k == cnt, (fam, lev, k)
        open(path, 'w', encoding='utf-8').write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')
        print(path, len(rows), 'tasks', flush=True)


def a1_load(split):
    return [json.loads(l) for l in open(a1p(f'tasks_{split}.jsonl'), encoding='utf-8')]


def a1_span(gen):
    """(length, closed) of the thinking span of a generation (token ids): tokens between <think> and its end token."""
    g = np.asarray(gen)
    th = np.nonzero(g == T.T_THINK)[0]
    if not len(th):
        return 0, True
    en = np.nonzero(g[th[0]:] == T.T_END)[0]
    return (int(en[0]) - 1, True) if len(en) else (len(g) - int(th[0]) - 1, False)


def a1_answer(content):
    """Final answer of a reply: the <answer> tag of the reasoning-gym prompt; without the tag the last non-empty line (flag False)."""
    from reasoning_gym.utils import extract_answer
    c = content or ''
    ans = extract_answer(c)
    if ans is not None:
        return ans, True
    lines = [l.strip().strip('*').strip() for l in c.splitlines() if l.strip()]
    return (lines[-1] if lines else None), False


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def a1_gens(name):
    """Last record without an error of every task of a run."""
    out = {}
    for l in open(a1p(f'gen_{name}.jsonl'), encoding='utf-8'):
        r = json.loads(l)
        if not r.get('error') and r.get('gen_tokens'):
            out[r['id']] = r
    return out


def a1_score(name, quiet=False):
    """Scores a run with the verifiers of reasoning-gym (the entry is regenerated from family / seed / index and checked against the
    stored question) -> score_<name>.json: {'items': {id: ...}, 'families': {...}}."""
    import reasoning_gym as rg
    tasks = {r['id']: r for sp in ('dev', 'test') if os.path.exists(a1p(f'tasks_{sp}.jsonl')) for r in a1_load(sp)}
    cache, items, lost = {}, {}, 0
    for tid, g in a1_gens(name).items():
        t = tasks[tid]
        key = (t['family'], t['seed'], t['size'], json.dumps(t['config'], sort_keys=True))
        if key not in cache:
            cache[key] = rg.create_dataset(t['family'], seed=t['seed'], size=t['size'], **t['config'])
        ds = cache[key]
        entry = ds[t['index']]
        if entry['question'] != t['question']:      # must not happen (a1_tasks keeps reproducible items only); then the stored answer is the reference
            entry, lost = dict(entry, question=t['question'], answer=t['answer']), lost + 1
        ans, tagged = a1_answer(g.get('content'))
        try:
            sc = float(ds.score_answer(ans, entry))
        except Exception:
            sc = 0.0
        L, closed = a1_span(g['gen_tokens'])
        items[tid] = {'family': t['family'], 'group': t['group'], 'level': t['level'], 'score': round(sc, 4), 'correct': bool(sc >= 0.99), 'tagged': tagged,
                      'think_len': L, 'closed': closed, 'gen_len': len(g['gen_tokens']), 'prompt_len': len(g['prompt_tokens']), 'finish': g.get('finish')}

    def agg(rows):
        n, k = len(rows), sum(r['correct'] for r in rows)
        lens = [r['think_len'] for r in rows] or [0]
        o = {'n': n, 'acc': round(k / max(n, 1), 4), 'ci95': wilson(k, n), 'no_tag': round(float(np.mean([not r['tagged'] for r in rows])) if n else 0, 4),
             'think_mean': round(float(np.mean(lens)), 1), 'think_median': float(np.median(lens)), 'think_p90': float(np.percentile(lens, 90)),
             'unclosed': round(float(np.mean([not r['closed'] for r in rows])) if n else 0, 4), 'finish_length': sum(r['finish'] == 'length' for r in rows),
             'gen_mean': round(float(np.mean([r['gen_len'] for r in rows] or [0])), 1)}
        for lev in ('base', 'hard'):
            s = [r['correct'] for r in rows if r['level'] == lev]
            if s and len(s) < n:
                o['acc_' + lev] = round(float(np.mean(s)), 4)
        return o
    rows = list(items.values())
    fam = {f: agg([r for r in rows if r['family'] == f]) for f in A1_FAM if any(r['family'] == f for r in rows)}
    grp = {g: agg([r for r in rows if r['group'] == g]) for g in ('logic', 'pattern', 'math') if any(r['group'] == g for r in rows)}
    res = {'name': name, 'families': fam, 'groups': grp, 'all': agg(rows), 'not_regenerated': lost, 'items': items}
    json.dump(res, open(a1p(f'score_{name}.json'), 'w'), indent=1)
    if not quiet:
        for k, v in list(fam.items()) + [('= ' + g, v) for g, v in grp.items()] + [('= all', res['all'])]:
            print(f'{k:22s} n {v["n"]:4d}  acc {v["acc"]:.3f} {v["ci95"]}  base/hard {v.get("acc_base", "-")}/{v.get("acc_hard", "-")}  no-tag {v["no_tag"]:.2f}  '
                  f'think mean {v["think_mean"]:.0f} med {v["think_median"]:.0f} p90 {v["think_p90"]:.0f}  unclosed {v["unclosed"]:.3f}  gen {v["gen_mean"]:.0f}', flush=True)
    return res


def a1_run(a):
    """Runs the tasks through llama-server with the stand's flags and request (chatgen.turn: template, effort, token ids). The replies
    are text answers only (nothing written by the model is executed), so this runs on the host; the caller holds gpu.busy."""
    import threading
    import concurrent.futures as cf
    sys.path.insert(0, os.path.join(M.ROOT, 'eval'))
    import stand as ST
    import chatgen as CG
    from reasoning_gym.utils import SYSTEM_PROMPTS
    if not os.path.exists(a1p(f'tasks_{a.split}.jsonl')):
        a1_tasks(a)
    assert a.split != 'test' or os.path.exists(a1p(f'frozen_{a.tag}.npz')), 'the test split runs only after `a1 probe --freeze` on dev'
    rows = a1_load(a.split)[:a.limit or None]
    path = a1p(f'gen_{a.name}.jsonl')
    done = set(a1_gens(a.name)) if os.path.exists(path) else set()
    rows = [r for r in rows if r['id'] not in done]
    print(f'{a.name}: {len(rows)} tasks to run, {len(done)} done', flush=True)
    if rows:
        lock, f, stat, eff = threading.Lock(), open(path, 'a', encoding='utf-8'), {'n': 0, 'tok': 0}, types.SimpleNamespace(EFFORT=a.effort)
        with ST.Server(a.model, a.ngl, a.ctx * a.slots, a.slots, a1p(f'server_{a.name}.log')) as srv:
            t0 = time.time()

            def one(r):
                msgs = [{'role': 'system', 'content': SYSTEM_PROMPTS['default']}, {'role': 'user', 'content': r['question']}]
                _, rec = CG.turn(srv.url, eff, msgs, None, a.max_tokens, a.temp, a.seed)
                with lock:
                    f.write(json.dumps({'id': r['id'], 'temp': a.temp, 'seed': a.seed, **rec}, ensure_ascii=False) + '\n'); f.flush()
                    stat['n'] += 1; stat['tok'] += len(rec.get('gen_tokens') or [])
                    if stat['n'] % 25 == 0:
                        el = time.time() - t0
                        print(f'{stat["n"]}/{len(rows)}  {stat["tok"]} generated tokens  {stat["tok"] / el:.0f} tok/s  {el / 60:.1f} min', flush=True)
            with cf.ThreadPoolExecutor(a.slots) as ex:
                list(ex.map(one, rows))
        f.close()
    a1_score(a.name)


def a1_windows(cls, n_prompt):
    """Token positions of the pooling windows of one trajectory. cls: T.chat_classes of prompt + generation."""
    th, an = np.nonzero(cls == 1)[0], np.nonzero(cls == 2)[0]
    th, an, e = th[th >= n_prompt], an[an >= n_prompt], np.zeros(0, np.int64)
    if len(th):
        th = th[:int(np.argmax(np.diff(th) > 1)) + 1] if (np.diff(th) > 1).any() else th      # the first thinking span only
    L = len(th)
    w = {'prompt': np.arange(n_prompt), 'think0': np.array([min(n_prompt + 1, len(cls) - 1)]),       # the second generated token is <think>: no thinking token read yet
         **{f'cum{k}': th[:k] if L >= k else e for k in A1_CUM}, 'think_end': th[-1:], 'ans': an}
    for i, q in enumerate(np.array_split(th, 4) if L >= 8 else [e] * 4):
        w[f'q{i + 1}'] = q
    return w


def a1_lens_pos(cls, n_prompt, n_ans, n_think):
    """Positions j whose next token is scored by the lens: up to n_think thinking tokens (evenly spaced), the end of thinking, the last
    n_ans answer tokens. -> (positions, kind of the predicted token: 1 thinking, 3 end of thinking, 2 answer)."""
    nx, j = cls[1:], np.arange(len(cls) - 1)
    ok = j + 1 >= n_prompt
    th, en, an = j[(nx == 1) & ok], j[(nx == 3) & ok][:1], j[(nx == 2) & ok][-n_ans:]
    if len(th) > n_think:
        th = th[np.unique(np.linspace(0, len(th) - 1, n_think).round().astype(int))]
    return np.concatenate([th, en, an]).astype(np.int64), np.concatenate([np.full(len(th), 1), np.full(len(en), 3), np.full(len(an), 2)]).astype(np.uint8)


@torch.no_grad()
def a1_trace_one(model, toks, cls, n_prompt, n_ans=32, n_think=32):
    """One trajectory through the 48 visits. Per token: the 8 experts of every visit and their gate weights (uint8, weight / 8 * 255),
    log-probability and entropy of the model's own next-token distribution. Per window x site: mean stream state (fp16).
    Per lens position x visit: log-probability, rank, entropy, top-1 of the early-exit distribution final_hidden(state after the visit)."""
    dev, Tn = model.dev, len(toks)
    t = torch.from_numpy(np.asarray(toks, dtype=np.int64)[None]).to(dev)
    pos = torch.arange(Tn, device=dev)
    win = {k: torch.from_numpy(v).to(dev) for k, v in a1_windows(cls, n_prompt).items()}
    J, kind = a1_lens_pos(cls, n_prompt, n_ans, n_think)
    Jt = torch.from_numpy(J).to(dev)
    nxt = t[0, Jt + 1]
    W = model.p['unembed'][:M.VOCAB].to(model.dt)
    route, gate = np.zeros((Tn, NV, M.TOPK), np.uint8), np.zeros((Tn, NV, M.TOPK), np.uint8)
    pooled = np.full((len(A1_WIN), len(A1_SITES), M.D), np.nan, np.float16)
    lp, ent = np.zeros((len(J), NV), np.float16), np.zeros((len(J), NV), np.float16)
    rank, top = np.zeros((len(J), NV), np.uint16), np.zeros((len(J), NV), np.int32)

    def pool(h, s):
        for wi, name in enumerate(A1_WIN):
            if len(win[name]):
                pooled[wi, s] = h[win[name]].float().mean(0).half().cpu().numpy()
    st = model.begin(t)
    model.force, model.record = None, {}
    for v in range(NV):
        model.step(st, v, pos)
        idx, w, _ = model.record.pop(v)
        route[:, v] = idx.cpu().numpy()
        gate[:, v] = (w.float() / M.ROUTE_SCALE * 255).round().clamp(0, 255).cpu().numpy()
        if v in A1_VIS:
            pool(st.h[0], A1_VIS.index(v))
        if len(J):
            z = F.log_softmax(model.logits(model.final_hidden(st)[0, Jt], W), -1)
            g = z.gather(1, nxt[:, None])[:, 0]
            lp[:, v], ent[:, v] = g.cpu().numpy(), (-(z.exp() * z).sum(1)).cpu().numpy()
            rank[:, v], top[:, v] = (z > g[:, None]).sum(1).clamp(max=65535).cpu().numpy(), z.argmax(1).cpu().numpy()
    hid = model.final_hidden(st)[0]
    model.record = None
    pool(hid, len(A1_SITES) - 1)
    lp_tok, ent_tok, hit = np.zeros(Tn, np.float16), np.zeros(Tn, np.float16), np.zeros(Tn, bool)      # of token i given the tokens before it (generated part)
    for o in range(max(n_prompt - 1, 0), Tn - 1, 256):
        e = min(o + 256, Tn - 1)
        z = F.log_softmax(model.logits(hid[o:e], W), -1)
        tg = t[0, o + 1:e + 1]
        lp_tok[o + 1:e + 1], ent_tok[o + 1:e + 1] = z.gather(1, tg[:, None])[:, 0].cpu().numpy(), (-(z.exp() * z).sum(1)).cpu().numpy()
        hit[o + 1:e + 1] = (z.argmax(1) == tg).cpu().numpy()
    return {'toks': np.asarray(toks, np.int32), 'cls': cls, 'route': route, 'gate': gate, 'lp_tok': lp_tok, 'ent_tok': ent_tok, 'pooled': pooled[None],
            'lpos': J.astype(np.int32), 'lkind': kind, 'llp': lp, 'lrank': rank, 'lent': ent, 'ltop': top,
            'agree': np.array([hit[n_prompt:].mean() if Tn > n_prompt else 0.0], np.float32), 'n_prompt': np.array([n_prompt], np.int32)}


A1_TOK = ('toks', 'cls', 'route', 'gate', 'lp_tok', 'ent_tok')      # per token (offsets `off`)
A1_LENS = ('lpos', 'lkind', 'llp', 'lrank', 'lent', 'ltop')         # per lens position (offsets `loff`)


def a1_trace(a):
    """trace_<name>.npz of every run of --names (resumable: saved every --save-every trajectories). The attention of the PyTorch
    model is dense (24 x T x T per tensor), so with all experts on the GPU only trajectories up to --long tokens fit (teach: 2 x 2048
    peaks at 20.7 GB, 4096 ran out of memory); the longer ones go through a second copy that reads the experts per visit."""
    dev, cuda = a.device, a.device != 'cpu'
    torch.set_num_threads(a.threads)
    runs = {}
    for name in a.names.split(','):
        path, gens = a1p(f'trace_{name}.npz'), (a1_gens(name) if not a.gen else {json.loads(l)['id']: json.loads(l) for l in open(a.gen, encoding='utf-8')})
        parts = [dict(np.load(path))] if os.path.exists(path) else []
        done = set(parts[0]['ids'].tolist()) if parts else set()
        runs[name] = (path, gens, parts, [k for k in sorted(gens) if k not in done][:a.limit or None])
        print(f'{name}: {len(runs[name][3])} trajectories to trace, {len(done)} done', flush=True)

    def save(path, parts):
        keys = [k for k in parts[0] if k not in ('ids', 'off', 'loff')]
        o = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        o['ids'] = np.concatenate([np.atleast_1d(p['ids']) for p in parts])
        for off, src in (('off', 'toks'), ('loff', 'lpos')):
            o[off] = np.concatenate([[0], np.cumsum(np.concatenate([np.diff(p[off]) if off in p else [len(p[src])] for p in parts]))]).astype(np.int64)
        np.savez(path + '.tmp.npz', **o); os.replace(path + '.tmp.npz', path)
        parts[:] = [o]
    length = lambda g: min(len(g['prompt_tokens']) + len(g['gen_tokens']), a.max_len)
    for phase, resident in (('short', 'all' if cuda else []), ('long', [])):
        want = {name: [k for k in r[3] if (length(r[1][k]) <= a.long) == (phase == 'short') or not cuda] for name, r in runs.items()}
        if not any(want.values()) or (phase == 'long' and not cuda):
            continue
        model = M.load('gguf', dev, torch.float32, resident=resident, gguf_path=a.gguf)
        for name, (path, gens, parts, _) in runs.items():
            t0, ntok, todo, skipped = time.time(), 0, want[name], []
            for n, tid in enumerate(todo):
                g = gens[tid]
                toks = np.array((g['prompt_tokens'] + g['gen_tokens'])[:a.max_len], dtype=np.int64)
                try:
                    r = a1_trace_one(model, toks, T.chat_classes(toks), min(len(g['prompt_tokens']), len(toks)), a.lens_ans, a.lens_think)
                    r['ids'] = np.array([tid])
                    parts.append(r); ntok += len(toks)
                except torch.OutOfMemoryError:
                    model.record = None
                    skipped.append((tid, len(toks))); torch.cuda.empty_cache()
                if parts and ((n + 1) % a.save_every == 0 or n + 1 == len(todo)):
                    save(path, parts)
                    print(f'{name} ({phase}): {n + 1}/{len(todo)}  {ntok / (time.time() - t0):.0f} tok/s  agreement with the emitted tokens {float(parts[0]["agree"].mean()):.4f}  '
                          f'{T.gb()} GB  skipped (out of memory) {skipped}', flush=True)
        del model
        if cuda:
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- A1 analysis (numpy only)
def auc(s, y):
    """Area under the ROC curve of scores s for labels y (ties get half)."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float('nan')
    o = np.argsort(s, kind='stable')
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    ss = np.asarray(s)[o]
    for a_, b_ in zip(*(lambda d: (np.r_[0, d + 1], np.r_[d + 1, len(ss)]))(np.nonzero(np.diff(ss) != 0)[0])):      # average ranks of ties
        if b_ - a_ > 1:
            r[o[a_:b_]] = (a_ + 1 + b_) / 2
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_strat(s, y, g):
    """AUC over the pairs inside one group only (family): removes 'the probe reads the family'. Weights n1 * n0."""
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        a_ = auc(s[m], y[m])
        if a_ == a_:
            w = float(y[m].sum() * (~y[m].astype(bool)).sum())
            num, den = num + w * a_, den + w
    return num / den if den else float('nan')


def a1_oof(X, Y, fold, lam=1.0, z=False):
    """Out-of-fold ridge scores in the dual form. X [n, d], Y [n, r] (labels and their permutations as columns) -> [n, r].
    lam is relative to the mean eigenvalue of the Gram matrix of the fold; a large lam gives the difference-of-means direction."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    S = np.zeros(Y.shape)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        mu = X[tr].mean(0)
        A, B = X[tr] - mu, X[te] - mu
        if z:
            sd = A.std(0) + 1e-9
            A, B = A / sd, B / sd
        K = A @ A.T
        al = np.linalg.solve(K + (lam * np.trace(K) / len(K) + 1e-12) * np.eye(len(K)), Y[tr] - Y[tr].mean(0))
        S[te] = B @ (A.T @ al)
    return S


def a1_perm(y, g, P, rng):
    """P permutations of the labels inside the groups (the family base rates stay) -> [n, P]."""
    out = np.tile(np.asarray(y, np.float64)[:, None], (1, P))
    for k in np.unique(g):
        m = np.nonzero(g == k)[0]
        for p in range(P):
            out[m, p] = out[rng.permutation(m), p]
    return out


def a1_cell(X, y, fam, fold, P=20, seed=0, z=False, lam=1.0):
    """One probe: out-of-fold ridge on the rows with finite features. AUC over all pairs, inside families, the same for the
    difference of means, and the permutation null of the whole procedure (labels shuffled inside families)."""
    m = np.isfinite(X).all(1)
    X, y, fam, fold = X[m], np.asarray(y, bool)[m], fam[m], fold[m]
    if m.sum() < 40 or y.sum() < 8 or (~y).sum() < 8 or len(np.unique(fold)) < 2:
        return {'n': int(m.sum()), 'pos': int(y.sum())}, None, m
    Yp = a1_perm(y, fam, P, np.random.default_rng(seed))
    S = a1_oof(X, np.c_[y.astype(float), Yp], fold, lam, z)
    null = [auc_strat(S[:, 1 + p], Yp[:, p] > 0.5, fam) for p in range(P)]
    dm = a1_oof(X, y.astype(float)[:, None], fold, 1e4, z)[:, 0]
    r = {'n': int(m.sum()), 'pos': int(y.sum()), 'auc': round(auc(S[:, 0], y), 4), 'auc_strat': round(auc_strat(S[:, 0], y, fam), 4),
         'dm_auc_strat': round(auc_strat(dm, y, fam), 4), 'null_mean': round(float(np.mean(null)), 4), 'null_p95': round(float(np.percentile(null, 95)), 4),
         'null': [round(float(x), 4) for x in null]}
    return r, S[:, 0], m


def a1_mi(C):
    """Mutual information in bits of a table of counts [E, F]."""
    p = C / max(C.sum(), 1e-30)
    q = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)
    m = p > 0
    return float((p[m] * np.log2(p[m] / q[m])).sum())


def a1_data(names):
    """Traces + scores of several runs as one table of trajectories (a task met in two runs gives two rows with the same task id)."""
    D = {'run': [], 'tid': [], 'tr': [], 'i': []}
    for ri, name in enumerate(names):
        z, sc = dict(np.load(a1p(f'trace_{name}.npz'))), json.load(open(a1p(f'score_{name}.json')))['items']          # in memory: about 1 GB per run of 600 tasks
        for i, tid in enumerate(z['ids'].tolist()):
            if tid in sc:
                D['run'].append(ri); D['tid'].append(tid); D['tr'].append(z); D['i'].append(i)
                for k, v in sc[tid].items():
                    D.setdefault(k, []).append(v)
    import zlib
    n = len(D['tid'])
    D = {k: (np.array(v) if k not in ('tr',) else v) for k, v in D.items()}
    D['y'] = D['correct'].astype(bool)
    D['fold'] = np.array([zlib.crc32(t.encode()) % 5 for t in D['tid']])
    fams = sorted(set(D['family'].tolist()))
    D['fams'], D['f'] = fams, np.array([fams.index(x) for x in D['family']])
    # per-trajectory features from the token-level arrays
    U = {k: np.zeros((n, NV * M.NE), np.float32) for k in ('gen', 'think', 'think64', 'prompt')}
    conf, lens, form = np.full((n, 4), np.nan), np.full((n, NV), np.nan), np.full(n, np.nan)
    base = (np.arange(NV) * M.NE)[None, :, None]
    for r in range(n):
        z, i = D['tr'][r], D['i'][r]
        a_, b_ = int(z['off'][i]), int(z['off'][i + 1])
        cls, npm = np.asarray(z['cls'][a_:b_]), int(z['n_prompt'][i])
        rt = np.asarray(z['route'][a_:b_]).astype(np.int64) + base
        th, an = (cls == 1) & (np.arange(b_ - a_) >= npm), (cls == 2) & (np.arange(b_ - a_) >= npm)
        for k, m in (('gen', th | an), ('think', th), ('think64', th & (np.cumsum(th) <= 64)), ('prompt', np.arange(b_ - a_) < npm)):
            U[k][r] = np.bincount(rt[m].ravel(), minlength=NV * M.NE)
        lpt, ett = np.asarray(z['lp_tok'][a_:b_], np.float64), np.asarray(z['ent_tok'][a_:b_], np.float64)
        if an.any():
            conf[r, 0], conf[r, 1] = lpt[an].mean(), lpt[an].min()
        if th.any():
            conf[r, 2], conf[r, 3] = ett[th].mean(), lpt[th].mean()
        la, lb_ = int(z['loff'][i]), int(z['loff'][i + 1])
        ak = np.asarray(z['lkind'][la:lb_]) == 2
        if ak.any():
            lens[r] = np.asarray(z['llp'][la:lb_], np.float64)[ak].mean(0)
            top1 = np.asarray(z['lrank'][la:lb_])[ak] == 0                                   # [positions, visits]
            form[r] = (NV - np.cumprod(top1[:, ::-1], 1).sum(1)).mean()                      # first visit from which the emitted token stays top-1 (48 = never)
    D.update(U=U, conf=conf, lens=lens, form=form, n=n)
    return D


def a1_pooled(D, wi, si):
    return np.stack([D['tr'][r]['pooled'][D['i'][r], wi, si] for r in range(D['n'])]).astype(np.float32)


def a1_surface(D):
    return np.c_[np.log1p(D['think_len']), np.log(np.maximum(D['prompt_len'], 1)), D['level'] == 'hard', ~D['closed']].astype(np.float64)      # no family indicator: the AUC is taken inside families


def a1_policies(D, s, m, cov=0.8):
    """What a correctness score buys: selective answering and the choice between two samples of one task (s: out-of-fold scores of the rows m)."""
    idx = np.nonzero(m)[0]
    sc = np.full(D['n'], np.nan); sc[idx] = s
    y, out = D['y'], {}
    for ri in np.unique(D['run']):
        k = (D['run'] == ri) & np.isfinite(sc)
        o = np.argsort(-sc[k])
        yy = y[k][o]
        out[f'run{ri}'] = {'n': int(k.sum()), 'acc': round(float(yy.mean()), 4), **{f'acc_at_cov{int(c * 100)}': round(float(yy[:max(int(len(yy) * c), 1)].mean()), 4) for c in (0.5, cov)},
                           'thr_cov80': float(np.sort(sc[k])[int(len(yy) * (1 - cov))])}
    if len(np.unique(D['run'])) >= 2:
        pos = {(t, r): i for i, (t, r) in enumerate(zip(D['tid'].tolist(), D['run'].tolist())) if np.isfinite(sc[i])}
        pairs = np.array([(pos[(t, 0)], pos[(t, 1)]) for t in sorted(set(D['tid'].tolist())) if (t, 0) in pos and (t, 1) in pos])
        if len(pairs) >= 20:
            a_, b_ = y[pairs[:, 0]].astype(float), y[pairs[:, 1]].astype(float)
            pick = np.where(sc[pairs[:, 0]] >= sc[pairs[:, 1]], a_, b_)
            rng, d = np.random.default_rng(0), pick - a_
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            dis = a_ != b_
            out['pair'] = {'tasks': len(pairs), 'acc_run0': round(float(a_.mean()), 4), 'acc_run1': round(float(b_.mean()), 4), 'acc_pick': round(float(pick.mean()), 4),
                           'acc_oracle': round(float(np.maximum(a_, b_).mean()), 4), 'acc_random': round(float((a_ + b_).mean() / 2), 4),
                           'pick_minus_run0': round(float(d.mean()), 4), 'ci95': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                           'discordant': int(dis.sum()), 'pick_right_on_discordant': round(float(pick[dis].mean()), 4) if dis.any() else None,
                           'phi': round(float(np.corrcoef(a_, b_)[0, 1]), 4) if a_.std() and b_.std() else None}
    return out


def a1_abort(D, s, m, k, fpr=0.1):
    """Early stop at thinking token k: recall of the failing runs at a fixed share of flagged correct runs, and the thinking tokens it frees."""
    y, L = D['y'][m], D['think_len'][m].astype(float)
    if y.all() or not y.any():
        return None
    thr = np.quantile(s[y], fpr)                      # correct runs below thr are flagged wrongly
    flag = s < thr
    return {'n': int(m.sum()), 'wrong': int((~y).sum()), 'thr': float(thr), 'recall_wrong': round(float(flag[~y].mean()), 4), 'flagged_correct': round(float(flag[y].mean()), 4),
            'think_tokens_freed_share': round(float((np.maximum(L - k, 0) * flag).sum() / max(L.sum(), 1)), 4)}


def a1_probe(a):
    names = a.names.split(',')
    D = a1_data(names)
    y, fam, fold, n = D['y'], D['f'], D['fold'], D['n']
    t0, P = time.time(), a.perms
    res = {'names': names, 'n': n, 'acc': round(float(y.mean()), 4), 'families': D['fams'], 'windows': A1_WIN, 'sites': A1_SITES,
           'acc_family': {f: round(float(y[fam == i].mean()), 4) for i, f in enumerate(D['fams'])}}
    # 1. baselines that need no trace of the stream
    res['baseline'] = {'surface': a1_cell(a1_surface(D), y, fam, fold, P, z=True)[0],
                       'confidence': a1_cell(D['conf'], y, fam, fold, P, z=True)[0],
                       'lens_curve': a1_cell(np.c_[D['lens'][:, list(A1_VIS)], D['form']], y, fam, fold, P, z=True)[0]}
    print(json.dumps({'baseline': res['baseline']}), flush=True)
    # 2. linear probes of the stream: window x site
    cells, keep = {}, {}
    for wi, w in enumerate(A1_WIN):
        for si, s in enumerate(A1_SITES):
            r, sc, m = a1_cell(a1_pooled(D, wi, si), y, fam, fold, P)
            cells[f'{w}@{s}'] = r
            if sc is not None:
                keep[(w, s)] = (sc, m)
        print(json.dumps({'window': w, **{s: (cells[f'{w}@{s}'].get('auc_strat'), cells[f'{w}@{s}'].get('null_p95')) for s in A1_SITES}, 'min': round((time.time() - t0) / 60, 1)}), flush=True)
    res['probe'] = cells
    full = [c for c in cells.values() if 'null' in c]           # 90 cells are searched: the best one is compared with the best cell of every permutation
    if full:
        nmax = np.max([c['null'] for c in full], 0)
        res['probe_max'] = {'cells': len(full), 'best': max(cells, key=lambda k: cells[k].get('auc_strat', 0)), 'auc_strat': max(c['auc_strat'] for c in full),
                            'null_max_mean': round(float(nmax.mean()), 4), 'null_max_p95': round(float(np.percentile(nmax, 95)), 4)}
        print(json.dumps({'probe_max': res['probe_max']}), flush=True)
    # 3. routing as features (usage of the 48 x 128 experts) and expert x family information
    Uf = {k: v / np.maximum(v.sum(1, keepdims=True), 1) * NV for k, v in D['U'].items()}
    res['route_probe'] = {k: a1_cell(np.where(D['U'][k].sum(1, keepdims=True) > 0, Uf[k], np.nan), y, fam, fold, P)[0] for k in Uf}
    print(json.dumps({'route_probe': res['route_probe']}), flush=True)
    C, F1 = D['U']['gen'].reshape(n, NV, M.NE).astype(np.float64), np.eye(len(D['fams']))[fam]
    rng = np.random.default_rng(1)
    tab = np.einsum('nve,nf->vef', C, F1)
    pf = tab[0].sum(0) / tab[0].sum()
    HF = float(-(pf[pf > 0] * np.log2(pf[pf > 0])).sum())
    mi = np.array([a1_mi(tab[v]) for v in range(NV)])
    nulls = np.array([[a1_mi(t) for t in np.einsum('nve,nf->vef', C, F1[rng.permutation(n)])] for _ in range(P)])
    cmi, cnull = np.zeros(NV), np.zeros((P, NV))          # I(expert; correct | family): tokens of the correct and of the wrong runs of one family
    for i in range(len(D['fams'])):
        k = fam == i
        if y[k].all() or not y[k].any():
            continue
        Y2, wgt = np.c_[y[k], ~y[k]].astype(float), tab[0][:, i].sum() / tab[0].sum()
        cmi += wgt * np.array([a1_mi(t) for t in np.einsum('nve,nf->vef', C[k], Y2)])
        for p in range(P):
            cnull[p] += wgt * np.array([a1_mi(t) for t in np.einsum('nve,nf->vef', C[k], Y2[rng.permutation(int(k.sum()))])])
    pe = tab / np.maximum(tab.sum(1, keepdims=True), 1)                  # p(expert | visit, family)
    pall = tab.sum(2) / np.maximum(tab.sum((1, 2))[:, None], 1)           # p(expert | visit)
    lift = pe / np.maximum(pall[:, :, None], 1e-12)
    spec = {f: [[int(v), int(e), round(float(lift[v, e, i]), 2), round(float(pe[v, e, i] * M.NE), 2)] for v, e in
                zip(*np.unravel_index(np.argsort(-(pe[:, :, i] * np.log2(np.maximum(lift[:, :, i], 1e-12))).ravel())[:8], (NV, M.NE)))] for i, f in enumerate(D['fams'])}
    res['experts'] = {'H_family_bits': round(HF, 4), 'mi_bits': mi.round(5).tolist(), 'mi_null': nulls.mean(0).round(5).tolist(), 'mi_excess_over_H': round(float((mi - nulls.mean(0)).mean() / HF), 4),
                      'mi_excess_by_group': {g: round(float((mi - nulls.mean(0))[list(vs)].mean()), 5) for g, vs in GROUPS.items()},
                      'cmi_correct_bits': cmi.round(6).tolist(), 'cmi_null': cnull.mean(0).round(6).tolist(), 'cmi_over_null': round(float(cmi.sum() / max(cnull.mean(0).sum(), 1e-12)), 3),
                      'specialists_visit_expert_lift_load': spec,
                      'n_specialist_pairs': {f: int(((lift[:, :, i] >= 4) & (pe[:, :, i] >= 2 / M.NE)).sum()) for i, f in enumerate(D['fams'])}}
    hp = T.route_path(types.SimpleNamespace(source='gguf', n=2048))
    if os.path.exists(hp):           # background: the same reference on the held calibration texts (en / code / ru); routing only, no text is read
        H = np.zeros((NV, M.NE))
        for r in torch.load(hp).values():
            for v in range(NV):
                H[v] += np.bincount(r[v].numpy().ravel(), minlength=M.NE)
        ph = H / H.sum(1, keepdims=True)
        lr = np.log2(np.maximum(pall, 1e-12) / np.maximum(ph, 1e-12))
        mid = (pall + ph) / 2
        js = 0.5 * (np.where(pall > 0, pall * np.log2(np.maximum(pall, 1e-30) / mid), 0).sum(1) + np.where(ph > 0, ph * np.log2(np.maximum(ph, 1e-30) / mid), 0).sum(1))
        sel = (lr >= 1) & (pall >= 1 / M.NE)                 # used at least twice as often as on ordinary text, and not rare
        by_layer = {}
        for v, (l, p) in enumerate(M.SCHED):
            by_layer.setdefault(l, set()).update(np.nonzero(sel[v])[0].tolist())
        res['experts']['vs_held'] = {'js_bits_by_visit': js.round(4).tolist(), 'analytic_pairs': int(sel.sum()), 'mass_covered': round(float((pall * sel).sum() / NV), 4),
                                     'analytic_experts_by_layer': {int(l): sorted(int(e) for e in s) for l, s in by_layer.items()},
                                     'share_of_expert_slots': round(sum(len(s) for s in by_layer.values()) / (M.NL * M.NE), 4)}
    print(json.dumps({'experts': {k: v for k, v in res['experts'].items() if k in ('mi_excess_over_H', 'mi_excess_by_group', 'cmi_over_null')}}), flush=True)
    # 4. lens: where the emitted answer token becomes the prediction
    ok = np.isfinite(D['form'])
    res['lens'] = {'lp_correct': np.nanmean(D['lens'][y & ok], 0).round(3).tolist() if (y & ok).any() else None, 'lp_wrong': np.nanmean(D['lens'][~y & ok], 0).round(3).tolist() if (~y & ok).any() else None,
                   'form_visit_correct': round(float(D['form'][y & ok].mean()), 2) if (y & ok).any() else None, 'form_visit_wrong': round(float(D['form'][~y & ok].mean()), 2) if (~y & ok).any() else None,
                   'form_auc_strat': round(auc_strat(-D['form'][ok], y[ok], fam[ok]), 4),
                   'form_visit_family': {f: round(float(D['form'][ok & (fam == i)].mean()), 2) for i, f in enumerate(D['fams']) if (ok & (fam == i)).any()}}
    # 5. when the error becomes predictable, and what the score buys
    best = {w: max((s for s in A1_SITES if (w, s) in keep), key=lambda s: cells[f'{w}@{s}']['auc_strat'], default=None) for w in A1_WIN}
    res['best_site'] = best
    res['onset'] = {w: {'site': best[w], **cells[f'{w}@{best[w]}']} for w in ['think0'] + [f'cum{k}' for k in A1_CUM] + ['q1', 'q2', 'q3', 'q4', 'think_end', 'ans'] if best[w]}
    res['policy'] = {w: a1_policies(D, *keep[(w, best[w])]) for w in A1_FREEZE if best[w]}
    res['abort'] = {f'cum{k}': a1_abort(D, *keep[(f'cum{k}', best[f'cum{k}'])], k) for k in A1_CUM if best[f'cum{k}']}
    res['scores'] = {w: {f'{D["tid"][i]}|{names[D["run"][i]]}': round(float(v), 5) for i, v in zip(np.nonzero(keep[(w, best[w])][1])[0], keep[(w, best[w])][0])}
                     for w in A1_FREEZE if best[w]}          # out-of-fold scores of the frozen windows per trajectory (for follow-up comparisons on dev)
    print(json.dumps({'onset': {w: (v['site'], v['auc_strat'], v['null_p95'], v['n']) for w, v in res['onset'].items()}}), flush=True)
    print(json.dumps({'policy': res['policy'], 'abort': res['abort']}), flush=True)
    json.dump(res, open(a1p(f'probe_{a.tag}.json'), 'w'), indent=1)
    if a.freeze:        # the probes fitted on all dev rows, their thresholds from the out-of-fold scores: nothing is chosen on test
        fz = {}
        for w in A1_FREEZE:
            if not best[w]:
                continue
            wi, si = A1_WIN.index(w), A1_SITES.index(best[w])
            X = a1_pooled(D, wi, si).astype(np.float64)
            m = np.isfinite(X).all(1)
            mu = X[m].mean(0)
            A = X[m] - mu
            K = A @ A.T
            wv = A.T @ np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), y[m] - y[m].mean())
            oof = keep[(w, best[w])][0]
            fz.update({f'{w}_site': si, f'{w}_mu': mu.astype(np.float32), f'{w}_w': wv.astype(np.float32), f'{w}_thr_cov80': np.quantile(oof, 0.2),
                       f'{w}_thr_abort': np.quantile(oof[y[m]], 0.1), f'{w}_dev_auc_strat': cells[f'{w}@{best[w]}']['auc_strat']})
        np.savez(a1p(f'frozen_{a.tag}.npz'), **fz)
        print('frozen', a1p(f'frozen_{a.tag}.npz'), flush=True)
    print('A1_PROBE_DONE', a1p(f'probe_{a.tag}.json'), f'{(time.time() - t0) / 60:.1f} min', flush=True)


def a1_apply(a):
    """The frozen probes on other traces (the test split): AUC, selective answering with the dev threshold, choice between two samples."""
    D, fz = a1_data(a.names.split(',')), np.load(a1p(f'frozen_{a.tag}.npz'))
    y, fam, res = D['y'], D['f'], {'names': a.names.split(','), 'n': D['n'], 'acc': round(float(D['y'].mean()), 4)}
    for w in A1_FREEZE:
        if f'{w}_w' not in fz:
            continue
        X = a1_pooled(D, A1_WIN.index(w), int(fz[f'{w}_site'])).astype(np.float64)
        m = np.isfinite(X).all(1)
        s = (X[m] - fz[f'{w}_mu']) @ fz[f'{w}_w']
        keep_ = s >= float(fz[f'{w}_thr_cov80'])
        flag = s < float(fz[f'{w}_thr_abort'])
        res[w] = {'site': A1_SITES[int(fz[f'{w}_site'])], 'n': int(m.sum()), 'dev_auc_strat': float(fz[f'{w}_dev_auc_strat']), 'auc': round(auc(s, y[m]), 4), 'auc_strat': round(auc_strat(s, y[m], fam[m]), 4),
                  'coverage': round(float(keep_.mean()), 4), 'acc_kept': round(float(y[m][keep_].mean()), 4) if keep_.any() else None, 'acc_all': round(float(y[m].mean()), 4),
                  'abort_recall_wrong': round(float(flag[~y[m]].mean()), 4) if (~y[m]).any() else None, 'abort_flagged_correct': round(float(flag[y[m]].mean()), 4) if y[m].any() else None,
                  'policy': a1_policies(D, s, m)}
    json.dump(res, open(a1p(f'apply_{a.tag}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def a1_main(argv):
    ap = argparse.ArgumentParser(prog='ink_diag.py a1')
    ap.add_argument('step', choices=['tasks', 'run', 'score', 'trace', 'probe', 'apply'])
    ap.add_argument('--per-family', type=int, default=50); ap.add_argument('--split', default='dev', choices=['dev', 'test']); ap.add_argument('--name', default='ref_dev_g')
    ap.add_argument('--names', default='ref_dev_g,ref_dev_s'); ap.add_argument('--tag', default='ref'); ap.add_argument('--model', default=M.GGUF_REF); ap.add_argument('--gguf', default=M.GGUF_REF)
    ap.add_argument('--temp', type=float, default=0.0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--effort', default='low', help='reasoning_effort of the request (the stand uses low)')
    ap.add_argument('--slots', type=int, default=8); ap.add_argument('--ctx', type=int, default=8192, help='context per slot'); ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--ngl', type=int, default=99); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=4608, help='trace: tokens of a trajectory kept'); ap.add_argument('--long', type=int, default=2304, help='trace: longer trajectories run without resident experts'); ap.add_argument('--lens-ans', type=int, default=32); ap.add_argument('--lens-think', type=int, default=32)
    ap.add_argument('--save-every', type=int, default=100); ap.add_argument('--gen', default='', help='trace: another jsonl with id / prompt_tokens / gen_tokens (one --names entry)')
    ap.add_argument('--perms', type=int, default=20); ap.add_argument('--freeze', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(A1, exist_ok=True)
    {'tasks': a1_tasks, 'run': a1_run, 'score': lambda a: a1_score(a.name), 'trace': a1_trace, 'probe': a1_probe, 'apply': a1_apply}[a.step](a)


# ================================================================ KV: one K/V bank for the three loop passes (papers/hyp/KV1_sources.md, section 7)
# The looped global blocks 11 and 17 keep one KV slot per pass (6 of the 8 global slots). Joint-KV of the Multi-Branch Transformer
# (arXiv 2611.19800) gives all the branches of one depth one bank; here the "branches" are the passes. Reference model only, no training:
#   fit    clean pass over train sequences: K / V / Q of the 6 visits -> similarity of the passes, PCA of the stacked passes (keys in the
#          metric of the pass's queries), share of the energy a bank of r numbers per head keeps
#   eval   held sequences: KL(clean || model whose earlier tokens are read from the bank), a token always reads its own K / V of the current
#          pass (decoding with one token per batch: the pessimistic case, inside a prefill chunk more tokens are exact)
# Variants: last (Dory last_loop: K/V of pass 3), last23 (pass 1 keeps its slot), mean, first, pcaR (bank of R numbers per head = R/128 slots,
#           linear read maps per pass), pK<r>V<r> (different ranks of the key and the value bank; 384 = separate slots), any of them with
#           @11 or @17 (only that block), parts joined by + (pK128V128@11+pK128V256@17). gK<r>V<r> / mK<r>V<r>: the same budget with a rank per
#           head (kv_alloc: the largest eigenvalues over all heads; m: weighted by the attention mass a head puts on the history). A suffix :att / :att1 / :atth takes the bank fitted
#           with the tokens weighted by the attention they received (plus a floor of 0.1 / 1 / square root) and the queries by the attention
#           they gave: KL of two attention rows ~ half the variance of the logit error under the attention, so the read keys matter. The bank of iteration n is built from the K/V of
#           iteration n-1 (iteration 0 = clean): the history of a real run was itself computed with the bank.
#   .venv/bin/python lb/ink_diag.py kv --device cuda --tag ref_n2048 --n 2048        (GPU: the caller holds gpu.busy)
KV_LAYERS = (11, 17)
KV_FIRST, KV_END = 11, M.CORE0 + (M.NPASS - 1) * (M.CORE1 - M.CORE0) + 12        # first visit that reads a loop slot; visit after (17, pass 3)


def kv_fit(X, Q=None, w=None, mq=None):
    """PCA of the three passes stacked per KV head. X: 3 x [N, NKV, HD]; Q: 3 x [N, NH, HD] (keys: error weighted by the second moment
    of the queries that read them) or None; w [N, NKV]: weight of a token (attention it received), mq: 3 x [N, NH] weight of a query
    (attention it gave to earlier tokens). -> mu [3, NKV, HD], S / Si [3, NKV, HD, HD], U [NKV, 3 HD, 3 HD], ev [NKV, 3 HD] (descending)."""
    X = [x.reshape(-1, M.NKV, M.HD).double() for x in X]
    w = torch.ones(X[0].shape[:2], dtype=torch.float64) if w is None else w.double()
    w = w / w.sum(0)
    mu = torch.stack([(x * w[..., None]).sum(0) for x in X])
    S = Si = torch.eye(M.HD, dtype=torch.float64).expand(M.NPASS, M.NKV, M.HD, M.HD)
    if Q is not None:
        S, Si = [], []
        for p, q in enumerate(Q):
            q = q.reshape(-1, M.NKV, M.NH // M.NKV, M.HD).double()
            c = torch.ones(q.shape[:3], dtype=torch.float64) if mq is None else mq[p].reshape(q.shape[:3]).double()
            lam, e = torch.linalg.eigh(torch.einsum('ngh,ngha,nghb->gab', c, q, q) / c.sum((0, 2))[:, None, None])
            lam = lam.clamp(min=1e-4 * lam.max(-1, keepdim=True).values).sqrt()
            S.append((e * lam[:, None, :]) @ e.transpose(1, 2)); Si.append((e / lam[:, None, :]) @ e.transpose(1, 2))
        S, Si = torch.stack(S), torch.stack(Si)
    Y = torch.cat([torch.einsum('nga,gab->ngb', x - m, s) for x, m, s in zip(X, mu, S)], -1)
    ev, U = torch.linalg.eigh(torch.einsum('ng,nga,ngb->gab', w, Y, Y))
    return {'mu': mu.float(), 'S': S.float(), 'Si': Si.float(), 'U': U.flip(-1).float(), 'ev': ev.flip(-1).float()}


def kv_code(f, X, r):
    """The passes X (3 x [B, T, NKV, HD]) through a bank of r numbers per head and token -> the three decoded passes."""
    Y = torch.cat([torch.einsum('ntga,gac->ntgc', x.float() - m, s) for x, m, s in zip(X, f['mu'], f['S'])], -1)
    rmax = int(r.max()) if torch.is_tensor(r) else r            # r: one rank, or a rank per KV head [NKV]
    U = f['U'][..., :rmax]
    c = torch.einsum('btga,gar->btgr', Y, U)
    if torch.is_tensor(r):
        c = c * (torch.arange(rmax, device=c.device) < r.to(c.device)[:, None]).to(c.dtype)
    Y = torch.einsum('btgr,gar->btga', c, U)
    return [torch.einsum('ntga,gac->ntgc', Y[..., p * M.HD:(p + 1) * M.HD], f['Si'][p]) + f['mu'][p] for p in range(M.NPASS)]


def kv_alloc(ev, r, wgt=None, floor=16):
    """Ranks per KV head with the mean r: the NKV * r largest (weighted) eigenvalues over all heads, at least floor per head.
    Minimises the sum over heads of the dropped eigenvalues = of the mean squared logit error (keys) under the same budget."""
    x = (ev.double() * (1 if wgt is None else wgt.double().to(ev.device)[:, None]))[:, floor:]
    thr = x.flatten().topk(M.NKV * (r - floor)).values[-1]
    return floor + (x >= thr).sum(1)


class KVBank:
    """Hook of Inkling.attention. Keeps the K / V (and Q if .keep_q) of the current run in .new; with .var set, the earlier tokens of
    a visit of .layers are read from the bank built from the K / V of the previous run (.old)."""

    def __init__(self):
        self.plan, self.old, self.new, self.q, self.w, self.keep_q, self.fit = {}, None, {}, {}, {}, False, None      # plan: {layer: variant}

    def set(self, spec):        # 'last', 'pca128@11', 'pK128V128@11+pK128V256@17' -> the plan
        self.plan = {}
        for part in (spec.split('+') if spec else []):
            nm, _, only = part.partition('@')
            self.plan.update({i: nm for i in ([int(only)] if only else KV_LAYERS)})

    def seen(self, i, ps, a):       # attention [B, NH, T, T] of a clean visit -> mass a key received from later tokens [B, T, NKV], mass a query gave to earlier tokens [B, T, NH]
        if i in KV_LAYERS:
            a = a - torch.diag_embed(a.diagonal(dim1=-2, dim2=-1))
            self.w[(i, ps)] = (a.sum(2).view(a.shape[0], M.NKV, M.NH // M.NKV, -1).sum(2).transpose(1, 2), a.sum(3).transpose(1, 2))

    def __call__(self, i, ps, q, k, v):
        if i not in KV_LAYERS:
            return None, None
        self.new[(i, ps)] = (k, v)
        if self.keep_q:
            self.q[(i, ps)] = q
        var, _, fn = (self.plan.get(i) or '').partition(':')         # ':att' etc.: the fit with attention weights
        if not var:
            return None, None
        fn = fn or 'pca'
        K, V = ([self.old[(i, p)][j] for p in range(M.NPASS)] for j in (0, 1))
        if var == 'last':
            return K[-1], V[-1]
        if var == 'first':
            return K[0], V[0]
        if var == 'last23':
            return (None, None) if ps == 0 else (K[-1], V[-1])
        if var == 'mean':
            return torch.stack(K).mean(0), M.urms(torch.stack(V).mean(0))
        rk, rv = (int(var[3:]),) * 2 if var.startswith('pca') else [int(x) for x in var[2:].split('V')]       # pcaR or pK<r>V<r>
        full = M.NPASS * M.HD                   # a bank of full rank is the separate slots: nothing to replace
        if var[0] in 'gm':                      # gK<r>V<r> / mK<r>V<r>: r is the mean over the heads, ranks by kv_alloc (m: weighted by the attention mass on the history)
            fk, fv = self.fit[(i, 'k', fn)], self.fit[(i, 'v', fn)]
            ms = fk['mass'] if var[0] == 'm' else None
            rk, rv = kv_alloc(fk['ev'], rk, ms), kv_alloc(fv['ev'], rv, None if ms is None else ms ** 2)
            return kv_code(fk, K, rk)[ps], kv_code(fv, V, rv)[ps]
        return (None if rk == full else kv_code(self.fit[(i, 'k', fn)], K, rk)[ps]), (None if rv == full else kv_code(self.fit[(i, 'v', fn)], V, rv)[ps])


@torch.no_grad()
def kv_run(model, codec, toks, st0=None, end=NV):
    """Visits 0..end-1, or KV_FIRST..end-1 from the state st0. -> final hidden (None if stopped early), state before visit KV_FIRST."""
    pos = torch.arange(toks.shape[1], device=toks.device)
    st, s11 = (snap(st0), st0) if st0 is not None else (model.begin(toks), None)
    model.force = model.record = None
    for v in range(KV_FIRST if st0 is not None else 0, end):
        if v == KV_FIRST and st0 is None:
            s11 = snap(st)
        model.step(st, v, pos, codec)
    return (model.final_hidden(st) if end == NV else None), s11


def kv_main(argv):
    ap = argparse.ArgumentParser(prog='ink_diag.py kv')
    ap.add_argument('--tag', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--gguf', default=M.GGUF_REF); ap.add_argument('--out-dir', default=T.WORK)
    ap.add_argument('--n', type=int, default=1024, help='tokens per sequence (prefix of a 2048-token sequence)')
    ap.add_argument('--held', default='1,4,7,10,13,15,18,20,22', help='held sequences of the KL (en 0-8, code 9-16, ru 17-22)')
    ap.add_argument('--fit-seqs', type=int, default=8, help='train sequences of the fit, evenly spaced')
    ap.add_argument('--variants', default='last,last23,mean,pca128,pca256,last@11,last@17')
    ap.add_argument('--iters', type=int, default=2); ap.add_argument('--batch', type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out_path = os.path.join(a.out_dir, f'kv_joint_{a.tag}.json')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    dev, cpu, t0 = a.device, a.device == 'cpu', time.time()
    src = M.GGUFSrc(a.gguf)
    cd = CachedTeacher(a.gguf, device=dev, dtype=torch.float32, resident=[], fallback=M.GGUFCodec(src, dev, torch.float32))
    tm = M.Inkling(M.dense_from_gguf(src), cd, dev, torch.float32, store=torch.float32 if cpu else torch.float16)
    tm.seq_ckpt, hook = False, KVBank()
    tm.kv = hook
    ns = types.SimpleNamespace(n=2048)
    S_tr, S_he = T.seqs(ns, 'train'), T.seqs(ns, 'held')
    fit_ids = sorted(set(np.linspace(0, len(S_tr) - 1, a.fit_seqs).round().astype(int).tolist()))
    ids = [int(x) for x in a.held.split(',')]
    dom = [next(d for d, lo, hi in T.HELD_DOM if lo <= i < hi) for i in ids]
    res = {'args': vars(a), 'fit_ids': fit_ids, 'domains': dom}
    print(f'loaded {time.time() - t0:.0f}s; fit {len(fit_ids)} train seqs, KL on {len(ids)} held seqs x {a.n} tokens', flush=True)

    def save():
        json.dump(res, open(out_path + '.tmp', 'w')); os.replace(out_path + '.tmp', out_path)

    # ---- fit: clean K / V / Q of the six loop slots on train sequences
    acc, hook.keep_q = {(i, p): ([], [], [], [], []) for i in KV_LAYERS for p in range(M.NPASS)}, True
    for o in range(0, len(fit_ids), a.batch):
        hook.new, hook.q, hook.w = {}, {}, {}
        kv_run(tm, cd, S_tr[fit_ids[o:o + a.batch], :a.n].to(dev), end=KV_END)
        for key in acc:
            for j, x in enumerate((*hook.new[key], hook.q[key])):
                acc[key][j].append(x.reshape(-1, x.shape[-2], M.HD).cpu())
            for j, x in enumerate(hook.w[key]):
                acc[key][3 + j].append(x.reshape(-1, x.shape[-1]).cpu())
    hook.keep_q, hook.q, hook.w, hook.fit, res['fit'] = False, {}, {}, {}, {}
    cos = lambda x, y: [round(float(c), 4) for c in F.cosine_similarity(x, y, -1).mean(0)]       # per KV head
    for i in KV_LAYERS:
        K, V, Q = ([torch.cat(acc[(i, p)][j]) for p in range(M.NPASS)] for j in range(3))
        fk, fv = kv_fit(K, Q), kv_fit(V)
        W, Mq = ([torch.cat(acc[(i, p)][j]) for p in range(M.NPASS)] for j in (3, 4))
        mass = torch.stack(Mq).double().mean((0, 1)).view(M.NKV, M.NH // M.NKV).mean(1).float()      # attention a query gives to earlier tokens, per KV head
        fk['mass'] = fv['mass'] = mass
        wt = sum(W).double()
        wt = wt / wt.mean(0)                    # attention a token received over the three passes, mean 1 per KV head
        for fn, tw in (('att', wt + 0.1), ('att1', wt + 1.0), ('atth', wt.sqrt() + 0.1)):       # the floor keeps the never-read tokens from rising
            for nm, f in (('k', kv_fit(K, Q, tw, Mq)), ('v', kv_fit(V, None, tw))):
                f['mass'] = mass
                hook.fit[(i, nm, fn)] = {k_: t.to(dev) for k_, t in f.items()}
        keep = lambda f, r: [round(float(x), 4) for x in f['ev'][:, :r].sum(-1) / f['ev'].sum(-1)]
        row = {'tokens': int(K[0].shape[0])}
        for nm, X, f in (('k', K, fk), ('v', V, fv)):
            row[nm] = {'cos12': cos(X[0], X[1]), 'cos23': cos(X[1], X[2]), 'cos13': cos(X[0], X[2]),
                       'rel_to_last': [round(float((X[p] - X[2]).square().sum() / X[p].square().sum()), 4) for p in (0, 1)],
                       'energy128': keep(f, 128), 'energy256': keep(f, 256)}
            hook.fit[(i, nm, 'pca')] = {k_: t.to(dev) for k_, t in f.items()}
        row['mass'], row['alloc'] = [round(float(x), 4) for x in mass], {}
        for md in 'gm':                         # ranks per head and the dropped (weighted) eigenvalue sum relative to the equal ranks: the prediction, printed before the eval
            for nm, f, wg in (('k', fk, mass if md == 'm' else None), ('v', fv, mass ** 2 if md == 'm' else None)):
                for r in (128, 192, 256):
                    rr = kv_alloc(f['ev'], r, wg)
                    e = f['ev'].double() * (1 if wg is None else wg.double()[:, None])
                    tail = lambda q: float(sum(e[g, int(q[g]):].sum() for g in range(M.NKV)))
                    row['alloc'][f'{md}{nm}{r}'] = {'ranks': rr.tolist(), 'tail_ratio': round(tail(rr) / tail([r] * M.NKV), 4)}
        print(json.dumps({'layer': i, 'mass': row['mass'], 'alloc': row['alloc']}), flush=True)
        res['fit'][f'L{i}'] = row
        m = lambda x: round(float(np.mean(x)), 3)
        print(json.dumps({'layer': i, **{f'{nm}_{s_}': m(row[nm][s_]) for nm in 'kv' for s_ in ('cos12', 'cos23', 'cos13', 'energy128', 'energy256')},
                          'min': round((time.time() - t0) / 60, 1)}), flush=True)
    del acc
    save()

    # ---- eval: KL to the clean model on held sequences
    variants = a.variants.split(',')
    kl = {(nm, it): [] for nm in variants for it in range(a.iters)}
    t1 = {key: [] for key in kl}
    for o in range(0, len(ids), a.batch):
        toks = S_he[ids[o:o + a.batch], :a.n].to(dev)
        hook.set(''); hook.new = {}
        hT, s11 = kv_run(tm, cd, toks)
        clean = dict(hook.new)
        for nm in variants:
            hook.set(nm); hook.old = clean
            for it in range(a.iters):
                hook.new = {}
                k, t = klvec(tm, kv_run(tm, cd, toks, s11)[0], hT)
                kl[(nm, it)].append(k.reshape(toks.shape[0], -1)); t1[(nm, it)].append(t.reshape(toks.shape[0], -1))
                hook.old = dict(hook.new)
        hook.set('')
        print(f'held batch {o // a.batch + 1} of {-(-len(ids) // a.batch)}: {(time.time() - t0) / 60:.1f} min', flush=True)
    res['eval'] = {}
    for nm in variants:
        for it in range(a.iters):
            k, t = np.concatenate(kl[(nm, it)]), np.concatenate(t1[(nm, it)])           # [seqs, n]
            per = k.mean(1)
            h = k.shape[1] // 2
            r = {'kl': round(float(k.mean()), 5), 'kl_se_seq': round(float(per.std(ddof=1) / np.sqrt(len(per))), 5) if len(per) > 1 else None,
                 'top1_agree': round(float(t.mean()), 4), 'kl_first_half': round(float(k[:, :h].mean()), 5), 'kl_second_half': round(float(k[:, h:].mean()), 5),
                 'kl_dom': {d: round(float(np.mean([per[j] for j in range(len(dom)) if dom[j] == d])), 5) for d in dict.fromkeys(dom)}}
            res['eval'][f'{nm}/it{it + 1}'] = r
            print(json.dumps({'cfg': f'{nm}/it{it + 1}', **r}), flush=True)
    save()
    np.savez_compressed(out_path.replace('.json', '.kl.npz'), **{f'{nm}_it{it + 1}': np.concatenate(v) for (nm, it), v in kl.items()})
    print('KV_DONE', out_path, f'{(time.time() - t0) / 60:.1f} min', flush=True)


# ================================================================ SKIP: fewer loop passes as a draft (self-speculative decoding)
# How often does the model with one or two passes of blocks 6-17 predict the token of the full model? Reference only, held sequences.
#   variants: p1 = prelude, pass 1, coda;  p12 = passes 1-2;  p13 = passes 1 and 3 (pass 3 reads the messages of pass 1)
#   .venv/bin/python lb/ink_diag.py skip --device cuda --tag ref_n2048 --n 2048
def skip_main(argv):
    ap = argparse.ArgumentParser(prog='ink_diag.py skip')
    ap.add_argument('--tag', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--gguf', default=M.GGUF_REF); ap.add_argument('--out-dir', default=T.WORK)
    ap.add_argument('--n', type=int, default=1024); ap.add_argument('--held', default='1,4,7,10,13,15,18,20,22')
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out_path = os.path.join(a.out_dir, f'skip_{a.tag}.json')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    dev, cpu = a.device, a.device == 'cpu'
    src = M.GGUFSrc(a.gguf)
    cd = CachedTeacher(a.gguf, device=dev, dtype=torch.float32, resident=[], fallback=M.GGUFCodec(src, dev, torch.float32))
    tm = M.Inkling(M.dense_from_gguf(src), cd, dev, torch.float32, store=torch.float32 if cpu else torch.float16)
    tm.seq_ckpt = False
    S_he = T.seqs(types.SimpleNamespace(n=2048), 'held')
    ids = [int(x) for x in a.held.split(',')]
    dom = [next(d for d, lo, hi in T.HELD_DOM if lo <= i < hi) for i in ids]
    L = M.CORE1 - M.CORE0
    pre, coda = list(range(M.CORE0)), list(range(M.CORE0 + M.NPASS * L, NV))
    ps = lambda p: list(range(M.CORE0 + p * L, M.CORE0 + (p + 1) * L))
    plans = {'p1': pre + ps(0) + coda, 'p12': pre + ps(0) + ps(1) + coda, 'p13': pre + ps(0) + ps(2) + coda}      # a pass after the first needs the bank of a pass before it
    acc = {k: ([], [], []) for k in plans}

    @torch.no_grad()
    def run(toks, visits):
        pos = torch.arange(toks.shape[1], device=toks.device)
        st = tm.begin(toks)
        tm.force = tm.record = None
        for v in visits:
            tm.step(st, v, pos, cd)
        return tm.final_hidden(st)

    for j, i in enumerate(ids):
        toks = S_he[[i], :a.n].to(dev)
        hT = run(toks, list(range(NV)))
        for nm, visits in plans.items():
            h = run(toks, visits)
            k, t = klvec(tm, h, hT)
            acc[nm][0].append(float(k.mean())); acc[nm][1].append(float(np.asarray(t, dtype=np.float64).mean())); acc[nm][2].append(dom[j])
        print(f'held {j + 1} of {len(ids)}', {nm: (round(v[0][-1], 4), round(v[1][-1], 4)) for nm, v in acc.items()}, flush=True)
    res = {'args': vars(a), 'visits': {k: len(v) for k, v in plans.items()}, 'full_visits': NV,
           'eval': {nm: {'kl': round(float(np.mean(v[0])), 5), 'top1_agree': round(float(np.mean(v[1])), 4),
                         'top1_dom': {d: round(float(np.mean([x for x, dd in zip(v[1], v[2]) if dd == d])), 4) for d in dict.fromkeys(dom)}} for nm, v in acc.items()}}
    json.dump(res, open(out_path, 'w'))
    for nm, r in res['eval'].items():
        print(json.dumps({'cfg': nm, 'visits': res['visits'][nm], **r}), flush=True)
    print('SKIP_DONE', out_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', default='trace,groups,noise'); ap.add_argument('--tag', default='V2c')
    ap.add_argument('--student-vq', default='inkref/vq_V2.pt'); ap.add_argument('--init', default='V2_c_s100')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--n', type=int, default=256, help='tokens per sequence'); ap.add_argument('--off', type=int, default=0)
    ap.add_argument('--seqs', default='4,12,20', help='held sequences of 2048 (en 0-8, code 9-16, ru 17-22)')
    ap.add_argument('--eps', type=float, default=0.05); ap.add_argument('--noise-visits', default='5,11,17,23,29,35,41,47')
    ap.add_argument('--gguf', default=M.GGUF_REF); ap.add_argument('--out-dir', default=T.WORK); ap.add_argument('--gains', default='1.03,1.06,1.1'); ap.add_argument('--gain-from', default='', help='gainv: diag_h4_*.json with a trace')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_path = os.path.join(a.out_dir, f'diag_h4_{a.tag}.json')
    assert not os.path.exists(out_path), f'{out_path} exists: choose another --tag'
    dev, cpu = a.device, a.device == 'cpu'
    xd = 'f32' if cpu else 'f16'
    args = types.SimpleNamespace(student_vq=a.student_vq, layer_list=list(range(M.NL)), xdtype=xd, train_tables=False, lr=2e-3, units=None, student_gguf=None,
                                 source='gguf', dtype='f32', gguf=a.gguf, h16=False, mask='auto', vocab_map='none', router_lr=2e-5, steer_lr=1e-3,
                                 steer='norms,ctrl', init=a.init, tag=a.init, code_layers=None, n=2048)
    S = T.seqs(args, 'held')
    ids = [int(x) for x in a.seqs.split(',')]
    toks = torch.stack([S[i][a.off:a.off + a.n] for i in ids]).to(dev)
    dom = [next(d for d, lo, hi in T.HELD_DOM if lo <= i < hi) for i in ids]
    t0 = time.time()
    src = M.GGUFSrc(a.gguf)
    cdT = Tap(CachedTeacher(a.gguf, device=dev, dtype=torch.float32, resident=[], fallback=M.GGUFCodec(src, dev, torch.float32)))
    tm = M.Inkling(M.dense_from_gguf(src), cdT, dev, torch.float32, store=torch.float32 if cpu else torch.float16)
    if cpu:           # the 9 GB of indices stay in the file mapping (page cache) instead of the process memory
        cdS = M.VQCodec(None, args.layer_list, dev, torch.float32, state=torch.load(a.student_vq, mmap=True, weights_only=False))
    else:
        cdS = T.load_student(args, dev)
    sm = T.student_model(args, dev, cdS)
    for k in ('embed', 'unembed'):          # identical frozen matrices: one copy for both models
        assert torch.equal(sm.p[k][:64], tm.p[k][:64])
        sm.p[k] = tm.p[k]
    if a.init:
        T.load_state(args, cdS, sm, T.optimizer(args, cdS, sm), 'ink_e2e')
    for p in list(sm.parameters()) + list(cdS.parameters()):
        p.requires_grad_(False)
    cdSt = Tap(cdS)
    comp = {l: torch.exp(sm.smul[f'L{l}_mlp_norm']).float() for l in range(M.NL) if f'L{l}_mlp_norm' in sm.smul}      # student mlp_norm scale / original
    res = {'args': vars(a), 'domains': dom, 'tokens': int(toks.numel()), 'sched': M.SCHED,
           'steer_drift': {k: round(float(v.abs().mean()), 5) for k, v in sm.smul.items() if k.endswith('mlp_norm') or not k.startswith('L')},
           'router_drift': [round(rel(sm.routers[l].weight, tm.routers[l].weight), 5) for l in range(M.NL)]}
    print(f'loaded {time.time() - t0:.0f}s; tokens {tuple(toks.shape)} {dom}', flush=True)

    def save():
        json.dump(res, open(out_path + '.tmp', 'w')); os.replace(out_path + '.tmp', out_path)

    def stat(name, hid, extra=None):
        k, t1 = klvec(tm, hid, hT)
        B = toks.shape[0]
        r = {'kl': round(float(k.mean()), 5), 'top1': round(float(t1.mean()), 4), 'kl_dom': {d: round(float(k.reshape(B, -1)[j].mean()), 5) for j, d in enumerate(dom)},
             'kl_se': round(float(k.std() / np.sqrt(len(k))), 5), **(extra or {})}
        KV[name] = k
        print(json.dumps({'cfg': name, **{x: y for x, y in r.items() if x != 'err'}, 'min': round((time.time() - t0) / 60, 1)}), flush=True)
        return r

    KV = {}
    # clean teacher and free student: states, MoE outputs, routing
    cdT.on = True
    hT, _, befT, aftT, recT = run(tm, cdT, toks, keep=True, record=True)
    yT, cdT.on, cdT.out = dict(cdT.out), False, {}
    routeT = {v: recT[v][0] for v in range(NV)}
    print(f'teacher pass {time.time() - t0:.0f}s', flush=True)
    cdSt.on = True
    hS, errS, befS, aftS, recS = run(sm, cdSt, toks, keep=True, record=True, ref=aftT)
    yS, cdSt.on, cdSt.out = dict(cdSt.out), False, {}
    res['student'] = stat('student_free', hS, {'err': errS})
    save()

    if 'trace' in a.what.split(','):
        rows, cdT.cd.keep = [], True
        for v, (l, p) in enumerate(M.SCHED):
            iS, wS, xS = recS[v]
            iT, wT, xT = recT[v]
            xc = xS / comp[l] if l in comp else xS          # the input as the teacher's router and experts expect it
            hs_, ht_ = aftS[v].float(), aftT[v].float()
            iR, wR = tm.routers[l](xc)                      # teacher router on the student's input
            _, wF = tm.routers[l](xc, iT)                   # clean teacher selection, weights from the student's input
            y_ss, y_t = yS[(l, p)], yT[(l, p)]
            y_ts = cdT.cd(l, p, xc, iS, wS)
            y_tr = cdT.cd(l, p, xc, iR, wR)
            y_tf = cdT.cd(l, p, xc, iT, wF)
            n2 = float(y_t.square().sum())
            sT = torch.sigmoid(F.linear(xT.float(), tm.routers[l].weight)) + tm.routers[l].bias
            sR = torch.sigmoid(F.linear(xc.float(), tm.routers[l].weight)) + tm.routers[l].bias
            top = sT.topk(M.TOPK + 1, -1).values
            ov = lambda x, y: float((x[:, :, None] == y[:, None, :]).any(1).float().mean())
            rows.append({'visit': v, 'layer': l, 'pass': p,
                         'err_stream': round(rel(hs_, ht_), 5), 'norm_ratio': round(float((hs_.norm(dim=-1) / ht_.norm(dim=-1)).mean()), 5),
                         'cos_stream': round(float(F.cosine_similarity(hs_, ht_, -1).mean()), 5), 'err_moe_in': round(rel(xc, xT), 5),
                         'overlap': round(ov(iS, iT), 4), 'overlap_router_params': round(ov(iS, iR), 4), 'overlap_input_drift': round(ov(iR, iT), 4),
                         'margin_med': round(float((top[:, -2] - top[:, -1]).median()), 5), 'dscore_rms': round(float((sR - sT).square().mean().sqrt()), 5),
                         'moe_total': round(float((y_ss - y_t).square().sum()) / n2, 5), 'moe_weights': round(float((y_ss - y_ts).square().sum()) / n2, 5),
                         'moe_router_params': round(float((y_ts - y_tr).square().sum()) / n2, 5), 'moe_flips_by_input': round(float((y_tr - y_tf).square().sum()) / n2, 5),
                         'moe_smooth_input': round(float((y_tf - y_t).square().sum()) / n2, 5),
                         'proj_s_on_t': round(float((y_ss * y_ts).sum() / y_ts.square().sum()), 4), 'proj_t_on_s': round(float((y_ss * y_ts).sum() / y_ss.square().sum()), 4),
                         'moe_norm_ratio': round(float(y_ss.norm() / y_ts.norm()), 4),
                         'moe_out_rms_over_stream_rms': round(float(y_t.square().mean().sqrt() / ht_.square().mean().sqrt()), 4)})
            print(json.dumps(rows[-1]), flush=True)
        res['trace'] = rows
        cdT.cd.keep, cdT.cd._cw = False, {}
        save()

    if 'groups' in a.what.split(','):
        g = res['groups'] = {}
        g['student_forced'] = stat('student_forced', run(sm, cdSt, toks, force=routeT)[0])           # = fixed_kl of ink_train.evaluate
        save()
        inv = {l: 1.0 / c for l, c in comp.items()}
        allv = set(M.SCHED)
        g['student_dense_teacher_experts'] = stat('student_dense_teacher_experts', run(sm, Mix(cdSt, cdT, allv, inv), toks)[0])      # KL of the steering set + router alone
        save()
        g['teacher_dense_student_experts'] = stat('teacher_dense_student_experts', run(tm, Mix(cdT, cdSt, allv, comp), toks)[0])
        g['teacher_dense_student_experts_forced'] = stat('teacher_dense_student_experts_forced', run(tm, Mix(cdT, cdSt, allv, comp), toks, force=routeT)[0])
        save()
        for name, vis in GROUPS.items():
            use = {M.SCHED[v] for v in vis}          # (layer, pass): one pass of the loop can be swapped alone, the codec is told the pass index
            s0 = vis[0]
            hid, err, *_ = run(tm, Mix(cdT, cdSt, use, comp), toks, start=s0, snaps=befT, ref=aftT)
            g[f'in_{name}'] = stat(f'in_{name}', hid, {'err': err})
            g[f'in_{name}_forced'] = stat(f'in_{name}_forced', run(tm, Mix(cdT, cdSt, use, comp), toks, start=s0, snaps=befT, force=routeT)[0])
            g[f'out_{name}'] = stat(f'out_{name}', run(sm, Mix(cdSt, cdT, use, inv), toks, start=s0, snaps=befS)[0])
            save()
        loop = {(l, p) for l in range(M.CORE0, M.CORE1) for p in range(M.NPASS)}
        g['in_loop'] = stat('in_loop', run(tm, Mix(cdT, cdSt, loop, comp), toks, start=6, snaps=befT)[0])
        g['out_loop'] = stat('out_loop', run(sm, Mix(cdSt, cdT, loop, inv), toks, start=6, snaps=befS)[0])
        save()

    if 'noise' in a.what.split(','):
        nz = res['noise'] = {'eps': a.eps}
        for v in [int(x) for x in a.noise_visits.split(',')]:
            hid, err, *_ = run(tm, cdT, toks, start=v, snaps=befT, noise=(v, a.eps), ref=aftT)
            nz[f'v{v}'] = stat(f'noise_v{v}', hid, {'err': err})
            nz[f'v{v}_forced'] = stat(f'noise_v{v}_forced', run(tm, cdT, toks, start=v, snaps=befT, noise=(v, a.eps), force=routeT)[0])
            save()
    if 'gain' in a.what.split(','):          # one global multiplier of every MoE output of the student
        gn = res['gain'] = {}
        for c in [float(x) for x in a.gains.split(',')]:
            gn[f'c{c}'] = stat(f'gain_{c}', run(sm, Gain(cdSt, c), toks)[0])
            save()
    if 'gainv' in a.what.split(','):         # one multiplier per block from the trace of --gain-from: least-squares gain <y_s, y_t> / |y_s|^2 at the
        tr = json.load(open(a.gain_from))['trace']      # student's own input and routing, averaged over the passes of a looped block
        ls = {l: float(np.mean([r['proj_t_on_s'] for r in tr if r['layer'] == l])) for l in range(M.NL)}
        ub = {l: float(np.mean([1.0 / r['proj_s_on_t'] for r in tr if r['layer'] == l])) for l in range(M.NL)}
        gv = res['gainv'] = {'ls': ls, 'unbiased': ub}
        half = {l: 1 + 0.5 * (v - 1) for l, v in ls.items()}
        tail = {l: (v if l >= M.CORE1 else 1.0) for l, v in ls.items()}
        allv = set(M.SCHED)
        for nm, c in (('ls', ls), ('ls_half', half), ('unbiased', ub), ('ls_tail_only', tail)):       # teacher's dense part: no trained steering set
            gv['tdense_' + nm] = stat(f'gainv_tdense_{nm}', run(tm, Mix(cdT, Gain(cdSt, c), allv, comp), toks)[0])
            save()
        for nm, c in (('ls', ls), ('ls_tail_only', tail)):                                             # the trained student
            gv['student_' + nm] = stat(f'gainv_student_{nm}', run(sm, Gain(cdSt, c), toks)[0])
            save()
    np.savez_compressed(out_path.replace('.json', '.kl.npz'), **KV)
    print('DIAG_DONE', out_path, f'{(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    {'a1': a1_main, 'kv': kv_main, 'skip': skip_main}[sys.argv[1]](sys.argv[2:]) if sys.argv[1:2] in (['a1'], ['kv'], ['skip']) else main()

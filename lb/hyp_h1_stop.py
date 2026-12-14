# H1 (papers/hyp/H1_stop_hazard.md): unclosed thinking of the compressed model. CPU only, never writes into an existing GGUF.
#   scale  copy a GGUF into a NEW file and multiply the output.weight rows of the given tokens by --alpha. output.weight is Q6_K:
#          a row of 2304 weights is 9 super-blocks of 210 bytes whose common factor d is an fp16 at byte 208, so the row is scaled
#          by rewriting 9 fp16 numbers; every other byte of the file stays as it was (checked after writing).
#          With the soft cap logit = 30 tanh(z / 30) the shift of the token's logit is (alpha - 1) z (1 - tanh^2(z / 30)): zero where
#          the token is implausible (z near 0), largest where it competes (z of 20-50), and greedy closing happens when alpha z_end > max z.
#   risk   what the TEACHER would do on a split of chat sequences (its cached final states from `ink_train.py teach`, e.g. the student's
#          own trajectories traj_<name>): at every position inside thinking its p(end) and the margin of the end token; per thinking span
#          the teacher's cumulative closing probability and whether / where the teacher itself would have closed (greedy). CPU, torch.
#   (library) branch_weights(): per-position loss weights for `ink_train.py e2e --branch-weight` (needs the patch papers/hyp/h1_data/h1_loss_weights.patch).
#   splice how long a model keeps thinking when it continues ANOTHER model's thinking: prefix = prompt + the first --cut thinking tokens of
#          every trajectory of --src (moved forward to a sentence end), continued greedily through llama-server /completion. Generation
#          only, no model-written code is run. Needs the GPU (take gpu.busy first) unless --cpu. --pack NAME writes the result as a
#          training split (prefix of the source = context, continuation = loss) for `ink_train.py teach` / `e2e --train-splits`.
#   rho    thinking lengths of trajectory files (lb/ink_train.py traj): unclosed share, mean / median, and against --ref the shift of
#          the log hazard of closing (two-sample Cox, 95% profile interval) and the paired count "who closes first on the same prompt".
# Examples:
#   .venv/bin/python lb/hyp_h1_stop.py scale --src gg/vq_V2c.gguf --out gg/vq_V2c_e106.gguf --alpha 1.06
#   .venv/bin/python lb/hyp_h1_stop.py risk --split traj_V2c2k --n 2048
#   .venv/bin/python lb/hyp_h1_stop.py splice --src inkref/traj/V2c.jsonl --model "$REF" --vocab-map none --cut 300 --kind code --out inkref/traj/splice_V2c_ref_c300.jsonl
#   python3 lb/hyp_h1_stop.py rho --ref inkref/traj/ref.jsonl inkref/traj/V2c.jsonl inkref/traj/V2c_e110.jsonl --kind code --pred papers/hyp/h1_data/pred_V2c_e110.json
import sys, os, json, argparse, shutil
from math import log
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOCK, D_OFF, QK = 210, 208, 256        # Q6_K super-block: ql 128 + qh 64 + scales 16 + d (fp16) 2 bytes for 256 weights
END, THINK = '<|end_message|>', '<|content_thinking|>'


def scale(args):
    sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
    os.environ['LB_GGUF_REPO'] = '1'
    import gguf
    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    assert not os.path.exists(out), f'{out} exists: new models go to new files only'
    size = os.path.getsize(src)
    free = shutil.disk_usage(os.path.dirname(out)).free
    if free - size < 15 * 2 ** 30:
        sys.exit(f'DISK: {free / 2 ** 30:.1f} GiB free, the copy needs {size / 2 ** 30:.1f} GiB and 15 GiB must stay free')
    r = gguf.GGUFReader(src)
    t = next(t for t in r.tensors if t.name == 'output.weight')
    n_in, n_vocab = int(t.shape[0]), int(t.shape[1])
    assert t.tensor_type.name == 'Q6_K' and n_in % QK == 0, (t.tensor_type.name, n_in)
    nb = n_in // QK
    assert t.n_bytes == n_vocab * nb * BLOCK
    vocab = r.get_field('tokenizer.ggml.tokens').contents()
    ids = [vocab.index(s) for s in args.tokens.split(',')]
    base = int(t.data_offset)
    old_rows = {i: np.array(gguf.quants.dequantize(np.asarray(t.data).reshape(-1)[i * nb * BLOCK:(i + 1) * nb * BLOCK], t.tensor_type), dtype=np.float64).ravel() for i in ids}
    del r, t
    shutil.copyfile(src, out + '.tmp')
    patched = {}
    with open(out + '.tmp', 'r+b') as f:
        for i in ids:
            for k in range(nb):
                off = base + (i * nb + k) * BLOCK + D_OFF
                f.seek(off); d = np.frombuffer(f.read(2), dtype='<f2')[0]
                nd = np.float16(np.float64(d) * args.alpha)
                assert np.isfinite(nd) and nd != 0
                f.seek(off); f.write(np.array([nd], dtype='<f2').tobytes())
                patched[off] = (float(d), float(nd))
    # check 1: the file differs from the source only inside the patched fp16 fields
    bad, pos = 0, 0
    with open(src, 'rb') as a, open(out + '.tmp', 'rb') as b:
        while True:
            x, y = a.read(1 << 26), b.read(1 << 26)
            if not x and not y:
                break
            assert len(x) == len(y)
            if x != y:
                for j in np.nonzero(np.frombuffer(x, dtype=np.uint8) != np.frombuffer(y, dtype=np.uint8))[0]:
                    if not any(o <= pos + int(j) < o + 2 for o in patched):
                        bad += 1
            pos += len(x)
    if bad:
        os.remove(out + '.tmp'); sys.exit(f'{bad} bytes changed outside the patched fields: nothing written')
    # check 2: the dequantized rows are alpha * the old rows (up to the fp16 grid of d, subnormal here: steps of 6e-8)
    r = gguf.GGUFReader(out + '.tmp')
    t = next(t for t in r.tensors if t.name == 'output.weight')
    rep = {}
    for i in ids:
        new = np.array(gguf.quants.dequantize(np.asarray(t.data).reshape(-1)[i * nb * BLOCK:(i + 1) * nb * BLOCK], t.tensor_type), dtype=np.float64).ravel()
        a_eff = float(new @ old_rows[i] / (old_rows[i] @ old_rows[i]))             # least-squares scale actually realised
        rep[vocab[i]] = {'id': i, 'alpha_realised': round(a_eff, 5),
                         'alpha_blocks': [round(nd / d, 4) for o, (d, nd) in sorted(patched.items()) if base + i * nb * BLOCK <= o < base + (i + 1) * nb * BLOCK],
                         'rel_dev_from_scaled_row': float(np.linalg.norm(new - a_eff * old_rows[i]) / np.linalg.norm(a_eff * old_rows[i]))}
    del r, t
    os.replace(out + '.tmp', out)
    print(json.dumps({'out': args.out, 'src': args.src, 'alpha': args.alpha, 'bytes_changed_fields': len(patched), 'size_gb': round(size / 1e9, 3), 'rows': rep}), flush=True)


def think_spans(t, ids):
    """Thinking spans of a token sequence: (a, b, closed); positions a..b-1 predict the tokens a+1..b, token b is the closing end."""
    th, en, model, others = ids
    out, i, n = [], 0, len(t)
    while i < n:
        if t[i] == th and i > 0 and t[i - 1] == model:
            j = i + 1
            while j < n and t[j] != en and t[j] != model and t[j] not in others:
                j += 1
            closed = j < n and t[j] == en
            out.append((i, j if closed else n - 1, closed))
            i = j
        i += 1
    return out


OLD_IDS = (200008, 200010, 200001, (200000, 200002, 200003))      # thinking, end of message, model header, other headers (original vocabulary)
SENT_END = ('.', '?', '!', '.)', '."', ').')
_SB = {}


def sentence_end_ids(path=None):
    """Ids (original vocabulary) of the tokens after which a new sentence of thinking starts: sentence punctuation and the blank line."""
    if 'ids' not in _SB:
        sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
        os.environ['LB_GGUF_REPO'] = '1'
        import gguf
        path = path or os.environ.get('INK_GGUF_REF', os.path.expanduser('~/models/Inkling-2-Mini/Inkling-2-Mini-Q4_K_M.gguf'))
        vocab = gguf.GGUFReader(path).get_field('tokenizer.ggml.tokens').contents()
        _SB['ids'] = np.array([i for i, x in enumerate(vocab) if x.replace('\u0120', '').replace('\u010a', '') in SENT_END or x == '\u010a\u010a'])
    return _SB['ids']


def branch_weights(toks, mk, lam, sb=None):
    """Loss weights of the positions selected by mk (bool [B * T]) for tokens [B, T] (original ids): 1 + lam where the position is inside
    a thinking span and its input token ends a sentence (the predicted token starts the next one: the branch points), else 1."""
    import torch
    t = toks.detach().cpu().numpy()
    w = np.ones(t.shape, dtype=np.float32)
    if lam > 0:
        sb = sentence_end_ids() if sb is None else np.asarray(sb)
        for r in range(t.shape[0]):
            for a, b, c in think_spans(t[r], OLD_IDS):
                seg = np.arange(a + 1, max(b - 1, a + 1))
                w[r, seg[np.isin(t[r, seg], sb)]] += lam
    return torch.from_numpy(w.reshape(-1))[mk.detach().cpu()]


def risk(args):
    import torch
    sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
    os.environ['LB_GGUF_REPO'] = '1'
    import gguf
    torch.set_num_threads(args.threads)
    work = os.path.join(ROOT, 'inkref')
    t = next(t for t in gguf.GGUFReader(args.head).tensors if t.name == 'output.weight')          # pruned-vocabulary container: the head of the student
    W = torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32).reshape([int(x) for x in reversed(t.shape)]))
    nid = np.load(os.path.join(ROOT, 'gg', 'ref_vocab_enru.vocabmap.npy'))
    end = int(nid[200010])
    S = np.fromfile(os.path.join(work, args.split + '.tokens.i32'), dtype=np.int32).reshape(-1, args.n)
    G = np.fromfile(os.path.join(work, args.split + '.gen.u8'), dtype=np.uint8).reshape(-1, args.n)
    dom = json.load(open(os.path.join(work, args.split + '.dom.json')))
    path = os.path.join(work, f'teach_gguf_{args.split}_n{args.n}')
    done = json.load(open(path + '.json'))['done']          # works on a teacher cache that is still being written
    H = np.load(path + '.npy', mmap_mode='r')
    rows, cap = [], 30.0
    kinds = set(args.kind.split(',')) if args.kind else None
    todo = [i for i in range(done) if not kinds or dom[i].replace('chat_', '') in kinds]
    for i in todo[:args.count or None]:
        sp = [(a, b, c) for a, b, c in think_spans(S[i], OLD_IDS) if G[i][a + 1:b + 1].all() and b > a]
        if not sp:
            continue
        h = torch.from_numpy(np.array(H[i])).float()
        le, lse, mx2 = [], [], []
        for o in range(0, args.n, 256):
            x = (cap * torch.tanh(h[o:o + 256] @ W.T / cap)).double()
            le.append(x[:, end].clone()); lse.append(torch.logsumexp(x, -1)); x[:, end] = -1e9; mx2.append(x.max(-1).values)
        le, lse, mx2 = torch.cat(le).numpy(), torch.cat(lse).numpy(), torch.cat(mx2).numpy()
        for a, b, c in sp:
            pe, mu = np.exp(le[a:b] - lse[a:b]), le[a:b] - mx2[a:b]
            pre = slice(0, b - a - 1) if c else slice(0, b - a)          # positions before the student's own closing point
            win = np.nonzero(mu[pre] > 0)[0]
            rows.append({'seq': i, 'kind': dom[i], 'length': b - a, 'closed': bool(c), 'cum_p_end_teacher': float(pe[pre].sum()),
                         'teacher_p_end_at_close': float(pe[-1]) if c else None, 'teacher_margin_at_close': float(mu[-1]) if c else None,
                         'teacher_would_close_at': int(win[0]) + 1 if len(win) else None, 'points_margin_gt_m3': int((mu[pre] > -3).sum()),
                         'max_margin_before_close': float(mu[pre].max()) if b - a > 1 or not c else None})
    if args.out:
        json.dump(rows, open(args.out, 'w'))
    for k in sorted(set(r['kind'] for r in rows)) + ['all']:
        X = [r for r in rows if k == 'all' or r['kind'] == k]
        long = [r for r in X if r['length'] >= args.long]
        early = [r for r in X if r['teacher_would_close_at']]
        tot = sum(r['length'] for r in X)
        print(json.dumps({'split': args.split, 'kind': k, 'spans': len(X), 'unclosed_in_window': sum(not r['closed'] for r in X),
                          'cum_p_end_teacher_before_close_mean': round(float(np.mean([r['cum_p_end_teacher'] for r in X])), 3),
                          'teacher_p_end_at_close_mean': round(float(np.mean([r['teacher_p_end_at_close'] for r in X if r['closed']] or [np.nan])), 3),
                          'teacher_agrees_with_close': round(float(np.mean([r['teacher_margin_at_close'] > 0 for r in X if r['closed']] or [np.nan])), 3),
                          'teacher_would_close_earlier': len(early),
                          'earlier_at_share_of_length_median': round(float(np.median([r['teacher_would_close_at'] / r['length'] for r in early])), 3) if early else None,
                          'decision_points_per_1000': round(1e3 * sum(r['points_margin_gt_m3'] for r in X) / max(tot, 1), 2),
                          f'spans_longer_{args.long}': len(long), 'of_them_teacher_would_close': sum(1 for r in long if r['teacher_would_close_at']),
                          'of_them_no_teacher_decision_point': sum(1 for r in long if r['points_margin_gt_m3'] == 0)}), flush=True)


def splice(args):
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.join(ROOT, 'eval')); sys.path.insert(0, os.path.join(ROOT, 'lb'))
    import stand as ST
    import chatgen as CG
    assert args.out and (args.repack or not os.path.exists(args.out)), 'give --out: a new file'
    kinds = set(args.kind.split(',')) if args.kind else {'code', 'math', 'general'}
    assert 'tool' not in kinds, 'agent dialogues are multi-turn and run code: not here'
    nid = np.load(os.path.join(ROOT, 'gg', 'ref_vocab_enru.vocabmap.npy'))
    back = np.full(int(nid.max()) + 1, -1, dtype=np.int64); back[nid[nid >= 0]] = np.nonzero(nid >= 0)[0]
    recs = {}
    for l in open(args.src, encoding='utf-8'):
        r = json.loads(l); recs[r['prompt_id']] = r
    src_old = any(max(r.get('gen_tokens') or [0]) >= int(nid.max()) + 1 for r in recs.values())
    model_old = args.vocab_map == 'none'                       # ids of the continuing model: original or pruned vocabulary
    th, en = 200008, 200010
    sb = sentence_end_ids()
    jobs = []
    for pid, r in sorted(recs.items()):
        if r.get('error') or not r.get('gen_tokens') or pid.split('-')[0] not in kinds:
            continue
        g = np.array(r['gen_tokens']); pr = np.array(r['prompt_tokens'])
        if not src_old:
            g, pr = back[g], back[pr]
        st = np.nonzero(g == th)[0]
        if not len(st):
            continue
        e = np.nonzero(g[st[0]:] == en)[0]
        L = int(e[0]) if len(e) else len(g) - int(st[0])
        cand = [j for j in range(int(st[0]) + args.cut, int(st[0]) + L - 1) if g[j] in sb]      # first sentence end at or after the cut
        if not cand:
            continue
        k = cand[0]
        pre = np.concatenate([pr, g[:k + 1]])
        if not model_old:
            pre = nid[pre]
            if (pre < 0).any():
                continue
        jobs.append({'prompt_id': pid, 'prefix': [int(x) for x in pre], 'cut': k - int(st[0]), 'src_length': L, 'src_closed': bool(len(e)),
                     'prefix_old': np.concatenate([pr, g[:k + 1]])})
    if args.count:
        jobs = jobs[:args.count]
    end = en if model_old else int(nid[en])
    if args.repack:         # only write the training split again from an existing --out
        return pack_splice(args, jobs, [json.loads(l) for l in open(args.out, encoding='utf-8')], model_old, back)
    out = open(args.out, 'w', encoding='utf-8')

    def one(j):
        r = CG.post(url, '/completion', {'prompt': j['prefix'], 'n_predict': args.max_new or max(16, 4096 - j['cut']), 'temperature': 0, 'seed': 1, 'return_tokens': True,
                                         'cache_prompt': False})
        t = np.array(r.get('tokens') or [])
        w = np.nonzero(t == end)[0]
        rec = {k: v for k, v in j.items() if k not in ('prefix', 'prefix_old')}
        rec.update({'rest_src': j['src_length'] - j['cut'], 'rest_model': int(w[0]) + 1 if len(w) else len(t), 'closed_model': bool(len(w)), 'model': args.model,
                    'gen_tokens': [int(x) for x in t]})
        out.write(json.dumps(rec) + '\n'); out.flush()
        return rec
    with ST.Server(args.model, 0 if args.cpu else 99, 8192 * args.np, args.np, args.out + '.server.log') as srv:
        url = srv.url
        with ThreadPoolExecutor(args.np) as ex:
            res = list(ex.map(one, jobs))
    out.close()
    if args.pack:
        pack_splice(args, jobs, res, model_old, back)
    for name, X in (('source thinking >= %d' % args.long, [r for r in res if r['src_length'] >= args.long]), ('shorter', [r for r in res if r['src_length'] < args.long])):
        if X:
            a, b = np.array([r['rest_src'] for r in X], float), np.array([r['rest_model'] for r in X], float)
            print(json.dumps({'group': name, 'prompts': len(X), 'cut_median': float(np.median([r['cut'] for r in X])),
                              'rest_source_median': float(np.median(a)), 'rest_model_median': float(np.median(b)), 'rest_model_mean': round(float(b.mean()), 1),
                              'model_unclosed': int(sum(not r['closed_model'] for r in X)), 'source_unclosed': int(sum(not r['src_closed'] for r in X)),
                              'model_rest_below_half_of_source': int((b < 0.5 * a).sum()), 'median_log_ratio_model_to_source': round(float(np.median(np.log(b / a))), 2)}), flush=True)


def pack_splice(args, jobs, res, model_old, back):
    """Training split inkref/splice_<--pack>.{tokens.i32, gen.u8, dom.json} in sequences of --n (original ids): the source prefix is
    context only (gen 0), the continuation of the model is what the loss is taken on (gen 1). Shorter sequences are padded with a
    repetition of themselves (gen 0), as `ink_train.py traj` does. Then: ink_train.py teach --split splice_<name>."""
    work, byid = os.path.join(ROOT, 'inkref'), {j['prompt_id']: j for j in jobs}
    base = os.path.join(work, 'splice_' + args.pack)
    assert not os.path.exists(base + '.tokens.i32'), base + '.tokens.i32 exists'
    TK, GN, dom = [], [], []
    for r in res:
        j = byid.get(r['prompt_id'])
        if j is None or not r.get('closed_model') or not r.get('gen_tokens'):       # only continuations that closed the thinking
            continue
        c = np.array(r['gen_tokens'], dtype=np.int64)
        c = c if model_old else back[c]
        t = np.concatenate([j['prefix_old'], c]); g = np.concatenate([np.zeros(len(j['prefix_old']), np.uint8), np.ones(len(c), np.uint8)])
        if len(t) < args.n:
            rem = args.n - len(t)
            t, g = np.concatenate([t, np.tile(t, -(-rem // len(t)))[:rem]]), np.concatenate([g, np.zeros(rem, np.uint8)])
        TK.append(t[:args.n]); GN.append(g[:args.n]); dom.append('chat_' + r['prompt_id'].split('-')[0])
    np.concatenate(TK).astype(np.int32).tofile(base + '.tokens.i32'); np.concatenate(GN).tofile(base + '.gen.u8'); json.dump(dom, open(base + '.dom.json', 'w'))
    print(json.dumps({'packed': base, 'sequences': len(TK), 'n': args.n, 'loss_tokens': int(np.concatenate(GN).sum())}), flush=True)


def lengths(path, kinds):
    """{prompt id: (thinking length of the last turn, closed)} of a trajectory file; ids of the original or of the pruned vocabulary."""
    recs = {}
    for l in open(path, encoding='utf-8'):
        r = json.loads(l)
        recs[r['prompt_id']] = r           # agent tasks: the last turn holds the whole dialogue
    nid = np.load(os.path.join(ROOT, 'gg', 'ref_vocab_enru.vocabmap.npy'))
    old = any(max(r.get('gen_tokens') or [0]) >= int(nid.max()) + 1 for r in recs.values())
    th, en = (200008, 200010) if old else (int(nid[200008]), int(nid[200010]))
    out = {}
    for pid, r in recs.items():
        if r.get('error') or not r.get('gen_tokens') or (kinds and pid.split('-')[0] not in kinds):
            continue
        g = np.array(r['gen_tokens'])
        s = np.nonzero(g == th)[0]
        if not len(s):
            continue
        e = np.nonzero(g[s[0]:] == en)[0]
        out[pid] = (int(e[0]) if len(e) else len(g) - int(s[0]), bool(len(e)))
    return out


def cox(Lp, cp, Lq, cq):
    """Two-sample Cox estimate of Delta = log hazard ratio (q against p) of closing, with the 95% profile-likelihood interval."""
    T, E, X = np.concatenate([Lp, Lq]), np.concatenate([cp, cq]), np.concatenate([np.zeros(len(Lp)), np.ones(len(Lq))])
    ev = np.nonzero(E)[0]
    n1 = np.array([(X[T >= T[i]] == 1).sum() for i in ev]); n0 = np.array([(X[T >= T[i]] == 0).sum() for i in ev])
    gs = np.linspace(-4, 4, 1601)
    pl = np.array([(b * X[ev] - np.log(n0 + n1 * np.exp(b))).sum() for b in gs])
    ok = gs[pl >= pl.max() - 1.92]
    return float(gs[pl.argmax()]), float(ok.min()), float(ok.max())


def rho(args):
    kinds = set(args.kind.split(',')) if args.kind else None
    ref = lengths(args.ref, kinds)
    for path in args.files:
        cand = lengths(path, kinds)
        ids = sorted(set(ref) & set(cand))
        Lp, cp = np.array([ref[i][0] for i in ids], float), np.array([ref[i][1] for i in ids], bool)
        Lq, cq = np.array([cand[i][0] for i in ids], float), np.array([cand[i][1] for i in ids], bool)
        d, lo, hi = cox(Lp, cp, Lq, cq)
        first_q, first_p = int((Lq < Lp).sum()), int((Lp < Lq).sum())
        print(json.dumps({'file': path, 'ref': args.ref, 'kind': args.kind or 'all', 'prompts': len(ids),
                          'unclosed': int((~cq).sum()), 'unclosed_ref': int((~cp).sum()),
                          'thinking_mean': round(float(Lq.mean()), 1), 'thinking_median': float(np.median(Lq)), 'thinking_p90': float(np.percentile(Lq, 90)),
                          'ref_mean': round(float(Lp.mean()), 1), 'ref_median': float(np.median(Lp)), 'ref_p90': float(np.percentile(Lp, 90)),
                          'longer_than_1200': int((Lq > 1200).sum()), 'ref_longer_than_1200': int((Lp > 1200).sum()),
                          'delta_cox': round(d, 2), 'delta_cox_95': [round(lo, 2), round(hi, 2)],
                          'closes_first': {'candidate': first_q, 'reference': first_p, 'tie': len(ids) - first_q - first_p},
                          'delta_paired': round(log(max(first_q, 0.5) / max(first_p, 0.5)), 2),
                          'median_log_length_ratio': round(float(np.median(np.log(np.maximum(Lq, 1) / np.maximum(Lp, 1)))), 3)}), flush=True)
        if args.pred:       # per-prompt forecast {prompt id: thinking length}: how many prompts came out as predicted
            pred = json.load(open(args.pred))
            both = [i for i in cand if i in pred and (not kinds or i.split('-')[0] in kinds)]
            d = np.array([cand[i][0] - pred[i] for i in both])
            print(json.dumps({'file': path, 'pred': args.pred, 'prompts': len(both), 'exact': int((d == 0).sum()), 'within_3_tokens': int((np.abs(d) <= 3).sum()),
                              'within_10_percent': int(sum(abs(cand[i][0] - pred[i]) <= 0.1 * pred[i] for i in both)),
                              'mean_predicted': round(float(np.mean([pred[i] for i in both])), 1), 'mean_measured': round(float(np.mean([cand[i][0] for i in both])), 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['scale', 'rho', 'risk', 'splice'])
    ap.add_argument('files', nargs='*', help='rho: trajectory files of the candidates')
    ap.add_argument('--src', default='', help='scale: source GGUF; splice: trajectory file whose thinking is continued'); ap.add_argument('--out', default=''); ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--tokens', default=END, help='scale: token strings (comma separated) whose output rows are scaled')
    ap.add_argument('--ref', default=os.path.join(ROOT, 'inkref', 'traj', 'ref.jsonl')); ap.add_argument('--kind', default='', help='rho, risk: code, math, general, tool (comma separated; default all)')
    ap.add_argument('--pred', default='', help='rho: json {prompt id: predicted thinking length} to compare every candidate with')
    ap.add_argument('--model', default='', help='splice: GGUF that continues'); ap.add_argument('--vocab-map', default='none', help='splice: none = the model has the original vocabulary')
    ap.add_argument('--cut', type=int, default=300, help='splice: thinking tokens kept from the source'); ap.add_argument('--np', type=int, default=8); ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--pack', default='', help='splice: also write the training split inkref/splice_<name>.* (prefix = context, continuation = loss)')
    ap.add_argument('--repack', action='store_true', help='splice: no generation, pack an existing --out')
    ap.add_argument('--max-new', type=int, default=0, help='splice: cap of generated tokens per prompt (0 = up to the usual 4096 in total)')
    ap.add_argument('--split', default='chatval'); ap.add_argument('--n', type=int, default=2048); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--head', default=os.path.join(ROOT, 'gg', 'ref_vocab_enru.gguf'), help='risk: GGUF whose output.weight is the (pruned-vocabulary) head')
    ap.add_argument('--count', type=int, default=0, help='risk: at most this many sequences (0 = all that the teacher cache has)')
    ap.add_argument('--long', type=int, default=1000, help='risk: thinking spans at least this long are reported separately')
    args = ap.parse_args()
    {'scale': scale, 'rho': rho, 'risk': risk, 'splice': splice}[args.cmd](args)


if __name__ == '__main__':
    main()

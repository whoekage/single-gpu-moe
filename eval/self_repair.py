"""Execution-Verified 1-Turn Self-Repair evaluator for coding benchmarks (dev_lc / code_rl).

Turn 1: Runs greedy (T=0) solution generation (or reuses existing gen.jsonl), grades in isolated eval/box.sh.
Turn 2: For every task that failed Turn 1, feeds the exact sandbox traceback/error back to the model for 1 repair turn,
        grades Turn 2 in eval/box.sh, and reports pass@1 vs pass@1+repair1 and exact token/latency overhead.

Usage:
    # Grade-only helper (runs inside eval/box.sh, BOX_GPU=0):
    BOX_GPU=0 eval/box.sh python3 eval/self_repair.py grade --tasks TASKS --gen GEN_JSONL --out OUT_JSONL
    # Build Turn-2 repair prompts from Turn-1 graded errors (CPU):
    .venv/bin/python3 eval/self_repair.py repair-prompts --tasks TASKS --t1-gen T1_GEN --t1-graded T1_GRADED --out OUT_DIR
    # Summarize Turn-1 vs Turn-2 repair lift (CPU):
    .venv/bin/python3 eval/self_repair.py report --t1 T1_GRADED --t2 T2_GRADED
"""
import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'eval'))

import code_rl as CRL

# Tasks in LeetCodeDataset dev_lc whose tests contradict their own problem statements or enforce one arbitrary order
# (unequal string lengths 11 vs 13; mixed 8- and 9-digit integers; exact-list equality on multi-valid stamping).
BROKEN_DEV_LC = frozenset({
    'lc_scramble-string',
    'lc_sum-of-digit-differences-of-all-pairs',
    'lc_stamping-the-sequence',
})


def cmd_grade(args):
    """Grade gen.jsonl inside eval/box.sh and persist per-task error traceback for self-repair."""
    tasks = {t['id']: t for t in map(json.loads, open(args.tasks, encoding='utf-8')) if t.get('id')}
    gens = [json.loads(l) for l in open(args.gen, encoding='utf-8') if l.strip()]

    def one(g):
        gid = g['prompt_id']
        t = tasks[gid]
        code = CRL.extract_python_code(g.get('content') or '')
        is_trunc = (g.get('finish') == 'length')
        if is_trunc:
            ok, err = False, 'Generation truncated at max_tokens limit before completing the function.'
        else:
            ok, err = CRL.grade_leetcode_one(t, code)
        return {
            'id': gid,
            'ok': bool(ok),
            'truncated': bool(is_trunc),
            'code': code,
            'error': '' if ok else str(err)[-800:],
            'gen_tokens': len(g.get('gen_tokens') or []),
        }

    out_rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(one, gens):
            out_rows.append(res)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open('w', encoding='utf-8') as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    n = len(out_rows)
    n_ok = sum(r['ok'] for r in out_rows)
    n_tr = sum(r['truncated'] for r in out_rows)
    print(json.dumps({
        'n': n, 'passed': n_ok, 'pass_pct': round(100.0 * n_ok / max(1, n), 1),
        'trunc_pct': round(100.0 * n_tr / max(1, n), 1), 'out': str(out_p),
    }), flush=True)


def cmd_repair_prompts(args):
    """Build multi-turn chatgen prompts.jsonl ONLY for tasks that failed Turn 1."""
    tasks = {t['id']: t for t in map(json.loads, open(args.tasks, encoding='utf-8'))}
    t1_gen = {g['prompt_id']: g for g in map(json.loads, open(args.t1_gen, encoding='utf-8'))}
    t1_res = [json.loads(l) for l in open(args.t1_graded, encoding='utf-8') if l.strip()]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = []
    for r in t1_res:
        if r['ok']:
            continue
        tid = r['id']
        t = tasks[tid]
        prev_content = (t1_gen[tid].get('content') or '').strip()
        if not prev_content:
            prev_content = f"```python\n{r['code']}\n```" if r['code'] else "(empty response)"
        user_p1 = (
            f'{t["description"].strip()}\n\n'
            f'Starter code:\n```python\n{t["starter_code"].strip()}\n```'
        )
        err_msg = (r.get('error') or 'AssertionError / runtime failure').strip()
        user_p2 = (
            "Your previous solution failed automated unit tests with the following error/output:\n"
            f"```\n{err_msg}\n```\n"
            "Carefully diagnose the bug (edge cases, time/space complexity, off-by-one, or truncation), "
            "and write the complete corrected Python 3 solution inside a single ```python ... ``` code block."
        )
        prompts.append({
            'id': tid,
            'kind': 'code',
            'source': 'leetcode_self_repair',
            'messages': [
                {'role': 'system', 'content': CRL.CODE_SYSTEM},
                {'role': 'user', 'content': user_p1},
                {'role': 'assistant', 'content': prev_content},
                {'role': 'user', 'content': user_p2},
            ],
        })

    with (out_dir / 'prompts.jsonl').open('w', encoding='utf-8') as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(f'Wrote {len(prompts)} Turn-2 repair prompts -> {out_dir / "prompts.jsonl"}', flush=True)


def cmd_report(args):
    t1 = {r['id']: r for r in map(json.loads, open(args.t1, encoding='utf-8'))}
    t2 = {r['id']: r for r in map(json.loads, open(args.t2, encoding='utf-8'))}
    n = len(t1)
    p1 = sum(1 for r in t1.values() if r['ok'])
    repaired = sum(1 for tid, r in t2.items() if (not t1[tid]['ok']) and r['ok'])
    p_tot = p1 + repaired
    tok1 = sum(r['gen_tokens'] for r in t1.values())
    tok2 = sum(r['gen_tokens'] for r in t2.values())
    summary = {
        'n': n,
        'turn1_passed': p1,
        'turn1_pct': round(100.0 * p1 / max(1, n), 1),
        'repaired': repaired,
        'turn2_attempted': len(t2),
        'repair_success_pct': round(100.0 * repaired / max(1, len(t2)), 1),
        'final_passed': p_tot,
        'final_pct': round(100.0 * p_tot / max(1, n), 1),
        'lift_pp': round(100.0 * repaired / max(1, n), 1),
        'tokens_t1': tok1,
        'tokens_t2': tok2,
        'token_overhead_pct': round(100.0 * tok2 / max(1, tok1), 1),
    }
    broken_present = sorted(BROKEN_DEV_LC & set(t1))
    if broken_present:
        clean_ids = [tid for tid in t1 if tid not in BROKEN_DEV_LC]
        n_clean = len(clean_ids)
        c_p1 = sum(1 for tid in clean_ids if t1[tid]['ok'])
        c_rep = sum(1 for tid in clean_ids if (not t1[tid]['ok']) and (tid in t2) and t2[tid]['ok'])
        c_tot = c_p1 + c_rep
        summary['clean_subset'] = {
            'excluded': broken_present,
            'n': n_clean,
            'turn1_passed': c_p1,
            'turn1_pct': round(100.0 * c_p1 / max(1, n_clean), 1),
            'final_passed': c_tot,
            'final_pct': round(100.0 * c_tot / max(1, n_clean), 1),
        }
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_g = sub.add_parser('grade')
    p_g.add_argument('--tasks', required=True)
    p_g.add_argument('--gen', required=True)
    p_g.add_argument('--out', required=True)
    p_g.add_argument('--workers', type=int, default=12)

    p_rp = sub.add_parser('repair-prompts')
    p_rp.add_argument('--tasks', required=True)
    p_rp.add_argument('--t1-gen', required=True)
    p_rp.add_argument('--t1-graded', required=True)
    p_rp.add_argument('--out', required=True)

    p_rep = sub.add_parser('report')
    p_rep.add_argument('--t1', required=True)
    p_rep.add_argument('--t2', required=True)

    args = ap.parse_args()
    {'grade': cmd_grade, 'repair-prompts': cmd_repair_prompts, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()

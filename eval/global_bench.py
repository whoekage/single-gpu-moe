#!/usr/bin/env python3
"""Unified Global SOTA Benchmark Runner (eval/global_bench.py).

Supports:
  - aime24         (30 problems, HuggingFaceH4/aime_2024)
  - aime25         (30 problems, math-ai/aime25)
  - gpqa           (198 PhD science MCQ, GPQA Diamond)
  - math500        (500 problems, HuggingFaceH4/MATH-500)
  - arc_agi        (400 pure-cognition grid puzzles, fchollet/ARC-AGI public eval)
  - humaneval_plus (164 problems with 80x EvalPlus tests; executes ONLY inside eval/box.sh!)

Reports both headline `pass@1` AND `trunc_pct` + `acc_when_finished` (so thinking-budget
truncations are cleanly separated from reasoning errors).

Usage:
    .venv/bin/python3 eval/global_bench.py --selftest
    .venv/bin/python3 eval/global_bench.py --server http://127.0.0.1:PORT --name vq_qwen4 --bench aime24,aime25,gpqa --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / 'eval'
GDIR = EVAL / 'data' / 'global'
OUT_DIR = EVAL / 'out' / 'global'

sys.path.insert(0, str(EVAL))


# ------------------------------------------------------------------ Answer Extraction & Normalization

def extract_boxed(text: str) -> str | None:
    """Extract the LAST balanced `\\boxed{...}` expression from text."""
    idx = text.rfind(r'\boxed{')
    if idx == -1:
        return None
    i = idx + len(r'\boxed{')
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return ''.join(out).strip()


def norm_math(s: str) -> str:
    s = (s or '').strip()
    s = s.replace(r'\left', '').replace(r'\right', '').replace(r'\,', '').replace(r'\!', '').replace(r'\;', '')
    s = s.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac').replace('$', '')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\s+', '', s)
    s = s.rstrip('.')
    return s.lower()


def grade_aime(gold_raw, content: str) -> tuple[bool, str]:
    gold = str(int(str(gold_raw).strip()))
    cand = extract_boxed(content)
    if cand is None:
        m = re.search(r'(?:answer|final\s+answer)\s*(?:is|:|=)\s*\$?\s*(\d{1,4})', content, re.I)
        cand = m.group(1) if m else ''
    nums = re.findall(r'\d+', cand or '')
    pred = str(int(nums[-1])) if nums else ''
    return (pred == gold), pred


def grade_gpqa(gold_raw: str, content: str) -> tuple[bool, str]:
    gold = str(gold_raw).strip().upper()[:1]
    bx = extract_boxed(content)
    if bx:
        m = re.search(r'\b([A-D])\b', bx.upper())
        if m:
            return (m.group(1) == gold), m.group(1)
    m = re.findall(r'(?:answer|choice|option)\s*(?:is|:)?\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b', content, re.I)
    if m:
        pred = m[-1].upper()
        return (pred == gold), pred
    # Fallback: final standalone letter in last 80 chars
    m2 = re.findall(r'\b([A-D])\b', content[-80:])
    pred = m2[-1].upper() if m2 else ''
    return (pred == gold), pred


def grade_math500(gold_raw: str, content: str) -> tuple[bool, str]:
    gold_n = norm_math(str(gold_raw))
    bx = extract_boxed(content)
    if bx is None:
        m = re.search(r'(?:answer|final\s+answer)\s*(?:is|:)\s*(.+)$', content.strip(), re.I | re.M)
        bx = m.group(1).strip() if m else ''
    pred_n = norm_math(bx)
    if pred_n == gold_n:
        return True, bx
    # Numeric equivalence fallback (e.g. 0.5 == 1/2)
    try:
        def to_f(x: str) -> float:
            m = re.fullmatch(r'(-?)\\frac\{([^}]+)\}\{([^}]+)\}', x)
            if m:
                sign = -1.0 if m.group(1) == '-' else 1.0
                return sign * float(m.group(2)) / float(m.group(3))
            return float(x)
        if abs(to_f(pred_n) - to_f(gold_n)) < 1e-6:
            return True, bx
    except Exception:
        pass
    return False, bx


def grade_arc_agi(gold_grid: list[list[int]], content: str) -> tuple[bool, str]:
    # Extract last JSON 2D array of ints from content
    blocks = re.findall(r'```(?:json)?\s*(\[\s*\[.*?\]\s*\])\s*```', content, re.S)
    cands = blocks if blocks else re.findall(r'(\[\s*\[[0-9,\s\[\]]+\]\s*\])', content, re.S)
    for raw in reversed(cands):
        try:
            arr = json.loads(raw)
            if isinstance(arr, list) and arr and all(isinstance(r, list) and all(isinstance(v, int) for v in r) for r in arr):
                return (arr == gold_grid), f'{len(arr)}x{len(arr[0])}'
        except Exception:
            continue
    return False, 'no_grid'


def grade_humaneval_plus(row: dict, content: str) -> tuple[bool, str]:
    if os.name != 'nt' and os.environ.get('LB_BOX') != '1':
        raise RuntimeError('humaneval_plus executes model code: run inside eval/box.sh!')
    import code_rl
    import resource
    import tempfile
    code = code_rl.extract_python_code(content)
    if not code:
        return False, 'empty'
    # Include prompt imports/helpers if model emitted only function body/def
    script = (
        row['prompt'] + '\n\n'
        + code + '\n\n'
        + row['test'] + '\n\n'
        + f'check({row["entry_point"]})\n'
        + 'print("__PASS__")\n'
    )
    td = Path(tempfile.mkdtemp(prefix='hep_'))
    try:
        (td / 'main.py').write_text(script, encoding='utf-8', newline='\n')
        def _limits():
            mem = 1536 * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            except Exception:
                pass
        env = {'PATH': '/usr/bin:/bin', 'HOME': str(td), 'TMPDIR': str(td), 'LANG': 'C.UTF-8', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
        try:
            proc = subprocess.run(
                [sys.executable, 'main.py'],
                cwd=str(td),
                env=env,
                capture_output=True,
                text=True,
                timeout=12,
                preexec_fn=_limits,
            )
            out = (proc.stdout or '') + (proc.stderr or '')
            ok = (proc.returncode == 0 and '__PASS__' in proc.stdout)
            return ok, ('ok' if ok else out[-180:])
        except subprocess.TimeoutExpired:
            return False, 'timeout'
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ------------------------------------------------------------------ Prompt Builders & Loader

def load_bench(bench: str, limit: int = 0) -> list[dict]:
    fname = {
        'aime24': 'aime_2024.jsonl',
        'aime25': 'aime_2025.jsonl',
        'gpqa': 'gpqa_diamond.jsonl',
        'math500': 'math_500.jsonl',
        'arc_agi': 'arc_agi_1_eval.jsonl',
        'humaneval_plus': 'humaneval_plus.jsonl',
    }[bench]
    p = GDIR / fname
    assert p.exists(), f'Missing benchmark file: {p}'
    rows = [json.loads(l) for l in p.open(encoding='utf-8') if l.strip()]
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_messages(bench: str, row: dict) -> list[dict]:
    if bench in ('aime24', 'aime25'):
        return [
            {'role': 'system', 'content': 'Solve the math competition problem carefully. Put your final integer answer (0-999) inside \\boxed{...}.'},
            {'role': 'user', 'content': row['problem']},
        ]
    if bench == 'math500':
        return [
            {'role': 'system', 'content': 'Solve the math problem clearly. Put your final simplified answer inside \\boxed{...}.'},
            {'role': 'user', 'content': row['problem']},
        ]
    if bench == 'gpqa':
        return [
            {'role': 'system', 'content': 'Solve this graduate-level multiple-choice science question. Put the single capital letter of the correct choice (A, B, C, or D) inside \\boxed{...}.'},
            {'role': 'user', 'content': row['question']},
        ]
    if bench == 'arc_agi':
        ex_txt = '\n\n'.join(
            f'Example {i+1}:\nInput:\n{json.dumps(ex["input"])}\nOutput:\n{json.dumps(ex["output"])}'
            for i, ex in enumerate(row['train'])
        )
        t_in = json.dumps(row['test'][0]['input'])
        return [
            {'role': 'system', 'content': 'You are solving an abstract grid transformation puzzle (ARC-AGI). Deduce the exact transformation rule from the examples and output ONLY the final output 2D integer grid as JSON inside a ```json ... ``` block.'},
            {'role': 'user', 'content': f'{ex_txt}\n\nTest Input:\n{t_in}\n\nPredict the Test Output grid:'},
        ]
    if bench == 'humaneval_plus':
        return [
            {'role': 'system', 'content': 'Complete the Python function cleanly. Output the complete function (including signature and helpers) inside a single ```python ... ``` code block.'},
            {'role': 'user', 'content': f'Complete the following Python function:\n\n```python\n{row["prompt"]}\n```'},
        ]
    raise ValueError(bench)


def ask_server(url: str, messages: list[dict], max_tokens: int, effort: str | None) -> dict:
    body: dict = {
        'messages': messages,
        'temperature': 0.0,
        'max_tokens': max_tokens,
    }
    if effort:
        body['chat_template_kwargs'] = {'reasoning_effort': effort}
        if effort == 'off':
            body['chat_template_kwargs']['enable_thinking'] = False
    req = urllib.request.Request(
        f'{url}/v1/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    ch = data['choices'][0]
    m = ch['message']
    return {
        'content': (m.get('content') or '').strip(),
        'reasoning': (m.get('reasoning_content') or '').strip(),
        'finish': ch.get('finish_reason') or 'stop',
        'tokens': (data.get('usage') or {}).get('completion_tokens', 0),
    }


def run_one_bench(args, bench: str, server_url: str) -> dict:
    t0 = time.time()
    lim = args.arc_limit if (bench == 'arc_agi' and args.arc_limit > 0) else args.limit
    rows = load_bench(bench, lim)
    max_toks = args.max_tokens or (8192 if bench in ('aime24', 'aime25') else 4096)

    def eval_item(pair):
        idx, row = pair
        msgs = build_messages(bench, row)
        try:
            res = ask_server(server_url, msgs, max_toks, args.effort or None)
        except Exception as e:
            return {'idx': idx, 'ok': False, 'trunc': False, 'pred': f'ERR:{str(e)[:80]}', 'tokens': 0}
        trunc = (res['finish'] == 'length') or (not res['content'])
        if bench in ('aime24', 'aime25'):
            ok, pred = grade_aime(row['answer'], res['content'])
        elif bench == 'gpqa':
            ok, pred = grade_gpqa(row['answer'], res['content'])
        elif bench == 'math500':
            ok, pred = grade_math500(row['answer'], res['content'])
        elif bench == 'arc_agi':
            ok, pred = grade_arc_agi(row['test'][0]['output'], res['content'])
        elif bench == 'humaneval_plus':
            ok, pred = (False, 'trunc') if trunc else grade_humaneval_plus(row, res['content'])
        else:
            ok, pred = False, ''
        return {'idx': idx, 'ok': bool(ok), 'trunc': bool(trunc), 'pred': str(pred)[:100], 'tokens': int(res['tokens'])}

    results = []
    done = 0
    passed_so_far = 0
    total = len(rows)
    step_log = 10 if total <= 60 else 25
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(eval_item, list(enumerate(rows))):
            results.append(r)
            done += 1
            if r['ok']:
                passed_so_far += 1
            if done % step_log == 0 or done == total:
                print(f'  [{args.name}/{bench}] {done}/{total} done, {passed_so_far} passed ({100.0*passed_so_far/done:.1f}%), {time.time()-t0:.0f}s', flush=True)

    n = len(results)
    passed = sum(1 for r in results if r['ok'])
    trunc = sum(1 for r in results if r['trunc'])
    fin = max(1, n - trunc)
    fin_ok = sum(1 for r in results if r['ok'] and not r['trunc'])
    summary = {
        'bench': bench,
        'name': args.name,
        'n': n,
        'passed': passed,
        'pass_pct': round(100.0 * passed / max(1, n), 1),
        'trunc': trunc,
        'trunc_pct': round(100.0 * trunc / max(1, n), 1),
        'acc_when_finished_pct': round(100.0 * fin_ok / fin, 1),
        'avg_tokens': round(sum(r['tokens'] for r in results) / max(1, n), 1),
        'sec': round(time.time() - t0, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f'{args.name}_{bench}.json'
    out_p.write_text(json.dumps({'summary': summary, 'results': results}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def selftest():
    assert grade_aime('204', r'Therefore the answer is \boxed{0204}.')[0] is True
    assert grade_aime(70, 'Final answer: 70')[0] is True
    assert grade_aime(70, r'\boxed{71}')[0] is False
    assert grade_gpqa('D', r'So the correct option is \boxed{D}.')[0] is True
    assert grade_gpqa('B', 'Answer: (B)')[0] is True
    assert grade_gpqa('A', r'\boxed{C}')[0] is False
    assert grade_math500(r'\left( 3, \frac{\pi}{2} \right)', r'\boxed{(3, \dfrac{\pi}{2})}')[0] is True
    assert grade_math500(r'\frac{1}{2}', r'\boxed{0.5}')[0] is True
    assert grade_arc_agi([[1, 2], [3, 4]], 'Result:\n```json\n[[1, 2], [3, 4]]\n```')[0] is True
    assert grade_arc_agi([[1, 2]], '```json\n[[2, 1]]\n```')[0] is False
    print('PASS global_bench.py selftest')


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def start_local_server(model: str, slots: int, ctx: int, reasoning_budget: int, name: str):
    bin_dir = Path(os.environ.get('LB_BIN') or ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin')
    srv_bin = bin_dir / 'llama-server'
    assert srv_bin.exists(), f'Missing llama-server: {srv_bin}'
    port = pick_free_port()
    extra = shlex.split(os.environ.get('LB_SERVER_EXTRA') or '')
    cmd = [
        str(srv_bin),
        '-m', model,
        '-ngl', '99',
        '-fa', 'on',
        '-c', str(ctx),
        '-np', str(slots),
        '-ctk', 'q8_0', '-ctv', 'q8_0',
        '--jinja',
        '--reasoning-budget', str(reasoning_budget),
        '--reasoning-budget-message', '\nOkay, I have thought enough. Time to give the final answer.\n',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--no-webui',
    ] + extra
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_f = (OUT_DIR / f'{name}_server.log').open('w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    url = f'http://127.0.0.1:{port}'
    for _ in range(180):
        if proc.poll() is not None:
            log_f.close()
            tail = (OUT_DIR / f'{name}_server.log').read_text(encoding='utf-8', errors='replace')[-1000:]
            raise RuntimeError(f'llama-server exited early ({proc.returncode}):\n{tail}')
        try:
            with urllib.request.urlopen(f'{url}/health', timeout=2) as r:
                if r.status == 200:
                    return proc, log_f, url
        except Exception:
            time.sleep(1)
    proc.terminate()
    log_f.close()
    raise RuntimeError('llama-server health timeout')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--server', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--name', default='model')
    ap.add_argument('--bench', default='aime24,aime25,gpqa')
    ap.add_argument('--effort', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--slots', type=int, default=4)
    ap.add_argument('--ctx', type=int, default=40960)
    ap.add_argument('--reasoning-budget', type=int, default=6144)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--arc-limit', type=int, default=50)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    proc = log_f = None
    server_url = args.server
    try:
        if args.model:
            proc, log_f, server_url = start_local_server(
                args.model, args.slots, args.ctx, args.reasoning_budget, args.name
            )
            print(f'[global_bench] started {args.name} on {server_url} (slots={args.slots}, ctx={args.ctx}, rbudget={args.reasoning_budget})', flush=True)
        assert server_url, 'Provide --server http://127.0.0.1:PORT or --model path.gguf'
        for b in [x.strip() for x in args.bench.split(',') if x.strip()]:
            run_one_bench(args, b, server_url)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(20)
            except Exception:
                proc.kill()
        if log_f is not None:
            log_f.close()


if __name__ == '__main__':
    main()

"""Reusable long-context (26K / 81K / 95K) VRAM & speed probe for llama.cpp-next + DFlash2 + optional LoRA."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('LB_BIN', str(ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin'))
sys.path.insert(0, str(ROOT / 'eval'))
import stand as ST
ST.BIN = Path(os.environ['LB_BIN'])


def gpu_vram_mib() -> int:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def make_long_prompt(target_tokens: int) -> str:
    block = (
        'def process_record(item_id: int, payload: dict) -> dict:\n'
        '    score = sum(ord(c) for c in str(payload.get("name", ""))) % 997\n'
        '    return {"id": item_id, "score": score, "ok": score > 10}\n\n'
    )
    # ~81 tokens per block under Inkling tokenizer
    reps = max(10, target_tokens // 81)
    return (
        'You are reviewing a large Python codebase excerpt. Answer briefly at the end.\n\n'
        + ''.join(f'# section {i}\n{block}' for i in range(reps))
        + '\nQuestion: What modulo constant is used inside `process_record`? Reply with just the number.'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--draft', default='')
    ap.add_argument('--lora', default='')
    ap.add_argument('--draft-n-max', type=int, default=7)
    ap.add_argument('--graph-slots', type=int, default=1)
    ap.add_argument('--depths', default='26000,81000,95000')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    os.environ['LB_BIN'] = str(ROOT / 'llama.cpp-next' / 'build-cuda' / 'bin')
    os.environ['LLAMA_GRAPH_SLOTS'] = str(args.graph_slots)
    extra = ['-c', '131072', '-ub', '128', '-ctk', 'q8_0', '-ctv', 'q8_0']
    if args.draft:
        extra += ['-md', args.draft, '-ngld', '99', '--spec-type', 'ngram-mod,draft-dflash2',
                  '--spec-draft-n-max', str(args.draft_n_max), '-bs', '--spec-draft-p-min', '0.5']
    if args.lora:
        extra += ['--lora', args.lora]

    results = []
    log_p = Path(args.out).with_suffix('.srv.log') if args.out else Path('/tmp/vram_probe.srv.log')
    with ST.Server(Path(args.model), 99, 131072, 1, log_p, extra) as srv:
        vram_loaded = gpu_vram_mib()
        # Warmup
        req = urllib.request.Request(
            srv.url + '/v1/chat/completions',
            data=json.dumps({'messages': [{'role': 'user', 'content': 'Say ok.'}], 'max_tokens': 16, 'temperature': 0.0}).encode(),
            headers={'Content-Type': 'application/json'},
        )
        urllib.request.urlopen(req, timeout=120).read()
        for depth in [int(x) for x in args.depths.split(',') if x.strip()]:
            prompt = make_long_prompt(depth)
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    srv.url + '/v1/chat/completions',
                    data=json.dumps({
                        'messages': [{'role': 'user', 'content': prompt}],
                        'max_tokens': 128, 'temperature': 0.0,
                        'chat_template_kwargs': {'reasoning_effort': 'low'},
                    }).encode(),
                    headers={'Content-Type': 'application/json'},
                )
                resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
                tim = resp.get('timings') or {}
                rec = {
                    'target_depth': depth,
                    'ok': True,
                    'prompt_tokens': (resp.get('usage') or {}).get('prompt_tokens'),
                    'gen_tokens': (resp.get('usage') or {}).get('completion_tokens'),
                    'vram_loaded_mib': vram_loaded,
                    'vram_after_mib': gpu_vram_mib(),
                    'prefill_tps': round(float(tim.get('prompt_per_second') or 0.0), 1),
                    'gen_tps': round(float(tim.get('predicted_per_second') or 0.0), 1),
                    'wall_s': round(time.time() - t0, 1),
                }
            except Exception as e:
                rec = {'target_depth': depth, 'ok': False, 'error': str(e)[:200], 'vram_mib': gpu_vram_mib()}
            results.append(rec)
            print(json.dumps(rec), flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

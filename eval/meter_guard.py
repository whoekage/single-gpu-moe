#!/usr/bin/env python3
"""Freeze and verify Bench releases (eval/releases/E<n>.json) without modifying repo files."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RELEASES_DIR = ROOT / 'eval' / 'releases'
ACTIVE_RELEASE_LINK = RELEASES_DIR / 'active.json'
AUDITS_DIR = ROOT / 'eval' / 'out' / 'audits'
GUARD_LATEST = AUDITS_DIR / 'meter_guard_latest.json'
GUARD_HISTORY = AUDITS_DIR / 'meter_guard_history.jsonl'

FROZEN_FILES = [
    'eval/gym.py',
    'eval/code_rl.py',
    'eval/audit_run.py',
    'eval/test_integrity.py',
    'eval/cot_health.py',
    'eval/box.sh',
    'eval/data/code_rl/dev_lc.jsonl',
    'eval/data/frontier_v2.jsonl',
    'eval/data/task_registry.jsonl',
    'runs/eval_dev_lc_arm.py',
    'runs/day_20261211/s4_splits.json',
]

FROZEN_BINARIES_AND_MODELS = [
    'llama.cpp-next/build-cuda/bin/llama-server',
    'gg/vq_G10_v31_rlhard2.gguf',
]

BASELINE_CACHES = {
    'dev_lc': 'eval/out/dev_lc_rlhard2_cert_k8/dev_lc_b1600_multi_summary.json',
    'frontier_v2': 'eval/out/gym/rlhard2-frontier-v2-k4/20261211-041120-dev/summary.json',
    'gym_dev': 'eval/out/gym/rlhard2-dev-k5-audit/20261211-013636-dev/summary.json',
}

DEFAULT_EXPOSURE_FILES = [
    'eval/out/day_20261211/synth_multibug_train.jsonl',
]


def full_sha256(path: str | Path | None) -> str:
    """Compute streaming full SHA-256 hex digest of a file, or '' if missing."""
    if not path:
        return ''
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ''
    h = hashlib.sha256()
    with p.open('rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fast_sha(path: str | Path | None) -> str:
    """Fast fingerprint matching eval/audit_run.py & eval_dev_lc_arm.py: sha256(size || head_4MB || tail_4MB)[:16]."""
    if not path:
        return ''
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists() or not p.is_file():
        return ''
    st = p.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode('ascii'))
    chunk = 4 * 1024 * 1024
    with p.open('rb') as f:
        h.update(f.read(chunk))
        if st.st_size > chunk:
            f.seek(max(0, st.st_size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def load_active_release(path: Path | None = None) -> dict[str, Any] | None:
    """Load the active release manifest (default eval/releases/active.json)."""
    p = path or ACTIVE_RELEASE_LINK
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


def get_active_release_id() -> str:
    """Return active release_id from LB_RELEASE env or active.json (fallback 'E1')."""
    env_rel = os.environ.get('LB_RELEASE', '').strip()
    if env_rel:
        return env_rel
    rel = load_active_release()
    if rel and rel.get('release_id'):
        return str(rel['release_id'])
    return 'E1'


def _git_output(args: list[str]) -> str:
    r = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        return ''
    return r.stdout.strip()


def _check_git_clean_for_frozen(frozen_paths: list[str]) -> list[str]:
    """Return list of tracked/frozen paths with uncommitted changes in git."""
    dirty: list[str] = []
    for rel in frozen_paths:
        p = ROOT / rel
        if not p.exists():
            continue
        is_tracked = subprocess.run(
            ['git', '-C', str(ROOT), 'ls-files', '--error-unmatch', rel],
            capture_output=True, text=True, check=False,
        ).returncode == 0
        if not is_tracked:
            is_ignored = subprocess.run(
                ['git', '-C', str(ROOT), 'check-ignore', '-q', rel],
                capture_output=True, text=True, check=False,
            ).returncode == 0
            if not is_ignored:
                dirty.append(f'{rel} (untracked)')
            continue
        st = _git_output(['status', '--porcelain', '--', rel])
        if st:
            dirty.append(f'{rel} ({st.splitlines()[0][:3].strip()})')
    return dirty


def _append_locked(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def freeze_release(
    release_id: str,
    out_path: Path | None = None,
    allow_dirty: bool = False,
    root: Path = ROOT,
    frozen_files: list[str] | None = None,
    frozen_bins: list[str] | None = None,
    baseline_caches: dict[str, str] | None = None,
    update_active_link: bool = True,
) -> dict[str, Any]:
    """Freeze a Bench release JSON with SHA-256 hashes of all measurement components."""
    files_list = list(frozen_files if frozen_files is not None else FROZEN_FILES)
    bins_list = list(frozen_bins if frozen_bins is not None else FROZEN_BINARIES_AND_MODELS)
    caches_map = dict(baseline_caches if baseline_caches is not None else BASELINE_CACHES)

    if not allow_dirty and root == ROOT:
        dirty = _check_git_clean_for_frozen(files_list)
        if dirty:
            raise RuntimeError(
                'Refusing to freeze release on dirty/untracked frozen files (commit first or pass --allow-dirty): '
                + ', '.join(dirty)
            )

    files_meta: dict[str, dict[str, Any]] = {}
    for rel in files_list:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f'Missing frozen file: {p}')
        files_meta[rel] = {
            'sha256': full_sha256(p),
            'size': p.stat().st_size,
        }

    bins_meta: dict[str, dict[str, Any]] = {}
    for rel in bins_list:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f'Missing frozen binary/model: {p}')
        bins_meta[rel] = {
            'fast_sha': fast_sha(p),
            'size': p.stat().st_size,
        }

    caches_meta: dict[str, dict[str, Any]] = {}
    for name, rel in caches_map.items():
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f'Missing baseline cache ({name}): {p}')
        caches_meta[name] = {
            'path': rel,
            'sha256': full_sha256(p),
            'size': p.stat().st_size,
        }

    if out_path is None:
        out_path = root / 'eval' / 'releases' / f'{release_id}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    git_commit = _git_output(['rev-parse', 'HEAD']) if root == ROOT else ''
    manifest: dict[str, Any] = {
        'release_id': release_id,
        'created_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'cadence_days': 14,
        'next_planned_release_date': '2026-12-26',
        'git_commit': git_commit,
        'protocol': {
            'ladder_version': 'v2',
            'shadow_ladder': 'v3',
            'lc_grader': 'v1',
            'shadow_lc_grader': 'v2',
            'prod_bin_dir': 'llama.cpp-next/build-cuda/bin',
            'prod_bin_build': 'b13117',
            'sampler_bin_dir': 'llama.cpp-next/build-cuda-b13146/bin',
            'prod_model': 'gg/vq_G10_v31_rlhard2.gguf',
            'sampling': {
                'dev_lc': {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'max_tokens': 4600, 'budget': 1600, 'effort': 'low'},
                'frontier_v2': {'temperature': [0, 0.7], 'top_p': 0.95, 'top_k': 20, 'max_tokens': 4096, 'effort': 'low'},
            },
        },
        'e2_backlog': [
            'Switch active ladder_version from v2 to v3',
            'Switch active LB_LC_GRADER from v1 to v2',
            'Quarantine frontier-v2-0036, lc_moving-stones-until-consecutive-ii, lc_maximize-palindrome-length-from-subsequences',
            'Update frontier-v2-0008 docstring (explicit weight=1 default for add)',
            'Expand _build_task_card limits + source cluster bootstrap',
        ],
        'files': files_meta,
        'binaries_and_models': bins_meta,
        'baseline_caches': caches_meta,
    }

    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if update_active_link:
        link_p = out_path.parent / 'active.json'
        tmp_link = out_path.parent / f'.active_{os.getpid()}.json.tmp'
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(out_path.name, tmp_link)
        os.replace(tmp_link, link_p)
    return manifest


def check_release(
    release_path: Path | None = None,
    root: Path = ROOT,
    run_selfcheck: bool = False,
    selfcheck_reps: int = 5000,
    exposure_files: list[str] | None = None,
    write_report: bool = True,
    report_path: Path = GUARD_LATEST,
    history_path: Path = GUARD_HISTORY,
) -> dict[str, Any]:
    """Verify integrity of frozen release files, exposure cleanliness, and selfcheck without modifying files."""
    rel_p = release_path or (root / 'eval' / 'releases' / 'active.json')
    if not rel_p.exists():
        raise FileNotFoundError(f'Release manifest not found: {rel_p}')
    rel = json.loads(rel_p.read_text(encoding='utf-8'))

    drift_files: list[dict[str, Any]] = []
    for path_rel, spec in (rel.get('files') or {}).items():
        p = root / path_rel
        expected = str(spec.get('sha256') or '')
        if not p.exists():
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': '', 'reason': 'missing'})
            continue
        actual = full_sha256(p)
        if actual != expected:
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': actual, 'reason': 'sha256_mismatch'})

    for name, spec in (rel.get('baseline_caches') or {}).items():
        path_rel = str(spec.get('path') or '')
        p = root / path_rel
        expected = str(spec.get('sha256') or '')
        if not p.exists():
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': '', 'reason': f'missing_cache:{name}'})
            continue
        actual = full_sha256(p)
        if actual != expected:
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': actual, 'reason': f'cache_sha256_mismatch:{name}'})

    for path_rel, spec in (rel.get('binaries_and_models') or {}).items():
        p = root / path_rel
        expected = str(spec.get('fast_sha') or '')
        if not p.exists():
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': '', 'reason': 'missing_binary_or_model'})
            continue
        actual = fast_sha(p)
        if actual != expected:
            drift_files.append({'path': path_rel, 'expected': expected, 'actual': actual, 'reason': 'fast_sha_mismatch'})

    # Exposure check (skip non-existent paths cleanly)
    exp_list = list(exposure_files if exposure_files is not None else DEFAULT_EXPOSURE_FILES)
    existing_exp = [root / e for e in exp_list if (root / e).exists()]
    eval_sets = [root / p for p in ('eval/data/code_rl/dev_lc.jsonl', 'eval/data/frontier_v2.jsonl') if (root / p).exists()]
    exposure_res: dict[str, Any] = {'checked_files': [str(p) for p in existing_exp], 'n_contaminated': 0, 'ok': True}
    if existing_exp and eval_sets:
        sys.path.insert(0, str(ROOT / 'eval'))
        import test_integrity as TI
        n_cont = 0
        details: list[dict[str, Any]] = []
        for ev_p in eval_sets:
            exp_out = TI.check_exposure(ev_p, existing_exp)
            hit = int(exp_out.get('n_exposed') or 0)
            n_cont += hit
            if hit:
                details.append({'eval_tasks': str(ev_p), 'exposed': exp_out.get('exposed', {})})
        exposure_res = {
            'checked_files': [str(p) for p in existing_exp],
            'n_contaminated': n_cont,
            'ok': n_cont == 0,
            'details': details[:10],
        }

    # Optional selfcheck (v2 & v3)
    selfcheck_res: dict[str, Any] = {'ran': False, 'ok': True}
    if run_selfcheck:
        sys.path.insert(0, str(ROOT / 'eval'))
        import audit_run as AR
        base_dir = root / 'eval' / 'out' / 'dev_lc_rlhard2_cert_k8'
        sc_v2 = AR.run_selfcheck(base_dir, n_reps=selfcheck_reps, ladder_version='v2')
        sc_v3 = AR.run_selfcheck(base_dir, n_reps=selfcheck_reps, ladder_version='v3')
        selfcheck_res = {
            'ran': True,
            'reps': selfcheck_reps,
            'ok': bool(sc_v2.get('ok')) and bool(sc_v3.get('ok')),
            'v2': sc_v2,
            'v3': sc_v3,
        }

    ok = (len(drift_files) == 0) and bool(exposure_res['ok']) and bool(selfcheck_res['ok'])
    res = {
        'ts_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'release_id': rel.get('release_id', ''),
        'release_path': str(rel_p),
        'ok': ok,
        'drift_count': len(drift_files),
        'drift_files': drift_files,
        'exposure': exposure_res,
        'selfcheck': selfcheck_res,
    }
    if write_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        _append_locked(history_path, json.dumps({
            'ts_utc': res['ts_utc'],
            'release_id': res['release_id'],
            'ok': res['ok'],
            'drift_count': res['drift_count'],
            'exposure_ok': exposure_res['ok'],
            'selfcheck_ok': selfcheck_res['ok'],
        }, ensure_ascii=False) + '\n')
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description='Bench release freeze and meter-guard verification')
    sub = ap.add_subparsers(dest='cmd_name', required=True)

    fr = sub.add_parser('freeze', help='Freeze a Bench release JSON manifest')
    fr.add_argument('--release', default='E1')
    fr.add_argument('--out', type=Path, default=None)
    fr.add_argument('--allow-dirty', action='store_true')

    ck = sub.add_parser('check', help='Verify frozen hashes, exposure cleanliness, and selfcheck')
    ck.add_argument('--release', type=Path, default=None)
    ck.add_argument('--run-selfcheck', action='store_true')
    ck.add_argument('--selfcheck-reps', type=int, default=5000)
    ck.add_argument('--exposure-files', nargs='*', default=None)
    ck.add_argument('--no-write-report', action='store_true')

    args = ap.parse_args()
    if args.cmd_name == 'freeze':
        man = freeze_release(args.release, out_path=args.out, allow_dirty=args.allow_dirty)
        print(json.dumps({
            'release_id': man['release_id'],
            'git_commit': man['git_commit'],
            'n_files': len(man['files']),
            'n_binaries': len(man['binaries_and_models']),
            'n_caches': len(man['baseline_caches']),
        }, indent=2, ensure_ascii=False))
    elif args.cmd_name == 'check':
        res = check_release(
            release_path=args.release,
            run_selfcheck=args.run_selfcheck,
            selfcheck_reps=args.selfcheck_reps,
            exposure_files=args.exposure_files,
            write_report=not args.no_write_report,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        sys.exit(0 if res['ok'] else 1)


if __name__ == '__main__':
    main()

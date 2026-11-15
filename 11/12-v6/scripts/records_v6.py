"""CPU. Snapshot a v6 run's experiment records into 11/12-v6/records/<runs dir name>/ and (with --push) commit only
that directory and push it to the current branch, so the run can be analysed remotely.

Kept: step logs with timestamps, timeline / invocations / GPU samples, every done.json, per-fold evaluation and
calibration, decision.json, diagnostics (inference-only probabilities, small), analysis/ (summary.md first), data
stream manifest, environment and code/asset fingerprints, and which stages are paused at a checkpoint.
Never kept: model weights or checkpoints (*.pt, *.safetensors), token caches, competition or pool text, Kaggle /
Hugging Face / GitHub credentials (any such environment value found in a copied file is redacted), host names.
The repository is public: everything under records/ is visible to anyone.

  python scripts/records_v6.py --runs runs_v6_smoke --phase smoke --push
  python scripts/records_v6.py --phase progress --push          # after a pause (exit 75) or any time
  python scripts/records_v6.py --phase final --push             # after run.py finished (decision.json exists)
  python scripts/records_v6.py --phase failed --note "..." --push
"""
import argparse
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import BASE, ROOT  # noqa: E402

TEXT = {'.log', '.json', '.jsonl', '.csv', '.md', '.txt'}
BINARY = {'.npy', '.npz'}
LOG_CAP = 4 << 20            # a log above this keeps its first 1 MB and last 3 MB
FILE_CAP = 6 << 20           # any other single file above this is listed, not copied
SECRET_ENV = ('KAGGLE_KEY', 'KAGGLE_API_TOKEN', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GITHUB_TOKEN', 'GH_TOKEN',
              'WANDB_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY')
PATTERNS = ['logs/*.log', 'logs/*.jsonl', 'logs/*.csv', 'analysis/*', 'decision.json', 'pretrain/done.json',
            'finetune/fold*/seed*/done.json', 'fold*/done.json', 'fold*/native_eval.json', 'fold*/native_eval_parity_failed.json',
            'fold*/calibration/fold.json', 'fold*/smoke_ok.json', 'fold*/smoke_failed.json', 'diagnostics/*.json', 'diagnostics/*.npy']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sh(cmd, cwd=ROOT, check=False):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f'{" ".join(cmd)} failed ({r.returncode}): {r.stderr.strip()[-800:]}')
    return r


def clean_text(text):
    home = str(Path.home())
    if home and home != '/':
        text = text.replace(home, '~')
    for name in SECRET_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 8:
            text = text.replace(value, f'<redacted {name}>')
    return text


def copy(src, dst, skipped):
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = src.stat().st_size
    if src.suffix in TEXT:
        data = src.read_bytes()
        if src.suffix == '.log' and size > LOG_CAP:
            data = data[:1 << 20] + f'\n... [{size - (4 << 20)} bytes cut by records_v6.py] ...\n'.encode() + data[-(3 << 20):]
        elif size > FILE_CAP:
            skipped.append(dict(file=str(src.name), bytes=size, reason='too large')); return
        dst.write_text(clean_text(data.decode('utf-8', errors='replace')))
    elif src.suffix in BINARY:
        if size > FILE_CAP:
            skipped.append(dict(file=str(src.name), bytes=size, reason='too large')); return
        shutil.copyfile(src, dst)
    else:
        skipped.append(dict(file=str(src.name), bytes=size, reason='type not recorded'))


def versions():
    out = {}
    for name in ('torch', 'transformers', 'peft', 'safetensors', 'accelerate', 'numpy', 'pandas', 'pyarrow', 'scipy', 'tokenizers'):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    try:
        import torch
        out['torch_cuda'] = torch.version.cuda
        out['cudnn'] = torch.backends.cudnn.version()
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        out['torch_import_error'] = str(exc)
    return out


def environment(runs):
    git = dict(commit=sh(['git', 'rev-parse', 'HEAD']).stdout.strip(), branch=sh(['git', 'rev-parse', '--abbrev-ref', 'HEAD']).stdout.strip(),
               dirty=[x for x in sh(['git', 'status', '--porcelain', '--untracked-files=no']).stdout.splitlines()][:50])
    smi = sh(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv,noheader'])
    mem = next((x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal')), '') if Path('/proc/meminfo').exists() else ''
    assets = {}
    for rel in ('vendor/native_q8.py', 'base_staged/config.json', 'base_staged/tokenizer.json',
                'external/native_q8/ntl-native-q8-multidepth-fivefold-0679/manifest.json',
                'external/native_q8_meta/ntl-native-q8-multidepth-fivefold-0679/oof_reference.npz',
                'external/open_pool_v15/fidelity_by_reasoning.csv', 'data/folds.json', 'data/original/train.csv'):
        p = BASE / rel
        assets[rel] = sha(p) if p.exists() else None
    pool = BASE / 'external/open_pool_v15/ntl_open_pool.parquet'
    stream_meta = ROOT / 'cache/stream_v6.json'
    code = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'scripts').glob('*.py'))}
    return dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), git=git, python=sys.version.split()[0],
                os=f'{platform.system()} {platform.release()}', cpus=os.cpu_count(), mem_total=mem.split(':')[-1].strip(),
                gpus=smi.stdout.strip().splitlines() if smi.returncode == 0 else [], packages=versions(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                assets_sha256=assets, open_pool_parquet=dict(bytes=pool.stat().st_size if pool.exists() else None,
                                                             verified_sha256_by_data_v6=json.loads(stream_meta.read_text())['pool_sha256'] if stream_meta.exists() else None),
                code_sha256=code, runs_dir=runs.name)


def status(runs, phase, note, analysis_code):
    stages = {}
    for path in sorted(runs.glob('pretrain/done.json')) + sorted(runs.glob('finetune/fold*/seed*/done.json')) + sorted(runs.glob('fold*/done.json')):
        stages[str(path.parent.relative_to(runs))] = json.loads(path.read_text()).get('status')
    for path in sorted(runs.glob('**/checkpoint.pt')):
        stages[str(path.parent.relative_to(runs))] = 'PAUSED_AT_CHECKPOINT'
    for k in range(5):
        if (runs / f'fold{k}/native_eval.json').exists():
            stages[f'fold{k}/native_eval'] = 'PASSED'
        elif (runs / f'fold{k}/native_eval_parity_failed.json').exists():
            stages[f'fold{k}/native_eval'] = 'PARITY_FAILED'
    inv = [json.loads(x) for x in (runs / 'logs/invocations.jsonl').read_text().splitlines() if x.strip()] if (runs / 'logs/invocations.jsonl').exists() else []
    ends = [x for x in inv if x.get('event') == 'end']
    errors = [x for x in inv if x.get('event') == 'error']
    decision = json.loads((runs / 'decision.json').read_text()).get('decision') if (runs / 'decision.json').exists() else None
    return dict(phase=phase, note=note, utc=dt.datetime.now(dt.timezone.utc).isoformat(), runs=runs.name, stages=stages,
                last_launcher_status=ends[-1]['status'] if ends else None, last_launcher_error=errors[-1] if errors else None,
                launcher_calls=len(ends), decision=decision, analysis_exit_code=analysis_code,
                scope='VALIDATION diagnostics on official train rows, not the leaderboard')


def push(dest, phase, state, branch):
    top = Path(sh(['git', 'rev-parse', '--show-toplevel'], cwd=dest, check=True).stdout.strip())
    rel = str(dest.resolve().relative_to(top.resolve()))
    branch = branch or sh(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=top, check=True).stdout.strip()
    if branch == 'HEAD':
        raise SystemExit('Detached HEAD: pass --branch v3-oof-ensemble-ce')
    sh(['git', 'add', '-A', '--', rel], cwd=top, check=True)
    if not sh(['git', 'diff', '--cached', '--quiet', '--', rel], cwd=top).returncode:
        print(json.dumps(dict(pushed=False, reason='records unchanged since the last commit'))); return
    label = state['decision'] or state['last_launcher_status'] or 'in progress'
    sh(['git', 'commit', '-m', f'11/12-v6 records: {phase} {state["runs"]} ({label})', '--', rel], cwd=top, check=True)
    for attempt in range(3):
        sh(['git', 'pull', '--rebase', '--autostash', 'origin', branch], cwd=top, check=True)
        r = sh(['git', 'push', 'origin', f'HEAD:{branch}'], cwd=top)
        if r.returncode == 0:
            print(json.dumps(dict(pushed=True, branch=branch, commit=sh(['git', 'rev-parse', 'HEAD'], cwd=top).stdout.strip(), path=rel)))
            return
    raise SystemExit(f'git push failed: {r.stderr.strip()[-800:]}\nRecords are committed locally under {rel}; push them by hand.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, default=ROOT / 'runs_v6')
    p.add_argument('--phase', choices=['smoke', 'progress', 'final', 'failed'], required=True)
    p.add_argument('--note', default='')
    p.add_argument('--dest', type=Path, default=None, help='default 11/12-v6/records/<runs dir name>')
    p.add_argument('--no-analyze', action='store_true')
    p.add_argument('--max-mb', type=float, default=25.)
    p.add_argument('--push', action='store_true')
    p.add_argument('--branch', default=None)
    a = p.parse_args()
    runs = (a.runs if a.runs.is_absolute() else ROOT / a.runs).resolve()
    if not runs.exists():
        raise SystemExit(f'No run directory {runs}')
    analysis_code = None
    if not a.no_analyze:
        analysis_code = subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_v6.py'), '--runs', str(runs)], cwd=ROOT,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='')).returncode
    dest = (a.dest or ROOT / 'records' / runs.name).resolve()
    shutil.rmtree(dest, ignore_errors=True); dest.mkdir(parents=True)
    skipped = []
    for pattern in PATTERNS:
        for src in sorted(runs.glob(pattern)):
            if src.is_file():
                copy(src, dest / src.relative_to(runs), skipped)
    for src, name in ((ROOT / 'cache/stream_v6.json', 'inputs/stream_v6.json'), (ROOT / 'cache/tokens_v6/manifest.json', 'inputs/tokens_v6_manifest.json'),
                      (ROOT / 'artifacts/experiment_plan.json', 'inputs/experiment_plan.json')):
        if src.exists():
            copy(src, dest / name, skipped)
    (dest / 'env.json').write_text(clean_text(json.dumps(environment(runs), indent=1)) + '\n')
    state = status(runs, a.phase, a.note, analysis_code)
    files = {str(f.relative_to(dest)): dict(bytes=f.stat().st_size, sha256=sha(f)) for f in sorted(dest.rglob('*')) if f.is_file()}
    state.update(files=files, skipped=skipped)
    (dest / 'status.json').write_text(clean_text(json.dumps(state, indent=1, ensure_ascii=False)) + '\n')
    total = sum(f.stat().st_size for f in dest.rglob('*') if f.is_file())
    if total > a.max_mb * (1 << 20):
        biggest = sorted(files.items(), key=lambda kv: -kv[1]['bytes'])[:8]
        raise SystemExit(f'Records are {total / (1 << 20):.1f} MB > --max-mb {a.max_mb}; largest: {biggest}')
    print(json.dumps(dict(records=str(dest), mb=round(total / (1 << 20), 2), files=len(files), skipped=len(skipped),
                          phase=a.phase, decision=state['decision'], stages=len(state['stages']))))
    if a.push:
        push(dest, a.phase, state, a.branch)


if __name__ == '__main__':
    main()

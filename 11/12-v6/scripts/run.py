"""v6 launcher, four cooperating GPUs; rerunning the same command resumes and reuses verified finished stages.
  CPU   data_v6 (Open Pool v15 stream) -> token cache (11/12 windows.py)
  GPU   pretrain (shared) -> [diag: pretrain zero-shot on official rows] -> per fold: finetune x seeds -> soup ->
        [diag: seeds vs soup] -> 11/12 evaluate.py (public native runtime, parity, inner-row calibration)
  CPU   decide_v6 (native-alone gate; decision.json) -> analyze_v6 (diagnostic tables, never changes the gate)
Exit code 75 = a time window ended with a checkpoint saved.

Experiment records (for records_v6.py / GitHub): every step's full output is tee'd to <root>/logs/<step>.log with
UTC timestamps; <root>/logs/timeline.jsonl has start/end/seconds/exit code per step; <root>/logs/gpu_samples.csv
samples nvidia-smi once a minute; <root>/logs/invocations.jsonl records every launcher call and how it ended.
Diagnostic steps ([diag], analyze) are inference/CPU only; their failure is recorded and does not stop training."""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from shared import BASE, ROOT, V1
import data_v6

PAUSED = 75
DIAG_MIN_MINUTES = 15


def now():
    return dt.datetime.now(dt.timezone.utc)


def gpu_query():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20)
        return out.stdout.strip().splitlines() if out.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return []


class Sampler(threading.Thread):
    """nvidia-smi once a minute -> gpu_samples.csv (utc, step, index, name, mem_used_mib, mem_total_mib, util, temp, power)."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.step, self.halt = path, 'idle', threading.Event()

    def run(self):
        new = not self.path.exists()
        with self.path.open('a') as fh:
            if new:
                fh.write('utc,step,index,name,mem_used_mib,mem_total_mib,util_pct,temp_c,power_w\n')
            while not self.halt.is_set():
                stamp = now().isoformat(timespec='seconds')
                for line in gpu_query():
                    fh.write(f'{stamp},{self.step},{line.replace(", ", ",")}\n')
                fh.flush()
                self.halt.wait(60)


def record(logs, path, value):
    with (logs / path).open('a') as fh:
        fh.write(json.dumps(value) + '\n')


def run_step(name, command, env, logs, sampler, cpu=False, optional=False, dry_run=False):
    """Run one step; tee its output to logs/<name>.log with UTC stamps; append to logs/timeline.jsonl.
    75 -> SystemExit(75) (paused); other non-zero -> SystemExit, unless optional (recorded, returned)."""
    command = [str(c) for c in command]
    print('COMMAND', name, json.dumps(command), flush=True)
    if dry_run:
        return 0
    sampler.step = name
    start = now(); gpus_before = [] if cpu else gpu_query()
    with (logs / f'{name}.log').open('a') as fh:
        fh.write(f'[{start.isoformat(timespec="seconds")}] COMMAND {json.dumps(command)}\n'); fh.flush()
        proc = subprocess.Popen(command, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES='') if cpu else env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace')

        def drain():
            for line in proc.stdout:
                sys.stdout.write(line); sys.stdout.flush()
                fh.write(f'[{now().isoformat(timespec="seconds")}] {line}'); fh.flush()
        try:
            drain()
        except KeyboardInterrupt:  # the children got SIGINT too: let them checkpoint and exit 75
            drain()
        code = proc.wait()
    end = now(); sampler.step = 'idle'
    record(logs, 'timeline.jsonl', dict(step=name, start=start.isoformat(), end=end.isoformat(),
                                        seconds=round((end - start).total_seconds(), 1), exit_code=code, optional=optional,
                                        cpu=cpu, gpus_at_start=gpus_before))
    if code == PAUSED:
        print(json.dumps(dict(status='PAUSED', step=name, note='window ended; checkpoint saved; rerun the same command')), flush=True)
        raise SystemExit(PAUSED)
    if code and optional:
        print(json.dumps(dict(status='DIAGNOSTIC_FAILED', step=name, exit_code=code, note='recorded; training continues')), flush=True)
        return code
    if code:
        raise SystemExit(f'Step {name} failed with exit code {code}: {command[:6]}')
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus', default='0,1,2,3')
    p.add_argument('--minutes', type=float, default=600, help='Wall-clock budget for this invocation (saves and pauses)')
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--presentations', type=int, default=400000)
    p.add_argument('--micro-batch', type=int, default=4)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--no-diag', action='store_true', help='skip the inference-only diagnostics (not recommended)')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    devices = a.gpus.split(',')
    if len(devices) != 4 or len(set(devices)) != 4:
        p.error('Four distinct GPU IDs are required')
    root = a.out.resolve() if a.out else ROOT / ('runs_v6_smoke' if a.smoke else 'runs_v6')
    seeds = a.seeds.split(',')[:2] if a.smoke else a.seeds.split(',')
    started = now()
    deadline_at = started + dt.timedelta(minutes=a.minutes)
    deadline = deadline_at.isoformat()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='true')
    torchrun = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4']
    common = ['--out', root, '--deadline', deadline, '--micro-batch', a.micro_batch]
    logs = root / 'logs'
    sampler = None
    if not a.dry_run:
        logs.mkdir(parents=True, exist_ok=True)
        sampler = Sampler(logs / 'gpu_samples.csv'); sampler.start()

    def execute(name, command, cpu=False, optional=False):
        return run_step(name, command, env, logs, sampler, cpu=cpu, optional=optional, dry_run=a.dry_run)

    def diag_time():
        return (deadline_at - now()).total_seconds() / 60 >= DIAG_MIN_MINUTES

    status = 'FAILED'
    try:
        if not a.dry_run:
            record(logs, 'invocations.jsonl', dict(event='start', utc=started.isoformat(), argv=sys.argv[1:], deadline=deadline,
                                             gpus=gpu_query()))
            from assets import originals
            originals()
            for need in (BASE / 'vendor/native_q8.py', BASE / 'base_staged/tokenizer.json', BASE / 'external/open_pool_v15/ntl_open_pool.parquet'):
                if not need.exists():
                    raise SystemExit(f'Missing asset {need}; see README (assets.py all + Open Pool v15 download)')
        if not data_v6.DEFAULT.exists():
            execute('data_v6', [sys.executable, ROOT / 'scripts/data_v6.py'], cpu=True)
        cache = ROOT / 'cache/tokens_v6'
        if not (cache / 'manifest.json').exists():
            execute('tokens', [sys.executable, V1 / 'scripts/windows.py', '--data', BASE / 'data/original', '--stream', data_v6.DEFAULT,
                               '--model', BASE / 'base_staged', '--out', cache], cpu=True)
        smoke_pre = ['--presentations', '512', '--max-steps', '4'] if a.smoke else ['--presentations', a.presentations]
        limit = ['--limit', '64'] if a.smoke else []
        execute('pretrain', torchrun + [ROOT / 'scripts/train_v6.py', '--stage', 'pretrain'] + common + smoke_pre)
        diag = ROOT / 'scripts/diag_v6.py'
        if not a.no_diag and (a.dry_run or (not (root / 'diagnostics/pretrain_official.json').exists() and diag_time())):
            execute('diag_pretrain', torchrun + [diag, '--what', 'pretrain', '--runs', root] + limit, optional=True)
        for k in ([0] if a.smoke else range(5)):
            for s in seeds:
                execute(f'finetune_f{k}_s{s}', torchrun + [ROOT / 'scripts/train_v6.py', '--stage', 'finetune', '--fold', k, '--seed', s]
                        + common + (['--max-steps', '2'] if a.smoke else []))
            if a.dry_run or not (root / f'fold{k}/done.json').exists():
                execute(f'soup_f{k}', torchrun + [ROOT / 'scripts/train_v6.py', '--stage', 'soup', '--fold', k, '--seeds', ','.join(seeds)] + common)
            if not a.no_diag and (a.dry_run or (not (root / f'diagnostics/fold{k}_seeds.json').exists() and diag_time())):
                execute(f'diag_seeds_f{k}', torchrun + [diag, '--what', 'seeds', '--fold', k, '--seeds', ','.join(seeds), '--runs', root]
                        + limit, optional=True)
            if a.smoke or a.dry_run or not (root / f'fold{k}/native_eval.json').exists():
                execute(f'evaluate_f{k}', [sys.executable, V1 / 'scripts/evaluate.py', '--run', root / f'fold{k}', '--fold', k, '--gpus', '4']
                        + (['--smoke', '200'] if a.smoke else []))
        if not a.smoke:
            execute('decide', [sys.executable, ROOT / 'scripts/decide_v6.py', '--runs', root], cpu=True)
        execute('analyze', [sys.executable, ROOT / 'scripts/analyze_v6.py', '--runs', root], cpu=True, optional=True)
        status = 'SMOKE_DONE' if a.smoke else 'DONE'
        print(json.dumps(dict(status=status, root=str(root))), flush=True)
    except SystemExit as e:
        status = 'PAUSED' if e.code == PAUSED else 'FAILED'
        if status == 'FAILED' and not a.dry_run:
            record(logs, 'invocations.jsonl', dict(event='error', utc=now().isoformat(), error=str(e.code)))
        raise
    finally:
        if not a.dry_run:
            record(logs, 'invocations.jsonl', dict(event='end', utc=now().isoformat(), status=status,
                                             seconds=round((now() - started).total_seconds(), 1)))
            sampler.halt.set()


if __name__ == '__main__':
    main()

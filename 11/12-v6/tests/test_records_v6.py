"""Analysis + records on the real pinned OOF (CPU, no model). A synthetic finished run (helpful fold evaluations from
test_decide_v6, the real gate, logged train steps, timeline, GPU samples, a paused checkpoint and diagnostics) ->
analyze_v6 fills every section and its numbers agree with decision.json; a run with nothing finished still yields a
summary with reasons. records_v6 keeps only whitelisted small files (no weights, no checkpoint), redacts credentials
and the home path, writes env/status, and --push commits only the records directory and pushes it to a remote."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
sys.path.insert(0, str(HERE.parent))
import shared  # noqa: F401,E402
import common as C  # noqa: E402
import records_v6 as R  # noqa: E402
from test_decide_v6 import family, decide  # noqa: E402

PY, SCRIPTS = sys.executable, HERE.parents[1] / 'scripts'
SECRET = 'kaggle-secret-value-123456'


def logs(runs):
    lg = runs / 'logs'; lg.mkdir(parents=True)
    lines = [f'[2026-11-15T01:{i // 60:02}:{i % 60:02}+00:00] ' + json.dumps(dict(stage='pretrain', fold=-1, seed=42, step=25 * (i + 1), of=500,
                                                                              lr_factor=.5, ce=3 - i / 20, cent=0., grad_norm=1 + i / 10))
             for i in range(20)]
    lines.append(f'[2026-11-15T02:00:00+00:00] token {SECRET} at {Path.home()}/x')
    (lg / 'pretrain.log').write_text('\n'.join(lines) + '\n')
    (lg / 'timeline.jsonl').write_text(json.dumps(dict(step='pretrain', start='a', end='b', seconds=3600., exit_code=75)) + '\n'
                                       + json.dumps(dict(step='pretrain', start='c', end='d', seconds=1800., exit_code=0)) + '\n')
    (lg / 'invocations.jsonl').write_text(json.dumps(dict(event='end', utc='x', status='PAUSED')) + '\n'
                                          + json.dumps(dict(event='end', utc='y', status='DONE')) + '\n')
    (lg / 'gpu_samples.csv').write_text('utc,step,index,name,mem_used_mib,mem_total_mib,util_pct,temp_c,power_w\n'
                                        + ''.join(f't,pretrain,{g},RTX 5000 Ada,{20000 + g},32760,95,70,200\n' for g in range(4)))
    (runs / 'pretrain').mkdir(); (runs / 'pretrain/done.json').write_text(json.dumps(dict(status='TRAINED', stage='pretrain', steps=500)))
    (runs / 'pretrain/state.pt').write_bytes(b'0' * 1000)
    (runs / 'finetune/fold1/seed44').mkdir(parents=True); (runs / 'finetune/fold1/seed44/checkpoint.pt').write_bytes(b'0' * 10)
    dg = runs / 'diagnostics'; dg.mkdir()
    rec = {c: 10. for c in C.classes}
    (dg / 'pretrain_official.json').write_text(json.dumps(dict(rows=C.N, per_fold_ba={'0': 10.}, note='n',
                                                               report=dict(pretrain=dict(ba=10., nll=2.5, recall=rec)))))
    (dg / 'fold0_seeds.json').write_text(json.dumps(dict(report={'seed42': dict(ba=60.), 'seed43': dict(ba=61.)}, soup_ba=62.,
                                                         prob_mean_of_seeds_ba=61.5, soup_minus_best_seed=1., soup_minus_mean_seed=1.5,
                                                         seed_pairwise_argmax_agreement={'seed42|seed43': .9})))
    np.save(dg / 'fold0_seeds_seed42.npy', np.zeros((3, 18), np.float32))


def analyze(runs):
    out = subprocess.run([PY, str(SCRIPTS / 'analyze_v6.py'), '--runs', str(runs)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads((runs / 'analysis/summary.json').read_text())


def git(cwd, *cmd):
    r = subprocess.run(['git', *cmd], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (cmd, r.stderr)
    return r.stdout.strip()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='v6_records_') as d:
        root = Path(d)
        runs = root / 'runs_v6'; family(runs, True, 1); good = decide(runs); logs(runs)
        s = analyze(runs)
        sections = ['decision', 'completions', 'timeline', 'training', 'gpu', 'evaluation', 'native_alone_vs_public',
                    'pretrain_zero_shot', 'seeds_vs_soup']
        if (HERE.parents[1] / 'cache/stream_v6.parquet').exists():  # built by data_v6.py; absent in a fresh checkout
            sections.append('data_profile')
        for name in sections:
            assert 'unavailable' not in s[name], (name, s[name])
        g2 = s['native_alone_vs_public']['groups_max2']
        assert abs(g2['ba_ours'] - round(good['native_alone']['groups_max2']['ba'], 2)) < .011
        assert abs(g2['ba_public'] - round(good['native_alone']['groups_max2']['base_ba'], 2)) < .011
        assert g2['fixes'] > g2['harms'] and set(g2['mix_ours_public_DIAGNOSTIC_ONLY']) == {'alpha_ours_0.25', 'alpha_ours_0.5', 'alpha_ours_0.75'}
        assert s['timeline']['per_step']['pretrain']['calls'] == 2 and s['training']['pretrain|fold-1|seed42']['logged_points'] == 20
        assert s['completions']['finetune/fold1/seed44']['status'].startswith('CHECKPOINT_ONLY')
        pc = pd.read_csv(runs / 'analysis/per_class.csv')
        assert len(pc) == 18 and {'recall_ours_groups_max2', 'recall_pretrain_zero_shot'} <= set(pc.columns)
        assert 'data_profile' not in sections or 'pool_rows' in pc.columns
        z = np.load(runs / 'analysis/oof_ours.npz')
        assert z['plain'].shape == (C.N, 18) and np.isfinite(z['plain']).all() and 'y' not in z.files
        assert '## native 单独 vs 公开 native' in (runs / 'analysis/summary.md').read_text()

        empty = root / 'runs_empty'; empty.mkdir()
        e = analyze(empty)
        assert all('unavailable' in e[n] for n in ('decision', 'training', 'native_alone_vs_public', 'seeds_vs_soup'))

        repo, remote = root / 'repo', root / 'remote.git'
        git(root, 'init', '--bare', '-b', 'main', str(remote)); git(root, 'init', '-b', 'main', str(repo))
        git(repo, 'config', 'user.email', 't@example.com'); git(repo, 'config', 'user.name', 'tester')
        (repo / 'other.txt').write_text('x'); git(repo, 'add', 'other.txt'); git(repo, 'commit', '-m', 'init')
        git(repo, 'remote', 'add', 'origin', str(remote)); git(repo, 'push', 'origin', 'main')
        (repo / 'other.txt').write_text('local edit that must not be committed')
        dest = repo / '11/12-v6/records/runs_v6'
        env = dict(os.environ, KAGGLE_API_TOKEN=SECRET)
        r = subprocess.run([PY, str(SCRIPTS / 'records_v6.py'), '--runs', str(runs), '--phase', 'final', '--dest', str(dest),
                            '--no-analyze', '--push'], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
        files = {str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()}
        assert not any(f.endswith(('.pt', '.safetensors')) or f.startswith('fold0/native_eval.npz') for f in files), files
        for need in ('status.json', 'env.json', 'decision.json', 'analysis/summary.md', 'analysis/oof_ours.npz', 'logs/pretrain.log',
                     'logs/timeline.jsonl', 'fold0/native_eval.json', 'fold0/calibration/fold.json', 'diagnostics/fold0_seeds.json'):
            assert need in files, need
        text = '\n'.join(p.read_text(errors='replace') for p in dest.rglob('*') if p.suffix in R.TEXT)
        assert SECRET not in text and str(Path.home()) + '/' not in text and '<redacted KAGGLE_API_TOKEN>' in text
        st = json.loads((dest / 'status.json').read_text())
        assert st['decision'] == 'v6' and st['stages']['finetune/fold1/seed44'] == 'PAUSED_AT_CHECKPOINT' and st['last_launcher_status'] == 'DONE'
        assert git(remote, 'log', '-1', '--format=%s', 'main').startswith('11/12-v6 records: final runs_v6 (v6)')
        changed = git(remote, 'show', '--name-only', '--format=', 'main').splitlines()
        assert changed and all(c.startswith('11/12-v6/records/runs_v6/') for c in changed), changed
        assert 'local edit' in (repo / 'other.txt').read_text()
        r2 = subprocess.run([PY, str(SCRIPTS / 'records_v6.py'), '--runs', str(runs), '--phase', 'final', '--dest', str(dest),
                             '--no-analyze', '--push'], capture_output=True, text=True, env=env)
        assert r2.returncode == 0, r2.stderr[-2000:]
    print(json.dumps(dict(analysis_sections_full=True, analysis_matches_gate=True, partial_run_reasons=True, whitelist_only=True,
                          secrets_and_home_redacted=True, push_commits_records_only=True)))

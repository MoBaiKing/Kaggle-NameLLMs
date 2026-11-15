"""Launcher records (CPU, tiny child processes): every step's output is tee'd to logs/<step>.log with UTC stamps and
appended to logs/timeline.jsonl; exit 75 pauses (SystemExit 75); an optional diagnostic failure is recorded and
returned; a required failure stops; the dry run lists 34 planned steps (+ data_v6 / tokens while their caches are
missing) including the 6 diagnostics."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
import run as L  # noqa: E402


def step(logs, name, code, optional=False):
    cmd = [sys.executable, '-c', f'import json,sys; print(json.dumps(dict(stage="x", step=1, ce=2.0))); print("plain line"); sys.exit({code})']
    return L.run_step(name, cmd, {}, logs, SimpleNamespace(step='idle'), cpu=True, optional=optional)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='v6_run_') as d:
        logs = Path(d)
        assert step(logs, 'ok', 0) == 0
        try:
            step(logs, 'pause', 75)
        except SystemExit as e:
            assert e.code == 75
        else:
            raise AssertionError('75 must pause')
        assert step(logs, 'diag', 3, optional=True) == 3
        try:
            step(logs, 'bad', 2)
        except SystemExit as e:
            assert 'bad failed with exit code 2' in str(e.code)
        else:
            raise AssertionError('required failure must stop')
        lines = (logs / 'ok.log').read_text().splitlines()
        assert lines[0].startswith('[') and 'COMMAND' in lines[0]
        assert lines[1].startswith('[') and lines[1].split('] ', 1)[1] == json.dumps(dict(stage='x', step=1, ce=2.0))
        tl = [json.loads(x) for x in (logs / 'timeline.jsonl').read_text().splitlines()]
        assert [(t['step'], t['exit_code'], t['optional']) for t in tl] == [('ok', 0, False), ('pause', 75, False), ('diag', 3, True), ('bad', 2, False)]
    out = subprocess.run([sys.executable, str(HERE.parents[1] / 'scripts/run.py'), '--dry-run'], capture_output=True, text=True)
    names = [x.split()[1] for x in out.stdout.splitlines() if x.startswith('COMMAND')]
    root = HERE.parents[1]
    expected = 34 + (not (root / 'cache/stream_v6.parquet').exists()) + (not (root / 'cache/tokens_v6/manifest.json').exists())
    assert out.returncode == 0 and len(names) == expected, (len(names), expected)
    assert sum(n.startswith('diag_') for n in names) == 6 and names[-2:] == ['decide', 'analyze']
    print(json.dumps(dict(tee_with_utc=True, timeline=True, pause_75=True, optional_diag_recorded=True, required_failure_stops=True,
                          dry_run_steps=len(names))))

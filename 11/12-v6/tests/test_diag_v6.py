"""v6 diagnostics on four Gloo ranks (CPU, tiny random 36-layer model, synthetic data, same fixture as
test_train_v6): pretrain zero-shot on every official row, seeds vs soup on the fold's held-out rows, soup numbers
match the soup stage's own val_probs_final, reuse without reloading a model, and a tampered seed state is refused.
Code test only, not an 8B run."""
import json
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
sys.path.insert(0, str(HERE.parent))
import train_v6 as G  # noqa: E402
import diag_v6 as D  # noqa: E402
from test_train_v6 import fixture, args, model_factory  # noqa: E402


def dargs(root, what, **kw):
    out = ['--what', what, '--runs', str(root / 'runs'), '--data', str(root / 'data'), '--model', str(root / 'model'),
           '--folds', str(root / 'folds.json'), '--stream', str(root / 'stream.parquet'), '--token-cache', str(root / 'tokens'),
           '--device', 'cpu']
    for k, v in kw.items():
        out += [f'--{k.replace("_", "-")}', str(v)]
    return out


def boom(*_):
    raise AssertionError('model rebuilt although the diagnostics were finished')


def worker(rank, port, directory):
    import os
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='4', MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.set_num_threads(1)
    root = Path(directory)
    G.main(args(root, 'pretrain'), model_factory=model_factory)
    for s in (42, 43):
        G.main(args(root, 'finetune', fold=0, seed=s), model_factory=model_factory)
    G.main(args(root, 'soup', fold=0, seeds='42,43'), model_factory=model_factory)
    D.main(dargs(root, 'pretrain'), model_factory=model_factory)
    D.main(dargs(root, 'seeds', fold=0, seeds='42,43'), model_factory=model_factory)
    D.main(dargs(root, 'pretrain'), model_factory=boom)
    D.main(dargs(root, 'seeds', fold=0, seeds='42,43'), model_factory=boom)


def tamper_worker(rank, port, directory):
    import os
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='4', MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.set_num_threads(1)
    try:
        D.main(dargs(Path(directory), 'seeds', fold=0, seeds='42,43'), model_factory=model_factory)
    except ValueError as e:
        assert 'state changed' in str(e)
    else:
        raise AssertionError('tampered seed state accepted')


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); return sock.getsockname()[1]


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='v6_diag_') as d:
        root = Path(d); fixture(root)
        mp.spawn(worker, args=(port(), d), nprocs=4, join=True)
        diag = root / 'runs/diagnostics'
        pre = json.loads((diag / 'pretrain_official.json').read_text())
        n_off = len(pd.read_csv(root / 'data/train.csv'))
        assert pre['rows'] == n_off and np.load(diag / 'pretrain_official_pretrain.npy').shape == (n_off, 18)
        assert set(pre['per_fold_ba']) == {'0'} and len(pre['report']['pretrain']['recall']) == 18
        seeds = json.loads((diag / 'fold0_seeds.json').read_text())
        p42, p43 = np.load(diag / 'fold0_seeds_seed42.npy'), np.load(diag / 'fold0_seeds_seed43.npy')
        assert p42.shape == p43.shape == (36, 18) and not np.allclose(p42, p43)
        soup = np.load(root / 'runs/fold0/val_probs_final.npy')
        y = np.searchsorted(sorted(pd.read_csv(root / 'data/train.csv').model.unique()), pd.read_csv(root / 'data/train.csv').model.values)
        val = np.load(root / 'runs/fold0/val_rows.npy')
        assert abs(seeds['soup_ba'] - round(100 * D.ba(y[val], soup.argmax(1)), 2)) < 1e-9
        assert set(seeds['seed_pairwise_argmax_agreement']) == {'seed42|seed43'}
        assert 'soup_minus_best_seed' in seeds and 'soup_vs_seed_argmax_agreement' in seeds
        state = root / 'runs/finetune/fold0/seed43/state.pt'
        t = torch.load(state, weights_only=False); k = next(iter(t)); t[k] = t[k] + 1; torch.save(t, state)
        (diag / 'fold0_seeds.json').unlink()
        mp.spawn(tamper_worker, args=(port(), d), nprocs=4, join=True)
    print(json.dumps(dict(world_size=4, pretrain_zero_shot_rows=n_off, seeds_vs_soup=True, soup_matches_stage=True,
                          reuse_without_model=True, tampered_state_refused=True)))

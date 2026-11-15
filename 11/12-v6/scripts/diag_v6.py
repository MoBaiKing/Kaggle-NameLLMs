"""v6 GPU diagnostics, inference only (never trains, never changes a training output or the gate). Four torchrun
ranks, same first-window plain-head probabilities as the soup stage's val_probs_final.npy, so all numbers compare.

  --what pretrain        the shared pretrain state (pool rows only) on ALL official train rows. None of these rows
                         was seen by pretrain, so this is the zero-shot transfer of Open Pool v15 to the real data:
                         which labels the pool already covers, which only the official finetune fixes.
  --what seeds --fold k  every seed state of fold k on that fold's held-out rows, next to the soup: does the soup
                         beat its own seeds, and how much do the seeds disagree.

Outputs go to <runs>/diagnostics/ (probabilities .npy + a small .json). A finished output whose source state hashes
still match is reused; anything else is recomputed. Results are VALIDATION diagnostics, not the leaderboard."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import BASE, ROOT  # noqa: E402
import train as S  # noqa: E402
from distributed import Runtime, predict as parallel_predict  # noqa: E402
from windows import TokenStore, identity as token_identity, sha  # noqa: E402
import data_v6 as DV  # noqa: E402


def ba(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def recall(y, p, classes):
    return {classes[c]: round(100 * float((p[y == c] == c).mean()), 2) for c in np.unique(y)}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--what', choices=['pretrain', 'seeds'], required=True)
    p.add_argument('--runs', type=Path, default=ROOT / 'runs_v6')
    p.add_argument('--fold', type=int, default=-1)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--data', type=Path, default=BASE / 'data/original')
    p.add_argument('--model', type=Path, default=BASE / 'base_staged')
    p.add_argument('--folds', type=Path, default=BASE / 'data/folds.json')
    p.add_argument('--stream', type=Path, default=DV.DEFAULT)
    p.add_argument('--token-cache', type=Path, default=ROOT / 'cache/tokens_v6')
    p.add_argument('--mem-cap-gb', type=float, default=28.5)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--limit', type=int, default=0, help='smoke only: first N rows (no soup comparison)')
    a = p.parse_args(argv)
    if a.what == 'seeds' and a.fold not in range(5):
        p.error('--fold 0..4 is required for --what seeds')
    return a


def _verified(run):
    done = json.loads((run / 'done.json').read_text())
    if sha(run / 'state.pt') != done['state_sha256']:
        raise ValueError(f'{run}: state changed after training')
    return done['state_sha256']


def _write(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=1) + '\n')
    os.replace(tmp, path)


def run(args, rt, model_factory):
    out = args.runs / 'diagnostics'
    tr = pd.read_csv(args.data / 'train.csv', dtype=str)
    classes = sorted(tr.model.unique())
    y = np.searchsorted(classes, tr.model.values)
    folds = {int(k): np.array(v) for k, v in json.loads(args.folds.read_text()).items()}
    if args.what == 'pretrain':
        sources = {'pretrain': args.runs / 'pretrain'}
        rows = np.arange(len(tr))
        target = out / 'pretrain_official'
    else:
        sources = {f'seed{s}': args.runs / f'finetune/fold{args.fold}/seed{s}' for s in args.seeds.split(',')}
        rows = folds[args.fold]
        target = out / f'fold{args.fold}_seeds'
    if args.limit:
        rows = rows[:args.limit]
    hashes = {name: _verified(d) for name, d in sources.items()}
    meta = target.with_suffix('.json')
    if meta.exists():
        old = json.loads(meta.read_text())
        files = old.get('outputs_sha256', {})
        if old.get('source_state_sha256') == hashes and files and all(
                (out / f).exists() and sha(out / f) == h for f, h in files.items()):
            if rt.primary:
                print(json.dumps(dict(reused=True, diagnostics=str(meta))), flush=True)
            return
    store = TokenStore(args.token_cache)
    stream_meta = json.loads(args.stream.with_suffix('.json').read_text())
    if store.manifest['identity'] != token_identity(args.data, args.stream, args.model):
        raise ValueError('Token cache differs from the current data/stream/tokenizer')
    if sha(args.stream) != stream_meta['payload_sha256']:
        raise ValueError('v6 stream changed after it was built')
    if rt.device.type == 'cuda':
        total = torch.cuda.mem_get_info(rt.device)[1] / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1., args.mem_cap_gb / total), rt.device)
    arch = SimpleNamespace(model=str(args.model), lora_drop=0., feat_drop=0., proj_dim=256)
    tok, model = model_factory(arch, len(classes), rt.device)
    ids = [store.select(int(r), first=True) for r in rows]
    probs, layout = {}, None
    for name, d in sources.items():
        state = torch.load(d / 'state.pt', map_location='cpu', weights_only=False)
        if layout is None:
            layout = set(state)
        if set(state) != layout:
            raise ValueError(f'{name}: state layout differs between sources')
        _, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f'{name}: unexpected tensors {unexpected[:3]}')
        model.eval()
        probs[name] = parallel_predict(model, tok, ids, rt.device, S.predict, rt)
    if not rt.primary:
        return
    out.mkdir(parents=True, exist_ok=True)
    yt = y[rows]
    files, report = {}, {}
    for name, pv in probs.items():
        f = f'{target.name}_{name}.npy'
        np.save(out / f, pv.astype(np.float32))
        files[f] = sha(out / f)
        report[name] = dict(ba=round(100 * ba(yt, pv.argmax(1)), 2), recall=recall(yt, pv.argmax(1), classes),
                            nll=round(float(-np.log(np.clip(pv[np.arange(len(yt)), yt], 1e-12, 1)).mean()), 4),
                            mean_max_prob=round(float(pv.max(1).mean()), 4))
    np.save(out / f'{target.name}_rows.npy', rows)
    files[f'{target.name}_rows.npy'] = sha(out / f'{target.name}_rows.npy')
    payload = dict(what=args.what, fold=args.fold, rows=int(len(rows)), metric='first-window plain head, argmax BA (%)',
                   split='official train rows; VALIDATION diagnostics, not the leaderboard', classes=classes,
                   source_state_sha256=hashes, outputs_sha256=files, report=report)
    if args.what == 'pretrain' and not args.limit:
        payload['per_fold_ba'] = {str(k): round(100 * ba(y[v], probs['pretrain'][v].argmax(1)), 2) for k, v in folds.items()}
        payload['note'] = 'pretrain saw pool rows only, so every official row is unseen (zero-shot transfer)'
    else:
        soup_path = args.runs / f'fold{args.fold}/val_probs_final.npy'
        val_rows = args.runs / f'fold{args.fold}/val_rows.npy'
        names = list(probs)
        arg = {n: probs[n].argmax(1) for n in names}
        payload['seed_pairwise_argmax_agreement'] = {f'{a}|{b}': round(float((arg[a] == arg[b]).mean()), 4)
                                                     for i, a in enumerate(names) for b in names[i + 1:]}
        mean_probs = np.mean([probs[n] for n in names], 0)
        payload['prob_mean_of_seeds_ba'] = round(100 * ba(yt, mean_probs.argmax(1)), 2)
        if soup_path.exists() and val_rows.exists() and np.array_equal(np.load(val_rows), rows):
            soup = np.load(soup_path)
            payload['soup_ba'] = round(100 * ba(yt, soup.argmax(1)), 2)
            payload['soup_minus_best_seed'] = round(payload['soup_ba'] - max(r['ba'] for r in report.values()), 2)
            payload['soup_minus_mean_seed'] = round(payload['soup_ba'] - float(np.mean([r['ba'] for r in report.values()])), 2)
            payload['soup_vs_seed_argmax_agreement'] = {n: round(float((soup.argmax(1) == arg[n]).mean()), 4) for n in names}
    _write(meta, payload)
    print(json.dumps({k: v for k, v in payload.items() if k not in {'report', 'classes', 'outputs_sha256'}}), flush=True)


def main(argv=None, model_factory=S.build_model):
    args = parse(argv)
    rt = Runtime(args.device)
    try:
        if rt.device.type == 'cuda' and rt.world != 4:
            raise ValueError('v6 diagnostics run on four torchrun ranks')
        with torch.no_grad():
            run(args, rt, model_factory)
        rt.barrier()
    finally:
        rt.close()


if __name__ == '__main__':
    main()

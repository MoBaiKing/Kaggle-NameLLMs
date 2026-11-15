"""CPU, read-only diagnostics for a v6 run (never changes training outputs, the gate or decision.json). Works on a
partial run: every section that lacks its inputs is written as {"unavailable": reason}. Outputs <runs>/analysis/:

  summary.json / summary.md   all sections below; the .md is the human-readable digest
  training_curves.csv         every logged train step (stage, fold, seed, step, lr factor, CE, centred loss, grad norm)
  per_class.csv               per label: public vs ours native-alone recall (groups<=2 and singletons), fixes/harms,
                              pretrain zero-shot recall, pool size and weight
  confusions.csv              top true->predicted confusions, ours vs public
  oof_ours.npz                our raw OOF head outputs on all official rows (plain, centred, fold, bias) - no labels,
                              no text - so the gate and any re-analysis can be recomputed offline
Sections: data profile (pool vs official text length, weights, reasoning settings), training dynamics, time per step,
GPU memory/utilisation, per-fold evaluation/parity/calibration, native-alone error structure vs the public native,
calibration quality (NLL/ECE), pretrain zero-shot transfer, seed vs soup, and an ours+public native mix that is
DIAGNOSTIC ONLY (not the gate, not a submission rule). All numbers are VALIDATION on official train rows."""
import argparse
import csv
import json
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import BASE, ROOT  # noqa: E402

LINE = re.compile(r'^\[(?P<t>[^\]]+)\] (?P<body>.*)$')


def _json_lines(path):
    for raw in path.read_text(errors='replace').splitlines():
        m = LINE.match(raw)
        body, t = (m['body'], m['t']) if m else (raw, None)
        if body.startswith('{'):
            try:
                yield t, json.loads(body)
            except json.JSONDecodeError:
                continue


def _jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def ba(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1); total = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def training(runs, out):
    rows = []
    for log in sorted((runs / 'logs').glob('*.log')):
        for t, v in _json_lines(log):
            if 'stage' in v and 'step' in v and 'ce' in v:
                rows.append(dict(utc=t, stage=v['stage'], fold=v.get('fold'), seed=v.get('seed'), step=v['step'], of=v.get('of'),
                                 lr_factor=v.get('lr_factor'), ce=v['ce'], cent=v.get('cent'), grad_norm=v.get('grad_norm')))
    if not rows:
        return dict(unavailable='no logged train steps in logs/*.log')
    df = pd.DataFrame(rows)
    df.to_csv(out / 'training_curves.csv', index=False)
    summary = {}
    for (stage, fold, seed), g in df.groupby(['stage', 'fold', 'seed'], dropna=False):
        g = g.sort_values('step'); n = max(1, len(g) // 10)
        ts = pd.to_datetime(g.utc, errors='coerce').dropna()
        gaps = ts.diff().dt.total_seconds().dropna()
        gaps = gaps[gaps < 3600]  # pauses between windows excluded
        steps_per_hour = float(25 * 3600 / gaps.median()) if len(gaps) else None
        summary[f'{stage}|fold{fold}|seed{seed}'] = dict(
            logged_points=int(len(g)), last_step=int(g.step.max()), of=int(g['of'].max()),
            ce_first10pct=round(float(g.ce.head(n).mean()), 4), ce_last10pct=round(float(g.ce.tail(n).mean()), 4),
            ce_min=round(float(g.ce.min()), 4), cent_last10pct=round(float(g.cent.tail(n).mean()), 4),
            grad_norm_max=round(float(g.grad_norm.max()), 3), grad_norm_median=round(float(g.grad_norm.median()), 3),
            nonfinite=int((~np.isfinite(g[['ce', 'cent', 'grad_norm']].to_numpy(float))).sum()),
            steps_per_hour=round(steps_per_hour, 1) if steps_per_hour else None)
    return summary


def timeline(runs):
    steps = _jsonl(runs / 'logs/timeline.jsonl')
    if not steps:
        return dict(unavailable='no logs/timeline.jsonl')
    agg = defaultdict(lambda: dict(seconds=0., calls=0, exit_codes=[]))
    for s in steps:
        a = agg[s['step']]; a['seconds'] += s['seconds']; a['calls'] += 1; a['exit_codes'].append(s['exit_code'])
    inv = _jsonl(runs / 'logs/invocations.jsonl')
    return dict(per_step={k: dict(v, hours=round(v['seconds'] / 3600, 3)) for k, v in agg.items()},
                total_hours=round(sum(v['seconds'] for v in agg.values()) / 3600, 3),
                invocations=[x for x in inv if x.get('event') in ('end', 'error')])


def gpu(runs):
    path = runs / 'logs/gpu_samples.csv'
    if not path.exists():
        return dict(unavailable='no logs/gpu_samples.csv')
    df = pd.read_csv(path)
    if df.empty:
        return dict(unavailable='no samples')
    out = {}
    for step, g in df.groupby('step'):
        out[step] = dict(samples=int(len(g)), mem_used_max_mib={str(i): int(v) for i, v in g.groupby('index').mem_used_mib.max().items()},
                         util_mean_pct={str(i): round(float(v), 1) for i, v in g.groupby('index').util_pct.mean().items()})
    first = df.drop_duplicates('index')
    return dict(gpus={str(r['index']): dict(name=r['name'], mem_total_mib=int(r.mem_total_mib)) for _, r in first.iterrows()},
                per_step=out)


def completions(runs):
    out = {}
    for path in sorted(runs.glob('pretrain/done.json')) + sorted(runs.glob('finetune/fold*/seed*/done.json')) + sorted(runs.glob('fold*/done.json')):
        d = json.loads(path.read_text())
        out[str(path.parent.relative_to(runs))] = {k: d.get(k) for k in ('status', 'stage', 'steps', 'rows', 'resumes', 'val_ba_first_window',
                                                                         'state_sha256', 'export_sha256', 'protocol_sha256') if k in d}
    for path in sorted(runs.glob('pretrain/checkpoint.pt')) + sorted(runs.glob('finetune/fold*/seed*/checkpoint.pt')):
        out[str(path.parent.relative_to(runs))] = dict(status='CHECKPOINT_ONLY (paused, not finished)')
    return out or dict(unavailable='no stage finished yet')


def data_profile(runs):
    stream = ROOT / 'cache/stream_v6.parquet'
    official_path = BASE / 'data/original/train.csv'
    if not stream.exists() or not official_path.exists():
        return dict(unavailable='stream or official train.csv missing')
    pool = pd.read_parquet(stream, columns=['text', 'model', 'w', 'gen_reasoning', 'source_dataset'])
    official = pd.read_csv(official_path, dtype=str)
    pool['chars'] = pool.text.str.len(); official['chars'] = official.text.fillna('').str.len()
    q = lambda s: [int(x) for x in np.quantile(s, [.1, .5, .9])]
    labels = {}
    for m in sorted(official.model.unique()):
        pm, om = pool[pool.model == m], official[official.model == m]
        w = pm.w.values
        labels[m] = dict(pool_rows=int(len(pm)), pool_effective_rows=int(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0,
                         official_rows=int(len(om)), pool_chars_p10_p50_p90=q(pm.chars) if len(pm) else None,
                         official_chars_p10_p50_p90=q(om.chars), w_p10_p50_p90=[round(float(x), 3) for x in np.quantile(w, [.1, .5, .9])] if len(w) else None,
                         chars_median_ratio_pool_over_official=round(float(pm.chars.median() / max(1, om.chars.median())), 3) if len(pm) else None,
                         reasoning_settings={str(k): int(v) for k, v in pm.gen_reasoning.value_counts().items()},
                         top_sources={str(k): int(v) for k, v in pm.source_dataset.value_counts().head(5).items()})
    meta = ROOT / 'cache/stream_v6.json'
    return dict(stream=json.loads(meta.read_text()) if meta.exists() else None, per_label=labels)


def evaluation(runs):
    out = {}
    for k in range(5):
        for name in ('native_eval.json', 'native_eval_parity_failed.json'):
            path = runs / f'fold{k}' / name
            if path.exists():
                rec = json.loads(path.read_text())
                pub_path = BASE / f'external/native_q8/ntl-native-q8-multidepth-fivefold-0679/calibration/fold{k}.json'
                pub = json.loads(pub_path.read_text())['models']['qwen8'] if pub_path.exists() else {}
                cal = rec.get('calibration', {})
                out[f'fold{k}'] = dict(file=name, parity_ok=rec.get('parity_ok'),
                                       public_runtime_argmax_agreement=rec.get('public_runtime_argmax_agreement'),
                                       export_argmax_agreement_single_window=rec.get('export_argmax_agreement_single_window'),
                                       ba_plain_ours_val=rec.get('ba_plain_ours_val'), ba_plain_public_val=rec.get('ba_plain_public_val'),
                                       calibration_ours={k_: cal.get(k_) for k_ in ('plain_scale', 'centered_scale', 'selected_centered_weight')},
                                       calibration_public={k_: pub.get(k_) for k_ in ('plain_scale', 'centered_scale', 'selected_centered_weight')},
                                       seconds=rec.get('seconds'))
    return out or dict(unavailable='no fold evaluated yet')


def oof(runs, out, per_class_rows):
    import common as C
    import proxy_v3 as X
    from decide_v6 import groups_m, native_probs, DRAWS
    pp, pc, row_fold = C.public_native_oof()
    plain, cent = np.full_like(pp, np.nan), np.full_like(pc, np.nan)
    bias, states = {}, {}
    for k in range(5):
        path = runs / f'fold{k}/native_eval.npz'
        if not path.exists() or not (runs / f'fold{k}/native_eval.json').exists():
            return dict(unavailable=f'fold{k} has no passed native evaluation')
        with np.load(path, allow_pickle=False) as z:
            plain[z['val']], cent[z['val']] = z['plain_ours'], z['centered_ours']; bias[k] = z['bias_ours']
        states[k] = json.loads((runs / f'fold{k}/calibration/fold.json').read_text())['models']['qwen8']
    np.savez_compressed(out / 'oof_ours.npz', plain=plain.astype(np.float32), centered=cent.astype(np.float32), row_fold=row_fold,
                        bias=np.stack([bias[k] for k in range(5)]).astype(np.float32),
                        note=np.array('our native raw head outputs on official train rows; each row scored by the fold that never saw it'))
    pub_state = {k: C.public_state(k) for k in range(5)}; pub_bias = {k: C.public_bias(k) for k in range(5)}
    y, classes = C.y_all, C.classes
    res = {}
    for name, m in (('groups_max2', 2), ('singletons', 1)):
        ours, pub = np.zeros((C.N, 18)), np.zeros((C.N, 18))
        draws = DRAWS if m > 1 else 1
        for d in range(draws):
            g = groups_m(m, 4000 + d)
            ours += native_probs(plain, cent, bias, states, row_fold, g) / draws
            pub += native_probs(pp, pc, pub_bias, pub_state, row_fold, g) / draws
        po, pb = ours.argmax(1), pub.argmax(1)
        sec = dict(ba_public=round(100 * ba(y, pb), 2), ba_ours=round(100 * ba(y, po), 2),
                   argmax_agreement=round(float((po == pb).mean()), 4),
                   fixes=int(((po == y) & (pb != y)).sum()), harms=int(((po != y) & (pb == y)).sum()),
                   both_wrong_same=int(((po != y) & (pb != y) & (po == pb)).sum()),
                   both_wrong_differ=int(((po != y) & (pb != y) & (po != pb)).sum()),
                   nll_public=round(float(-np.log(np.clip(pub[np.arange(C.N), y], 1e-12, 1)).mean()), 4),
                   nll_ours=round(float(-np.log(np.clip(ours[np.arange(C.N), y], 1e-12, 1)).mean()), 4),
                   ece_public=round(ece(pub, y), 4), ece_ours=round(ece(ours, y), 4),
                   mean_max_prob_public=round(float(pub.max(1).mean()), 4), mean_max_prob_ours=round(float(ours.max(1).mean()), 4))
        mixes = {}
        for alpha in (.25, .5, .75):
            lp = alpha * np.log(np.clip(ours, 1e-12, 1)) + (1 - alpha) * np.log(np.clip(pub, 1e-12, 1))
            r = X.paired_report(y, C.pid, pub, lp, draws=1000)
            mixes[f'alpha_ours_{alpha}'] = dict(ba=round(r['ba'], 2), delta_vs_public=round(r['delta'], 2), ci95=[round(x, 2) for x in r['ci95']])
        sec['mix_ours_public_DIAGNOSTIC_ONLY'] = mixes
        conf = defaultdict(lambda: [0, 0])
        for t, a_, b_ in zip(y, po, pb):
            if a_ != t:
                conf[(classes[t], classes[a_])][0] += 1
            if b_ != t:
                conf[(classes[t], classes[b_])][1] += 1
        top = sorted(conf.items(), key=lambda kv: -max(kv[1]))[:25]
        sec['top_confusions'] = [dict(true=t, pred=p_, ours=v[0], public=v[1]) for (t, p_), v in top]
        if name == 'groups_max2':
            with (out / 'confusions.csv').open('w', newline='') as fh:
                w = csv.writer(fh); w.writerow(['true', 'pred', 'ours_count', 'public_count'])
                for (t, p_), v in sorted(conf.items(), key=lambda kv: -max(kv[1])):
                    w.writerow([t, p_, v[0], v[1]])
        for c, label in enumerate(classes):
            m_ = y == c
            row = per_class_rows.setdefault(label, dict(label=label, official_rows=int(m_.sum())))
            row[f'recall_public_{name}'] = round(100 * float((pb[m_] == c).mean()), 2)
            row[f'recall_ours_{name}'] = round(100 * float((po[m_] == c).mean()), 2)
            row[f'delta_{name}'] = round(row[f'recall_ours_{name}'] - row[f'recall_public_{name}'], 2)
            row[f'fixes_{name}'] = int(((po == y) & (pb != y) & m_).sum()); row[f'harms_{name}'] = int(((po != y) & (pb == y) & m_).sum())
        res[name] = sec
    return res


def pretrain_zero_shot(runs, per_class_rows):
    meta = runs / 'diagnostics/pretrain_official.json'
    if not meta.exists():
        return dict(unavailable='no diagnostics/pretrain_official.json (diag_pretrain not run or failed)')
    d = json.loads(meta.read_text())
    for label, r in d['report']['pretrain']['recall'].items():
        per_class_rows.setdefault(label, dict(label=label))['recall_pretrain_zero_shot'] = r
    return {k: d.get(k) for k in ('rows', 'per_fold_ba', 'note')} | dict(ba=d['report']['pretrain']['ba'], nll=d['report']['pretrain']['nll'])


def seeds(runs):
    out = {}
    for path in sorted((runs / 'diagnostics').glob('fold*_seeds.json')):
        d = json.loads(path.read_text())
        out[path.stem] = dict(seed_ba={k: v['ba'] for k, v in d['report'].items()}, soup_ba=d.get('soup_ba'),
                              prob_mean_of_seeds_ba=d.get('prob_mean_of_seeds_ba'), soup_minus_best_seed=d.get('soup_minus_best_seed'),
                              soup_minus_mean_seed=d.get('soup_minus_mean_seed'), seed_pairwise_argmax_agreement=d.get('seed_pairwise_argmax_agreement'))
    return out or dict(unavailable='no diagnostics/fold*_seeds.json')


def decision(runs):
    path = runs / 'decision.json'
    if not path.exists():
        return dict(unavailable='no decision.json yet')
    d = json.loads(path.read_text())
    keep = dict(decision=d.get('decision'), reason=d.get('reason'), gate=d.get('gate'))
    for name, r in (d.get('native_alone') or {}).items():
        keep[name] = {k: r.get(k) for k in ('base_ba', 'ba', 'delta', 'ci95', 'per_fold_delta')}
    return keep


def _round(v, nd=3):
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, dict):
        return {k: _round(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def markdown(s):
    s = _round(s)

    def table(head, rows):
        return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])
    lines = ['# v6 运行记录摘要（验证集诊断，不是公榜）', '']
    d = s['decision']
    lines += ['## 门槛', '', '```', json.dumps(d, ensure_ascii=False)[:3000], '```', '']
    o = s['native_alone_vs_public']
    if 'unavailable' not in o:
        lines += ['## native 单独 vs 公开 native', '']
        lines += [table(['分组', '公开 BA', '我们 BA', '修好', '改坏', 'NLL 公开/我们', 'ECE 公开/我们', 'mix α=.5 Δ [95%]'],
                        [[k, v['ba_public'], v['ba_ours'], v['fixes'], v['harms'], f"{v['nll_public']}/{v['nll_ours']}",
                          f"{v['ece_public']}/{v['ece_ours']}",
                          f"{v['mix_ours_public_DIAGNOSTIC_ONLY']['alpha_ours_0.5']['delta_vs_public']} {v['mix_ours_public_DIAGNOSTIC_ONLY']['alpha_ours_0.5']['ci95']}"]
                         for k, v in o.items() if isinstance(v, dict) and 'ba_ours' in v]), '']
    pz = s['pretrain_zero_shot']
    if 'unavailable' not in pz:
        lines += ['## pretrain 零样本（只见过 Open Pool）', '', f"BA {pz['ba']}，各折 {pz.get('per_fold_ba')}", '']
    sd = s['seeds_vs_soup']
    if 'unavailable' not in sd:
        lines += ['## 种子 vs 汤（首窗 plain BA）', '',
                  table(['fold', '各种子', '汤', '汤-最好种子', '概率平均'],
                        [[k, v['seed_ba'], v['soup_ba'], v['soup_minus_best_seed'], v['prob_mean_of_seeds_ba']] for k, v in sd.items()]), '']
    ev = s['evaluation']
    if 'unavailable' not in ev:
        lines += ['## 每折评估', '', table(['fold', 'parity', '公开运行时一致', '导出一致', 'plain BA 我们/公开', '校准 我们', '校准 公开'],
                                        [[k, v['parity_ok'], v['public_runtime_argmax_agreement'], v['export_argmax_agreement_single_window'],
                                          f"{v['ba_plain_ours_val']}/{v['ba_plain_public_val']}", v['calibration_ours'], v['calibration_public']]
                                         for k, v in ev.items()]), '']
    tr = s['training']
    if 'unavailable' not in tr:
        lines += ['## 训练动态', '', table(['run', '步', 'CE 前10%→后10%', 'centred 后10%', 'grad max', '非有限', '步/小时'],
                                         [[k, f"{v['last_step']}/{v['of']}", f"{v['ce_first10pct']}→{v['ce_last10pct']}", v['cent_last10pct'],
                                           v['grad_norm_max'], v['nonfinite'], v['steps_per_hour']] for k, v in tr.items()]), '']
    tl = s['timeline']
    if 'unavailable' not in tl:
        lines += ['## 耗时', '', f"合计 {tl['total_hours']} 小时", '',
                  table(['步骤', '小时', '调用次数', '退出码'], [[k, v['hours'], v['calls'], v['exit_codes']] for k, v in tl['per_step'].items()]), '']
    lines += ['## 不可用的部分', ''] + [f'- {k}: {v["unavailable"]}' for k, v in s.items() if isinstance(v, dict) and 'unavailable' in v]
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=ROOT / 'runs_v6')
    a = p.parse_args()
    runs = a.runs.resolve(); out = runs / 'analysis'; out.mkdir(parents=True, exist_ok=True)
    per_class = {}
    summary = {}

    def section(name, fn, *args):
        try:
            summary[name] = fn(*args)
        except Exception as exc:  # a diagnostic must never take the run down; the reason is recorded instead
            summary[name] = dict(unavailable=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-2000:])

    section('decision', decision, runs)
    section('completions', completions, runs)
    section('timeline', timeline, runs)
    section('training', training, runs, out)
    section('gpu', gpu, runs)
    section('evaluation', evaluation, runs)
    section('native_alone_vs_public', oof, runs, out, per_class)
    section('pretrain_zero_shot', pretrain_zero_shot, runs, per_class)
    section('seeds_vs_soup', seeds, runs)
    section('data_profile', data_profile, runs)
    if 'per_label' in summary.get('data_profile', {}):
        for label, v in summary['data_profile']['per_label'].items():
            per_class.setdefault(label, dict(label=label)).update(pool_rows=v['pool_rows'], pool_effective_rows=v['pool_effective_rows'],
                                                                  chars_median_ratio_pool_over_official=v['chars_median_ratio_pool_over_official'])
    if per_class:
        pd.DataFrame(list(per_class.values())).to_csv(out / 'per_class.csv', index=False)
    summary['scope'] = 'VALIDATION diagnostics on official train rows (each scored by the fold that never saw it); not the leaderboard'
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str) + '\n')
    (out / 'summary.md').write_text(markdown(summary))
    print(json.dumps({k: ('unavailable' if isinstance(v, dict) and 'unavailable' in v else 'ok') for k, v in summary.items() if k != 'scope'}))


if __name__ == '__main__':
    main()

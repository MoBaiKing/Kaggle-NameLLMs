# v6 运行记录摘要（验证集诊断，不是公榜）

## 门槛

```
{"decision": "not_ready", "reason": null, "gate": {"metric": "native-alone balanced accuracy vs public native (author OOF), all 2,699 official rows", "rule": "groups<=2: delta > 0 and 95% lower > 0; singletons: delta >= 0; five folds parity_ok", "passed": false}, "groups_max2": {"base_ba": 66.942, "ba": 63.09, "delta": -3.851, "ci95": [-5.593, -1.998], "per_fold_delta": {"0": -2.037, "1": -3.333, "2": -3.519, "3": -2.95, "4": -7.407}}, "singletons": {"base_ba": 65.164, "ba": 62.053, "delta": -3.111, "ci95": [-4.963, -1.37], "per_fold_delta": {"0": -1.481, "1": -3.148, "2": -2.407, "3": -1.845, "4": -6.667}}, "groups_max3": {"base_ba": 67.832, "ba": 63.387, "delta": -4.445, "ci95": [-6.222, -2.741], "per_fold_delta": {"0": -2.222, "1": -4.63, "2": -5.185, "3": -2.388, "4": -7.778}}}
```

## native 单独 vs 公开 native

| 分组 | 公开 BA | 我们 BA | 修好 | 改坏 | NLL 公开/我们 | ECE 公开/我们 | mix α=.5 Δ [95%] |
|---|---|---|---|---|---|---|---|
| groups_max2 | 66.94 | 63.09 | 208 | 312 | 0.934/1.009 | 0.055/0.028 | -0.07 [-1.33, 1.27] |
| singletons | 65.16 | 62.05 | 226 | 310 | 0.954/1.054 | 0.033/0.048 | 0.71 [-0.59, 1.96] |

## pretrain 零样本（只见过 Open Pool）

BA 59.31，各折 {'0': 58.52, '1': 59.44, '2': 59.63, '3': 60.84, '4': 58.15}

## 种子 vs 汤（首窗 plain BA）

| fold | 各种子 | 汤 | 汤-最好种子 | 概率平均 |
|---|---|---|---|---|
| fold0_seeds | {'seed42': 62.04, 'seed43': 60.37, 'seed44': 60.74} | 60.93 | -1.11 | 61.3 |
| fold1_seeds | {'seed42': 62.78, 'seed43': 63.33, 'seed44': 64.07} | 64.63 | 0.56 | 64.07 |
| fold2_seeds | {'seed42': 62.78, 'seed43': 61.11, 'seed44': 61.3} | 61.48 | -1.3 | 61.67 |
| fold3_seeds | {'seed42': 62.87, 'seed43': 62.5, 'seed44': 61.74} | 62.12 | -0.75 | 62.12 |
| fold4_seeds | {'seed42': 59.07, 'seed43': 60.37, 'seed44': 60.0} | 60.56 | 0.19 | 60.74 |

## 每折评估

| fold | parity | 公开运行时一致 | 导出一致 | plain BA 我们/公开 | 校准 我们 | 校准 公开 |
|---|---|---|---|---|---|---|
| fold0 | True | 0.993 | 0.994 | 61.11/62.59 | {'plain_scale': 1.0, 'centered_scale': 1.456, 'selected_centered_weight': 0.35} | {'plain_scale': 1.104, 'centered_scale': 1.218, 'selected_centered_weight': 0.5} |
| fold1 | True | 0.989 | 0.985 | 64.26/66.67 | {'plain_scale': 0.917, 'centered_scale': 1.414, 'selected_centered_weight': 0.35} | {'plain_scale': 1.107, 'centered_scale': 1.233, 'selected_centered_weight': 0.35} |
| fold2 | True | 0.996 | 0.983 | 61.67/63.7 | {'plain_scale': 0.917, 'centered_scale': 1.374, 'selected_centered_weight': 0.15} | {'plain_scale': 1.064, 'centered_scale': 1.162, 'selected_centered_weight': 0.35} |
| fold3 | True | 0.993 | 0.991 | 62.49/64.15 | {'plain_scale': 0.944, 'centered_scale': 1.456, 'selected_centered_weight': 0.35} | {'plain_scale': 1.094, 'centered_scale': 1.2, 'selected_centered_weight': 0.35} |
| fold4 | True | 0.991 | 0.996 | 60.74/67.96 | {'plain_scale': 0.944, 'centered_scale': 1.498, 'selected_centered_weight': 0.35} | {'plain_scale': 1.052, 'centered_scale': 1.198, 'selected_centered_weight': 0.5} |

## 训练动态

| run | 步 | CE 前10%→后10% | centred 后10% | grad max | 非有限 | 步/小时 |
|---|---|---|---|---|---|---|
| finetune|fold0|seed42 | 52/52 | 1.186→0.486 | 0.494 | 10.181 | 0 | 1565.2 |
| finetune|fold0|seed43 | 52/52 | 1.548→0.541 | 0.595 | 11.647 | 0 | 1592.9 |
| finetune|fold0|seed44 | 52/52 | 1.083→0.621 | 0.54 | 9.054 | 0 | 1565.2 |
| finetune|fold1|seed42 | 52/52 | 1.31→0.657 | 0.609 | 10.064 | 0 | 1607.1 |
| finetune|fold1|seed43 | 52/52 | 1.426→0.792 | 0.753 | 10.546 | 0 | 1592.9 |
| finetune|fold1|seed44 | 52/52 | 1.319→0.731 | 0.653 | 11.65 | 0 | 1578.9 |
| finetune|fold2|seed42 | 52/52 | 1.461→0.759 | 0.737 | 10.275 | 0 | 1578.9 |
| finetune|fold2|seed43 | 52/52 | 1.386→0.489 | 0.537 | 12.053 | 0 | 1578.9 |
| finetune|fold2|seed44 | 52/52 | 1.339→0.844 | 0.742 | 10.876 | 0 | 1607.1 |
| finetune|fold3|seed42 | 52/52 | 1.455→0.607 | 0.604 | 11.562 | 0 | 1578.9 |
| finetune|fold3|seed43 | 52/52 | 1.689→0.608 | 0.584 | 14.393 | 0 | 1578.9 |
| finetune|fold3|seed44 | 52/52 | 1.504→0.608 | 0.545 | 11.8 | 0 | 1551.7 |
| finetune|fold4|seed42 | 52/52 | 1.26→0.632 | 0.615 | 9.871 | 0 | 1578.9 |
| finetune|fold4|seed43 | 52/52 | 1.431→0.695 | 0.768 | 11.159 | 0 | 1621.6 |
| finetune|fold4|seed44 | 52/52 | 1.163→0.694 | 0.588 | 9.896 | 0 | 1607.1 |
| pretrain|fold-1|seed42 | 6250/6250 | 1.949→0.605 | 0.0 | 40.129 | 0 | 927.8 |

## 耗时

合计 7.824 小时

| 步骤 | 小时 | 调用次数 | 退出码 |
|---|---|---|---|
| pretrain | 6.731 | 1 | [0] |
| diag_pretrain | 0.01 | 1 | [0] |
| finetune_f0_s42 | 0.066 | 1 | [0] |
| finetune_f0_s43 | 0.066 | 1 | [0] |
| finetune_f0_s44 | 0.066 | 1 | [0] |
| soup_f0 | 0.006 | 1 | [0] |
| diag_seeds_f0 | 0.007 | 1 | [0] |
| evaluate_f0 | 0.009 | 1 | [0] |
| finetune_f1_s42 | 0.064 | 1 | [0] |
| finetune_f1_s43 | 0.066 | 1 | [0] |
| finetune_f1_s44 | 0.066 | 1 | [0] |
| soup_f1 | 0.006 | 1 | [0] |
| diag_seeds_f1 | 0.007 | 1 | [0] |
| evaluate_f1 | 0.009 | 1 | [0] |
| finetune_f2_s42 | 0.064 | 1 | [0] |
| finetune_f2_s43 | 0.064 | 1 | [0] |
| finetune_f2_s44 | 0.064 | 1 | [0] |
| soup_f2 | 0.006 | 1 | [0] |
| diag_seeds_f2 | 0.007 | 1 | [0] |
| evaluate_f2 | 0.009 | 1 | [0] |
| finetune_f3_s42 | 0.064 | 1 | [0] |
| finetune_f3_s43 | 0.064 | 1 | [0] |
| finetune_f3_s44 | 0.066 | 1 | [0] |
| soup_f3 | 0.006 | 1 | [0] |
| diag_seeds_f3 | 0.007 | 1 | [0] |
| evaluate_f3 | 0.009 | 1 | [0] |
| finetune_f4_s42 | 0.064 | 1 | [0] |
| finetune_f4_s43 | 0.064 | 1 | [0] |
| finetune_f4_s44 | 0.064 | 1 | [0] |
| soup_f4 | 0.006 | 1 | [0] |
| diag_seeds_f4 | 0.007 | 1 | [0] |
| evaluate_f4 | 0.009 | 1 | [0] |
| decide | 0.001 | 1 | [0] |
| analyze | 0.001 | 1 | [0] |

## 不可用的部分


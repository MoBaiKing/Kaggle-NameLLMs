# v6 运行记录摘要（验证集诊断，不是公榜）

## 门槛

```
{"unavailable": "no decision.json yet"}
```

## pretrain 零样本（只见过 Open Pool）

BA 5.56，各折 None

## 种子 vs 汤（首窗 plain BA）

| fold | 各种子 | 汤 | 汤-最好种子 | 概率平均 |
|---|---|---|---|---|
| fold0_seeds | {'seed42': 5.56, 'seed43': 5.56} | None | None | 8.33 |

## 训练动态

| run | 步 | CE 前10%→后10% | centred 后10% | grad max | 非有限 | 步/小时 |
|---|---|---|---|---|---|---|
| finetune|fold0|seed42 | 2/2 | 7.941→7.941 | 2.804 | 82.723 | 0 | None |
| finetune|fold0|seed43 | 2/2 | 7.837→7.837 | 2.739 | 73.873 | 0 | None |
| pretrain|fold-1|seed42 | 4/4 | 10.95→10.95 | 0.0 | 159.421 | 0 | None |

## 耗时

合计 0.049 小时

| 步骤 | 小时 | 调用次数 | 退出码 |
|---|---|---|---|
| tokens | 0.005 | 1 | [0] |
| pretrain | 0.009 | 1 | [0] |
| diag_pretrain | 0.005 | 1 | [0] |
| finetune_f0_s42 | 0.006 | 1 | [0] |
| finetune_f0_s43 | 0.007 | 1 | [0] |
| soup_f0 | 0.006 | 1 | [0] |
| diag_seeds_f0 | 0.005 | 1 | [0] |
| evaluate_f0 | 0.006 | 1 | [0] |
| analyze | 0.0 | 1 | [0] |

## 不可用的部分

- decision: no decision.json yet
- evaluation: no fold evaluated yet
- native_alone_vs_public: fold0 has no passed native evaluation

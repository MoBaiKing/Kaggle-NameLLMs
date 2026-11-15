# 11/12-v6 实验记录

本目录只由 `scripts/records_v6.py` 写入，每个子目录对应一个运行目录：`runs_v6_smoke/` 是 smoke，`runs_v6/` 是正式运行。每次推送都会整体刷新对应子目录的快照，旧快照留在 git 历史里。

建议的阅读顺序：

1. `status.json`：阶段、各 stage 状态（TRAINED / PAUSED_AT_CHECKPOINT / PARITY_FAILED）、最近一次启动的结果、decision、文件清单。
2. `analysis/summary.md`：门槛、native 单独与公开 native 的对比、pretrain 零样本、种子与汤、每折 parity 和校准、训练动态、耗时。
3. `analysis/per_class.csv`、`analysis/confusions.csv`、`analysis/training_curves.csv`：逐类指标、易混对和训练曲线。
4. `logs/`：每一步带 UTC 时间戳的完整输出，以及 `timeline.jsonl`、`invocations.jsonl`、`gpu_samples.csv`。
5. `env.json`：commit、包版本、GPU、资产和代码的哈希。
6. `analysis/oof_ours.npz`：我们的原始 OOF 头输出（plain、centered、row_fold、bias），离线复算门槛或做其他分析用。

所有数字都是官方训练行上的验证集诊断，不是公榜成绩。这里没有权重、断点、文本或凭据。仓库是公开的。

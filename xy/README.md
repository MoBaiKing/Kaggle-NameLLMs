# Name That LLM：公开方案与复现路线

调研日期：**2026-11-16（北京时间）**。比赛：[Name That LLM](https://www.kaggle.com/competitions/name-that-llm/overview)。

**已经找到同比赛的公开方案。** 这里优先整理有代码或实验记录的直接方案，再补充相似任务。比赛仍在进行，本文不是赛后获奖方案汇总；表中均未核实最终名次。本次工作是检索、源码阅读与整理，未训练模型、未代提交 Kaggle。

## 文件导航

- [solution_survey.md](solution_survey.md)：任务说明、8 个直接方案入口、技术分析、相似任务与推荐顺序。
- [method_templates.md](method_templates.md)：分组验证、融合、外部数据审计及提交检查模板。
- [sources.json](sources.json)：机器可读来源清单，含访问方式、核验范围及已读取 GitHub 文件的 blob SHA。
- [notes.md](notes.md)：检索过程与证据边界。
- [task_plan.md](task_plan.md)：执行记录。

## 优先读哪些

| 目标 | 推荐入口 | 理由 |
| --- | --- | --- |
| CPU 基线 | [satriadaffa](https://github.com/satriadaffa/name-that-llm/blob/main/src/cv_multiview.py) | 四种 n-gram 视角，代码短，能逐项消融 |
| 单 GPU 起步 | [dcw06](https://github.com/dcw06/NameThatLLM/blob/main/docs/qwen-blend.md) | 冻结 Qwen 特征、分类头和嵌套融合验证有明确配置 |
| 两阶段训练 | [zayd8890](https://github.com/zayd8890/Name_That_LLM/blob/Name_That_LLM/src/train_qlora.py) | 两阶段 QLoRA 训练代码和提交日志均可读 |
| 高分工件入口 | [0.684 Clean Baseline](https://www.kaggle.com/code/wadigongren/name-that-llm-0684-clean-baseline) | Kaggle 页面索引展示 0.684；完整源码、权重及隐藏测试复现尚未由本次核验 |

**建议顺序：固定 prompt 分组验证 → 四视角 n-gram → 冻结 Qwen 特征融合 → 审计外部数据 → 两阶段 QLoRA。** 这是根据公开证据给出的实施建议，不是本仓库新增的实测结论。各路线分数的验证集与资源条件不同，不能直接横向排序。

仅保存原创摘要、来源链接和说明模板；比赛文本、API 凭证及第三方模型权重不包含在此目录。

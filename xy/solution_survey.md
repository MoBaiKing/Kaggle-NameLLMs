# Name That LLM 公开方案调研

日期：2026-11-16（Asia/Shanghai）。证据索引见 [sources.json](sources.json)。

## 1. Competition Brief：任务与约束

这是 **18 类 LLM 文本来源识别**：根据短文本预测具体生成模型。官方说明给出约 4,000 条隐藏测试文本，长度在 40–250 词间变化，测试 prompt 未在训练中出现。指标为 **balanced accuracy，即 18 类召回率的平均值**；测试集各类数量不等，公榜与私榜的类别构成也不同。[官方说明](https://www.kaggle.com/competitions/name-that-llm/overview/abstract)

多个作者仓库一致记录：训练集 2,699 行、150 个 prompt，列为 `id,prompt_id,text,model`；测试输入只有 `id,text`。训练结构接近每个 prompt 对应全部 18 个模型。本次未下载比赛数据，行数由公开作者记录交叉核对。[tannxin](https://github.com/tannxin/name-that-llm-open/blob/main/README.md)、[YeshwanthUdayshankar](https://github.com/YeshwanthUdayshankar/name-that-llm/blob/main/README.md)

官方要求通过 Notebook 提交，CPU/GPU 运行均不超过 9 小时、关闭联网，可用公开外部数据与预训练模型，输出 `submission.parquet`，含唯一 `id` 和有效 `model`。官方文字截止时间为 2027-01-13 23:59 UTC，即 **北京时间 2027-01-14 07:59**；后续变更以官方页面为准。[官方说明](https://www.kaggle.com/competitions/name-that-llm/overview/abstract)

## 2. Original Summaries：直接方案总览

下面的编号为阅读编号，**不是比赛排名**。“作者自报”表示读取了作者仓库记录，未登录对方账号验证提交；“页面索引”表示检索服务返回 Kaggle 页面公开元数据。所有分数均非本次实测。

| 编号 | 作者/入口 | 方法 | 已公开结果及口径 | 本次核验范围 |
| --- | --- | --- | --- | --- |
| D1 | [satriadaffa/name-that-llm](https://github.com/satriadaffa/name-that-llm) | 四视角 TF-IDF + LinearSVC | 作者自报：host-only 分组 CV **0.385**，大公开池 CV **0.441** | README、核心训练源码 |
| D2 | [dcw06/NameThatLLM](https://github.com/dcw06/NameThatLLM) | 冻结 Qwen3-8B + CPU 模型融合 | 作者自报：融合分组 CV **0.4541**、公榜 **0.421**；后续专家公榜 **0.429** | README、融合技术记录 |
| D3 | [YeshwanthUdayshankar/name-that-llm](https://github.com/YeshwanthUdayshankar/name-that-llm) | 多尺寸 Qwen 隐藏层特征 + TF-IDF | 作者自报：v2 分组 OOF **0.458**、公榜 **0.429** | README、特征提取源码 |
| D4 | [zayd8890/Name_That_LLM](https://github.com/zayd8890/Name_That_LLM) | 两阶段 QLoRA + n-gram 融合 | 作者自报：自有 Notebook 公榜 **0.541**；fork 的 **0.641** 不属于其原创训练结果 | README、训练源码、提交日志 |
| D5 | [tannxin/name-that-llm-open](https://github.com/tannxin/name-that-llm-open) | 风格稀疏特征 + RoBERTa/ModernBERT | 作者自报：E24 开发 OOF **0.4250**、公榜 **0.434** | README、详细实验表 |
| D6 | [stewari1210/name-that-llm](https://github.com/stewari1210/name-that-llm) | LM 统计、盲聚类相对特征、分层分类 | 作者自报：开发 CV **0.455**、独立留出集 **0.486** | README；未读取对应训练脚本 |
| D7 | [wadigongren / 0.684 Clean Baseline](https://www.kaggle.com/code/wadigongren/name-that-llm-0684-clean-baseline) | 高分公开 Notebook 入口，内部方法未核验 | Kaggle 页面索引：V1 公榜 **0.684** | 仅元数据；未读取完整源码或下载工件 |
| D8 | [Maman Salto / Two-Stage LoRA & Hungarian](https://www.kaggle.com/code/saddamaditya/name-that-llm-two-stage-lora-hungarian) | 标题声明两阶段 LoRA 与 Hungarian | Kaggle 页面索引：V1 公榜 **0.604** | 仅元数据；未核验训练细节 |

## 3. 公开方案详细技术分析

### D1：四视角 n-gram，适合作为 CPU 基线

已读取 [cv_multiview.py](https://github.com/satriadaffa/name-that-llm/blob/main/src/cv_multiview.py)。字符、词、词形和功能词四路分别拟合 TF-IDF，再加权拼接；`GroupKFold(5)`，`LinearSVC(C=0.5,class_weight="balanced",max_iter=5000)`。源码配置为字符 3–5 gram、词 1–3 gram、shape 2–6 gram、功能词 1–3 gram，权重依次为 1、0.7、0.5、0.5。

源码里的 shape 将每个字母词整体压成 `X` 或 `x`；不能按 README 的示例理解成逐字保留完整词长。外部数据中的 `train_regen` 被排除以减少重建训练 prompt 的污染。这是值得复用的思路，但仍需自行核对其他外部行的 prompt 来源。

作者 README 还报告伪标签从 0.441 降到 0.422、Hungarian 的模拟收益未转化为公榜收益；最终约 0.60 的提交是他人公开 Notebook 的 fork。[作者说明](https://github.com/satriadaffa/name-that-llm/blob/main/README.md)

### D2：冻结 Qwen 特征，优先考虑的单 GPU 路线

[技术记录](https://github.com/dcw06/NameThatLLM/blob/main/docs/qwen-blend.md)固定 `Qwen/Qwen3-8B-Base` revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`，保留前 24 个 decoder block，NF4、FP16，取 block 7/22 的 masked mean 拼接为 8,192 维，长度上限 512。每折独立拟合标准化与 `LogisticRegression(C=0.005)`。

融合为 `(1-w)×CPU+w×Qwen`，在外层训练数据内再做三折 prompt 验证选择权重。作者记录：单 T4 提取 2,699 条耗时 509 秒、峰值显存 5.25 GB；融合 CV 0.4541、公榜 0.421。这些资源数值属于作者环境，不是此处基准测试。

后续 Claude–GLM 专家将公榜提高到 0.429；同仓库 QLoRA 对照没有稳定胜过冻结方案，说明“加入 LoRA”本身不保证提升。[作者实验总览](https://github.com/dcw06/NameThatLLM/blob/main/README.md)

### D3：小模型探针与多层表示

作者比较 0.6B、1.7B、4B 的冻结表示；v2 用 TF-IDF/0.6B/4B 的 0.5/0.1/0.4 融合，记录 OOF 0.458、公榜 0.429。逐级探针有助于先判断表示是否有效，再投入微调资源。[README](https://github.com/YeshwanthUdayshankar/name-that-llm/blob/main/README.md)

[embed.py](https://github.com/YeshwanthUdayshankar/name-that-llm/blob/main/src/embed.py)按长度排序减少 padding，masked mean 池化后恢复原始行序，并保存 passage ID；完整 LM 路径另算 log-prob、熵等统计，截断层数的路径会跳过这些统计。默认 dtype 为 BF16，而脚注明确提示 T4 应使用 FP16，迁移硬件时需调整。

### D4：两阶段 QLoRA，适合有可信外部数据后再做

[train_qlora.py](https://github.com/zayd8890/Name_That_LLM/blob/Name_That_LLM/src/train_qlora.py)展示：阶段一用公开池及自采数据，阶段二续训官方训练折及自采数据；前 24 层 Qwen3-8B、masked mean + 18 类线性头。默认 NF4、rank 16、alpha 32、dropout 0.05、长度 384、batch 8、累积 2、LoRA/head 学习率 `1e-4/1e-3`。

复现前有两个需处理的问题：自采数据在源码中直接加入每个折，必须按来源 prompt 排除验证相关行；代码使用 BF16，不能直接假设适配 T4。上述参数只是作者脚本默认值，未证明就是公榜 0.541 的精确训练配方。

[提交日志](https://github.com/zayd8890/Name_That_LLM/blob/Name_That_LLM/SUBMISSIONS.md)明确区分自训的 0.513/0.541 与 fork 的 0.639/0.641。[README](https://github.com/zayd8890/Name_That_LLM/blob/Name_That_LLM/README.md)说明数据/权重依赖 DVC remote，单独 clone 代码并不保证能取齐工件。

### D5：有完整消融记录的中等算力路线

作者固定 30 prompt 留出集，其余 120 prompt 做五折。稀疏风格模型与 RoBERTa 的逐行分数标准化融合，再加入三种子 ModernBERT；公开记录将开发 OOF、留出集、公榜分别报告。[README](https://github.com/tannxin/name-that-llm-open/blob/main/README.md)

[实验表](https://github.com/tannxin/name-that-llm-open/blob/main/docs/results.md)记录 E24 外部数据融合 OOF 0.4250、公榜 0.434；后续监督 Qwen3-Embedding-8B 分支融合 OOF 0.4486，但未据此声明新公榜成绩。其通用冻结语义 embedding 多数偏弱，不能据此否定监督训练后的 embedding。外部数据生成协议参考了全量官方统计，因此相应 OOF 只应视作探索性证据。

### D6：分层专家与 prompt 相对特征，作为备选

[作者说明](https://github.com/stewari1210/name-that-llm/blob/main/README.md)用盲文本聚类估计 prompt 组，组合风格与 LM 统计，先预测 ClaudeGLM/Gemini/GPTKimiQwen 三组，再预测组内版本，最终概率为 `P(group)×P(model|group)`。留出集 0.486 对比平面分类 0.447，但不确定区间重叠，不能断言普适增益。该 README 的部分 LM 统计实现依赖 Apple MLX；迁移 CUDA 需要对应实现和数值检查。

### D7/D8：高分公开 Notebook 是入口，复现仍需核对工件

[D7 页面索引](https://www.kaggle.com/code/wadigongren/name-that-llm-0684-clean-baseline/comments)返回 V1 公榜 0.684、可见运行约两分钟；[D8 页面索引](https://www.kaggle.com/code/saddamaditya/name-that-llm-two-stage-lora-hungarian)返回 V1 公榜 0.604。两者都不能仅凭名称或页面运行时间推断完整训练、隐藏集推理成本或增益来源。

本次浏览工具无法读取这两份 Notebook 的完整代码。后续应在 Kaggle 下载指定版本，核对 Input 数据集版本、模型 revision、许可、离线依赖和全量推理路径，再做隐藏提交复现。不能将这些分数称为当前最优分数或最终排名。

## 4. 相似任务的解决方法

即使直接方案已存在，相似任务仍能帮助选择表示和数据策略。

| 相似任务 | 原始来源 | 可迁移方法 | 迁移边界 |
| --- | --- | --- | --- |
| LLM - Detect AI Generated Text，第一名公开方案 | [作者仓库](https://github.com/rbiswasfc/llm-detect-ai)、[官方 write-up](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups/comprehensive-1st-place-write-up) | QLoRA 判别器、DeBERTa ranking、监督对比表示、多样化生成数据 | 原任务二分类，不能直接拿 AI 概率区分 18 个模型 |
| Few-Shot Detection of Machine-Generated Text using Style Representations，ICLR 2024 | [官方 LUAR 子目录](https://github.com/llnl/LUAR/tree/main/fewshot_iclr2024) | 以作者风格表征做少样本识别，关注新领域与新模型的分布变化 | 原评估含 few-shot/pAUC，不能当成本赛 balanced accuracy |

[第一名代码说明](https://github.com/rbiswasfc/llm-detect-ai/blob/main/README.md)提供 `train_r_detect.py`、`train_r_ranking.py`、`train_r_embed.py` 与配置入口，训练硬件为四张 A100/A6000。迁移时把最终目标改为本赛 18 类，保留 prompt 隔离；生成数据只能作为有明确实际模型来源的样本使用。

[LUAR 官方说明](https://github.com/llnl/LUAR/blob/main/fewshot_iclr2024/README.md)研究作者风格表示在机器文本检测与跨域条件下的用途，可试冻结向量 + 线性头或类原型。D2 作者也测试过 LUAR 特征却未见增益，所以这里将它列为备选实验，不作为已验证提升。[本赛反例](https://github.com/dcw06/NameThatLLM/blob/main/README.md)

## 5. 推荐复现顺序与 Best Practices

1. **先固定验证协议。** 按 `prompt_id` 划分，词表、scaler、特征选择只在训练折拟合；保留固定的独立 prompt 留出集，避免反复用它选方案。
2. **跑 D1 和 D2 的对照。** 使用相同折、相同 ID/类别顺序比较稀疏模型、冻结 Qwen 和二者融合；融合权重在内层分组验证选取。优先保存 OOF 分数与每类 recall。
3. **再比较外部数据。** 记录实际 served model/version、来源 prompt、采样设置、许可和去重结果。重建官方 prompt 的回答不得进入对应验证折的训练。逐源增量消融，不以数据量代替有效性。
4. **有稳定增益再做两阶段 QLoRA。** 保留 adapters-disabled 对照；先测单折显存与吞吐，再做完整五折。模型选择、截断层和输入长度也属于需要验证的超参数。
5. **保守处理批次结构。** 官方只说明类别数量不等，不能据训练排布推断测试每 prompt 恰好每模型一次。Hungarian 与强类别配额需缺失类别、组大小变化和聚类错误的压力测试。
6. **最后核验离线运行。** 输入 ID 唯一、类别字符串精确、无空值；用约 4,000 条规模测真实路径。Notebook 预览时间、作者 CV、公榜分数分别记录。

上述顺序是基于本次公开证据的判断。原始参考方案、代码片段与数据的许可各自适用；本目录没有复制比赛原始文本或第三方权重。

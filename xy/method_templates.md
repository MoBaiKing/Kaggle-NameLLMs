# 可复用方法模板

以下为本次整理的流程与说明性伪代码，不是已执行的训练脚本。具体可运行实现优先参考 [方案调研](solution_survey.md) 中已经核对的作者源码。

## 1. 固定 prompt 分组验证

```text
输入：train[id, prompt_id, text, model]
检查：ID 唯一、字段非空、标签属于官方 18 类
保存：数据哈希、排序后的标签列表、seed、每行 fold 编号

按 prompt_id 留出一组固定 holdout
在其他 prompt 上建立固定的 5 个 GroupKFold
对每折：
    确认 train_prompt ∩ valid_prompt 为空
    外部样本按原始/重建 prompt 来源排除验证相关行
    仅用该折训练文本拟合 TF-IDF
    仅用该折训练特征拟合 scaler、特征选择器和分类器
    对验证行保存 id、true_label、每个类别的 score

按全部 OOF 行计算 mean(per_class_recall)
另外报告逐折分数、逐类 recall 和混淆矩阵
按 prompt 重采样计算候选间差值区间
holdout 仅用于设计冻结后的最终检查
```

若用外部数据预训练，预训练阶段同样受验证 prompt 隔离约束。冻结且未用本任务标签拟合的 backbone 可逐条预提取表示；监督适配 backbone 必须按折训练。使用测试批次聚类或中心化时，验证也需重建相同的无标签批次路径，并检查批次构成变化。

## 2. 四视角稀疏基线

参考 [D1 核心代码](https://github.com/satriadaffa/name-that-llm/blob/main/src/cv_multiview.py)。

| 视角 | 处理 | 作者源码中的配置 |
| --- | --- | --- |
| character | 保留标点及大小写 | 3–5 gram，最多 250,000 特征，权重 1.0 |
| word | 单词与标点 token | 1–3 gram，最多 180,000 特征，权重 0.7 |
| shape | 字母词压缩成 `X/x` | 字符 2–6 gram，最多 60,000 特征，权重 0.5 |
| function | 内容词替换为占位符 | 1–3 gram，最多 50,000 特征，权重 0.5 |

各路 TF-IDF 使用 `sublinear_tf=True,min_df=2,lowercase=False`，拼接后训练 balanced LinearSVC。这里是参数记录，不保证在其他划分或数据池上达到作者分数。

## 3. 融合与指标对齐

先按 `id` 对齐行，按显式 `labels` 对齐列；禁止假设不同分类器的内部类别顺序一致。

```text
若都是已验证可比较的类别概率：
    score = (1-w) * p_sparse + w * p_qwen
    w 在外层训练集内的 prompt 分组内层验证中选取

若是不同量纲的 margin/logit，固定规则对每行先做：
    z = (s - mean_across_classes(s)) / max(std_across_classes(s), eps)
    再对各模型 z 等权或按内层验证权重相加

prediction = labels[argmax(score)]
```

第二种规则只是候选，margin 标准化不等于概率校准。融合规则、温度与类别偏置都需计入选模过程。参数调整后在同一 OOF 上反复报告最优值会产生选择偏差。

## 4. 外部样本来源清单

```text
sample_id, source_url, source_version, license,
requested_model, actual_served_model, model_revision,
source_prompt_id, related_official_prompt_id, generation_protocol,
temperature, top_p, max_tokens, generated_at,
text_hash, near_duplicate_group, split_exclusion, audit_status
```

推荐按源比较：不加外部数据、单一源、多个源；只在官方验证行计分。模型标识仅有营销名称或请求别名而缺实际后端证据时，需明确标成未验证。避免混淆 Base/Instruct、模型尺寸、Embedding/生成基座和相邻版本。

## 5. 实验记录模板

```text
experiment_id:
source_commit_and_model_revision:
official_data_hash:
external_source_versions_and_audit:
split_manifest_hash:
changed_factor:
baseline_and_candidate:
fold_balanced_accuracy:
aggregate_oof_balanced_accuracy:
per_class_recall:
paired_prompt_bootstrap_interval:
peak_memory_and_full_scale_runtime:
promotion_rule_and_decision:
kaggle_notebook_version:
public_score:                  # 未提交时填未测
private_score:                 # 未公开时填未知
```

## 6. 提交核验

按 [官方说明](https://www.kaggle.com/competitions/name-that-llm/overview/abstract) 输出 `submission.parquet`。所有测试 ID 恰好出现一次，`id,model` 无空值且标签合法；可见测试行数不能硬编码。

离线包需包含 tokenizer、准确 revision 的 backbone、adapter、分类头、标签列表及必要依赖。量化配置、pooling、截断层数、dtype、padding 与训练或已验证提取环境一致。测试真实模型推理路径的全量规模耗时，分别记录预览和隐藏重跑；训练耗时与推理耗时分开。

本次未执行这些训练或 Kaggle 提交步骤。

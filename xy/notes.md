# 调研记录

- 调研日期：2026-11-16（Asia/Shanghai）。
- 用户提供比赛：https://www.kaggle.com/competitions/name-that-llm/overview
- 目标仓库：https://github.com/MoBaiKing/Kaggle-NameLLMs
- 搜索：GitHub repository search `"name-that-llm"`、`"name that llm"`；Web 搜索同比赛公开方案、评估与数据。
- 已找到多个同比赛公开仓库，故报告优先分析直接方案，附相似任务作为补充。
- Kaggle overview 直接抓取出现 cache miss，继续读取官方 description/data 页面与作者原始仓库交叉核对。

## 已核实

- 官方 `overview/abstract` 的检索结果含完整任务说明、指标、Notebook 要求与时间线。
- GitHub 插件直接读取 7 个仓库 README；其中 FredWltr 是 EDA 课程项目，未作为完整预测方案列入主表。
- 深读 `satriadaffa/src/cv_multiview.py`、`YeshwanthUdayshankar/src/embed.py`、`zayd8890/src/train_qlora.py`，以及 dcw06 融合技术记录、tannxin 实验表。
- D1 的 shape 实现把整词缩成 X/x，与 README 示例的词长表意不完全一致；报告按源码表述。
- D4 自采样本直接加入各折，严格复现需要另做验证 prompt 隔离；其 BF16 默认值需针对硬件检查。
- 相似任务采用原作者 `rbiswasfc/llm-detect-ai` 和 LLNL LUAR 的 ICLR 2024 官方目录。

## 检索边界与未采用材料

- Kaggle 高分 Notebook 的完整主代码读取失败；0.684 和 0.604 只保留页面索引分数，不推断内部方法。
- `tannxin/docs/leader_methods_update_2026-11-10.md` 讨论了 0.680 集成，但本次无法直接读其 Kaggle 原始代码，故未以二手技术描述作为主要方法证据。
- `omkarpattanaik/Name-That-LLM/README.md` 在 GitHub 插件读取返回 404，未采用该仓库的搜索摘要做技术结论。
- `defuddle` 未安装，且 Kaggle 动态页面读取有限；未为此安装额外软件，使用 Web 检索与 GitHub 插件原始文件读取。
- 当前 checkout 含不在 main 的既有实验提交，且有多项未提交实验文件。本次仅发布新建 xy；原文件、staging 与 checkout 不做切换。

## 核验口径

`github_file_read` 为插件读取原始文件成功，blob SHA 在 sources.json；`official_search_snapshot` 为官方页面的检索快照；`kaggle_metadata_only` 为 Notebook 元数据。分数未经本次训练或登录提交页复测，全部标记来源口径。blob SHA 是文件对象 ID，不是仓库 commit SHA。

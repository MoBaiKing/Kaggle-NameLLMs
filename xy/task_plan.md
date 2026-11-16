# Name That LLM 公开方案调研计划

目标：核实本比赛公开方案，整理方法与复现入口到 `xy/`，提交并推送 GitHub。

- [x] 检查仓库状态与 remote；确认没有 `.codegraph/`。
- [x] 检索比赛官方说明、公开讨论、GitHub 代码及相似任务。
- [x] 整理中文方案报告、来源清单与可复用模板。
- [x] 检查内容与文件，准备仅含本次 `xy/` 文件的 GitHub 同步提交。

约束：保留仓库已有的未提交改动；区分作者自报分数、官方排名与本次实测；不虚构赛后获奖方案。

环境记录：普通 shell 因 bwrap loopback namespace 错误无法启动，读取命令改用审批后执行。

补充：当前 checkout 为 detached HEAD，含两个不在 main 的既有实验提交。使用 GitHub Contents/Git Data 工具在远端 main 基础上仅添加 xy，避免将既有实验提交一并发布。

核验：6 个 UTF-8 文件、18 条唯一来源、GitHub blob SHA 格式、Markdown 本地链接和代码围栏均通过检查。没有执行训练或 Kaggle 提交。

发布方式：以远端 main 的 14b84a45fa55746e7de08192ba002290dcfa4521 为父提交，使用 GitHub Git Data API 原子更新；只添加 xy。最终远端 SHA 与同步核验结果见交付消息，避免在提交中自引用其 SHA。

状态：调研与文件核验完成；正在执行 GitHub 同步，结果以远端提交及交付消息为准。

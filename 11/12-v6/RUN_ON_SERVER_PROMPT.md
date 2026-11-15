请在 4 张 NVIDIA RTX 5000 Ada 上完整运行 Kaggle Name That LLM 的 11/12-v6，并把实验记录推回 GitHub：拉取代码、准备环境和数据、做 CPU 检查和 4 卡 smoke，然后正式训练、评估、过门槛。门槛通过后，构建并提交一次 Kaggle。

每个阶段都用 `records_v6.py --push` 把记录推回仓库，远端据此分析问题。过程中遇到可恢复的问题就自己处理，但不要改方法，也不要用测试集或公榜调参。

## 硬约束

- **代码**：仓库 https://github.com/MoBaiKing/Kaggle-NameLLMs ，分支 `v3-oof-ensemble-ce`，方法目录 `11/12-v6/`。
  - 新建独立 checkout，记录完整 commit SHA。先读 `11/12-v6/README.md`。
  - 不要运行其他版本的训练入口。
- **冻结项**：`train_v6.py`、`data_v6.py`、`decide_v6.py`、超参数、数据规则和门槛都已冻结，不要改。
  - 必须用 seed 42/43/44 三个种子做汤，4 个 torchrun rank 协作。
- **出错处理**：代码报错时，先推一次 failed 记录再排查。只修环境、路径、依赖这类问题；要动方法代码的，先停下报告。
- **断点**：不要删断点（`runs_v6/**/checkpoint.pt`、`state.pt`），不要换参数续跑。退出码 75 表示本窗口时间到，断点已保存。
- **提交**：只有 `decision == "v6"` 才提交，并且只提交一次。不提交未改动的公开 Notebook，没有任何兜底提交。
- **仓库是公开的**：
  - records 只能用 `records_v6.py` 生成，它不收权重、文本和凭据。
  - 不要手动 `git add` 权重、断点、缓存、数据文件或 `runs_v6/` 下的其他内容。
  - `--note` 里不要写 token 或密码。
- **分支提交范围**：推送只提交 `11/12-v6/records/` 下的文件。不要改动和推送其他文件。

## 0. 代码与推送权限

```bash
git clone -b v3-oof-ensemble-ce https://github.com/MoBaiKing/Kaggle-NameLLMs.git ntl-v6 && cd ntl-v6
git rev-parse HEAD
git push --dry-run origin HEAD:v3-oof-ensemble-ce
cd 11/12-v6
```

`git push --dry-run` 失败，说明没有写权限。这时照常运行，只是不加 `--push`，记录会写在 `11/12-v6/records/` 下。每个阶段把它打包（`tar czf v6_records_<阶段>.tgz -C 11/12-v6 records`）发给我。

## 1. 环境、资产、数据

环境和资产按 `11/11/README.md` 准备：Python 3.10 venv、torch 2.2.1 cu121、requirements，另建一个 kaggle 2.2.5 的 CLI 环境。然后在 `11/12-v6/` 下执行：

```bash
python ../11/scripts/assets.py all
mkdir -p ../11/external/open_pool_v15
kaggle datasets download crtproduction/name-that-llm-open-pool/17 -f ntl_open_pool.parquet -p ../11/external/open_pool_v15 --unzip
kaggle datasets download crtproduction/name-that-llm-open-pool/17 -f fidelity_by_reasoning.csv -p ../11/external/open_pool_v15 --unzip
sha256sum ../11/external/open_pool_v15/ntl_open_pool.parquet
```

- Kaggle 数据集版本 17 就是作者说的 Open Pool v15。`ntl_open_pool.parquet` 的 SHA256 必须是 `5a3dc82288328abedf49b7dd5e866e5c69eb922f9d6008e6fd78cf5153c12332`。对不上就停下报告，不要改代码绕过。
- 下载命令里的 `/17` 用来固定版本，不要去掉。

## 2. 数据流与 CPU 检查（不占 GPU）

```bash
CUDA_VISIBLE_DEVICES='' python scripts/data_v6.py
python -c "import json; print(json.load(open('cache/stream_v6.json'))['payload_sha256'])"
for t in test_data_v6 test_train_v6 test_decide_v6 test_diag_v6 test_records_v6 test_run_v6; do
  CUDA_VISIBLE_DEVICES='' python tests/$t.py || { echo "FAILED $t"; break; }
done
python scripts/run.py --dry-run | grep -c '^COMMAND'
```

- payload SHA256 必须是 `ce7f0e08fa714bdb9e5aba6a6d087e10d3254465e8acd7e98e7a210c6f7d24bf`（保留 219,631 行），对不上就停下报告。
- 6 个测试应全部打印一行 JSON 且退出码为 0。
- dry run 应为 35 步：token 缓存 1 步；pretrain 加 1 个诊断；5 折 ×（3 个种子精调 + 汤 + 1 个诊断 + 评估）；最后 decide 和 analyze。token 缓存建好后，再 dry run 是 34 步。

## 3. 4 卡 smoke（几分钟到半小时）

```bash
nvidia-smi
python scripts/run.py --smoke 2>&1 | tee smoke_console.log
python scripts/records_v6.py --runs runs_v6_smoke --phase smoke --push
```

smoke 必须满足以下几点，任一不满足就推 failed 记录并报告：
- 最后一行是 `{"status": "SMOKE_DONE", ...}`；
- `runs_v6_smoke/fold0/smoke_ok.json` 存在；
- `runs_v6_smoke/diagnostics/pretrain_official.json` 和 `fold0_seeds.json` 存在；
- `runs_v6_smoke/analysis/summary.md` 生成了。

smoke 只验证代码能在真卡上跑通，它的数值都没有意义。

## 4. 正式运行（可跨多个窗口续跑）

GPU 能连续使用时，用这个循环自动续跑，每个窗口结束都推一次进度记录：

```bash
nohup bash -c '
while true; do
  python scripts/run.py --minutes 600; code=$?
  if [ $code -eq 75 ]; then python scripts/records_v6.py --phase progress --push || true; continue; fi
  if [ $code -eq 0 ]; then python scripts/records_v6.py --phase final --push; else python scripts/records_v6.py --phase failed --note "run.py exit $code" --push; fi
  break
done' > run_v6_console.log 2>&1 &
```

如果 GPU 只在固定窗口可用：
- 每个窗口执行一次 `python scripts/run.py --minutes <窗口剩余分钟数-20>`；
- 退出码 75 时，推 `--phase progress`，下个窗口用同一条命令续跑。

注意事项：
- **显存与速度**：显存不足时，训练会自动减小 micro batch。pretrain 约 6,250 步（40 万次样本 / 64），4 卡粗估 6–12 小时；每折精调 3 个种子约 10–20 分钟。
- **诊断步骤**（`diag_pretrain`、`diag_seeds_f*`、`analyze`）只做推理或 CPU 计算。它们失败时只记录 `DIAGNOSTIC_FAILED`，训练照常继续；不要为它们重跑训练。距窗口截止不到 15 分钟时，诊断会推迟到下次续跑。
- **监控位置**：
  - 进度看 `runs_v6/logs/pretrain.log`，每 25 步一行 JSON（ce、cent、grad_norm）；
  - `runs_v6/logs/timeline.jsonl` 有每步耗时；
  - `runs_v6/logs/gpu_samples.csv` 有显存和利用率。
- **其他报错**：`Step ... failed`、NCCL 或 OOM 到 micro batch 1 仍失败时：
  1. 先执行 `python scripts/records_v6.py --phase failed --note "<一句话原因>" --push`；
  2. 再排查环境问题，修好后用同一条命令续跑。

## 5. 结果

`run.py` 输出 `{"status": "DONE"}` 后会自动生成 `runs_v6/decision.json` 和 `runs_v6/analysis/summary.md`。如果上面的循环已经推过 final，就不必再推；否则执行：

```bash
python scripts/records_v6.py --phase final --push
```

在对话里报告以下内容，负结果如实报告：
- `decision.json`：`decision`，以及 `native_alone` 在 groups_max2、singletons、groups_max3 三种分组下的 base_ba / ba / delta / ci95 / per_fold_delta；
- `summary.md` 里的这些部分：
  - native 单独 vs 公开 native 表（修好/改坏、NLL/ECE、mix 诊断）；
  - pretrain 零样本 BA；
  - 种子 vs 汤表；
  - 每折 parity 与校准；
  - 训练动态表；
  - 耗时。

## 6. 提交（只在 decision 为 v6 时）

```bash
python scripts/build_submission.py --username <你的 Kaggle 账号名>
python scripts/publish.py
python scripts/publish.py --submit
```

- 上传约 900 MB；`--submit` 会消耗一次提交。
- Kaggle 上的 commit 运行完成后，确认日志里有 v6 的 setup 标记、没有报错，再算提交成功。
- 出分后推一次记录：

```bash
python scripts/records_v6.py --phase final --note "kaggle submission ref <编号>, public LB <分数>" --push
```

`decision` 为 `not_ready` 时**不提交**，在对话里报告原因（见 `decision.json` 的 `reason` 或 `native_alone`）。

## 最终交付（在对话里）

- commit SHA（代码）和每次 records 推送的 commit SHA；
- GPU 型号和编号；
- 资产与数据哈希：Open Pool parquet、`stream_v6.json` payload；
- smoke 结果；
- 各阶段耗时：取 `analysis/summary.md` 的“耗时”表；
- `decision.json` 摘要；
- 如已提交：提交编号和公榜分数；
- 所有失败、重试，以及对应的处理方式。

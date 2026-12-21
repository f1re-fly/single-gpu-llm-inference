# 集成交付版：运行与分工

## 我们交付什么

这是一个能运行的 **单 GPU 自适应投机解码研究原型**，不是训练模型的工具，也不是封装一次 generate 调用。
目标是：在目标模型输出不变的条件下，研究联合调整草稿模型的 KV 缓存预算 B 和每轮草稿长度 k，能否减少实际推理时间。

目标模型 Qwen2.5-1.5B-Instruct 始终保留完整缓存；草稿模型 Qwen2.5-0.5B-Instruct 使用“开头少量位置 + 最近位置”的缓存。B 表示每轮确认、裁剪后的草稿 KV 保留位置上限，不是总显存硬上限：候选生成期间缓存会临时增长，完整预填充后才裁剪，预算扩容重建时也可能同时存在旧、新缓存。缩小预算会裁剪；扩大预算会从已确认文本重建，成本必须计入。控制器根据开发集实测成本选择 B、k，并设置预算切换间隔和最小收益门槛。

这是已有投机解码、缓存裁剪和成本控制思路的组合实验实现，不能仅凭实现声称学术首创。能否构成项目贡献，取决于对照实验、适用场景和成本分析。

## 一次运行

在云服务器项目目录解压交付包，沿用已经安装好的环境与两个本地模型：

```bash
cd /root/bayes-tmp/llm-project
python -m zipfile -e llm-project-final.zip .
source .venv/bin/activate
nohup python -u run_project.py --mode all > project_run.log 2>&1 &
```

查看进度：`tail -n 40 project_run.log`。完成时会打印 `Completed.`，并生成 `results/final/report.html`。
同一目录不要同时启动多个运行，否则会争用 GPU、干扰计时和写入结果。

程序依次执行：单元测试 → 长短输入与强制切换正确性检查 → 开发集固定参数搜索与成本标定 → 测试集九种方法对比 → 结果汇总。
任何输出 token 不一致都会保存现场并停止。查看日志中具体错误，不要把失败结果作为加速证据。
断线不会主动停止 nohup 任务；平台停止/回收容器仍会终止任务。重启同一命令可复用已完成记录；失败记录不会被静默跳过。
代码、数据、配置或环境改变时使用新输出目录，例如 `--output results/final_v2`，避免混合数据。不要在进程运行期间改代码。

在本地安排实验时，`python run_project.py --mode plan --suite configs/project.json` 会校验数据和配置，并列出测试集的样本、方法与重复次序。该命令只需要 Python。

有运行记录后，可以用 `python run_project.py --mode status --output results/final` 查阅通过、待跑、失败和冲突的测量。该命令只读取清单和已写入的正式记录，适合检查中途停止的任务。

公开负载有独立的 [FP16 配置](../configs/project_public.json) 和 [目标 FP32 配置](../configs/project_public_target_fp32.json)。每套安排 12 条测试输入、九种方法、三次重复，共 324 项正式测量，输出上限为 128 token。使用 `--suite` 选择配置，并为本次运行指定新的 `--output`。来源及分词长度见 [数据说明](../data/README.md)。

## vLLM 服务的逐 token 验收

已有 [T4 实测汇总](../presentation-data/README.md) 使用 vLLM 0.8.5。针对公开任务和已知差异样例，保留当时的提示词、生成上限、请求接口和并发。用同一套模型、精度和聊天模板，依次启动普通解码、原生投机和项目投机三个服务配置。投机配置启用 logprobs，即在 `--speculative-config` 内设置 `"disable_logprobs": false`。 [vLLM 0.8.5 投机配置](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/config.py)

下面以公开 test 集和并发 1 为例。`VLLM_MODEL_NAME` 取服务统一使用的模型名。切换服务配置后用 `--variant native` 或 `--variant project` 分别采集，输出路径也相应改为 `native_c1.json` 或 `project_c1.json`。使用并发 2 时，三种配置统一设置 `--concurrency 2` 并写入对应文件。

```bash
mkdir -p results/vllm-check
python -m scripts.export_serving_workload > results/vllm-check/public_test.jsonl
python -m scripts.vllm_token_check capture --variant ordinary --model "$VLLM_MODEL_NAME" \
    --workload results/vllm-check/public_test.jsonl --concurrency 1 --repeats 3 \
    --output results/vllm-check/ordinary_c1.json
python -m scripts.vllm_token_check compare results/vllm-check/ordinary_c1.json \
    results/vllm-check/project_c1.json --output results/vllm-check/ordinary_vs_project_c1.json
```

用同一条比较命令核对 `ordinary` 与 `native`、`native` 与 `project`，并为每组比较指定独立的输出文件。重放历史 `/v1/completions` 请求时，提供原请求的完整 `prompt`，并使用 `--route completion`。记录实际启用的停止设置，固定输出长度的实验按原协议选用 `--ignore-eos`。

采集和比较失败时会保留对应样本、重复编号和错误，输出不一致时记录首个差异位置。正式计时沿用原始压测配置，逐 token 采集结果用于正确性验收。将采集文件、比较报告、启动参数和原始压测包交给成员 9。 [现有原始包索引](../presentation-data/sources.csv)

原始 ZIP 可放在仓库内的 `results/member8-vllm/archives/`。下列命令校验 SHA-256 和包内汇总。可以重复传入 `--archive` 指定本次验收的包。

```bash
python -m scripts.verify_run_archives --archive-dir results/member8-vllm/archives \
    --output results/member8-vllm/archive-audit.json
```

## 比较哪些方法

| 标识 | 含义 |
| --- | --- |
| ordinary | 普通目标模型贪心解码 |
| builtin_fixed | Transformers 内置投机解码，固定草稿长度 |
| builtin_dynamic | 内置投机解码，使用 0.4 置信度阈值提前结束草稿 |
| manual_full | 自定义循环，草稿缓存不裁剪 |
| fixed | 从开发集选择的最佳固定 B、k |
| dynamic_k | 固定 B，只动态选择 k |
| dynamic_b | 固定 k，只动态选择 B |
| joint | 同时选择 B、k，并计算切换成本 |
| ignore_switch_cost | 同样的选择器，但决策时忽略切换成本；实际耗时仍包含切换 |

默认 B 为 128/512，k 为 2/4，输出最多 64 token，每个测试样例重复 3 次。配置见 `configs/project.json`。
控制器是测量查表预测器，不是训练的神经网络；按上下文长度桶估计每个输出 token 的耗时。B 最少保持 8 轮，k 可逐轮调整。控制器可能不切换，这也是应记录的结果。

## 九个人分别负责什么

已有集成代码使各成员可以直接开展验证和改进，不必从空目录起步。以下是长期模块归属，不要求每个人重写已有实现。

| 成员 | 独立负责范围 | 应交付和验收 |
| --- | --- | --- |
| 1：解码引擎 | `engine/` 与 `optimizer/generation.py`；维护草稿、目标校验、接受/拒绝、EOS、回滚；评估 Python 与 CPU 同步开销 | 普通、内置、自定义输出一致；新场景必须有正确性检查；可单独测完整缓存版本 |
| 2：缓存压缩 | `optimizer/cache.py` 中位置保留、掩码、裁剪和缓存统计 | 长输入和回滚后位置正确；明确 B 是轮末保留上限，轮内暂存可超过 B；报告缓存字节和接受率变化 |
| 3：对照方法 | `optimizer/experiments.py` 的 execute 方法中普通/内置对照部分；维护相同生成配置 | 固定/内置动态/完整缓存对照都运行；公平计时；解释内置方案与自定义方案的差异 |
| 4：成本预测 | `optimizer/policy.py` 的 CostTable；开发集标定和独立预测误差分析 | 只用 dev 拟合；报告预测成本与留出数据实际成本的差异；未知配置不假定免费 |
| 5：联合控制 | `optimizer/policy.py` 的 Policy；B/k 决策、最小保持时间和收益门槛 | 测试高切换成本、不足收益、临近结束等情况；与只调 B、只调 k、忽略成本比较 |
| 6：重建切换 | `optimizer/cache.py` 的 switch_budget；扩容重建、失败回退及开销标定 | 缩容无需完整重建；扩容旧状态在成功前有效；真实计入重建时间，核查峰值显存 |
| 7：正确性与复现 | `tests/`、正确性检查脚本；独立增加长输入、拒绝、EOS、长度上限用例 | 所有测试通过；固定环境下从空结果目录复跑；发现不一致保留输入和 token 现场 |
| 8：数据与实验执行 | `data/`、`configs/project.json`、实验队列与结果记录部分 | 扩展真实任务和长度覆盖；dev/test 不重复，不按 test 挑参数；记录运行环境、重复次数、未完成任务 |
| 9：性能分析 | `optimizer/report.py`；配对统计、逐输入波动、控制/重建开销与失败场景分析 | 生成 CSV/网页与原始记录索引；不把轮数减少等同加速；解释何时更快、何时更慢 |

共享文件按类或函数划分所有权；改公共接口先在 PR 中写明影响。每人在自己的分支工作，合并前跑测试；正式 GPU 计时按顺序排队，不同时运行九个人的实验。

## 输出与验收

- `results/final/manifest.json`：环境、配置、代码/数据指纹、模型配置哈希。
- `calibration.json`：开发集成本表和最佳固定 B、k。
- `records/`：每次测量的输出 token、正确性、耗时、显存与逐轮决策。
- `summary.csv` / `summary.json`：吞吐、相对普通/最佳固定的加速比、接受率、重建次数及逐轮草稿 KV 张量字节数的均值/最大值。
- `per_prompt.json`：每个输入的重复耗时均值和标准差。
- `completion.json`：所有测试方法和重复是否完整。
- `report.html`：可直接用浏览器打开的结果表。

交付验收分两层：首先确保全部预期实验完成、token 一致、结果可复现；其次根据实测判断是否加速。加速比大于 1 才表示更快；应重点比较 joint 与最佳固定及内置动态，不能只挑比普通解码好的少数样例。

## 当前验证范围与限制

你已经在 T4 上验证了此前自定义完整缓存引擎：17 个测试通过，3 个真实输入 × 2 个 k 的输出完全一致。本次新增稀疏缓存、重建和调度尚需由上述一条命令完成云端验收。本地不具备 torch/transformers，涉及真实张量的测试会明确跳过，不能据此宣称 GPU 验证通过。

草稿 KV 缓存压缩的 `draft_kv_bytes` 是缓存 key/value 张量当前逻辑存储字节数；它不等于整卡峰值显存，也不含完整目标缓存。报告中的 `max_peak_GiB` 来自实验记录的 CUDA 峰值 allocated 显存。接受率按逐轮 accepted_tokens / candidate_tokens 汇总；候选数为零时不计算接受率。

默认 12 条数据是合成诊断输入，dev/test 内容分开但模板相同。它适合先得到完整实验闭环，不足以支撑跨任务普遍加速结论。正式作业应扩展独立来源输入、上下文长度与输出长度，并增加重复或多次独立运行。不要用 test 反复挑参数后仍称其为未见测试集。

当前只支持 Qwen2 架构、Transformers 4.51.3、batch=1、无 padding、贪心生成。目标模型始终使用完整缓存；草稿先完整预填充再裁剪，因此预填充和重建的峰值显存不保证降低。所有方法驻留两个模型，所以 ordinary 的显存不代表仅加载一个模型的最低显存。

正式耗时包含生成期间的 prefill、草稿、校验、调度与重建，不包含加载和分词。逐轮同步只用于开发集标定；正式测试不逐轮同步计时，但切换计时本身仍同步。现阶段不测 TTFT、能耗、并发或服务排队延迟。完整 Python 原型可能受 CPU 调度和同步限制，缓存更小也不保证更快。

新增代码改变后需重新标定和运行；归档原始结果并记录对应提交。共享给组员的是代码和实验记录，不上传模型、虚拟环境或账号凭据。平台缓存盘停止后会清理，结果应及时下载备份。

## 成员 8 的完整缓存开发集对照

从仓库根目录执行。默认使用 configs/project.json 的模型配置和六条开发集输入。若模型位于另一目录，可用 --models 指定含 target 和 draft 子目录的父目录。每个子目录需包含本地权重、模型与生成配置、tokenizer.json 和 tokenizer_config.json。

```bash
python -m experiments.dev --suite configs/project.json
python -m scripts.dev_summary results/dev/RUN_ID
python -m experiments.dev --suite configs/project.json --resume RUN_ID
```

将命令中的 `RUN_ID` 替换为首次启动时打印的目录名。续跑需保留原来的 `--models`、`--suite` 和 `--output` 参数。一个目录同时只运行一个进程。代码、配置、环境或输入变化时另起一次运行。原有九方法入口继续使用显式指定的输出目录，每个新目录的清单会生成独立 run_id。旧版清单仍可离线查看，不能混入新版记录。

队列只取 dev，按样本和重复轮次交替 k 的顺序。每项先运行普通贪心参考，再按 warmups 预热，最后进行一次独立计时。计时边界沿用 Experiment.execute 的 CUDA 同步，包含 prefill 和整个生成过程。默认两个 k 各测 6 × 3 次，不能用这组数据推断相对普通解码的加速比。

- `manifest.json` 保存启动提交、代码与输入指纹、环境、模型配置和分词器哈希。模型权重需自行固定版本。
- `records/dev_full/` 以样本、方法、B、k、重复号和阶段区分记录。原始 token、参考 token 和逐轮日志保存在同一条记录中。发现 token 不一致时保留现场并停止。
- `failures/` 单独保存加载、测量或切换时的异常和键盘中断。重试成功仍保留历史。进程被强制终止时可能没有异常日志，未写完的临时文件不会被计入。
- `scripts.dev_summary` 从原始记录重算已完成和待跑任务。只有完整、正确的配对才输出各 k 的总生成时间、总输出 token 除以总秒数、最大峰值分配显存。缺项或错误时退出码非零。
- 正式套件的开发集切换标定按输入、旧预算、新预算和重复号写入 `records/switch/`，恢复后从各次原始耗时重算中位数。查看正式队列时，`--mode status` 同时列出历史异常和当前缺项。

本地模拟中断与恢复可运行 `python -m unittest discover -s tests -p test_experiment_resume.py`。

### 开发集验收记录

运行 `38d49602f7ec426ebdca8e0a445e0031` 使用提交 `879f1d9`、默认合成开发集、RTX 4060 Laptop GPU、WSL、PyTorch 2.6.0+cu124 和 Transformers 4.51.3。Qwen2.5-1.5B-Instruct（989aa79）和 0.5B-Instruct（7ae5576）均使用 FP16。首次加载缺少 Accelerate，安装 1.6.0 后沿用同一运行 ID，保留加载失败记录。36 项均与普通解码逐 token 一致，无待跑项。每项预热一次，输出均达到 64 token 上限。

| k | 实测次数 | 输出 token 总数 | 总生成时间（秒） | 吞吐量（token/s） |
| --- | ---: | ---: | ---: | ---: |
| 2 | 18 | 1152 | 34.248 | 33.64 |
| 4 | 18 | 1152 | 43.340 | 26.58 |

这组结果只覆盖本机完整缓存开发集。公开负载的 FP16 和目标 FP32 套件各核对了 324 个正式任务的排程，未在本轮执行这两套正式测速。

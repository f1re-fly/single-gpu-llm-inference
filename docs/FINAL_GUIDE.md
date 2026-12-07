# 集成交付版：运行与分工

## 我们交付什么

这是一个能运行的 **单 GPU 自适应投机解码研究原型**，不是训练模型的工具，也不是封装一次 generate 调用。
目标是：在目标模型输出不变的条件下，研究联合调整草稿模型的 KV 缓存预算 B 和每轮草稿长度 k，能否减少实际推理时间。

目标模型 Qwen2.5-1.5B-Instruct 始终保留完整缓存。草稿模型 Qwen2.5-0.5B-Instruct 使用“开头少量位置 + 最近位置”的缓存。B 表示每轮确认、裁剪后的草稿 KV 保留位置上限。候选生成和完整预填充会临时增加显存占用，重建时可能同时保留新旧缓存。缩小时按需裁剪。扩大预算时，已有历史齐全就沿用缓存，存在缺失位置才从已确认 token 重建。控制器按实际切换类型查开发集成本，并设置预算切换间隔和最小收益门槛。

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

## 单独验收成员 6

在已安装依赖和模型的单 GPU 项目环境中运行下面的命令。

```bash
python run_project.py --mode rebuild --suite configs/project_target_fp32.json --output results/member6_rebuild_v1
```

运行器对每个开发集输入重复测量预算切换，再对实际分词后最短和最长的输入强制切换，与同精度普通解码逐 token 比较。它还在长输入的一次实际重建完成分配后注入显存不足异常，核对旧预算仍生效、生成能继续、输出仍一致。专项验收查看 `rebuild_validation.json` 的 `complete`。通过需要覆盖只改预算、裁剪、成功重建和失败回退。单次原始耗时和 CUDA 已分配显存记录在 `switch_trials`，失败注入的逐轮证据在 `recovery`，正常强制切换记录在 `records/rebuild_check/`。

CUDA 从切换前重新累计该阶段峰值。阶段增量等于阶段峰值减去切换前的已分配显存，其中既可能有新旧草稿缓存，也可能有重建计算的临时张量。运行器将各阶段峰值合并，保留完整生成的峰值。注入异常只用于验证可恢复性，正常切换的测量和开销标定另外执行。

2026 年 12 月 6 日，云端单 GPU 专项验收通过。目标模型使用 FP32，草稿模型使用 FP16。6 条开发集输入各测了两个预算方向，每个方向重复 3 次，36 次正常切换全部成功。长短输入的逐 token 比对和注入显存不足后的回退检查均通过。[原始报告](https://chatgpt.com/library?file_id=libfile_0a7ad9326be081918e54599212427f03&account_id=personal)

| 正常切换类型 | 次数 | 耗时中位数（ms） | 耗时范围（ms） | 最大阶段峰值（GiB） | 最大显存增量（MiB） |
| --- | --- | --- | --- | --- | --- |
| 只改预算 | 6 | 0.017 | 0.014–0.030 | 6.692 | 0 |
| 裁剪 | 15 | 0.615 | 0.599–0.647 | 6.698 | 1.50 |
| 重建 | 15 | 48.03 | 23.03–131.23 | 6.804 | 115.11 |

114 token 的输入在预算双向切换中均复用现有缓存。2440 token 的输入从 128 扩至 512 时需要重建，3 次耗时的中位数为 130.66 ms。一次独立的异常注入测试在第 0 轮回退到 128，在第 2 轮成功重建至 512，最终 64 个输出 token 均与参考一致。表内时间和显存仅统计正常切换，端到端加速由完整策略基准另行评估。

### 分块重建对照

参考 Sarathi-Serve 的分块预填充，只在草稿缓存扩容需要重算时把确认前缀拆成小块。每块仍可读取前面已生成的完整 KV，处理完前缀后再按预算裁剪。该对照保留单请求执行方式，研究能否减少重建阶段的峰值显存。达到相同预算所需的最终 KV 大小一致，较小的块也可能增加前向调用开销。[Sarathi-Serve（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)

从同一版本的项目根目录，在同一台 GPU 上依次运行。

```bash
python run_project.py --mode rebuild --suite configs/project_target_fp32.json --output results/rebuild_full
python run_project.py --mode rebuild --suite configs/project_target_fp32.json --rebuild-chunk-tokens 512 --output results/rebuild_512
python run_project.py --mode rebuild --suite configs/project_target_fp32.json --rebuild-chunk-tokens 1024 --output results/rebuild_1024
```

先检查每份 `rebuild_validation.json` 的 `complete`，再比较 `switch_trials` 中 `switch_action` 为 `rebuild` 的同一输入、预算方向和重复编号。用 `rebuild_prefill_chunks` 确认发生了分块，用 `switch_ms`、`switch_peak_allocated_bytes` 和 `switch_extra_allocated_bytes` 比较耗时、峰值和增量。专项验收沿用逐 token 比对和注入显存不足后的回退检查。套件也可直接设置 `rebuild_chunk_tokens`。运行标定和正式测量时使用同样的块大小，以保证成本表与执行方式一致。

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
| 6：重建切换 | `optimizer/cache.py` 的 `switch_budget` 与 `optimizer/generation.py` 的切换测量；裁剪、复用、重建、失败回退 | T4 专项验收逐 token 一致，保存每次切换耗时、阶段峰值和相对切换前的增量 |
| 7：正确性与复现 | `tests/`、正确性检查脚本；独立增加长输入、拒绝、EOS、长度上限用例 | 所有测试通过；固定环境下从空结果目录复跑；发现不一致保留输入和 token 现场 |
| 8：数据与实验执行 | `data/`、`configs/project.json`、实验队列与结果记录部分 | 扩展真实任务和长度覆盖；dev/test 不重复，不按 test 挑参数；记录运行环境、重复次数、未完成任务 |
| 9：性能分析 | `optimizer/report.py`；配对统计、逐输入波动、控制/重建开销与失败场景分析 | 生成 CSV/网页与原始记录索引；不把轮数减少等同加速；解释何时更快、何时更慢 |

共享文件按类或函数划分所有权；改公共接口先在 PR 中写明影响。每人在自己的分支工作，合并前跑测试；正式 GPU 计时按顺序排队，不同时运行九个人的实验。

## 输出与验收

- `results/final/manifest.json`：环境、配置、代码/数据指纹、模型配置哈希。
- `calibration.json`：开发集成本表、最佳固定 B、k 和逐次预算切换测量。
- `records/`：每次测量的输出 token、正确性、耗时、显存与逐轮决策。
- `summary.csv` / `summary.json`：吞吐、相对普通/最佳固定的加速比、接受率、重建次数、切换阶段峰值和逐轮草稿 KV 张量字节数。
- `per_prompt.json`：每个输入的重复耗时均值和标准差。
- `completion.json`：所有测试方法和重复是否完整。
- `report.html`：可直接用浏览器打开的结果表。

交付验收分两层：首先确保全部预期实验完成、token 一致、结果可复现；其次根据实测判断是否加速。加速比大于 1 才表示更快；应重点比较 joint 与最佳固定及内置动态，不能只挑比普通解码好的少数样例。

## 当前验证范围与限制

此前 T4 验证中，自定义完整缓存引擎通过了 17 个测试，3 个真实输入 × 2 个 k 的输出完全一致。稀疏缓存和重建的完整 GPU 验收仍待确认。本地依赖齐备时可运行小型 Qwen 张量测试。实际重建耗时和 CUDA 峰值以专项验收产物为准。

草稿 KV 缓存压缩的 `draft_kv_bytes` 是缓存 key/value 张量当前逻辑存储字节数；它不等于整卡峰值显存，也不含完整目标缓存。报告中的 `max_peak_GiB` 来自实验记录的 CUDA 峰值 allocated 显存。接受率按逐轮 accepted_tokens / candidate_tokens 汇总；候选数为零时不计算接受率。

默认 12 条数据是合成诊断输入，dev/test 内容分开但模板相同。它适合先得到完整实验闭环，不足以支撑跨任务普遍加速结论。正式作业应扩展独立来源输入、上下文长度与输出长度，并增加重复或多次独立运行。不要用 test 反复挑参数后仍称其为未见测试集。

当前只支持 Qwen2 架构、Transformers 4.51.3、batch=1、无 padding、贪心生成。目标模型始终使用完整缓存；草稿先完整预填充再裁剪，因此预填充和重建的峰值显存不保证降低。所有方法驻留两个模型，所以 ordinary 的显存不代表仅加载一个模型的最低显存。

正式耗时包含生成期间的 prefill、草稿、校验、调度与重建，不包含加载和分词。逐轮同步只用于开发集标定；正式测试不逐轮同步计时，但切换计时本身仍同步。现阶段不测 TTFT、能耗、并发或服务排队延迟。完整 Python 原型可能受 CPU 调度和同步限制，缓存更小也不保证更快。

新增代码改变后需重新标定和运行；归档原始结果并记录对应提交。共享给组员的是代码和实验记录，不上传模型、虚拟环境或账号凭据。平台缓存盘停止后会清理，结果应及时下载备份。

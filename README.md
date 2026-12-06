# 单 GPU 自适应投机解码项目

**精度对照更新：[独立目标 FP32 实验](docs/PRECISION_EXPERIMENT.md)**。开发集诊断中 FP16 为 50/54 逐 token 一致，目标 FP32 / 草稿 FP16 为 54/54；新增配置独立标定和测量，不代表 FP16 部署已获加速。

**组员开工入口：[START_HERE](docs/START_HERE.md)** · [模块接口提案](docs/interfaces.md) · [九人首批任务与认领](docs/FIRST_TASKS.md)

**集成交付入口：[运行说明与九人模块归属](docs/FINAL_GUIDE.md)**。包含草稿缓存裁剪、扩容重建、实测成本预测、B/k 联合控制、九种方案实验与结果报告。云端运行 `python run_project.py --mode all` 可一次完成验收和实验。

## 项目目标

联合调整草稿模型的历史 KV 缓存预算 B 和每轮草稿长度 k，在保持目标模型生成规则的前提下，研究是否能够降低真实生成耗时。核心开发内容是草稿缓存管理、预算重建、成本预测和在线联合调度。

## 当前进度

此前的自定义完整缓存引擎已经由组长在 T4 上验证，17 个测试通过，3 条输入 × 2 个 k 的输出与普通/内置解码完全一致。压缩与联合控制已经集成，完整策略的 GPU 验收和端到端性能对比仍待完成。

成员 6 已于 2026 年 12 月 6 日通过云端单 GPU 缓存切换专项验收。目标模型为 FP32，草稿模型为 FP16，36 次正常切换全部成功，长短输入的逐 token 比对和注入显存不足后的回退均通过。见 [专项验收摘要](docs/FINAL_GUIDE.md#单独验收成员-6)和[原始报告](https://chatgpt.com/library?file_id=libfile_0a7ad9326be081918e54599212427f03&account_id=personal)。

- 目标模型：Qwen2.5-1.5B-Instruct。
- 草稿模型：Qwen2.5-0.5B-Instruct。
- 原始 smoke 中两个模型均在同一张 Tesla T4 上使用 FP16。
- 已检查词表和特殊 token 编号一致。
- 原始 smoke 使用完整草稿缓存、最多 4 个候选；新实验配置在 `configs/project.json`。
- 用户提供的云端测试结果：3 个样例输出 token 一致；其中 2 个达到 128 token 上限。这是初步联调，不能代表所有边界情况均正确。
- 模型加载后已分配显存约 3.81 GiB；这不是生成期间峰值。

## 文件

| 文件 | 用途 |
| --- | --- |
| `baseline_smoke.py` | 目标模型普通 greedy 生成，保存输入输出 token |
| `speculative_smoke.py` | 运行三条输入，逐 token 比较普通与投机解码 |
| `requirements.txt` | 已验证环境中的核心依赖版本 |
| `results/` | 运行生成的结果，不提交到 Git，重要结果另行备份 |

## 模块化入口（已通过三个样例的云端回归）

组长已在云端运行提交 `4e8bb72` 对应的新入口：三个样例均与普通解码及重构前输入/输出记录一致。该结果来自组长提供的终端输出，尚不代表完整正确性或性能验收。

原始两份脚本保持不变，继续作为参照。新增模块：

- `engine/config.py`：读取和检查配置及测试输入。
- `engine/loading.py`：加载模型、检查分词器兼容性。
- `engine/generation.py`：统一输入准备、普通生成和完整缓存投机生成。
- `engine/comparison.py`：逐 token 比较及历史结果检查。
- `configs/baseline.json`：模型路径、精度、输出上限和草稿长度。
- `data/smoke_prompts.json`：原来的三个测试输入。
- `scripts/check_generation.py`：统一运行并保存结果。

从项目根目录运行本地检查，不需要模型或 GPU：

```bash
python -m unittest discover -s tests -v
python -m scripts.check_generation --help
```

将新文件同步到云端项目目录，在已激活的 `.venv` 中运行：

```bash
python -m scripts.check_generation --config configs/baseline.json --reference results/speculative_smoke.json --output results/check_generation.json
```

`--reference` 使用此前保存的原始结果，不要先重新运行旧脚本覆盖它。新入口检查两条生成路径是否一致，也检查输入与两条输出是否分别与历史记录一致。全部通过返回 0，有 token 差异返回 1，参数错误或运行异常返回非零。此入口不测量性能。

新成员没有历史结果时，可省略 `--reference`，但只能验证普通与投机路径之间的一致性，不能证明重构前后相同。结果包括配置、软件版本、GPU 型号、token 序列和首个差异位置。

提示词文件路径相对配置文件解析；当前模型路径为云端绝对路径。输出路径相对运行目录。当前配置固定单卡 FP16、SDPA、greedy、完整缓存；B 的压缩策略尚未接入。

## 开发和运行位置

本地代码目录：`C:\Users\28343\Desktop\llm-project`。

云端代码目录：`/root/bayes-tmp/llm-project`。

模型目录：`/root/bayes-tmp/models`，两个模型分别位于以模型名称命名的子目录。

本地编辑不会自动同步到云端。本地普通终端也不会自动使用云端 GPU。当前脚本含云端模型路径，应在云端运行。

## 云端运行

已验证环境：Ubuntu 22.04、Python 3.12.4、PyTorch 2.5.1+cu124、Transformers 4.51.3、Accelerate 1.6.0、Safetensors 0.5.3。

```bash
cd /root/bayes-tmp/llm-project
source .venv/bin/activate
python baseline_smoke.py
python speculative_smoke.py
```

现有环境已可用，不需要为运行这两个脚本重新安装依赖。`requirements.txt` 不包含所有间接依赖、驱动或下载工具；重建完整环境时需要另外保存云端 `python -m pip freeze` 和 GPU 环境信息。

所有模型从本地目录加载，测试时不需要连接 Hugging Face。模型权重、虚拟环境不上传到 Git。

成功条件：脚本完成，两个模型设备为 `cuda:0`，三个样例的 `token 完全一致` 均为 `True`。当前对照脚本遇到输出不一致时仍会保存记录并正常结束，因此不能仅用退出码判断正确性。

滑动窗口警告：Transformers 4.51.3 的 Qwen2 警告条件没有检查 `use_sliding_window` 开关。当前已核对目标模型配置为关闭；不要仅为消除提示而更换注意力实现。后续仍需完成长上下文正确性检查。

## 协作规则

1. 每个人使用自己的本地副本和分支，不共同编辑云端同一工作目录。
2. 推理引擎、缓存、基线、预测器、控制器、重建、验证、实验和测量模块分别由对应负责人维护。
3. 模块接口和日志字段共同约定；需要改接口时先与调用方确认。
4. 每次提交包含一项可检查的改动，并说明运行方式及测试结果。GPU 测试由小组安排时段。
5. 主分支保留可运行版本。共享仓库为 https://github.com/f1re-fly/single-gpu-llm-inference 。开发改动先保存在独立分支，云端验证后再合入主分支。本地尚未推送的提交不属于远程备份。
6. 平台提示停止任务后缓存盘可能在 4 天后清理，代码和重要结果须另行备份。

## 下一项开发任务

按 [开工说明](docs/START_HERE.md) 确认共同版本，填写 [首批任务](docs/FIRST_TASKS.md) 并对齐 [接口提案](docs/interfaces.md)。随后并行实现固定预算缓存及可靠计时，不把基础联调结果当成加速结论。

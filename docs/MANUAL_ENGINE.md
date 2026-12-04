# 自定义逐轮推理引擎：首版

原开发分支：`feature/manual-speculation`。组长已提供云端结果：17 个测试通过，真实 Qwen 的 3 条输入 × 2 个 k 检查全部通过。本页描述完整缓存引擎；新增压缩与联合调度见 [FINAL_GUIDE](FINAL_GUIDE.md)，新增部分仍待云端验收，不代表已实现加速。

## 为什么先做这个模块

联合调度是研究核心；逐轮引擎是接入它的基础。原来的 `target.generate(assistant_model=...)` 将候选生成、验证和回退隐藏在库内，不能直接让我们的控制器每轮调整预算。

本实现显式控制每轮：草稿生成 → 目标验证 → 提交合法前缀及纠正/额外 token → 回退未接受缓存 → 下一轮。

## 文件和边界

- `engine/speculation.py`：纯 Python 循环、提交选择与逐轮记录，不依赖 GPU 包。
- `engine/full_cache_session.py`：Transformers DynamicCache 适配器，读取模型生成配置，保留重复惩罚及多个 EOS。
- `scripts/check_manual_generation.py`：同输入比较普通、库内投机、自定义投机三条路径。
- `tests/test_speculation.py`：强制拒绝/接受/EOS/长度边界与带历史依赖的模拟模型测试。
- `tests/test_tensor_session.py`：小型随机 Qwen 的真实张量与缓存检查，无须下载权重；本地没有 PyTorch 时跳过，在云端执行。

当前仅支持 batch=1、无 padding、完整缓存、固定 k 和无采样 greedy。不支持的生成约束会拒绝运行，而不是静默忽略。目标模型官方配置的 repetition_penalty=1.1 也参与每个位置的决策。

## Cache session 接口（已实现）

| 接口 | 含义 |
| --- | --- |
| `predict(prefix)` | 处理尚未缓存的确认前缀，返回下一候选 token |
| `verify(prefix, candidates)` | 目标一次前向返回候选各位置及额外位置的 greedy 预测 |
| `crop(length)` | 回退到已处理前缀长度，丢弃错误候选 KV |
| `cached_length` | 已实际计算的 KV 长度，不等同于已确认文本长度 |

当前缓存是连续前缀，因此通过长度找到待计算 token。全部候选接受后，草稿缓存可能比目标缓存少一个位置；下一轮会补算所有尚未处理的确认 token，不能只无条件输入最后一个 token。

**稀疏缓存必须区分逻辑位置和物理保留数。** 不能直接把裁剪后的 `get_seq_length()` 用作完整序列切片偏移。当前集成循环位于 `optimizer/generation.py`，已调用策略和预算切换接口；本页的 `run_speculative` 仍是固定 k、完整缓存参照路径。

## 任务一：统一生成入口与接入边界

`engine.generation.generate_request(runtime, inputs, config, *, mode="ordinary", policy=None, profile=False, sinks=4, selector=None)`
提供四种路径：`ordinary` 普通解码、`builtin` 内置投机、`manual` 自定义完整缓存、`adaptive` 自定义缓存与策略集成。
adaptive 必须传入 policy；其他路径不接收 policy。已有低层入口保留，供实验代码继续使用。

统一返回字典包含 `text`、`token_ids`、`rounds`、`stop_reason` 和 `mode`。
text 使用 tokenizer 解码并隐藏特殊 token，token_ids 保留实际输出（包括 EOS）。普通及内置路径的 rounds 为空，因为库内没有公开本项目所需的逐轮事件；不能将空列表解释为零轮生成。
自定义路径记录候选、接受和输出数量及 token，目标缓存长度；集成路径还记录预算、决策原因和切换结果。缓存维护、策略和切换的内部算法继续由对应模块负责。

每轮边界：读取已确认前缀 → 策略决策及预算切换 → 草稿候选 → 目标验证 → 提交 → 回退 → 草稿裁剪 → 记录事件。
最后输出的 token 可以尚未计算 KV；下轮须补算缺失的确认前缀。目标模型始终保留完整历史，草稿的物理保留数不能用来推导目标回退位置。

本地补充测试覆盖连续零接受后的缓存内容、草稿 EOS 被目标拒绝后的继续生成、统一入口路由与事件保留。它们用于验证控制流，不替代真实模型测试。

### 待执行的真实模型验收

在配置模型路径和 GPU 环境后运行，FP16 和目标 FP32 的记录分别保存：

```bash
python -m unittest discover -s tests -v
python -m scripts.check_manual_generation --config configs/baseline.json --k 1 4 8 --output results/task1_fp16.json
python -m scripts.check_manual_generation --config configs/target_fp32.json --k 1 4 8 --output results/task1_target_fp32.json
```

检查结果文件的 status、每个样例的 first_differences、输入输出 token 和 rounds；有差异保存现场，不按语义相似判通过。还需用长输入、短输出上限和自然 EOS 样例补充验证。集成缓存与切换的 GPU 验收按 FINAL_GUIDE 单独执行。记录代码提交、环境、精度与配置，不能把本地跳过的张量测试记作通过。

## 云端检查

从项目根目录、已激活 `.venv` 的终端执行：

```bash
python -m unittest discover -s tests -v
python -m scripts.check_manual_generation --k 1 4
```

第二条命令运行三个已有输入、两种 k，共 6 个配置样例。输出写入 `results/manual_generation.json`，包含实际 token、首个差异、停止原因以及逐轮候选/接受/输出数与缓存长度。所有比较一致返回 0，存在差异返回 1，异常保存已完成记录并抛出。

真实模型 FP16 多位置验证与逐 token 前向可能存在数值差异。出现不一致时保留记录，定位首个差异、位置和分数；不能因为输出语义类似就算通过，也不应立即断言一定是缓存错误。

## 这版尚不能用于性能结论

为便于验证，代码包含 Python 前缀一致性检查、逐位置重复惩罚处理和 CPU token 转移。它复用 KV，但这些额外开销需要后续测量和优化。没有性能测试就不能宣称比内置实现快。

先通过云端正确性检查，再接固定预算缓存、每轮 k 选择和真实预算切换。正式测速继续保留已验证的库内投机策略作为强对照。

实现依据：[Transformers 4.51.3 DynamicCache](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/cache_utils.py)、[Qwen 目标模型生成配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/generation_config.json)。

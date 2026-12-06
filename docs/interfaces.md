# 模块接口约定 v0.1

> 历史设计提案。当前可调用实现见 `optimizer/cache.py`、`optimizer/policy.py`、`optimizer/generation.py`；旧提案中的接口名称不保证已按原名实现。运行说明见 [FINAL_GUIDE](FINAL_GUIDE.md)。

状态：供全组对齐的提案。下文明确区分现有函数和拟实现接口；未实现的接口不能直接调用。第一批开发优先按这些语义提供模拟实现或独立测试，再接入主流程。

## 1. 现有可运行接口

| 位置与函数 | 输入 | 输出 |
| --- | --- | --- |
| `engine.config.load_config(path)` | 配置 JSON 路径 | `InferenceConfig` 和提示词列表 |
| `engine.loading.load_runtime(config)` | 配置 | `Runtime(tokenizer, target, draft, device)`；两个模型同卡 |
| `engine.generation.prepare_inputs(runtime, prompt)` | 运行对象和原始文本 | GPU 上的 token 输入及 attention mask |
| `generate_ordinary(runtime, inputs, config)` | 同上和配置 | 新生成 token ID 列表，不含 prompt |
| `generate_assisted(runtime, inputs, config)` | 同上和配置 | 完整缓存、固定 k 的内置投机生成 token ID 列表 |
| `engine.comparison.first_difference(expected, actual)` | 两个 token 列表 | 首个差异的零基位置，完全相同返回 `None` |

配置当前没有 B 字段。`num_assistant_tokens` 对应 k，EOS 和剩余输出长度可能使实际候选数少于 k。新增优化配置时扩展配置读取器并补测试；不能只在 JSON 中加字段就假设算法生效。

现有 `generate()` 只暴露完整请求，不暴露每一轮。成员 1 负责下一步建立逐轮集成入口，保持现有内置实现作为对照。

## 2. 全组统一的语义

- 一个请求、batch size 1、单张 GPU、greedy 解码；目标模型始终保留完整历史。
- `B`：每层草稿历史缓存保留位置数上限；`None` 表示完整历史。不是总显存上限。候选临时位置、重建副本另计。
- `k`：本轮允许生成的草稿 token 数上限，正整数。实际候选数由 EOS、剩余输出上限等限制。
- `confirmed_token_ids`：完整输入加已确认输出的 token 序列；不能从稀疏缓存反推全部历史。
- `logical_position`：token 在完整序列中的原始零基位置；裁剪后不重新连续编号。
- 已确认 token 可能尚未全部计算进 KV：必须分别记录已确认文本、已处理位置和仍待处理 token。
- 每轮实际输出数包含接受的候选及纠正/额外 token，遵守 EOS 与长度上限；不等于接受的候选数。
- 时间单位统一毫秒，显存统一字节；图表展示时再换单位。缺失测量写 `null`，不冒充零。

## 3. 策略与预测接口（拟实现）

`Policy.decide(state) -> Decision`，成员 3 的对照策略与成员 5 的联合策略共用。

`state` 至少包含：`request_id`、`round_index`、`context_tokens`、`generated_tokens`、`remaining_token_budget`、`current_B`、`current_k`、`past_rounds`。

- `context_tokens` 是当前完整确认序列长度，包含 prompt。
- `remaining_token_budget` 是用户设定的输出上限减已生成数，不是未来真实输出长度。
- `past_rounds` 仅含已经完成的轮次统计：候选数、接受数、实际输出数、执行配置及耗时。
- `Decision` 包含 `B`、`k`、`reason`。调度器不持有或修改缓存张量。

`Predictor.estimate(state, candidates) -> list[Estimate]` 由成员 4 提供：每项对应一个 `(B, k)`，返回 `feasible`、`round_ms`、`expected_emitted_tokens`、`switch_ms`、`reason`。缺少数据时给出缺失标志及回退原因，不伪造高置信度结果。

`round_ms` 含草稿、验证与正常维护，排除单列的切换成本；控制/预测开销单独测量。单位输出成本以预计或累计实际输出数计算，避免按接受率直接排序。成员 5 负责决定未来收益估计区间，不能使用测试样本真实剩余长度。

候选列表和资源约束由配置指定。第一版先返回固定配置，再接入查表预测；未接通重建时不能宣称支持请求内动态 B。

## 4. 缓存接口（拟实现，成员 2）

建议采用显式事务，避免候选生成提前淘汰回退后需要的历史：

| 方法 | 语义 |
| --- | --- |
| `inspect()` | 返回有效历史位置、已处理的逻辑位置、临时候选数、B、逻辑 KV 字节数和实际存储字节数 |
| `begin_round()` | 保存回退所需元数据，创建候选事务 |
| `append_candidate(kv, positions)` | 暂存真实计算的候选 KV，保留原始位置 |
| `finish_round(accepted_positions)` | 仅保留属于接受前缀的候选 KV，丢弃其余候选；此时暂不裁剪新历史 |
| `append_confirmed(kv, positions)` | 加入引擎之后实际计算得到的纠正/额外 token KV，不能凭空制造缓存 |
| `prune(B)` | 在确认边界执行固定预算裁剪；失败显式报错 |
| `new_container(...)` / `replace(...)` | 为成员 6 提供新建和安全替换操作 |

元数据不能把尚未处理的 token 算成已有缓存。容器采用何种张量布局由成员 2 决定，但调用方不直接修改其内部列表或长度。初版保留开头少量位置加最近历史，保留数量配置公开。

精确提交顺序由成员 1、2 在首个集成样例中确认：大模型验证 → 提交合法输出 → 回退草稿候选 → 补算尚未处理的确认 token → 裁剪历史。序列结束时不必为不再使用的输出额外补算。任何裁剪必须保持逻辑位置与因果可见关系。

## 5. 重建接口（已实现，成员 6）

`optimizer.cache.switch_budget(session, confirmed, budget)` 返回生效的缓存对象及是否重建。只在确认边界调用，缓存中的已处理 token 必须匹配确认前缀，并且至少留一个 token 待处理。预算降低时按需裁剪。扩大时，保留位置覆盖所有已处理 token 就复用缓存。需要重建时，先核对新缓存的确认前缀和原始位置，再返回新对象。

`optimizer.generation.measure_budget_switch(..., measure_memory=True)` 返回生效缓存和测量记录。显存不足时保留旧缓存，`switch_success` 为 false。其余异常传播给调用方。`switch_action` 区分只改预算、裁剪和重建。CUDA 下额外记录 `switch_before_allocated_bytes`、`switch_peak_allocated_bytes` 和 `switch_extra_allocated_bytes`。生成循环也记录实际生效的 `applied_B`。

`optimizer.policy.CostTable.switch_cost(context, old, new, action=...)` 根据上下文长度和切换类型查已测耗时。缺少该类型的记录时返回 `None`。仅用开发集标定。

## 6. 主流程的调用顺序（拟实现，成员 1）

1. 准备输入，建立目标和草稿状态；为请求分配 ID。
2. 将已知状态交给策略，验证 B、k 和资源约束。
3. 在安全边界执行必要的预算切换；失败按策略维持有效旧状态或终止。
4. 草稿模型生成最多 k 个候选，目标模型验证；只提交连续合法前缀及允许的纠正/额外输出。
5. 按缓存协议回退、补算、裁剪，处理 EOS 和输出上限。
6. 产生本轮记录，再更新策略可以看到的历史。

采样算法、多个并发请求、多 GPU 和目标缓存压缩不属于第一版范围。

## 7. 数据、日志与测量（拟实现，成员 7、8、9）

成员 7 提供请求：`sample_id`、`prompt`、`task`、`split`、`source`。数据来源、截断规则和长度分组可追溯；当前三个字符串样例仍作为 smoke 输入，后续新增数据适配器，不静默改变旧格式。

每次独立运行：`run_id`、代码提交号、配置、模型与分词器版本/校验信息、环境、随机种子（如使用）、测量模式。每条请求记录输入/输出 token 数、结束原因（EOS / 长度上限 / 错误）、完整生成耗时及全过程峰值。原始 token 序列单独保存供正确性检查。

逐轮日志至少包含：

| 字段 | 含义 |
| --- | --- |
| `run_id, sample_id, round_index` | 唯一关联到一次运行的一轮 |
| `requested_B, applied_B, k, candidate_tokens` | 期望预算、实际预算、候选上限、实际候选数 |
| `accepted_tokens, emitted_tokens` | 接受的候选数与本轮实际提交数 |
| `control_ms, switch_ms, draft_ms, verify_ms, maintenance_ms` | 对应阶段耗时；分阶段详细值只在诊断模式记录 |
| `draft_kv_bytes, allocated_bytes, reserved_bytes, peak_allocated_bytes` | 逻辑缓存、分配/保留显存与峰值，不能互相替代 |
| `switch_success, decision_reason, status, error` | 真实执行状态，不丢失失败样本 |

成员 9 实现测量原语；成员 8 调用它们调度和统计实验。正式耗时用 GPU 完成同步包围生成区间，包含 prefill、所有轮次、控制与切换，排除模型加载、文本分词和结果落盘，并明确命名为 `generation_ms`。如果需要用户端到端耗时，应另设覆盖分词等工作的计时字段。解码阶段测速单列，不能将整段生成时间命名为 decode 时间。

诊断模式可增加阶段同步；正式测速不混入逐阶段同步开销。阶段区间互斥，重建不能在 switch 和 maintenance 中重复计费；不要强求 GPU 事件时间之和等于 CPU 墙钟时间。正式测量先预热、交替次序、独占 GPU，主要配置至少重复三次，记录全部结果。

## 8. 变更与交接

提出接口变更时写明提供方、调用方、字段/语义变化、受影响测试。更新本文并给出最小示例。每个模块有一个主要负责人，接口审阅由调用方参与。

本文件不是已经实现的 API 文档；接口真正接入后，将对应章节改为“已实现”，补上源码路径和运行测试命令。

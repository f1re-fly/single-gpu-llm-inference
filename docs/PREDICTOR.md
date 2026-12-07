# 成员 4 交付：运行成本预测器

对应任务文档第 3 页「运行成本预测器」，以及 [FINAL_GUIDE](FINAL_GUIDE.md) 第 4 行
「`optimizer/policy.py` 的 CostTable；开发集标定和独立预测误差分析」。

本模块**不重写**已有的 `CostTable`，而是在它之上补三条缺失能力：预测「一轮耗时 + 实际输出数」、
提供可解释的回退阶梯、给出留出集上的误差与排序评估。

## 一句话现状

代码、测试、评估工具已完成并跑通；**真实 GPU 标定数据尚未到手**，因此本文所有误差数字都
来自合成日志，只证明管道可用，**不能作为实验结果引用**。

## 快速开始

```bash
# 1. 只有 Python 就够，不需要 torch / GPU
python -m unittest tests.test_predictor tests.test_validate_predictor -v

# 2. 生成明确标注的合成标定日志（仅流程验证）
python -m scripts.make_mock_calibration --output artifacts/mock --seed 0

# 3. 拟合 + 留出集评估，产出报告与错选样例
python -m scripts.validate_predictor \
    --records artifacts/mock/records/calibration \
    --switches artifacts/mock/switch_trials.json \
    --output artifacts/mock/predictor
```

真实数据到手后，把 `--records` 指向 `results/<run>/records/calibration/`
（`results/` 不入库，需向组长索取），`--switches` 指向同一批原始切换试验即可，命令不变。

产物：

| 文件 | 内容 |
| --- | --- |
| `predictor-validation.json` | 划分、误差、排序、切换代价、预测开销与数据来源 |
| `predictor-table.json` | 拟合出的成本表，可直接交给调度器 |
| `predictor-wrong-choices.csv` | 预测排序与实测排序不一致的分组（无误判时不会生成） |

## 交付物

| 文件 | 作用 |
| --- | --- |
| `optimizer/predictor.py` | `Estimate`、`CostPredictor`、`split_requests`、`assert_disjoint` |
| `scripts/validate_predictor.py` | 留出集误差、候选排序、切换代价、预测自身开销、错选分析 |
| `scripts/make_mock_calibration.py` | 合成标定日志（每条记录带 `synthetic: true`） |
| `tests/test_predictor.py` | 29 项：拟合、回退阶梯、钳制、划分、与 `Policy` 的兼容 |
| `tests/test_validate_predictor.py` | 9 项：误差指标、排序一致性、错选与 regret 上报 |

## 接口

`predictor.predict(state, candidates) -> list[Estimate]`，与
[interfaces.md](interfaces.md) 第 3 节一致。`state` 只用决策时已知的字段：
`context_tokens`、`B`、`k`、`remaining`（**用户设定上限减已生成数，不是未来真实剩余长度**）、
`round_index`、可选的 `switch_action`。

```python
Estimate(
    B, k,                      # 候选配置
    feasible,                  # 这张表能不能给这个候选打分
    round_ms,                  # 一轮的解码成本（含草稿、验证、常规维护）
    expected_emitted_tokens,   # 这一轮预计实际输出多少 token
    switch_ms,                 # 从当前 B 切过去的成本；None 表示没测过
    unit_ms,                   # 每输出 token 的耗时，调度器应据此排序
    reason,                    # 人可读的依据，含回退与钳制说明
    fallback,                  # 命中了哪一级回退
    samples,                   # 支撑这条估计的实测轮数
)
```

`rank(state, candidates)` 按 `unit_ms` 升序返回，无法打分的候选排在最后而不是被丢弃。

### 与旧 `CostTable` 的关系

`CostPredictor` 是 `CostTable` 的超集，保留同名方法，所以 **`Policy` 不用改一行**就能直接使用：

```python
Policy("dynamic_k", 128, 2, [128], [2, 4], predictor)   # 直接传
```

`fit()` / `to_dict()` / `estimate()` / `switch_cost()` 签名保持兼容，`calibration.json`
新旧两种解析方式都能读。`switch_cost()` 额外接受 `action=` 关键字，与
`feature/cache-rebuild` 分支的缩容/扩容区分对齐，两边的改动可以共存。

## 回退阶梯（这一条是任务文档明确要求的）

未测过的配置**不会被假装成便宜的**，这是整个模块最重要的不变量：

| 级别 | 条件 | 行为 |
| --- | --- | --- |
| `exact` | `(B, k)` 在该上下文桶有实测 | 直接给出估计 |
| `nearest-bucket` | 有 `(B, k)`，但没测过这个上下文长度 | 取最近桶，`reason` 标明距离 |
| `rate-only-missing-emitted-count` | 旧版成本表只有 `ms_per_token` | 只报单位成本，`round_ms` 留 `None`，不编造轮长 |
| `unmeasured-config` | `(B, k)` 完全没测过 | `feasible=False`，数值全为 `None` |

切换代价同理：`old == new` 返回 `0.0`；两侧都没测过时返回 `None`，**绝不当成 0**，
调度器因此不会为了「免费扩容」而误切换。

此外把预计输出数按 `min(remaining, min(k, remaining) + 1)` 钳制——上界来自
`engine/speculation.py::select_commit` 的真实规则，不是拍脑袋的常数；发生钳制时 `reason`
会写明钳制前后的数值。

## 请求级划分

`split_requests(records, holdout=0.34, seed=0)`：

- 按 **请求 id** 划分，同一请求的所有轮次只会落在一侧，相邻轮次不会既当训练又当验证；
- 用 `blake2b(seed:id)` 决定归属，与输入顺序无关，同样输入永远得到同样划分；
- 返回前按 id 排序，结果可复现；
- `assert_disjoint()` 会在拟合前拦截任何泄漏。

拟合入口自身也拒绝 `split != "dev"` 的记录，测试集进不了成本表。

## 验收对照

| 任务文档要求 | 交付 |
| --- | --- |
| 从开发集日志构建状态与候选对应的样本 | `CostPredictor.fit`，按 `(B, k, 上下文桶)` 聚合 |
| 预测一轮耗时**及实际输出数** | `round_ms` + `expected_emitted_tokens` 两个量都给出 |
| 按请求划分校准与验证，防相邻轮泄漏 | `split_requests` / `assert_disjoint` |
| 查表或小型回归 | 查表（沿用了组里已有的查表思路，降低引入风险） |
| 草稿、验证、维护、重建代价纳入估计 | `clean_decode_ms` 从 `round_ms` 中扣除 `switch_ms` 与 `control_ms`；重建代价由 `switch_cost` 单列 |
| 稀疏数据与未见配置有明确回退 | 上表四级阶梯 |
| 验证候选排序与误差 | `ranking()`：top-1 一致率、平均 regret、Spearman |
| 测量预测自身开销 | `overhead()`：均值、P95、相对轮长占比 |
| 分析选错样例 | `predictor-wrong-choices.csv` |
| 只用决策时已知信息 | 只用 `context_tokens` / `B` / `k` / `remaining` |

## 合成数据上的流程验证结果

**以下是合成日志的结果，仅用于确认管道能跑通，不是实测结论，不得引用为实验结果。**

数据：8 个合成请求 × B∈{128,512} × k∈{2,4} = 32 份逐轮记录，共 376 个可评分轮次；
按 `holdout=0.34, seed=0` 划出 5 个请求拟合、3 个请求留出。

| 指标 | 值 | 解读 |
| --- | --- | --- |
| 留出覆盖率 | 100% | 每个留出轮次都能给出估计 |
| 轮耗时 MAE | 0.72 ms | — |
| 轮耗时 MAPE | 11.0% | — |
| 输出数 MAPE | 55.2% | 单轮输出数只有 1–5，均值预测偏差大，属预期 |
| 排序 top-1 一致率 | 100%（3 组） | 合成世界差异太明显，不足以体现难度 |
| 平均 Spearman | 0.87 | — |
| 平均 regret | 1.00 | 选中即最优 |
| 切换代价 MAE / MAPE | 0.27 ms / 16.7% | 扩容重算的误差明显大于缩容裁剪 |
| 预测开销 | 约 50–100 µs / 次（4 个候选），P95 约 130–150 µs | 同一台机器重复运行波动大，见下 |

预测开销的绝对值是这个模块真实的 CPU 成本，与日志内容无关；`overhead_pct_of_round`
（本次约 1%）只是相对合成轮长的比值，换成真实轮长后必须重算。

为降低开销，`CostPredictor` 在构造时建立了 `(B, k)` 与 `(old, new)` 索引，单行分组跳过
`statistics.median` 排序。这两处是必要的工程改动——线性扫描会随成本表增大而退化——
但本机计时噪声很大（同样代码 5 次运行均值在 68–96 µs 之间），**不能据此声称精确的降幅**。
要判断真实开销，应在测量机器上空载重复测量，而不是引用这两个数字。

## 已知限制

1. **没有真实数据。** 上面每个数字都来自合成日志。真实误差、真实排序一致性目前未知。
2. **上下文桶粒度粗。** 沿用 `optimizer/policy.py::bucket` 的 `bit_length` 分桶，
   context 300 与 500 落在同一桶。改细会同时影响 `feature/cache-rebuild` 的切换标定
   与已有 `calibration.json`，属于跨模块变更，因此没在本次单方面改动。
3. **排序评估的分组口径。** 每个 `(B,k)` 是两次独立运行，在同一个上下文桶内比较速率，
   是在有限数据下的近似；组数太少（本次仅 3 组）时不具统计意义。
4. **尚未接入主流程。** 见下一节。

## 接入主流程：等 `feature/cache-rebuild` 合并后再做

把 `optimizer/experiments.py` 换成新预测器只需三行：

```diff
-from optimizer.policy import CostTable, Policy, bucket
+from optimizer.policy import CostTable, Policy, bucket
+from optimizer.predictor import CostPredictor
...
-        self.table = CostTable.fit(measurements, switches, {"fingerprint": self.identity, "fit_split": "dev"})
+        self.table = CostPredictor.fit(measurements, switches, {"fingerprint": self.identity, "fit_split": "dev"})
...
-        self.table = CostTable(**table)
+        self.table = CostPredictor(**table)
```

**本次故意没有改**，原因是 `origin/feature/cache-rebuild`（成员 6）正在重写
`optimizer/experiments.py` 的 `calibrate()` 与切换标定路径，也改了 `optimizer/policy.py`
的 `switch_cost` 签名。现在改这三行，等对方合并时必然冲突。新模块与当前主分支完全兼容，
等那个分支进 `main` 之后再落这三行，是成本最低的顺序。

## 拿到真实 GPU 标定数据后的三件事

1. 用真实 `records/calibration/` 重跑第 3 条命令，把 `data_source` 变成 `measured` 的那份报告
   替换掉本文的合成表格。
2. 如果覆盖率明显低于 100%（很多 `(B,k)` 没测过），说明标定预算应该向「配置覆盖」倾斜，
   而不是继续加重复次数——这是本项目里预测器能否起作用的前提。
3. 若排序 top-1 一致率低，先看 `predictor-wrong-choices.csv` 里的 `regret`：
   regret 接近 1 说明选错但没有代价，可以接受；regret 明显大于 1 才需要改模型。

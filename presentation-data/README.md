# 单卡 LLM 推理实验 · 汇报数据

单卡 Tesla T4，目标模型 Qwen2.5-1.5B-Instruct，使用草稿模型的实验搭配 Qwen2.5-0.5B-Instruct。服务实验使用 vLLM 0.8.5。不同实验的负载和精度设置有差异，加速比只在同一实验内比较。

| PPT 要回答的问题 | 推荐用图及文件 | 实测结论 |
|---|---|---|
| 用户什么时候能更快收到回复？ | 用 [prefix-chart.csv](prefix-chart.csv) 做两张分组柱状图，分别比较端到端延迟和首 token 延迟。时间单位均为毫秒，越低越好。 | 启用 vLLM 内置前缀缓存后，24 对共享前缀后续请求的首 token 平均等待从 647 ms 降到 59 ms，端到端从 906 ms 降到 313 ms。 |
| 首次请求的代价算进去了吗？ | 同一表中同时展示首次、后续、一次性三组，将整体单独标注。 | 首次请求平均从 907 ms 增至 1603 ms，一次性请求从 931 ms 增至 1298 ms。本负载有 24/36 对后续请求，整体端到端从 909 ms 降到 709 ms，36/36 对输出一致。 |
| 自研策略解决了什么？ | 用 [adaptive-summary.json](adaptive-summary.json) 的 test 部分画各策略平均延迟。结合 [query-cache-v2-18题对照.csv](query-cache-v2-18题对照.csv) 看保留的历史信息与验证轮数。 | 草稿 KV 选择与路由已接入服务。四种负载桶的校准均选普通路径。测试中自适应策略 16/16 一致，平均 1.485 s，接近基线 1.477 s。固定 query 策略为 2.109 s。 |
| 自研服务与原生实现的结果是否一致？ | [public-http-task-comparison.csv](public-http-task-comparison.csv) 分任务和并发数，[replay-summary.json](replay-summary.json) 记录差异样例重放。 | 公开任务上原生与项目投机路径 144/144 对一致。长输入实验普通与项目路径 188/192 对一致。对差异案例重放，原生与项目路径 4/4 对一致。 |

### 数字怎么引用

加速比为普通路径平均耗时除以优化路径平均耗时。1.28× 对应本负载端到端耗时下降约 22%。11.00× 仅对应共享前缀后续请求的首 token 延迟。前缀实验采用两轮相反运行顺序，后续请求端到端加速比分别为 2.87× 和 2.91×。服务输出一致指比较生成文本、token 数和结束原因。上述数值描述本次测量，未估计对其他负载的置信区间。

### 文件索引

- 前缀复用的逐对数据在 [prefix-speed-verified-pairs.csv](prefix-speed-verified-pairs.csv)，分轮统计在 [prefix-summary.csv](prefix-summary.csv)。
- 投机解码服务的短请求吞吐量、P50 和 P95 延迟在 [vllm-http-benchmark-summary.csv](vllm-http-benchmark-summary.csv)，按输入长度、输出长度与并发分组的结果在 [vllm-long-http-verified.csv](vllm-long-http-verified.csv)。
- 自研 KV 策略的分轮结果在 [adaptive-kv-verified-blocks.csv](adaptive-kv-verified-blocks.csv)。早期离线实验见 [query-summary.csv](query-summary.csv) 和 [extended-summary.csv](extended-summary.csv)。
- [sources.csv](sources.csv) 列出八份直接从实验 ZIP 提取的汇总、原始包名和 SHA-256，便于复核。

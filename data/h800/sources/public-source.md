# 公开输入与出处

以下为 [原项目数据目录](https://github.com/f1re-fly/single-gpu-llm-inference/tree/cc25ec3/data) 中 24 条公开样本的说明。文件名与重建命令均指原项目。试跑包中的 mixed 另含 16 条原创题目。

`project_prompts.jsonl` 是现有的中文合成诊断集。`public_workload.jsonl` 有 24 条英文提示词，每个划分各含 4 条文档检索、4 条文档摘要和 4 条 Python 函数补全。项目的 dev 用于标定，test 用于锁定配置后的验收。SQuAD 的文章和 HumanEval 的题目在两个划分间各自互斥。

`input_band` 按 Qwen2.5-1.5B-Instruct 的 [分词器修订 `989aa79`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) 划分，计入项目实际使用的聊天模板。短输入少于 128 token，中等输入为 128 至 512，长输入超过 512。检索和摘要覆盖短、长两档，代码补全覆盖短、中两档。实际输入和输出 token 数由每次运行记录。

## 来源与复现

- 文档来自 Wikipedia 贡献者经 SQuAD 2.0 发布的段落和问题。项目 dev 选自 SQuAD `train`，项目 test 选自 SQuAD `dev`。适配包括选择并连接段落、添加检索或摘要指令。`source` 记录文章、从零开始的段落索引以及检索题 ID。相关材料按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分发。 [SQuAD 官方数据说明](https://rajpurkar.github.io/SQuAD-explorer/)
- 代码补全来自 OpenAI HumanEval，保留函数签名、题面和示例，并添加输出指令。`source.task_id` 对应原始题号。随附 [MIT 许可](HumanEval-LICENSE.txt)。 [HumanEval 源码与数据](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf/data)

重新生成时，把 [SQuAD train](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json)、[SQuAD dev](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) 和 [HumanEval.jsonl.gz](https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) 放进同一个目录并保留原文件名。从仓库根目录执行下列命令。脚本会核对输入 SHA-256。

```bash
python -m scripts.build_public_workload --sources path/to/sources
```

该负载用于测量公开样本上的输出一致性与生成耗时。对照基准是同精度的普通贪心解码。任务准确率、跨语言和跨领域泛化需要各自的评估。

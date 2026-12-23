# 质量控制

从输出目录的 `summary.json` 开始。分别报告输入错误、生成数、提交数和各状态的题量。按输入查 `inputs[].status` 和错误原因，按题查 `candidates.jsonl` 及 `items/<id>/tasks/<task_id>.json`。

## 判断哪些题可进入复核

| 状态 | 如何处理 |
| --- | --- |
| `draft` | 未做视觉盲答。检查是否为合成标注、未提供可读原片或关闭了核验。 |
| `review` | 自动筛查通过。回看原片，逐项检查事实、首次出现时间、答案唯一性和干扰项，区分自动提取与人工校对。 |
| `rejected` | 查看初筛或复测失败原因。保留记录，不导出该题的任务包。 |

`by_status` 只统计成功处理的输入所产出的题目记录。输入错误另计在 `errors`。画面排序另看 `initial_passes`、`confirmation_passes` 与 `source_review`，两轮通过后仍待复核。字段 `certified_evidence_spans` 表示建议证据区间，训练去向保留 `unrouted`。

## 检查导出和回放

- 给作答者提供任务包的 `instruction.md` 与 `environment/workspace/`。隔离含答案的候选记录、`tests/` 和 `solution/`。原片单独只读挂载。
- `oracle_dry_run=passed` 表示用已知解跑通打包脚本，格式、答案、时间区间匹配与可见性检查均通过。模拟回看无法验证原片内容。
- 保留原始输入、配置、代码、提示词、输出目录和模型参数，原命令追加 `--replay`，检查退出码和 `replay.json` 中的错误。回放复用已记录的响应，不会发起新模型请求。

[任务包自检](../../runtime/export/export.py) · [运行与回放](../../docs/guide.md) · [返回能力指南](../README.md)

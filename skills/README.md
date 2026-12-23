# 能力指南

从一次运行留下的文件定位问题。下表按数据流排列，文件路径相对于输出目录中的 `items/<id>/`。这些文档供开发和复核时查阅，Python 工作流可独立运行。

| 要查的问题 | 先看哪份记录 | 指南 |
| --- | --- | --- |
| 画面里有哪些可见事实？ | `annotation.json`、`frames/` | [视频理解](video_understanding/SKILL.md) |
| 哪些片段属于同一事件？ | `graph.json` | [事件建图](graph_construction/SKILL.md) |
| 题型、答案与证据从哪里来？ | `control.json`、`tasks/<task_id>.json` | [问题生成](question_generation/SKILL.md) |
| 去掉一段画面后还能答对吗？ | 题目记录中的 `causal_audit`、可选的 `confirmation` | [证据核验](evidence_verification/SKILL.md) |
| 哪些题待复核，哪些输入失败了？ | 输出目录下的 `summary.json` 和 `candidates.jsonl` | [质量控制](quality_control/SKILL.md) |

第一次运行可从[离线示例](../docs/quickstart.md)开始。选择或扩展控制方式见[架构说明](../docs/architecture.md)和[注册流程](../docs/registration.md)。模型收到的具体指令见[提示词目录](../prompts/README.md)。

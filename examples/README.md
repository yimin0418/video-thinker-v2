# 离线出题示例

[输入清单](seeds_manifest.jsonl)只引用一份[虚构的篮球训练标注](annotations/relations_fixture.json)。标注包含十段描述和对应的结构化观测。用 Python 3.9 及以上版本在仓库根目录运行，无需视频、模型或 API 密钥。

```bash
python3 -m workflows.synthesis --manifest examples/seeds_manifest.jsonl --out-dir artifacts/synthesis/example
python3 -m workflows.synthesis --manifest examples/seeds_manifest.jsonl --out-dir artifacts/synthesis/example --replay
```

第一条命令生成五道草稿和五个完整的 Harbor 任务包，第二条命令回放并核对结果。查看 `artifacts/synthesis/example/summary.json`，应有 `by_status.draft = 5`、`model_requests = 0` 和 `errors = 0`。每个任务包都用预设答案和模拟的片段查看记录运行一次评分程序。这项自检不涉及真实画面、模型表现或容器部署。

## 对照输入和输出

- [五类题目的候选记录](questions/candidates.jsonl)与运行输出的 `candidates.jsonl` 对应，仅省略随输入绝对路径和代码版本变化的 `package` 字段。每行含答案、推导理由和建议证据区间，应与盲答输入分开。
- [Harbor 示例](harbor/)只收录一道排序题的文件节选，供比对[题面](harbor/tasks/vt2_97d137d29625140e1915/instruction.md)、[元数据](harbor/tasks/vt2_97d137d29625140e1915/task.toml)和[参考答案](harbor/tasks/vt2_97d137d29625140e1915/tests/ground_truth.json)。其中 `synthetic://relations_fixture` 没有对应视频，概览帧数为零。
- 要查看含工具、解题和评分脚本的完整任务包，将运行输出中的 `package` 拼接到 `artifacts/synthesis/example/` 下。仓库中的节选无法单独执行。

## 其他样例

[烹饪标注](annotations/demo_cooking_001.json)供事件图测试使用，缺少离线出题所需的 `observations`。[手写的烹饪任务](fixtures/vt2_demo_cooking_001_q01.json)用于测试导出和评分，其中的分数及训练分流均为测试数据。这两份文件未列入离线输入清单。

使用自己的数据时，每行 JSON 写入 `annotation_path` 或 `video_uri`，两者均有时优先读取标注。相对路径先从清单所在目录查找，再从仓库根目录查找。原视频单独存放，运行真实 Harbor 任务时将视频目录只读挂载到 `/mnt/videos_ro`。

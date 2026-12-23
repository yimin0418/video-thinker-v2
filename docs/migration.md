# 目录迁移与旧记录回放

主入口仍为 `python3 -m workflows.synthesis`。现有控制模式名、动作格式和题目判分标准保持不变。

| 原位置 | 当前使用位置 |
| --- | --- |
| `workflows/modes.py`、`control.py`、`agent_control.py` | [注册表](../workflows/registry.py)、[公共接口](../workflows/base.py)、[三种控制器](../workflows/pipelines/) |
| `workflows/synth_pipeline.md` | [运行指南](guide.md)和[注册示例](registration.md) |
| `runtime/tools/`、`runtime/model_calls.py` | [视频](../runtime/video/)、[推理](../runtime/reasoning/)、[模型](../runtime/models/)、[评测](../runtime/evaluation/)、[导出](../runtime/export/) |
| `runtime/batch_runner.py`、`runtime/h200_smoke_runner.py` | [独立的历史工具](../runtime/legacy/)。旧的 Python 模块入口保留兼容转发 |
| `configs/synthesis.json` | [workflow.json](../configs/workflow.json)。旧路径在命令行中仍可用 |
| `source/dense_annotated/`、`source/seeds_manifest.jsonl` | [示例标注](../examples/annotations/)和[可运行的清单](../examples/seeds_manifest.jsonl) |
| `artifacts/` 中的旧烹饪题、`harbor_dataset_vt2/` | [历史测试数据](../examples/fixtures/)和[当前格式节选](../examples/harbor/) |
| `.claude/skills/`、早期设计文档 | [能力指南](../skills/README.md)和[历史资料](research/README.md) |

原先的两个标注文件和示例清单名称由命令行兼容处理，已有的用户文件优先。直接读取这些路径的外部脚本需要改用对应新路径。原清单的三个外部占位样例不再作为演示输入。自备视频请用自己的清单或 `--media-dir`。

## 安全地回放

1. 保留原输出目录、原始输入和抽帧文件。原片、模型参数、配置、版本标识及输入绝对路径均参与核对。随仓库移动的两份示例标注有路径映射。
2. 使用原命令和原来的 `--out-dir`，加 `--replay`。即便原配置使用 HTTP 或 vLLM，也不会发出新推理请求。回放只更新 `replay.json`。
3. 查看 `errors`、`model_requests` 和 `inputs`。当前版本没有对应记录时，[检查点模块](../workflows/checkpoints.py)会尝试匹配从干净版本 `73bfc14` 或 `c97a9d6` 运行得到的记录。匹配需要原始代码清单摘要、提示词内容、配置、输入摘要及目录键一致。旧记录匹配后，`inputs[].replayed_from` 标明对应版本。
4. 若记录来自其他版本、自定义脚本、缺少文件或校验失败，请保留原目录，使用当时的代码和执行入口复核。早期实验自带的回放脚本仍可以使用原 Python 导入。不要把缺失的调用记录补成模拟回答。

**普通运行会使用新的版本标识。** 旧版兼容查找仅在 `--replay` 时启用。直接重新运行真实视频可能产生新的模型费用。新增记录会跟踪控制器、现行运行代码和各组提示词的内容，调整历史实验、下游训练工具或文档不会改变新产线的检查点键。

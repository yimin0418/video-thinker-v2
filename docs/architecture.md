# 视频推理数据合成架构

项目有两个独立的选择。**控制模式**决定谁来选题和安排送审，**出题方法**决定可以根据哪些证据生成什么题。切换到 Agent 主导模式后，若仍指定 `--visual-events`，就仍然只会生成排序题。

```mermaid
flowchart TD
    I["视频或标注"] --> P["提取观测 · 构建事件图"]
    P --> R["注册表按 mode 选择控制器"]
    R --> W["workflow · 按配置生成并全部提交"]
    R --> H["hybrid · 先生成，再一次选题"]
    R --> A["agent · 逐步生成、查证、提交"]
    W --> T["共用工具和出题器"]
    H --> T
    A --> T
    T --> Q["按配置审查已提交的候选"]
    Q -->|仅 agent 获取状态和失败标签| A
    Q --> E["控制完成后写入草稿、待审任务或拒绝记录"]
```

## 处理一个输入

1. [命令行](../workflows/synthesis.py) 解析[配置](../workflows/configuration.py)，由 [runner](../workflows/runner.py) 读取单个输入或清单，确定记录目录。未指定模式时默认执行 `workflow`。
2. [视频工具](../runtime/video/) 采样、提取观测或核对跨段线索。[建图工具](../runtime/reasoning/graph_builder.py) 将等价事件合并。已有观测的标注可以直接建图。
3. [注册表](../workflows/registry.py) 选择[控制器](../workflows/pipelines/)。每条输入有独立的 [ControlContext](../workflows/base.py)。所有模式都通过相同的生成和送审接口处理候选。
4. [模型客户端](../runtime/models/) 负责请求、重试、校验和回放。两种 Agent 模式通过 [JSON 动作](../workflows/pipelines/_controller.py) 决策。控制器只看到候选编号、题面、选项和相关事件。标准答案和判分逻辑保留在 Python 中。盲答请求不附带控制过程。
5. [审查程序](../runtime/evaluation/) 评估候选是否依赖多段画面。符合自动标准的题仍待人工复核。[导出模块](../runtime/export/) 为草稿和待审题生成 Harbor 任务包。拒绝的题保留记录。控制出错会保留过程并停止该输入的导出。

## 三种出题方法

| 方法 | 所需证据 | 可用题型 |
| --- | --- | --- |
| [关系模板](../runtime/reasoning/relations.py) | 片段级结构化观测 | 时序、状态、位置、尝试比较。仅在逐次完整标注下增加条件计数 |
| [原片复核](../runtime/reasoning/authoring.py) `--grounded` | 多帧核对的实体与轨迹 | 时序、状态、位置、尝试比较 |
| [画面变化](../runtime/reasoning/changes.py) `--visual-events` | 关键画面、邻帧及更早出现的相似画面 | 三项或四项首次出现排序 |

## 在哪里修改

- 改选题顺序、审查反馈的使用方式或停止条件，见[注册新策略](registration.md)。
- 改模型所见指令，见[提示词目录](../prompts/README.md)。Python 直接读取文本模板。[五份能力指南](../skills/README.md)用于开发和复核。
- 增加题型时，需要对齐出题、答案推导、证据约束、判分、导出和测试。只修改提示词不会自动增加题型。
- [历史实验](../runtime/legacy/)和[训练辅助工具](../runtime/training/)可单独调用。当前合成流程不会将题目自动分配到训练集。

有关模型调用、盲测阈值和输出字段的说明见[运行指南](guide.md)。回放旧记录前请阅读[迁移说明](migration.md)。

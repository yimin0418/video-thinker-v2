# 快速开始

在仓库根目录使用 Python 3.9 或更高版本。离线示例只用标准库。原视频处理另需 FFmpeg、ffprobe 和可接收图片的模型服务。

## 先用一份标注走完流程

```bash
python3 -m workflows.synthesis --list-modes
bash scripts/local/demo.sh
```

脚本依次执行[离线出题和回放](../examples/README.md)，只使用随仓库提供的虚构标注。预期输出在 `artifacts/synthesis/example/`。

| 先看哪里 | 如何判断 |
| --- | --- |
| `summary.json` | `errors` 和 `model_requests` 均为 0，`by_status.draft` 为 5 |
| `candidates.jsonl` | 每行一道题，可核对题干、答案、证据和任务包路径 |
| `items/<id>/control.json` | 可以看到控制器生成、查看、提交了哪些候选以及为何停止 |
| `replay.json` | 无新增模型请求，题目和判定与保存记录一致 |

[查看五道示例题](../examples/questions/candidates.jsonl)。它们只用于检验代码和导出格式。人审通过的真实题需要来自原片的独立核对。

## 更换模式

默认 [workflow.json](../configs/workflow.json) 定义了完整配置。[hybrid.json](../configs/hybrid.json) 和 [agent.json](../configs/agent.json) 仅覆盖模式及步数，其他设置继承同一份默认值。可以用 `--mode` 直接覆盖。选择 `--visual-events` 时推荐搭配 [visual_events.json](../configs/visual_events.json)，用 `--mode` 指定控制器。

下面的命令会将提示词和采样图发送给本机已启动的模型服务。若改用第三方端点，请先确认数据权限与调用费用。

```bash
python3 -m workflows.synthesis --video /path/to/video.mp4 --grounded \
  --backend http --base-url http://127.0.0.1:8000/v1 --model Qwen3-VL-8B-Instruct \
  --config configs/hybrid.json --out-dir artifacts/synthesis/first-hybrid
```

更换模型、配置或产线时，使用独立的输出目录。每次正式运行会更新对应目录下的汇总文件。回放用原命令加 `--replay`，首次使用旧版记录请先读[迁移说明](migration.md)。

## 安装与测试

```bash
python3 -m pip install .
vt2 --list-modes
python3 -m unittest discover -s tests -v
```

安装包提供命令行、默认配置和提示词。示例数据与测试位于源码仓库。使用安装后的命令时，输入可以指定绝对路径。媒体工具缺失时，依赖它们的测试会跳过。通过 HTTP 调用现有服务时无需安装 vLLM，本地直接加载模型可在兼容的 GPU 环境中安装 `.[vllm]`。

[代码架构](architecture.md) · [参数与质量门槛](guide.md) · [注册新策略](registration.md) · [按记录排查](../skills/README.md)

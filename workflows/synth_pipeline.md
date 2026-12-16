# Video-Thinker v2 关系出题流程

执行入口是 [synthesis.py](synthesis.py)。从仓库根目录运行，Python 3.9 及以上即可处理带观测的标注。命令行、批任务或其他程序都可以调用同一套流程。运行时不读取 Markdown，也不执行模型生成的指令。

## 先验证本地流程

```bash
python3 -m workflows.synthesis --annotation source/dense_annotated/relations_fixture.json
python3 -m workflows.synthesis --annotation source/dense_annotated/relations_fixture.json --replay
python3 -m unittest discover -s tests -v
```

这份文件是虚构事件标注，没有原片。运行会生成五类草稿和本地 Harbor 格式任务包。自检把预设答案交给评分程序，用模拟的 zoom 日志验证文件和答案格式。它不检验模型能力、原片事实或真实容器环境。

## 使用视频或已有标注

```bash
# 本机已启动的兼容 OpenAI Chat Completions 的多模态服务
python3 -m workflows.synthesis --video /path/to/video.mp4 \
  --backend http --model Qwen3-VL-8B-Instruct \
  --base-url http://127.0.0.1:8000/v1 --out-dir artifacts/synthesis/local

# 在具备相应环境的机器上，直接调用本地 vLLM
python3 -m workflows.synthesis --media-dir /path/to/videos --limit 1 \
  --backend vllm --model /path/to/model --tp 2 \
  --revision weights-v1 --out-dir artifacts/synthesis/video

# 通过 DeepSeek 官方 API 使用 Flash。事先在当前环境设置 DEEPSEEK_API_KEY。
python3 -m workflows.synthesis --media-dir /path/to/videos --limit 5 \
  --backend http --base-url https://api.deepseek.com --model deepseek-flash \
  --grounded --revision flash-p0 --out-dir artifacts/synthesis/flash-grounded

# 已有片段描述、没有 observations，先提取观测并生成草稿
python3 -m workflows.synthesis --annotation source/dense_annotated/demo_cooking_001.json \
  --backend http --no-audit --out-dir artifacts/synthesis/captions
```

- 原视频需要 ffprobe、ffmpeg 和多模态模型。HTTP 模式会把图片和提示词发往指定的服务。用环境变量 `VT2_API_KEY` 提供密钥。vLLM 模式直接加载本地模型目录，按需初始化，审查时每次最多 64 张图。
- 对官方 `https://api.deepseek.com` 或其 `/v1` 地址的 `deepseek-flash` 请求，优先读取 `DEEPSEEK_API_KEY`。流程使用非思考模式和 JSON 输出，按接口返回记录每次请求的 token 用量。密钥只用于请求头，避免在命令行、配置或提示词中填写。采样帧会传给服务商并产生费用。具体支持范围见[图像输入说明](https://api-docs.deepseek.com/zh-cn/guides/vision/)和[价格表](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。
- 更换模型时使用新的 `--revision` 和输出目录。这个参数用于区分本地记录，不能锁定服务商的模型版本。若要复核旧结果，用原配置加 `--replay`，保留原来的图片和请求记录。
- 输入四选一。除了以上三种，还可用 `--manifest seeds.jsonl`。每行含 `annotation_path` 或 `video_uri` 本地路径，前者优先。相对路径先在清单目录查找，再查仓库根目录。已有标注的原片用标注内的 `video_uri` 指定，相对路径以标注所在目录为基准。仓库旧清单包含示例路径，不能用来验证真实素材是否齐备。
- `--limit` 限制输入数量。`families` 和 `max_per_family` 在 [配置](../configs/synthesis.json) 中限制每个输入要审查的题型及各类型候选上限。标注字段见 [观测规范](../prompts/README.md)。没有可用关系的输入记为 `no_relations`，不会随机凑题。
- 无原片、默认离线模式、显式 `--no-audit` 或标记为 `synthetic` 的输入只出草稿。缺少观测且没有可调用模型会报错。真实视频的试产和人审应在另一批次进行。

## 原片跨段复核和撰题

加 `--grounded` 可用于 `--video`、`--media-dir` 或仅含原片的清单，需选择 HTTP 或 vLLM 后端。H200 镜像构建后可通过 `VT2_GROUNDED=1` 启用。每段仍由模型描述，后续流程由 Python 编排，命令不依赖交互式 Agent。

1. [提取与核对](../runtime/tools/grounding.py) 把全部采样帧及片段描述交给模型建立视频内的实体 ID 和轨迹。第二次请求用原图复核同一实体、同义动作、状态差异和真实位移。程序检查引用、排除有矛盾的片段，保留原值、图号及拒绝原因。不同事件即使涉及同一物体，也单独保留证据。
2. [撰题](../runtime/tools/authoring.py) 在同一条轨迹选取三个不同动作或两个可比较的不同状态、位置、尝试结果。程序优先选择间隔大的独立片段，固定事实和证据。模型看到参考帧并撰写题干及错误选项的短语，程序分配动作标签或组合四项选择，推导答案。稀疏采样不生成穷举计数题。
3. 模型在盲答前对照相关片段的图片核查题意、事实和干扰项。每个视频的 `authoring.json` 保存草稿、判断和拒绝原因。通过这一步仍须按照下文做盲答，复核与盲答若使用同一模型，仍须警惕共同误判。加 `--no-audit` 会跳过盲答，仍会调用模型撰题及核对画面。

## 按画面变化出排序题

`--visual-events` 是独立的原片流程，与 `--grounded` 互斥。只生成首次出现顺序题。以下命令使用官方 Flash 服务，先设置环境变量 `DEEPSEEK_API_KEY`。使用新的输出目录以保留旧试验。调用会发送采样图并产生费用。

```bash
python3 -m workflows.synthesis --media-dir /path/to/videos --limit 5 \
  --backend http --base-url https://api.deepseek.com --model deepseek-flash \
  --revision flash-events-v1 --config configs/visual_events.json \
  --visual-events --group-views --locate-evidence \
  --out-dir artifacts/synthesis/flash-events-v1
```

1. [选帧](../runtime/tools/keyframes.py) 保留 8 段各 3 张的盲测输入。默认 `contrast` 用 4 fps 缩略图挑选差异较大、运动较稳定的画面。每段至少 3 秒。加 `--event-sampling uniform` 可沿用均匀采样点。另取 48 张间隔图和 48 张邻帧用于核实线索，盲答模型看不到这些补图。
2. [画面核实](../runtime/tools/landmarks.py) 和 [早期排查](../runtime/tools/onset.py) 要求原图及至少一张邻帧支持描述，找出容易混淆的更早画面。自动路径记录后续重现并在选题时降低其优先级。只凭文字就容易猜对前后关系的组合也降权。筛查只覆盖抽到的画面，可能漏掉更早的短暂出现。
3. [组成题目](../runtime/tools/changes.py) 要求两处时间窗不重叠，再把打乱的图片与描述交给模型匹配。程序固定证据、分配字母并计算答案。默认四项排序。`--group-views` 公开哪两个画面相邻，隐藏组间和组内顺序。它会降低排列难度，应另报结果。`--event-size 3` 生成一对变化与一个独立画面，不能开启分组。
4. 初筛标准见下文。通过后[轮换字母复测](confirmation.py)，更新采样种子并完整重做所有条件。默认每条件从 4 次增至 8 次。两个证据段对应八种输入，完整跑完两轮需要 96 次盲答，另计提取、校验和重试。格式重试耗尽记为不完整并拒绝该题，服务故障保留错误供断点恢复。`--no-audit` 跳过两轮盲答，仍需模型核对线索。
5. 两轮都通过才进入 `review`。可加 `--locate-evidence`，按区间内约 2 fps、每段最多 42 张[重新定位](../runtime/tools/locate.py)。它只提供补查证据，保留原题、答案和两轮盲答输入。次序冲突、缺图或定位并列时标记 `source_review=check_alignment`，其余待审题为 `pending`。发现区间外已有同一画面或文字证据过强时仍需剔除。该选项不能与 `--no-audit` 合用。

`--reviewed-cues /path/to/cues.json` 可选用[已校对的画面短语](../prompts/README.md#排序题的画面短语)。录入者只提供描述。保留 `fact_source` 的 `automatic` 和 `reviewed_descriptions` 区分，分开统计。核对 `annotation.json` 中的 `selected`、`onset_checks`、`event_segments` 和 `predictability`，题目记录保留 `causal_audit`、复测 `confirmation` 及可选的 `source_check`。单次 CLI 运行使用当前参数，不自动汇总其他配置的候选。

H200 的 vLLM 入口可设置 `VT2_VISUAL_EVENTS=1` 和 `VT2_CONFIG=configs/visual_events.json`。对应选项为 `VT2_EVENT_SAMPLING`、`VT2_EVENT_SIZE`、`VT2_GROUP_VIEWS=1`、`VT2_LOCATE_EVIDENCE=1`。官方 HTTP 试验直接使用上面的 Python 命令。回放保持原命令、代码及素材，追加 `--replay`，无需 API 密钥。

## 默认模板路径

1. Python 按配置均匀分段、采样并保留 JPEG。模型只描述帧、提取观测、建议语义蕴含边和回答盲测题。已有的观测和边优先使用。模型输出须通过类型、区间及引用校验。
2. [建图](../runtime/tools/graph_builder.py) 合并互相蕴含的事件，计算 Allen 时间关系及等效证据区间。[关系规则](../runtime/tools/relations.py) 将观测绑定至事件，按实体、属性、比较维度分组。相同事件重复出现、证据区间重叠或时间顺序不明的组不用于出题。
3. 程序从关系推导答案、选项和必需证据。每题保留 `relation`、`slot_ids`、`temporal_signature` 和简短的 `rationale`，供对照原标注。模型无权决定题型、通过条件、重试次数或导出路径。

| 题型 | 如何生成 | 如何判分 |
| --- | --- | --- |
| temporal_order | 从同一实体选三个不同动作，排除直接透露顺序的描述，随机分配字母 | 每个字母恰好一次，顺序完全一致 |
| state_change | 比较同一属性前后状态。三次及以上观测时比较第二次和末次相对首次是否相同 | 单选，逐项改变比较结果 |
| object_tracking | 多实体同场且起点和终点各自唯一时，用起点定位对象并匹配终点。否则尝试单个对象的跨段位置比较 | 单选，交换身份或终点 |
| conditional_count | 按同一主体、尝试类型和结果筛选。至少两次命中、一次排除，保留全部尝试的 coverage_slot_ids | 非负整数完全匹配 |
| attempt_comparison | 比较同一主体执行同一任务时的可见结果，区分重复、变化及回到初始结果 | 单选，比较两个结果或两次相对变化 |

稀疏抽帧不能保证次数完整。程序把模型提取的 `complete` 强制设为 false，计数只使用已有的、逐次标注且全部标记 `complete: true` 的尝试。图中实体名称和属性依赖一致的字面表述。稀疏观测可能漏掉真正的首次、末次或中间动作。多人同名、不同镜头的同一主体、字幕泄漏和干扰项合理性仍需回看原片。

## 审查与结果

[审查程序](audit.py) 按每题的证据区间选择对应帧，逐轮对齐选项排列和采样种子。它分别测试全部采样帧、仅证据帧、纯文字、每个证据段的代表单帧、乱序帧和逐个移除证据段后的剩余帧。所有条件均隐藏时间戳。这里的移除只作用于模型输入中的采样帧。没有重编码整段视频。

配置默认每种条件 4 次，四选一的正确选项位置轮换。完整输入和仅证据输入要求各答对至少 3 次，每移除一处证据准确率至少下降 25 个百分点。顺序相关的四类题对乱序应用相同的降幅要求。计数只报告乱序结果。四选一的纯文本和最强单帧上限分别为 25% 和 50%，排序与计数则相对于完整输入检查降幅。默认阈值仅供起步，四次试验的一次波动就有 25 个百分点，无法据此证明统计显著或因果关系。

| 状态 | 含义 | 产物 |
| --- | --- | --- |
| draft | 未做视觉审查 | 草稿任务包，禁止当作已验收题 |
| review | 自动检查通过，待独立复核 | 带真实采样帧的待审任务包 |
| rejected | 未通过自动检查 | 保留判定和失败原因，不导出任务包 |

每个任务的训练分流均为 `unrouted`。不运行学生 Agent，不按筛题模型表现淘汰训练难度低的题。字段 `certified_evidence_spans` 沿用 Harbor 旧接口，在此仅代表建议证据。真实运行任务包时，将对应视频父目录只读挂载至 `/mnt/videos_ro`。仅显式 `VT2_DRY_RUN=1` 才允许 Oracle 模拟 zoom。

## 断点与回放

- 默认输出在 `artifacts/synthesis/`。每次常规运行更新当前批次的 `summary.json` 和 `candidates.jsonl`。后者含答案和审查数据，不能直接作为作答输入。给答题模型使用任务包的 `instruction.md` 和 `environment/workspace/`。
- `items/<id>/` 按输入路径、内容、配置、代码、提示词和模型标识隔离，保存 `source.json`、`annotation.json`、`graph.json`、`frames/`、`calls/`、`tasks/` 和任务包。原地更换模型权重时同步更新 `--revision`。该参数仅用于隔离记录。
- 每次模型调用保存提示词、图片摘要、采样设置、原始回复和失败原因。失败默认最多重试两次。单个输入失败会记录错误并继续后续输入，命令最终返回非零。用原命令重跑会复用完整标注和已校验响应，并重建后续产物。
- 在原命令末尾添加 `--replay`。保留原输入、目录、模型参数和代码。程序从已完成的标注和留存的审查回复重建题目、答案及审查决定，并核对每题记录和 ID 清单。整个过程禁用新模型请求。缺记录或结果不一致则失败，仅写入 `replay.json`。新的模型采样可能因环境不同产生差异。

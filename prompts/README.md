# 提示词目录与观测格式

从仓库根目录运行 `python3 -m workflows.synthesis`，参数见[使用指南](../docs/guide.md)。默认流程从视频采样帧或已有标注提取观测，再按模板出题。原片模式可加 `--grounded`，启用跨片段看图核对和模型撰题。标准答案由程序推导。

| 目录 | 用途 |
| --- | --- |
| [perception/](perception/) | 描述采样帧，从片段描述提取观测和蕴含边 |
| [grounding/](grounding/) | 追踪实体，查找相似画面、首次出现时间和证据帧 |
| [generation/](generation/) | 撰写题干、干扰项和画面短语 |
| [verification/](verification/) | 核对画面和题意，检查文字可猜性，独立盲答 |
| [controllers/](controllers/) | 在 `hybrid` 和 `agent` 模式下选择下一步动作 |

[加载器](__init__.py) 按不含扩展名的文件名查找模板。例如，`prompts.load_prompt("caption")` 读取完整文本，`prompts.prompt_path("caption")` 返回文件路径。新增模板放在相应子目录，文件名须在各组间唯一，并同步更新[目录测试](../tests/test_prompt_catalog.py)。

## 选择出题动作

默认的 `workflow` 模式由程序决定出题和送审顺序。另两种模式通过提示词让模型选择动作。

- [hybrid](../workflows/pipelines/hybrid.py) 使用 [hybrid_control.txt](controllers/hybrid_control.txt)，模型可查看片段并一次选出送审题。
- [agent](../workflows/pipelines/agent.py) 使用 [agent_control.txt](controllers/agent_control.txt)，模型可选择生成某类题、看片、逐题送审或结束。

每轮附加当前可用的事件、候选和剩余步数。控制器只接受[预定义的 JSON 动作](../workflows/pipelines/_controller.py)。盲答请求单独构建，不附带决策历史或标准答案。

## 原片的跨片段复核

1. 每段仍用 [caption.txt](perception/caption.txt)。在 `--grounded` 模式下，后续调用 [entities.txt](grounding/entities.txt) 和 [semantics.txt](grounding/semantics.txt) 取代原有的 [observations.txt](perception/observations.txt)。前者同时看整组图和各段描述，按视频内的实体 ID 记录外观、别名、动作或状态和可定位的线索。后者重新看图，给每条轨迹核对身份、实际移动或变化，统一同义描述，把没有依据的观测置空。
2. `annotation.json` 保留 `entities`、原始 `tracks`、`semantic_checks` 和过滤后的 `observations`。`frame` 是按片段和采样顺序从 1 开始的全局图号。`track` 从 1 开始。程序剔除同段多值冲突，记录 `excluded_segments`。仍需有不同片段支持不同取值。实体共指不会产生事件蕴含边。
3. [author.txt](generation/author.txt) 接受已确定的事实及逐条参考图，只能返回 `question` 和 `foils`。排序题由程序分配动作字母，选择题由程序把两组正误取值交叉组合、重排并锁定答案。模型可返回空题干放弃。[verify_question.txt](verification/verify_question.txt) 读取对应片段的全部采样帧，检查题意、事实和干扰项。通过后使用独立的 [audit.txt](verification/audit.txt) 请求盲答。具体记录见每部视频的 `authoring.json` 与 `tasks/`。

## 排序题的画面短语

使用 `--visual-events` 时，模型负责提出和核实可见线索、估计文字可猜性及盲答。程序把核实后的短语组成题干，按图片时间生成答案。

- [contrasts.txt](generation/contrasts.txt)、[landmark_short.txt](generation/landmark_short.txt)、[specific_view.txt](generation/specific_view.txt) 从不同角度提取画面差异。[landmark_check.txt](verification/landmark_check.txt)、[moment_verify.txt](verification/moment_verify.txt)、[matched_clue.txt](verification/matched_clue.txt) 复核原图和邻帧，筛掉难以证实的描述。
- [landmark_find.txt](grounding/landmark_find.txt)、[moment_conflict.txt](verification/moment_conflict.txt)、[onset_match.txt](grounding/onset_match.txt) 检查重复或更早的画面。[episode_check.txt](verification/episode_check.txt)、[detail_assign.txt](verification/detail_assign.txt) 核对描述与图片的对应关系。[order_guess.txt](verification/order_guess.txt) 只接受成对短语，每对展示两种顺序。
- 两轮盲答共用 `audit.txt`。定位使用 [locate_evidence.txt](grounding/locate_evidence.txt)，仅剩一张时使用 [locate_single.txt](grounding/locate_single.txt) 的一维评分数组。最后用 [locate_best.txt](grounding/locate_best.txt) 选出证据段内的清晰画面。此阶段不会改写盲答输入。

可选的 `--reviewed-cues` 读取一个 JSON 对象。顶层键为原视频文件名去掉扩展名。每条记录仅含 `video_sha256`、`frames` 和 `cues`。前者是原片 SHA-256，`frames` 是 `annotation.json` 中按 `segments[].frames[]` 顺序展开的全部原采样图 SHA-256 数组。排除邻帧和加密采样图。每条 `cues` 的键为从 1 开始的图号字符串，值为 3 至 24 个英文单词的可见事实，例如 `{"2":"A folded sheet over a green case"}`。不得提供答案或先后提示。原片或图像摘要不符会拒绝使用。校对短语仍需邻帧、局部匹配、更早画面排查和两轮盲答，输出单列为校对组。

## 输入和调用

1. 本地视频路径交给 `extract_annotation(video_path, work_dir, ask, config)`。需要在 PATH 上提供 ffprobe 和 ffmpeg。默认将视频均分为 8 段，每段均匀抽取 3 张 JPEG，分别由正整数 `segments` 和 `frames_per_segment` 控制。每个采样点位于对应小区间的中点。抽帧缺失或为空时终止该视频的提取。
2. 每段按时间顺序将图像和 `caption.txt` 交给模型。追加的 JSON 包含 id、start、end、timestamps_sec。调用名形如 `caption_seg_1`，返回形如 `{"caption":"A red suitcase is on the bench."}` 的对象。
3. 程序把全部片段的 id、start、end 和 caption 附在 `observations.txt` 后，调用名为 `observations`。这次仅传文本，要求返回 observations 和 entailment_edges 两个数组，无法确定事实时允许返回空数组。
4. 已有标注 JSON 可直接交给 `enrich_annotation(annotation, ask)`，省略抽帧和图像描述。必须有 video_id、正数 duration_sec 和非空 segments 数组。每段必须具有唯一字符串 id、非空 caption 和满足 0 ≤ start < end ≤ duration_sec 的秒数。已提供的 entailment_edges 优先于旧字段 demo_entailment_edges 和模型建议。已提供 observations 数组（含空数组）时只做校验，不调用模型。若希望重新提取观测，删除输入副本中的 observations 字段。

## 输出示例

以下是一个片段的结构示例，时间和路径仅作说明。每段的 frames 记录本次抽样请求的时间和保留的本地文件，未提供视频的已有标注可以省略 frames 和 video_uri。采样时间不是逐帧解码取得的显示时间戳。

```json
{
  "video_id": "case_demo",
  "duration_sec": 6.0,
  "video_uri": "/videos/case_demo.mp4",
  "segments": [
    {
      "id": "seg_1",
      "start": 0.0,
      "end": 6.0,
      "caption": "A red suitcase is on the bench.",
      "frames": [{"timestamp_sec": 3.0, "path": "/work/frames/seg_1/frame_000_3.00s.jpg"}]
    }
  ],
  "entailment_edges": [],
  "observations": [
    {
      "segment_id": "seg_1",
      "subject": "red suitcase",
      "attribute": "location",
      "aspect": "room",
      "value": "on the bench",
      "complete": false
    }
  ]
}
```

每条观测必须引用原始片段 id，subject 是跨片段一致的实体名称，attribute 取 state、location、action 或 attempt，value 是明确可见的单项事实。aspect 区分同一实体的不同属性维度。稀疏抽帧无法保证看到了所有尝试，程序将模型提取的 complete 一律设为 false。仅在已有标注确实穷尽相关尝试时才可预先标为 true。

蕴含边形如 `{"specific":"seg_1","general":"seg_2"}`，两端必须指向不同的已有片段。它表达同一事件的事实蕴含关系。两个动作先后发生本身不足以建立蕴含边。校验器检查数据结构和引用，画面事实仍需通过独立审查。

# 视频理解

把原片或已有标注整理成 `annotation.json`，保留每个事实对应的片段和可复查的抽样帧。

## 选择输入

- **已有标注**　对照[合成示例](../../examples/annotations/relations_fixture.json)检查 `video_id`、`duration_sec` 和 `segments`。每段需要唯一的 `id`、非空 `caption`，以及满足 `0 ≤ start < end ≤ duration_sec` 的秒数。离线运行时提供 `observations` 数组，空数组也会被采用。缺少该字段时需要模型提取观测。
- **原始视频**　需要 ffmpeg、ffprobe 和多模态后端。普通路径默认均分 8 段，每段抽 3 帧，先描述画面，再从文字提取观测。模型生成的观测标为 `complete=false`，稀疏采样可能漏掉尝试。
- **原片扩展选项**　`--grounded` 结合画面核对跨段实体与属性。若只做首次出现顺序题，`--visual-events` 会额外检查邻帧和更早的相似画面。两项互斥。

## 复查观测

从 `observations[].segment_id` 找到对应的 `segments[].id`，对照画面检查主体、属性和取值。时间戳表示请求的抽样时刻。画面排序路径另看 `event_segments` 和 `onset_checks`，保留 `fact_source` 区分自动提取与人工校对短语。补查图与盲答输入分开保存。

[标注提取](../../runtime/video/extraction.py) · [实体核对](../../runtime/video/grounding.py) · [首次出现排查](../../runtime/video/onset.py) · [事件建图](../graph_construction/SKILL.md)

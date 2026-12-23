# 事件建图

将重复描述归并为事件，让出题程序能按事件引用时间区间。普通路径使用 `annotation.json` 的 `segments`，画面排序路径使用 `event_segments`。

## 判断两条描述的关系

只有在同一事件中，具体描述足以推出一般描述的全部事实时，才记录 `{"specific":"s1","general":"s2"}`。例如，“球员罚球命中”可以推出“球员罚球”。先后发生、通常会发生，或另一轮中重复的动作都不足以建立这条边。

## 核对 graph.json

1. 在 `canonical_nodes[].member_segments` 查原片段 ID。程序把蕴含图中能互相到达的片段合并为一个节点。若独立动作被合并，先排查错误的蕴含环。
2. 在 `temporal_edges` 查节点两两之间的 Allen 时间关系。关系根据最早开始到最晚结束的 `bounding_interval` 计算，核对具体画面时看节点的 `intervals`，其中可能包含多段分离区间。
3. 在 `entailment_edges` 查直接边。给指定节点汇总证据时，程序合并自身区间与直接蕴含它的具体事件区间，最多扩展一步。图只能给出候选证据，每段是否必要还要[盲答核验](../evidence_verification/SKILL.md)。

[建图与区间计算](../../runtime/reasoning/graph_builder.py) · [问题生成](../question_generation/SKILL.md)

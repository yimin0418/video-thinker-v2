# 问题生成

先用事件关系确定可核查的事实，再组织题面。要解释一道题，先在 `tasks/<task_id>.json` 找到 `family` 和 `relation`，再用 `slot_ids` 回查事件图及原始标注。

## 从事实到答案

| 生成路径 | 如何确定题目 |
| --- | --- |
| [默认关系规则](../../runtime/reasoning/relations.py) | 按主体、属性和比较维度分组。可产出动作排序、状态变化、对象追踪、条件计数、尝试结果比较。 |
| [原片核对后撰题](../../runtime/reasoning/authoring.py) | `--grounded` 让模型围绕已核对事实撰写题干和干扰项。程序保留答案决定权，排除条件计数。 |
| [四画面](../../runtime/reasoning/changes.py)或[三画面](../../runtime/reasoning/triples.py) | `--visual-events` 只做首次出现顺序题。程序分配字母，按画面时间算出排列。四画面可用 `--group-views` 公开分组，比较结果时单列。 |

例如，[示例标注](../../examples/annotations/relations_fixture.json)中蓝衣球员罚球三次，前两次命中。问“命中了几次”时，`slot_ids` 指向两次命中，`coverage_slot_ids` 还包含未命中的一次。检查全部尝试都已逐次标注为 `complete=true`，才能解释这个计数。

## 有事实却没出题时

先看 `control.json` 区分未尝试生成、没有候选和未提交。再看实体名称是否统一、取值能否区分、时间区间是否重叠。原片扩展路径还保留 `authoring.json` 或按题型拆分的撰题记录。复核时检查题干是否泄露时间顺序、干扰项能否仅凭常识排除。

[控制方式](../../docs/architecture.md) · [证据核验](../evidence_verification/SKILL.md)

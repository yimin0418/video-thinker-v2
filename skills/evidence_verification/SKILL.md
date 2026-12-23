# 证据核验

检查模型在不同画面条件下能否答对同一道题。核验需要真实采样帧和可用的模型后端。合成标注示例只产生草稿。

## 如何读 causal_audit

先在题目记录里查看 `passed` 和 `failures`，再追查 `conditions` 中的抽帧索引、预测和预期答案。每个证据段至少要有一张抽样帧，且各段不能共用同一帧。以下为[默认配置](../../configs/workflow.json)每种条件试答 4 次的判据。

| 条件 | 检查方法 |
| --- | --- |
| 全部采样帧、仅证据帧 | 两者都至少答对 3 次。 |
| 纯文字、各证据段的代表单帧 | 四选一分别至多答对 1 次和 2 次，单帧取最高分。计数与排序均需比完整输入低至少 25 个百分点。 |
| 帧顺序打乱 | 顺序相关题的正确率至少下降 25 个百分点。条件计数只记录该项。 |
| 逐个移除证据段 | 查看 `slot_drops`，每次相对完整输入至少下降 25 个百分点。这里只从输入移除采样帧，原片保持不变。 |

## 画面排序的复测

`--visual-events` 初筛通过后轮换字母、改用新种子复测，默认每条件 8 次。检查 `confirmation.audit`。该路径的盲答格式错误耗尽重试后，记录 `complete=false` 并拒绝该题。两轮通过后可用 `--locate-evidence` 在证据区间内补查，`source_review=check_alignment` 时优先回看原片。定位结果不会替换盲答帧。

四次试答中一次波动就相差 25 个百分点。自动通过只表示达到本次筛选阈值，仍需独立核对原片和题意。

[初筛](../../runtime/evaluation/audit.py) · [异常答复处理](../../runtime/evaluation/checked_audit.py) · [复测](../../runtime/evaluation/confirmation.py) · [质量控制](../quality_control/SKILL.md)

---
name: three-blind-auditor
description: Certify candidate video reasoning tasks via Three-Blind shortcut filtering (text-only, single-frame, shuffled-frame), Visual Leave-One-Slot-Out causal intervention, and student pass@k routing.
---

# Skill: `three-blind-auditor`

## Purpose
Replace purely textual heuristics with empirical **causal necessity certification** and route certified items to the optimal training stage (`drop_too_easy`, `route_rl`, or `route_sft_bootstrap`).

## Funnel Procedure (Cheapest Filter First)
1. **Text-Only Blind Check** (0 visual cost): Query student model across `M = 8` option-permuted trials without video (`T = 0.7`). Reject if accuracy `> 1 / m`.
2. **Single-Frame Blind Check**: Query with 1 uniformly/middle-sampled frame. Reject if accuracy `> 0.35`.
3. **Shuffled-Frame Blind Check** (for temporal/causal tasks): Query with 16 randomly shuffled frames. Reject if accuracy `> 0.45`.
4. **Visual Leave-One-Slot-Out Causal Intervention**:
   - Use `runtime.tools.causal_audit.build_ffmpeg_mask_command` to black out every certified interval in `I(s_j)` for each required slot `s_j`.
   - Measure full-video accuracy (`full_video_acc >= 0.50`) and masked accuracy for every slot `j`.
   - Require significant accuracy drop `full_video_acc - acc_without_slot_j >= 0.20` for **every** designated slot.
5. **Deterministic Gate & `pass@k` Routing**:
   ```bash
   python3 -m runtime.tools.causal_audit --audit-json <audit_record.json>
   ```
   - `route == "reject"` -> discard or return to `counterfactual-qa-gen` to strengthen weak distractors.
   - `route == "drop_too_easy"` (`pass@k > 0.70`) -> drop to avoid wasted RL compute.
   - `route == "route_rl"` (`0.20 <= pass@k <= 0.70`) -> export to RL Harbor pool.
   - `route == "route_sft_bootstrap"` (`pass@k < 0.20`) -> export to self-bootstrapping SFT pool.

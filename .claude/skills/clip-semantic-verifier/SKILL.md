---
name: clip-semantic-verifier
description: Verify trajectory faithfulness (clip evidence sufficiency + reasoning-to-answer consistency) and select zero-distillation student self-bootstrapped SFT cold-start traces from Harbor rollouts.
---

# Skill: `clip-semantic-verifier`

## Purpose
Eliminate both **closed-source CoT distillation** and **ungrounded/hallucinated captions** via counterfactual faithfulness verification and Harbor-verified self-bootstrapping.

## Two Core Checks
1. **Observability & Span-F1 Verification (Deterministic)**:
   - Every cited `<time>` span must be supported by either `overview/manifest.json` or an audited `zoom_clip.py` record in `.viewed_log.json` (`vis_ok == 1.0`).
   - Predicted spans must achieve high 1-to-1 Hungarian-matched `span_f1` (eliminating sliding-window or duplicate span-spamming).
2. **Counterfactual Faithfulness Check (`e_sem`)**:
   - **Evidence Sufficiency (Video -> Reasoning)**: Discard all un-cited video segments and keep only the high-FPS clips extracted from the model's cited `<time>` spans; verify with a blind independent VLM judge (host-internal vLLM endpoint `VT2_VERIFIER_JUDGE_URL`) whether those clips factually support the captions and answer.
   - **Derivation Faithfulness (Reasoning -> Answer)**: Hide the video and check whether the written captions + reasoning logically entail the chosen `<answer>`.

## Zero-Distillation Self-Bootstrapping SFT Collection
Instead of writing 10K SFT trajectories with a proprietary frontier model:
1. Run the target student model (`Qwen3-VL-8B` via `runtime/tools/multimodal_adapter.py`) across certified Harbor tasks for `G` rollouts per task.
2. Collect traces using `select_self_bootstrapped_sft_traces` (`answer_acc == 1.0`, `vis_ok == 1.0`, `span_f1 >= 0.65`, `e_sem >= 0.70`).
3. Mix 20–30% general video instruction data with the bootstrapped trajectories during SFT cold-start to prevent alignment tax.

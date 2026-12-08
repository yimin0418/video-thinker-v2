---
description: Run the Video-Thinker v2 synthesis pipeline for a seed video and export a CI-verified Harbor Task.
---

Execute the Video-Thinker v2 state-machine pipeline defined in `workflows/synth_pipeline.md` for `$ARGUMENTS` (default: `source/dense_annotated/demo_cooking_001.json`):

1. Invoke skill `video-graph-builder` to build the canonicalized Allen + entailment Video Reasoning Graph via `python3 -m runtime.tools.graph_builder`.
2. Invoke skill `counterfactual-qa-gen` to draft a non-redundant multi-hop question with slot-omission distractors (or counting/ordering variant).
3. Invoke skill `three-blind-auditor` to verify Three-Blind + Visual Leave-One-Slot-Out causal intervention metrics and determine `pass@k` routing via `python3 -m runtime.tools.causal_audit`.
4. Invoke skill `harbor-task-exporter` to export the certified task to `harbor_dataset_vt2/tasks/<task_id>/` via `python3 -m runtime.tools.harbor_exporter`.
5. Run the Oracle CI check (`solution/solve.sh` -> `tests/test.sh`) and confirm `/logs/verifier/reward.json` passes `answer_acc == 1.0`, `span_f1 == 1.0`, and `vis_ok == 1.0`.
6. Report the exported Harbor directory path, audit summary, and CI metrics.

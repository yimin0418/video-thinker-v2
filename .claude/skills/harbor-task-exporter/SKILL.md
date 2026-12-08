---
name: harbor-task-exporter
description: Export certified Video-Thinker v2 reasoning tasks into standard Harbor Task format (task.toml, instruction.md, environment/Dockerfile, solution/solve.sh, tests/test.sh & verify.py) and run oracle CI validation.
---

# Skill: `harbor-task-exporter`

## Purpose
Package every certified Video-Thinker v2 reasoning instance into a reproducible, self-contained **Harbor Task** directory ready for `harbor run`, Claude Code evaluation, or multimodal GRPO rollouts.

## Procedure
1. **Export Task Directory**:
   ```bash
   python3 -m runtime.tools.harbor_exporter \
     --task-json <certified_task.json> \
     --dataset-root harbor_dataset_vt2
   ```
2. **Verify Zero Leakage**:
   - Confirm `instruction.md` contains **no** ground-truth spans, **no** reasoning graph, and **no** answer keys.
   - Confirm `tests/ground_truth.json` lives strictly under `tests/` (never mounted into `/workspace` during agent execution).
   - Confirm `environment/Dockerfile` inherits `vt2-runtime:latest` and does **not** `COPY` raw `.mp4` files.
3. **Mandatory Oracle CI Gate**:
   Run `solution/solve.sh` followed by `tests/test.sh` inside a temporary workspace copy (with `VT2_DRY_RUN=1` locally if `ffmpeg` is absent) and assert:
   - `reward.txt` == `1.0`
   - `reward.json`: `answer_acc == 1.0`, `format_ok == 1.0`, `span_f1 == 1.0`, `vis_ok == 1.0`, `e_combined == 1.0`.
   Reject export if the oracle fails any assertion.

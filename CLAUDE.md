# Video-Thinker v2 (`cc` + Harbor Architecture)

Use `python3 -m workflows.synthesis` for relation-based question generation. See `workflows/synth_pipeline.md` for inputs, optional model backends, review statuses and replay. The old smoke experiment and training utilities remain separate.

## Architecture Overview
- `source/`: Synthesis seed pools (`seeds_manifest.jsonl`, `dense_annotated/`, `raw_long_videos/`, `programmatic_3d/`, `hard_cases/`). **Never copy raw `.mp4` files into git or per-task Docker images.**
- `runtime/`: Shared base container (`Dockerfile` -> `vt2-runtime:latest`), deterministic pure-Python toolbox (`runtime/tools/`), and graph-only legacy batch utility (`runtime/batch_runner.py`).
- `.claude/skills/` (also linked at `skills/`): 5 modular Claude Code Agent Skills covering graph construction, counterfactual QA drafting, three-blind + causal intervention auditing, semantic/faithfulness verification + self-bootstrapping, and Harbor Task export.
- `.claude/commands/vt2-pipeline.md` & `workflows/synth_pipeline.md`: Optional command wrapper and documentation. Python controls the pipeline and reads templates from `prompts/`.
- `harbor_dataset_vt2/`: Generated standard Harbor dataset (`dataset.toml` + `tasks/<task_id>/...`).

## Research targets for downstream training and certification

Draft and review tasks require independent validation. The current workflow does not run training or assign a training route.
1. **Zero Closed-Source CoT Distillation**: Never copy proprietary model CoT directly as SFT targets when building final cold-start corpora; use `multimodal_adapter.select_self_bootstrapped_sft_traces` on student Harbor rollouts verified by `tests/test.sh`.
2. **Observability Contract**: Models may only assert `<time>` intervals actually witnessed in `overview/manifest.json` or logged via `zoom_clip.py` in `.viewed_log.json`. Unseen intervals are flagged as hallucinations (`vis_ok = 0.0`).
3. **Causal Necessity Certification**: The reasoning graph is only a candidate proposal generator. A task is certified only after passing Three-Blind + Visual Leave-One-Slot-Out causal intervention (`runtime/tools/causal_audit.py`).
4. **Anti-Spamming Span-F1 & Lexicographic RL**: Single Harbor containers score `answer_acc`, Hungarian-matched `span_f1`, `vis_ok`, and `e_sem` into `/logs/verifier/reward.json`. The outer RL trainer computes group-level lexicographic advantage (`runtime/tools/metrics.py:compute_lexicographic_advantage`) under `lam < 1 / sqrt(G - 1)`.

## Quick Commands
```bash
# Run full unit + end-to-end Harbor CI test suite (zero external dependencies)
python3 -m unittest discover -s tests -v

# Build Video Reasoning Graph from a seed JSON
python3 -m runtime.tools.graph_builder \
  --input source/dense_annotated/demo_cooking_001.json \
  --output artifacts/demo_graph.json --k 3

# Run async batch graph generation across source/seeds_manifest.jsonl
python3 -m runtime.batch_runner --manifest source/seeds_manifest.jsonl --out-dir artifacts/graphs
```

# Video-Thinker v2 Synthesis Workflow (`workflows/synth_pipeline.md`)

> State-machine orchestration connecting `source/` seeds, `runtime/` deterministic tools, `.claude/skills/`, and `harbor_dataset_vt2/` outputs.

```text
[1. Seed Ingest & Dedup]
        │
        ▼
[2. video-graph-builder]  ──▶ Allen 13 relations + single-call atomic entailment DAG -> antichain subsets A
        │
        ▼
[3. counterfactual-qa-gen] ──▶ Slot-omission distractors (MCQ) / Counting / Ordering drafts
        │
        ▼
[4. three-blind-auditor]  ──▶ Text-blind -> 1-frame -> Shuffled -> Visual Leave-One-Slot-Out -> pass@k route
        │  (if reject: loop back once to Step 3 to harden distractors, else discard)
        ▼
[5. harbor-task-exporter] ──▶ Export standard Harbor Task + run Oracle CI (solve.sh -> test.sh)
        │
        ▼
[6. clip-semantic-verifier] ──▶ Student Harbor Rollouts -> Self-Bootstrapped SFT + Lexicographic GRPO
```

## Scaling Rule (Prototype vs. Production)
- **Single-video prototyping, prompt tuning & failure audits**: Run interactively inside Claude Code (`cc`) using `/vt2-pipeline <seed_path>`.
- **Large-scale production (20K+ tasks)**: Never run `cc` serially over 20K videos; invoke `python3 -m runtime.batch_runner` backed by local `vLLM` or Batch API workers, then spot-audit outputs with `cc`.

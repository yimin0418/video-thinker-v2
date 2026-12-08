# Video-Thinker v2

**Causally Certified, Visibility-Audited Video Reasoning Data Synthesis (`Claude Code` + `Harbor` Format)**

`Video-Thinker v2` is an open-source, reproducible data synthesis factory and **Harbor-format** task environment for video reasoning. Built around `source + runtime + skills + workflows` (natively compatible with **Claude Code (`cc`)** and adaptable to **Codex**), it packages causally verified multi-hop video reasoning tasks into standardized Harbor sandboxes for agent evaluation, zero-distillation SFT self-bootstrapping, and process-supervised GRPO reinforcement learning.

---

## Core Design Pillars

1. **Zero Closed-Source CoT Distillation (Self-Bootstrapping)**:
   Uses deterministic graph truth + Harbor Verifier (`tests/test.sh`) over student rollouts to collect cold-start SFT trajectories where the student itself passes `answer_acc == 1.0`, `vis_ok == 1.0`, and `span_f1 >= 0.65`.
2. **Observability Contract (Eliminating Out-of-View Hallucinations)**:
   Harbor workspaces initially expose only sparse overview frames (`overview/manifest.json`). Whenever a detail falls in an unseen gap, the agent invokes the audited `zoom_clip.py` tool, which logs every inspected interval to `.viewed_log.json`. Unviewed `<time>` assertions are deterministically caught and penalized (`vis_ok = 0.0`).
3. **Visual Causal Intervention Certification (Leave-One-Slot-Out)**:
   Treats the Allen-algebra + atomic-entailment Video Reasoning Graph as a structured proposal generator, then enforces empirical **Three-Blind + Visual Leave-One-Slot-Out** causal intervention (`runtime/tools/causal_audit.py`) and student `pass@k` routing (`drop_too_easy` / `route_rl` / `route_sft_bootstrap`).
4. **Anti-Spamming Span-F1 & Lexicographic Dual-Objective RL**:
   Replaces single-sided recall `max` grounding with exact 1-to-1 Hungarian bipartite matching **Span-F1** (defeating sliding-window and duplicate-span reward hacking) inside Harbor's `/logs/verifier/reward.json`, paired with group-level **Lexicographic Advantage Redistribution** ($\lambda < 1/\sqrt{G - 1}$, strictly sign-preserving in mixed groups, non-negative tie-breaking in all-correct groups, and muted in all-incorrect groups).

---

## Repository Structure

```text
video-thinker-v2/
├── CLAUDE.md                           # Claude Code project instructions & invariants
├── .claude/
│   ├── commands/vt2-pipeline.md        # `/vt2-pipeline` slash command
│   └── skills/                         # 5 modular Claude Code skills (symlinked at ./skills)
│       ├── video-graph-builder/        # Allen 13 relations + atomic entailment DAG
│       ├── counterfactual-qa-gen/      # Non-redundant sampling + slot-omission distractors
│       ├── three-blind-auditor/        # Three-Blind + Visual Leave-One-Slot-Out + pass@k routing
│       ├── clip-semantic-verifier/     # Counterfactual faithfulness + self-bootstrapping SFT
│       └── harbor-task-exporter/       # Standard Harbor task export + Oracle CI gate
├── workflows/synth_pipeline.md         # State-machine synthesis workflow
├── source/                             # Synthesis seed pools (no raw .mp4 files in git!)
│   ├── seeds_manifest.jsonl
│   ├── dense_annotated/
│   ├── raw_long_videos/
│   ├── programmatic_3d/
│   └── hard_cases/
├── runtime/
│   ├── Dockerfile                      # Unified shared base image: vt2-runtime:latest
│   ├── batch_runner.py                 # Async concurrent batch processor for 20K+ scaling
│   └── tools/                          # Zero-dependency pure Python 3.9+ core library
│       ├── graph_builder.py            # Allen 13 algebra, Tarjan SCC DAG, antichain & span closure
│       ├── metrics.py                  # Hungarian Span-F1, Visibility Contract, Lexicographic RL
│       ├── zoom_clip.py                # Audited on-demand clip extractor (.viewed_log.json)
│       ├── causal_audit.py             # Leave-One-Slot-Out ffmpeg masker & pass@k router
│       ├── harbor_exporter.py          # Standard Harbor Task exporter & standalone verify.py
│       └── multimodal_adapter.py       # Multimodal image bridge & self-bootstrapping selector
├── harbor_dataset_vt2/                 # Exported standard Harbor dataset + sample task
│   ├── dataset.toml
│   └── tasks/vt2_demo_cooking_001_q01/
├── tests/test_vt2_pipeline.py          # Unit + end-to-end Harbor Oracle & adversarial CI tests
└── docs/                               # Research notes, pipeline analyses & design proposals (CN)
```

---

## Quick Start

### 1. Run Verification Tests (Zero External Dependencies)
The deterministic Python core and local Harbor Oracle CI run on standard Python 3.9+ with no `pip install` needed:

```bash
python3 -m unittest discover -s tests -v
```

### 2. Run Interactively in Claude Code (`cc`)
```bash
claude
# Inside Claude Code:
/vt2-pipeline source/dense_annotated/demo_cooking_001.json
```

### 3. Build Shared Docker Runtime & Mount Read-Only Video Volume
```bash
docker build -t vt2-runtime:latest ./runtime

# Never bake raw .mp4 files into per-task Docker images; mount read-only at runtime:
export VT2_HOST_VIDEOS_DIR=/path/to/your/videos_ro
export VT2_VERIFIER_JUDGE_URL=http://127.0.0.1:8000/v1/verify_faithfulness
```

### 4. Batch Graph Processing Across Seed Manifest
```bash
python3 -m runtime.batch_runner \
  --manifest source/seeds_manifest.jsonl \
  --out-dir artifacts/graphs \
  --concurrency 8
```

---

## Design & Research Documentation (`docs/`)
- [Video-Reasoning-Onepage.md](docs/Video-Reasoning-Onepage.md) — Literature landscape, core open problems, task taxonomy & related work.
- [Video-Thinker-Pipeline-分析与优化.md](docs/Video-Thinker-Pipeline-分析与优化.md) — End-to-end breakdown and optimization plan of the Video-Thinker pipeline.
- [Video-Thinker-v2-方法论改进思路.md](docs/Video-Thinker-v2-方法论改进思路.md) — Four paradigm-level methodological upgrades addressing distillation, hallucination, causal necessity, and reward hacking.
- [Video-Thinker-v2-Harbor-架构设计.md](docs/Video-Thinker-v2-Harbor-架构设计.md) — `source + runtime + skill/workflow` and Harbor Task specification.

---

## License

Released under the [MIT License](LICENSE).

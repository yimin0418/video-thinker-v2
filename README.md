# Video-Thinker v2

Video-Thinker derives video reasoning questions from event annotations or sampled video frames. Three registered controllers share the same evidence, answer, screening and Harbor export code. Claude Code and Codex are optional development interfaces.

## Start here

Run these commands from the repository root with Python 3.9 or later.

```bash
python3 -m workflows.synthesis --list-modes
python3 -m workflows.synthesis --annotation source/dense_annotated/relations_fixture.json
python3 -m workflows.synthesis --annotation source/dense_annotated/relations_fixture.json --replay
python3 -m unittest discover -s tests -v
```

The synthetic annotation exercises five question families without video or model dependencies. See `artifacts/synthesis/summary.json` and `artifacts/synthesis/candidates.jsonl`. Drafts are unverified. Automatically screened items require review before release. The generator never assigns SFT/RL splits from the screening score.

[Workflow and CLI guide (中文)](workflows/synth_pipeline.md) · [Observation format](prompts/README.md) · [Configuration](configs/synthesis.json)

## Synthesis modes

| CLI | Who controls generation and submission |
| --- | --- |
| `--mode workflow` (default) | Python generates and submits every eligible candidate. Individual steps can still call a model. |
| `--mode hybrid` | Python generates the pool. A model can inspect events and select one batch before screening starts. |
| `--mode agent` | A model chooses which families to generate, inspects events, submits individual candidates and can adapt to screening feedback or finish. |

Both agent modes use the configured HTTP or vLLM backend. `--agent-steps` limits decisions per input, with a default of 12. Generation, screening and retries can require additional model calls. Each input records its decisions in `control.json`. See the [registry](workflows/modes.py) and [registration example](workflows/synth_pipeline.md#注册新策略).

| Component | Responsibility |
| --- | --- |
| `source/` | Video references and annotations |
| `runtime/tools/` | Frame sampling, event graph, relation rules, model clients and Harbor utilities |
| `runtime/model_calls.py` | Bounded retries, validated transcripts and replay |
| `prompts/` | Caption, observation, visual comparison, question writing, controller and blind audit templates |
| `workflows/` | Controller registry, shared tools, orchestration, evaluation and packaging |
| `.claude/skills/` | Optional research and development notes |

## Video and H200 integration

For raw video, add `--grounded` to enable visual entity linking, event comparisons, and model-written questions with program-derived answers. The H200 synthesis entrypoint accepts `VT2_GROUNDED=1` for the same path. The flag is optional and requires a multimodal backend. Check `authoring.json` for draft decisions and `tasks/` for blind audit results.

For temporal ordering, `--visual-events --config configs/visual_events.json` selects distinct moments, checks neighboring frames and earlier lookalikes, and tests each initial pass again with rotated labels and new seeds. Add `--group-views` for two unordered pairs of views and `--locate-evidence` for a denser review inside each proposed interval. This path requires raw video and a multimodal backend. Its extra checks incur model calls. See the [workflow guide](workflows/synth_pipeline.md#按画面变化出排序题) for limits and replay instructions.

Use ffmpeg and ffprobe with a local vLLM model or an explicitly selected compatible multimodal HTTP endpoint. The H200 image must be built with the repository root as context (`docker build -f runtime/Dockerfile.h200 .`). Its entrypoint defaults to `VT2_MODE=synthesis`. Set `VT2_SYNTHESIS_MODE` to choose the controller and optionally set `VT2_AGENT_STEPS` for either agent mode. Set `VT2_MODE=legacy-smoke` for the old two-detail smoke experiment. The old `runtime.batch_runner` utility only builds graphs from existing dense annotations.

## Harbor evaluation and training utilities

The generated packages include a standalone verifier for exact answers, temporal matching and visibility checks. The workflow runs a dry-run packaging test with a known solution. Actual visual validation requires the source video. The optional student rollout, self-bootstrap selector and group advantage utilities are separate from question generation.

### Build Shared Docker Runtime & Mount Read-Only Video Volume
```bash
docker build -t vt2-runtime:latest ./runtime

# Never bake raw .mp4 files into per-task Docker images; mount read-only at runtime:
export VT2_HOST_VIDEOS_DIR=/path/to/your/videos_ro
export VT2_VERIFIER_JUDGE_URL=http://127.0.0.1:8000/v1/verify_faithfulness
```

## Design & Research Documentation (`docs/`)
- [Video-Reasoning-Onepage.md](docs/Video-Reasoning-Onepage.md) — Literature landscape, core open problems, task taxonomy & related work.
- [Video-Thinker-Pipeline-分析与优化.md](docs/Video-Thinker-Pipeline-分析与优化.md) — End-to-end breakdown and optimization plan of the Video-Thinker pipeline.
- [Video-Thinker-v2-方法论改进思路.md](docs/Video-Thinker-v2-方法论改进思路.md) — Four paradigm-level methodological upgrades addressing distillation, hallucination, causal necessity, and reward hacking.
- [Video-Thinker-v2-Harbor-架构设计.md](docs/Video-Thinker-v2-Harbor-架构设计.md) — `source + runtime + skill/workflow` and Harbor Task specification.

---

## License

Released under the [MIT License](LICENSE).

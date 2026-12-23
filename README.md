# Video-Thinker v2

Generate video reasoning questions from sampled video frames or event annotations. Choose who controls generation and submission, then use a shared set of evidence checks and export tools.

[中文快速开始](docs/quickstart.md) · [Architecture](docs/architecture.md) · [CLI guide](docs/guide.md) · [Register a strategy](docs/registration.md) · [Example questions](examples/README.md)

## Try the offline example

From the repository root, run these commands with Python 3.9 or newer. The example uses invented event annotations and requires no model, GPU, API key or video.

```bash
python3 -m workflows.synthesis --list-modes
python3 -m workflows.synthesis --manifest examples/seeds_manifest.jsonl --out-dir artifacts/synthesis/example
python3 -m workflows.synthesis --manifest examples/seeds_manifest.jsonl --out-dir artifacts/synthesis/example --replay
```

Expect **5 drafts, zero model requests and zero errors**. Open `artifacts/synthesis/example/summary.json` for counts, or compare the [sample input](examples/annotations/relations_fixture.json) with the [five output records](examples/questions/candidates.jsonl). The records include answers. For blind evaluation, share only the task instructions and agent workspace.

## Choose a controller

All modes use the same Python entry point. Claude Code and Codex are optional development tools.

| Mode | How candidates reach screening |
| --- | --- |
| [`workflow`](workflows/pipelines/workflow.py) · default | Python generates and submits all eligible candidates within the configured limits. |
| [`hybrid`](workflows/pipelines/hybrid.py) | Python generates the pool. A model can inspect sampled frames and select one batch before any review feedback. |
| [`agent`](workflows/pipelines/agent.py) | A model chooses a family, inspects events, submits candidates individually and adapts to screening results. |

The controller is separate from the question generation method. With a multimodal backend, `--grounded` uses visually checked entity tracks for up to four question families. `--visual-events` generates ordering questions only. The [CLI guide](docs/guide.md) covers both methods, the HTTP and vLLM backends, and costs. Agent modes default to 12 decisions per input. Actual model requests also include generation, retries and screening.

## Read a result

- `draft` means visual screening was skipped. Synthetic examples stay here.
- `review` means automatic checks passed. A reviewer still needs to check the source video.
- `rejected` retains failure reasons without exporting a task package.

The [quality guide](skills/quality_control/SKILL.md) explains how to trace a decision. Screening never automatically assigns training splits.

## Find the implementation

| Directory | Start here |
| --- | --- |
| [workflows/](workflows/) | [Registry](workflows/registry.py), [controller interface](workflows/base.py) and [runner](workflows/runner.py) |
| [runtime/](runtime/) | Video processing, model clients, reasoning, screening and Harbor export |
| [prompts/](prompts/README.md) | Model instructions grouped by stage |
| [skills/](skills/README.md) | Five developer guides to inputs, outputs and checks |
| [configs/](configs/) | [Defaults](configs/workflow.json), mode presets and visual event settings |
| [examples/](examples/README.md) | Synthetic annotations, output records and a Harbor task excerpt |
| [scripts/](scripts/) | [Local demo](scripts/local/demo.sh) and [H200 container entry point](scripts/h200/entrypoint.sh) |
| [tests/](tests/) | Local regression tests, including replay and controlled model responses |

Run `python3 -m unittest discover -s tests -v` to test locally. Install FFmpeg and ffprobe for the media tests. For a console entry point, install with `python3 -m pip install .` and run `vt2 --list-modes`.

[Migration and replay](docs/migration.md) · [Historical research notes](docs/research/README.md) · [MIT license](LICENSE)

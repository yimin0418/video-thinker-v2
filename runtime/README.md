# Shared runtime

Start at [workflows/runner.py](../workflows/runner.py) for the end-to-end execution path.

| Package | Responsibility |
| --- | --- |
| [models](models/) | HTTP and vLLM clients, validated model transcripts and replay |
| [video](video/) | Frame sampling, dense probes, caption and observation extraction, grounding and localization |
| [reasoning](reasoning/) | Event graph, evidence relations, question templates and grounded authoring |
| [evaluation](evaluation/) | Paired blind tests, input perturbations and rotated-label confirmation |
| [export](export/) | Task records, Harbor packages, verifier checks and video inspection |

[legacy](legacy/) holds the graph-only utility, the historical H200 smoke experiment and its separate audit. [training](training/) contains optional downstream tools. The old `runtime.tools`, `runtime.model_calls` and runner imports remain available for existing scripts. New code should import from the packages in the table. See [migration notes](../docs/migration.md).

---
description: Invoke the deterministic Video-Thinker v2 synthesis command and report draft and review counts.
---

Run the Python workflow documented in `workflows/synth_pipeline.md` from the repository root.
For a JSON annotation path, use `python3 -m workflows.synthesis --annotation <path>`.
The offline demonstration uses `source/dense_annotated/relations_fixture.json`.
Pass explicit input and backend flags through to the same command for live material.
Read the resulting `summary.json`. Report drafts, pending reviews, rejections and failures separately.
Do not invent missing observations, grade candidates by hand or route them to a training split.

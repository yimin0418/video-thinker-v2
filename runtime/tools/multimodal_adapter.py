#!/usr/bin/env python3
"""Multimodal Harbor Agent Adapter & Self-Bootstrapping SFT Collector.

Bridges two critical gaps identified for Video-Thinker v2:
1. Visual I/O Bridge: Intercepts JSON stdout from container tools (`zoom_clip.py`)
   containing {"new_frames": [...]}, encodes extracted frames as base64 data URIs,
   and injects them as native multimodal `image_url` blocks into the next turn of
   Qwen3-VL / OpenAI-compatible VLM rollouts.
2. Zero-Distillation Self-Bootstrapping: Filters student rollouts using Harbor's
   own `/logs/verifier/reward.json` (keeping only trajectories where answer_acc == 1.0,
   vis_ok == 1.0, and span_f1 >= threshold) to build cold-start SFT corpora without
   proprietary teacher CoT distillation.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional


def encode_image_data_uri(image_path: Path) -> Optional[str]:
    """Encode a local JPEG/PNG frame into a base64 data URI for VLM API payloads."""
    if not image_path.exists() or image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        return None
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_tool_observation(tool_stdout: str, max_frames: int = 8) -> List[Dict]:
    """Convert `zoom_clip.py` JSON output into OpenAI/Qwen3-VL multimodal content blocks."""
    content: List[Dict] = [{"type": "text", "text": tool_stdout}]
    try:
        parsed = json.loads(tool_stdout)
    except json.JSONDecodeError:
        return content

    frame_paths = parsed.get("new_frames", [])
    if not isinstance(frame_paths, list):
        return content

    # Uniformly subsample if tool extracted more frames than per-turn visual budget
    if len(frame_paths) > max_frames:
        step = len(frame_paths) / float(max_frames)
        frame_paths = [frame_paths[int(i * step)] for i in range(max_frames)]

    for raw_path in frame_paths:
        uri = encode_image_data_uri(Path(raw_path))
        if uri:
            content.append({"type": "image_url", "image_url": {"url": uri}})
    return content


def select_self_bootstrapped_sft_traces(
    rollout_records: List[Dict],
    min_span_f1: float = 0.65,
    require_vis_ok: bool = True,
    min_e_sem: float = 0.70,
) -> List[Dict]:
    """Select student-generated trajectories verified by Harbor reward.json for SFT cold-start.

    Zero closed-source CoT distillation: only trajectories solved by the student itself
    with verified grounding and zero observability violations are kept.
    """
    accepted: List[Dict] = []
    for rec in rollout_records:
        reward = rec.get("verifier_reward", {})
        if float(reward.get("answer_acc", 0.0)) < 1.0:
            continue
        if float(reward.get("format_ok", 0.0)) < 1.0:
            continue
        if require_vis_ok and float(reward.get("vis_ok", 0.0)) < 1.0:
            continue
        if float(reward.get("span_f1", 0.0)) < min_span_f1:
            continue
        if float(reward.get("e_sem", 0.0)) < min_e_sem:
            continue
        accepted.append(
            {
                "task_id": rec["task_id"],
                "source": "student_self_bootstrapped",
                "trajectory": rec["trajectory"],
                "verifier_reward": reward,
            }
        )
    return accepted

#!/usr/bin/env python3
"""Video-Thinker v2 Real 8xH200 End-to-End Smoke Runner (Zero Closed-Source APIs).

Runs inside AWS Batch + SageMaker (ml.p5en.48xlarge) using local vLLM (`Qwen3-VL-8B-Instruct`)
mounted at /opt/ml/input/data/model and real videos mounted at /opt/ml/input/data/data/media.

For each real video, executes the full Video-Thinker v2 pipeline:
  1. Temporal segmentation & frame-grounded event captioning (ffmpeg + Qwen3-VL-8B)
  2. Video Reasoning Graph construction (Allen 13 relations + single-call atomic entailment DAG)
  3. Non-redundant antichain sampling + counterfactual slot-omission MCQ generation
  4. Real Three-Blind (text / 1-frame / shuffled) + Real ffmpeg Visual Leave-One-Slot-Out audit
  5. Standard Harbor Task export (with real 16-frame overview JPEGs) + Oracle CI verification
  6. Real Qwen3-VL-8B multi-turn agent rollout with audited `zoom_clip.py` -> Harbor `tests/test.sh`

All progress is checkpointed atomically to CHECKPOINT_DIR (/opt/ml/checkpoints) so Spot
interruptions resume cleanly without losing completed videos.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from runtime.tools.causal_audit import build_ffmpeg_mask_command, evaluate_causal_audit
from runtime.tools.graph_builder import (
    build_video_reasoning_graph,
    certified_evidence_spans,
    induced_temporal_signature,
    sample_non_redundant_subsets,
)
from runtime.tools.harbor_exporter import export_harbor_task
from runtime.tools.vlm_client import extract_json_object


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def probe_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return max(1.0, float(out))


def extract_frames_at_timestamps(
    video_path: Path,
    timestamps: Sequence[float],
    out_dir: Path,
    width: int = 512,
    duration_sec: Optional[float] = None,
) -> List[Tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Tuple[float, Path]] = []
    max_ts = max(0.0, duration_sec - 0.25) if duration_sec is not None else None
    for idx, ts in enumerate(timestamps):
        safe_ts = max(0.0, float(ts))
        if max_ts is not None:
            safe_ts = min(safe_ts, max_ts)
        out_jpg = out_dir / f"frame_{idx:03d}_{safe_ts:.2f}s.jpg"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{safe_ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-q:v",
            "4",
            str(out_jpg),
        ]
        subprocess.run(cmd, check=False)
        if out_jpg.exists() and out_jpg.stat().st_size > 0:
            extracted.append((round(safe_ts, 2), out_jpg))
    return extracted


class LocalVllmRunner:
    """In-process vLLM engine matching vla-mt H200 conventions (file:// image paths)."""

    def __init__(
        self,
        model_path: str,
        tp: int = 2,
        max_model_len: int = 32768,
        max_images_per_prompt: int = 64,
    ) -> None:
        from vllm import LLM

        self.max_images_per_prompt = max_images_per_prompt
        print(
            f"[vllm] Loading model from {model_path} with TP={tp}, "
            f"max_model_len={max_model_len}, max_images={max_images_per_prompt}",
            flush=True,
        )
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tp,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": max_images_per_prompt},
            max_model_len=max_model_len,
            gpu_memory_utilization=0.85,
            allowed_local_media_path="/",
        )
        print("[vllm] Model loaded successfully.", flush=True)

    def chat_batch(
        self,
        conversations: List[List[Dict[str, Any]]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> List[str]:
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.chat(conversations, params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]

    def chat_one(
        self,
        system_prompt: str,
        user_prompt: str,
        frames: Sequence[Tuple[float, Path]] = (),
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        content: List[Dict[str, Any]] = []
        for ts, fpath in frames:
            content.append({"type": "text", "text": f"[Frame at {ts:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"file://{fpath}"}})
        content.append({"type": "text", "text": user_prompt})
        convs = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]]
        return self.chat_batch(convs, temperature=temperature, max_tokens=max_tokens)[0]


def parse_mcq_letter(text: str) -> str:
    m = re.search(r"<answer>\s*([A-D])\s*</answer>", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    obj = extract_json_object(text)
    if obj and "answer" in obj:
        m2 = re.search(r"\b([A-D])\b", str(obj["answer"]).upper())
        if m2:
            return m2.group(1)
    m3 = re.search(r"\b([A-D])\b", text.strip().upper())
    return m3.group(1) if m3 else "?"


def balanced_option_permutations(
    options: Dict[str, str],
    gt_letter: str,
    num_trials: int = 8,
    seed: int = 42,
) -> List[Tuple[Dict[str, str], str]]:
    """Build position-balanced option permutations so GT lands on A/B/C/D equally often."""
    rng = random.Random(seed)
    letters = ["A", "B", "C", "D"]
    gt_text = options[gt_letter]
    base_texts = [options[l] for l in letters]
    rng.shuffle(base_texts)

    trials: List[Tuple[Dict[str, str], str]] = []
    for t in range(num_trials):
        if t > 0 and t % 4 == 0:
            rng.shuffle(base_texts)
        shift = t % 4
        rotated = base_texts[shift:] + base_texts[:shift]
        perm_map = {letters[i]: rotated[i] for i in range(4)}
        expected = [k for k, v in perm_map.items() if v == gt_text][0]
        trials.append((perm_map, expected))
    return trials


def evaluate_mcq_permuted(
    engine: LocalVllmRunner,
    question: str,
    options: Dict[str, str],
    gt_letter: str,
    frames: Sequence[Tuple[float, Path]],
    num_trials: int = 8,
    temperature: float = 0.7,
    seed: int = 42,
    show_timestamps: bool = True,
) -> float:
    """Evaluate MCQ accuracy across position-balanced option-permuted batched trials."""
    perm_trials = balanced_option_permutations(options, gt_letter, num_trials=num_trials, seed=seed)
    convs: List[List[Dict[str, Any]]] = []
    expected_letters: List[str] = []

    for perm_map, expected in perm_trials:
        expected_letters.append(expected)
        opt_str = "\n".join(f"{k}. {v}" for k, v in perm_map.items())
        prompt = (
            f"Question: {question}\n\nOptions:\n{opt_str}\n\n"
            "Select the single best option based strictly on the provided visual frames (if any). "
            "Wrap only the option letter in <answer>X</answer>."
        )
        content: List[Dict[str, Any]] = []
        for idx, (ts, fpath) in enumerate(frames, start=1):
            label = f"[t={ts:.1f}s]" if show_timestamps else f"[Frame #{idx}]"
            content.append({"type": "text", "text": label})
            content.append({"type": "image_url", "image_url": {"url": f"file://{fpath}"}})
        content.append({"type": "text", "text": prompt})
        convs.append(
            [
                {"role": "system", "content": "You are a precise video reasoning evaluator."},
                {"role": "user", "content": content},
            ]
        )

    responses = engine.chat_batch(convs, temperature=temperature, max_tokens=64)
    hits = sum(1 for resp, exp in zip(responses, expected_letters) if parse_mcq_letter(resp) == exp)
    return round(hits / float(num_trials), 4)


def run_student_harbor_rollout(
    engine: LocalVllmRunner,
    task_dir: Path,
    video_path: Path,
    overview_frames: List[Tuple[float, Path]],
    max_zoom_turns: int = 2,
) -> Dict[str, Any]:
    """Run a real multi-turn Qwen3-VL-8B agent rollout inside a Harbor task workspace."""
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "workspace"
        rew_dir = Path(tmp) / "verifier"
        shutil.copytree(task_dir / "environment/workspace", ws)

        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
        sys_prompt = (
            "You are a video reasoning agent operating under the Observability Contract. "
            "You start with sparse overview frames. You may request up to 2 high-FPS clip zooms "
            "by returning ONLY JSON: {\"action\": \"zoom\", \"start\": <sec>, \"end\": <sec>, \"fps\": 2.0}. "
            "When ready to answer, return ONLY JSON: "
            "{\"action\": \"answer\", \"evidence\": [{\"start\": <sec>, \"end\": <sec>, \"caption\": \"...\"}], "
            "\"reasoning\": \"...\", \"answer\": \"A\"}. "
            "Cite ONLY the minimal necessary evidence spans you visually observed."
        )

        max_images = getattr(engine, "max_images_per_prompt", 64)
        used_images = 0
        content: List[Dict[str, Any]] = []
        for ts, fpath in overview_frames:
            if used_images >= max_images:
                break
            content.append({"type": "text", "text": f"[Overview frame t={ts:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"file://{fpath}"}})
            used_images += 1
        content.append({"type": "text", "text": instruction})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ]

        trace_turns: List[Dict[str, Any]] = []
        final_obj: Optional[Dict[str, Any]] = None
        zooms_used = 0

        for turn in range(max_zoom_turns + 2):
            raw = engine.chat_batch([messages], temperature=0.2, max_tokens=768)[0]
            parsed = extract_json_object(raw) or {}
            trace_turns.append({"turn": turn, "raw_response": raw, "parsed": parsed})
            messages.append({"role": "assistant", "content": raw})

            action = str(parsed.get("action", "")).lower()
            if action == "zoom" and zooms_used < max_zoom_turns:
                remaining_budget = max(0, max_images - used_images)
                if remaining_budget <= 0:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Image frame budget reached. Return the final answer JSON now.",
                        }
                    )
                    continue
                try:
                    s = max(0.0, float(parsed["start"]))
                    e = max(s + 1.0, float(parsed["end"]))
                    fps = min(2.0, max(0.5, float(parsed.get("fps", 1.5))))
                    cmd = [
                        "python3",
                        str(ws / "tools/zoom_clip.py"),
                        "--video",
                        str(video_path),
                        "--start",
                        f"{s:.2f}",
                        "--end",
                        f"{e:.2f}",
                        "--fps",
                        f"{fps:.1f}",
                        "--out-dir",
                        str(ws / "clips"),
                        "--audit-log",
                        str(ws / ".viewed_log.json"),
                    ]
                    out_str = subprocess.check_output(cmd, text=True)
                    zoom_res = json.loads(out_str)
                    zooms_used += 1
                    cap = min(6, remaining_budget)
                    new_frames = [Path(p) for p in zoom_res.get("new_frames", [])][:cap]
                    obs_content: List[Dict[str, Any]] = [
                        {"type": "text", "text": f"Zoomed clip [{s:.1f}s, {e:.1f}s] extracted {len(new_frames)} frames:"}
                    ]
                    for idx, fp in enumerate(new_frames):
                        if fp.exists() and used_images < max_images:
                            est_t = s + idx / fps
                            obs_content.append({"type": "text", "text": f"[Zoom frame t={est_t:.1f}s]"})
                            obs_content.append({"type": "image_url", "image_url": {"url": f"file://{fp}"}})
                            used_images += 1
                    if zooms_used >= max_zoom_turns:
                        next_hint = (
                            "No zooms remaining. Return ONLY valid final answer JSON with keys "
                            '"action": "answer", "evidence", "reasoning", "answer".'
                        )
                    else:
                        next_hint = (
                            f"Continue reasoning ({max_zoom_turns - zooms_used} zoom remaining). "
                            "Either zoom again or return the final answer JSON."
                        )
                    obs_content.append({"type": "text", "text": next_hint})
                    messages.append({"role": "user", "content": obs_content})
                    continue
                except Exception as exc:
                    messages.append({"role": "user", "content": f"Zoom tool error: {exc}. Return final answer JSON now."})
                    continue

            if "evidence" in parsed and "answer" in parsed:
                final_obj = {
                    "evidence": parsed["evidence"],
                    "reasoning": parsed.get("reasoning", ""),
                    "answer": parsed["answer"],
                }
                break
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": 'Return ONLY valid JSON with keys "action": "answer", "evidence", "reasoning", "answer".',
                    }
                )

        if final_obj is not None:
            (ws / "output.json").write_text(json.dumps(final_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        env = os.environ.copy()
        env["VT2_WORKSPACE"] = str(ws)
        env["VT2_REWARD_DIR"] = str(rew_dir)
        subprocess.run(["bash", str(task_dir / "tests/test.sh")], env=env, check=True)
        reward = json.loads((rew_dir / "reward.json").read_text(encoding="utf-8"))
        return {"verifier_reward": reward, "final_output": final_obj, "turns": trace_turns, "total_images": used_images}


_TITLE_CARD_HINTS = (
    "title card",
    "logo",
    "website",
    "subscribe",
    "social media",
    "opening graphic",
    "static text",
    "intro",
    "outro",
)


def _is_likely_title_card(caption: str) -> bool:
    low = caption.lower()
    return any(tok in low for tok in _TITLE_CARD_HINTS)


def build_symmetric_2x2_mcq(
    fact_1: str,
    foil_1: str,
    fact_2: str,
    foil_2: str,
    question: str,
    seed_key: str,
) -> Tuple[str, Dict[str, str], str]:
    """Assemble a strictly frequency-balanced 2x2 visual counterfactual MCQ.

    Each clause (fact_1, foil_1, fact_2, foil_2) appears in exactly 2 of 4 options,
    eliminating plurality-voting and length shortcuts in text-only blind audits while
    making both slots causally necessary under Leave-One-Slot-Out masking.
    """
    c1 = fact_1.strip().rstrip(".")
    f1 = foil_1.strip().rstrip(".")
    c2 = fact_2.strip().rstrip(".")
    f2 = foil_2.strip().rstrip(".")

    candidates = [
        (True, f"Both appear in the video: (1) {c1}; and (2) {c2}."),
        (False, f"Both appear in the video: (1) {c1}; and (2) {f2}."),
        (False, f"Both appear in the video: (1) {f1}; and (2) {c2}."),
        (False, f"Both appear in the video: (1) {f1}; and (2) {f2}."),
    ]
    rng = random.Random(seed_key)
    rng.shuffle(candidates)
    letters = ["A", "B", "C", "D"]
    options = {letters[i]: candidates[i][1] for i in range(4)}
    gt_letter = [letters[i] for i in range(4) if candidates[i][0]][0]
    clean_q = question.strip() or (
        "Which option accurately pairs TWO concrete visual details that both actually appear in the video?"
    )
    return clean_q, options, gt_letter


def process_single_video(
    engine: LocalVllmRunner,
    video_path: Path,
    checkpoint_dir: Path,
    zoom_clip_src: Path,
    k_slots: int = 2,
) -> Dict[str, Any]:
    t0 = time.time()
    video_id = video_path.stem
    duration = probe_duration(video_path)
    num_segs = 6 if duration >= 30.0 else 4
    seg_len = duration / float(num_segs)

    with tempfile.TemporaryDirectory() as work_tmp:
        tmp_dir = Path(work_tmp)

        # Step 1: Segment video & caption each segment with 2 representative frames
        segments: List[Dict[str, Any]] = []
        seg_convs: List[List[Dict[str, Any]]] = []
        seg_bounds: List[Tuple[float, float]] = []
        seg_frames_map: Dict[str, List[Tuple[float, Path]]] = {}
        audit_frames: List[Tuple[float, Path]] = []

        for idx in range(num_segs):
            s = round(idx * seg_len, 2)
            e = round(min(duration, (idx + 1) * seg_len), 2)
            seg_bounds.append((s, e))
            t_mid1 = s + 0.30 * (e - s)
            t_mid2 = s + 0.70 * (e - s)
            frames = extract_frames_at_timestamps(
                video_path, [t_mid1, t_mid2], tmp_dir / f"seg_{idx+1}", duration_sec=duration
            )
            seg_frames_map[f"seg_{idx+1}"] = frames
            audit_frames.extend(frames)
            content: List[Dict[str, Any]] = []
            for ts, fp in frames:
                content.append({"type": "text", "text": f"[t={ts:.1f}s]"})
                content.append({"type": "image_url", "image_url": {"url": f"file://{fp}"}})
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Describe the concrete physical action, subject, and object visible in this video segment "
                        f"({s:.1f}s to {e:.1f}s) in ONE concise factual sentence. Do not speculate beyond what is shown."
                    ),
                }
            )
            seg_convs.append(
                [
                    {"role": "system", "content": "You are an objective visual annotator."},
                    {"role": "user", "content": content},
                ]
            )

        captions = engine.chat_batch(seg_convs, temperature=0.1, max_tokens=128)
        for idx, ((s, e), cap) in enumerate(zip(seg_bounds, captions), start=1):
            segments.append({"id": f"seg_{idx}", "start": s, "end": e, "caption": cap.strip()})

        # Step 2: Single-call atomic factual entailment labelling
        ev_lines = "\n".join(f"- {s['id']} [{s['start']:.1f}s-{s['end']:.1f}s]: \"{s['caption']}\"" for s in segments)
        ent_prompt = (
            "Compare these short event captions from one video and identify strict directional propositional entailment "
            "(specific => general) using an atomic fact checklist (who, action, object, attribute). "
            "Do NOT report causal likelihood, temporal precedence, or separate occurrences. "
            "Report both directions only if two captions describe the exact same physical state. "
            "Return strictly valid JSON: {\"edges\": [{\"specific\": \"seg_X\", \"general\": \"seg_Y\"}]}. "
            "Most pairs have no edge.\n\n[Events]\n" + ev_lines
        )
        ent_raw = engine.chat_one("You judge strict logical entailment between captions.", ent_prompt, temperature=0.0, max_tokens=512)
        ent_obj = extract_json_object(ent_raw) or {}
        raw_edges = ent_obj.get("edges", []) if isinstance(ent_obj.get("edges"), list) else []
        clean_edges = [
            {"specific": str(e["specific"]), "general": str(e["general"])}
            for e in raw_edges
            if isinstance(e, dict) and "specific" in e and "general" in e
        ]

        graph = build_video_reasoning_graph(
            video_id=video_id,
            segments=segments,
            entailment_edges=clean_edges,
            duration_sec=duration,
        )
        subsets = sample_non_redundant_subsets(graph, k=k_slots)
        if not subsets:
            raise RuntimeError(f"No valid non-redundant k={k_slots} subsets found for {video_id}")

        # Rank non-redundant subsets: prefer non-title-card action segments with wide temporal separation
        node_map = {n["id"]: n for n in graph["canonical_nodes"]}

        def _subset_rank(sub: List[str]) -> Tuple[int, float]:
            title_hits = sum(1 for sid in sub if _is_likely_title_card(node_map[sid]["caption"]))
            starts = sorted(node_map[sid]["bounding_interval"][0] for sid in sub)
            span_gap = starts[-1] - starts[0]
            return (title_hits, -span_gap)

        subsets.sort(key=_subset_rank)

        # Prepare segment-aligned audit frames so full video clearly shows every segment
        # and ffmpeg Leave-One-Slot-Out masking blacks out the exact frames of the masked slot.
        audit_ts = [ts for ts, _ in audit_frames]
        full_frames = audit_frames
        mid_frame = [full_frames[len(full_frames) // 2]] if full_frames else []
        shuffled_frames = list(full_frames)
        random.Random(123).shuffle(shuffled_frames)

        # Steps 3 & 4: Visual 2x2 Counterfactual Slot-Omission Synthesis + Causal Audit (up to 2 candidate subsets)
        task_id = f"vt2_{video_id}_q01"
        max_attempts = min(2, len(subsets))
        best_candidate: Optional[Dict[str, Any]] = None

        for attempt in range(max_attempts):
            cand_sub = sorted(subsets[attempt], key=lambda sid: node_map[sid]["bounding_interval"][0])
            cand_spans = certified_evidence_spans(graph, cand_sub)
            cand_sig = induced_temporal_signature(graph, cand_sub)

            slot1_id, slot2_id = cand_sub[0], cand_sub[-1]
            slot1_frames: List[Tuple[float, Path]] = []
            for raw_sid in node_map[slot1_id].get("member_segments", []):
                slot1_frames.extend(seg_frames_map.get(raw_sid, []))
            slot2_frames: List[Tuple[float, Path]] = []
            for raw_sid in node_map[slot2_id].get("member_segments", []):
                slot2_frames.extend(seg_frames_map.get(raw_sid, []))
            qa_frames = slot1_frames[:2] + slot2_frames[:2]

            other_caps = "\n".join(
                f"- {n['id']} ({n['bounding_interval'][0]:.1f}s-{n['bounding_interval'][1]:.1f}s): {n['caption']}"
                for n in graph["canonical_nodes"]
                if n["id"] not in cand_sub
            )
            qa_prompt = (
                "You are constructing a strictly visual, zero-shortcut 2x2 counterfactual video reasoning MCQ "
                "grounded in TWO target segments (Slot 1 and Slot 2) whose frames are shown above.\n"
                f"Slot 1 ({slot1_id}, {node_map[slot1_id]['bounding_interval'][0]:.1f}s-"
                f"{node_map[slot1_id]['bounding_interval'][1]:.1f}s): {node_map[slot1_id]['caption']}\n"
                f"Slot 2 ({slot2_id}, {node_map[slot2_id]['bounding_interval'][0]:.1f}s-"
                f"{node_map[slot2_id]['bounding_interval'][1]:.1f}s): {node_map[slot2_id]['caption']}\n\n"
                f"Other segments in the video (AVOID picking visual details that also appear here):\n{other_caps}\n\n"
                "Rules (CRITICAL):\n"
                "1. fact_1: 6-14 words describing ONE unmistakable visual detail (specific object, color, tool, container, or action) "
                "clearly visible in Slot 1 frames AND absent from the other segments.\n"
                "2. foil_1: 6-14 words changing ONLY 1-2 concrete visual attributes of fact_1 into an equally plausible everyday visual "
                "alternative NOT shown in Slot 1 (exact same tone and length, NO negations like 'no/not/without', NOT absurd).\n"
                "3. fact_2: 6-14 words describing ONE unmistakable visual detail clearly visible in Slot 2 frames AND absent from the other segments.\n"
                "4. foil_2: 6-14 words changing ONLY 1-2 concrete visual attributes of fact_2 into an equally plausible everyday visual "
                "alternative NOT shown in Slot 2 (same tone and length, NO negations, NOT absurd).\n"
                "5. question: ONE neutral question asking which option accurately pairs two visual details shown in the video, "
                "WITHOUT mentioning any timestamp, clip index, or specific object/color from fact_1/foil_1/fact_2/foil_2.\n"
                "Return strictly valid JSON: "
                "{\"question\": \"...\", \"fact_1\": \"...\", \"foil_1\": \"...\", \"fact_2\": \"...\", \"foil_2\": \"...\", \"reasoning\": \"...\"}"
            )
            qa_raw = engine.chat_one(
                "You synthesize zero-shortcut visual counterfactual questions.",
                qa_prompt,
                frames=qa_frames,
                temperature=0.2 + 0.15 * attempt,
                max_tokens=512,
            )
            qa_obj = extract_json_object(qa_raw) or {}
            req_keys = ("fact_1", "foil_1", "fact_2", "foil_2")
            if not all(isinstance(qa_obj.get(k), str) and len(qa_obj[k].strip()) >= 6 for k in req_keys):
                if attempt == max_attempts - 1 and best_candidate is None:
                    raise RuntimeError(f"Failed to parse valid 2x2 counterfactual QA JSON: {qa_raw[:300]}")
                continue

            cand_q, cand_opts, cand_ans = build_symmetric_2x2_mcq(
                fact_1=qa_obj["fact_1"],
                foil_1=qa_obj["foil_1"],
                fact_2=qa_obj["fact_2"],
                foil_2=qa_obj["foil_2"],
                question=str(qa_obj.get("question", "")),
                seed_key=f"{video_id}_att{attempt}",
            )

            # Real Three-Blind + Real ffmpeg Visual Leave-One-Slot-Out Causal Audit (M=8 balanced trials)
            text_acc = evaluate_mcq_permuted(
                engine, cand_q, cand_opts, cand_ans, [], num_trials=8, temperature=0.7, seed=11 + attempt, show_timestamps=False
            )
            single_acc = evaluate_mcq_permuted(
                engine, cand_q, cand_opts, cand_ans, mid_frame, num_trials=8, temperature=0.7, seed=22 + attempt, show_timestamps=False
            )
            shuf_acc = evaluate_mcq_permuted(
                engine, cand_q, cand_opts, cand_ans, shuffled_frames, num_trials=8, temperature=0.7, seed=33 + attempt, show_timestamps=False
            )
            full_acc = evaluate_mcq_permuted(
                engine, cand_q, cand_opts, cand_ans, full_frames, num_trials=8, temperature=0.7, seed=44 + attempt, show_timestamps=True
            )

            slot_accs: Dict[str, float] = {}
            for slot_id, spans in cand_spans.items():
                masked_mp4 = tmp_dir / f"att{attempt}_masked_{slot_id}.mp4"
                mask_cmd = build_ffmpeg_mask_command(str(video_path), str(masked_mp4), spans)
                subprocess.run(mask_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                masked_frames = extract_frames_at_timestamps(
                    masked_mp4, audit_ts, tmp_dir / f"att{attempt}_audit_mask_{slot_id}", duration_sec=duration
                )
                slot_accs[slot_id] = evaluate_mcq_permuted(
                    engine, cand_q, cand_opts, cand_ans, masked_frames, num_trials=8, temperature=0.7, seed=55 + attempt, show_timestamps=True
                )

            cand_audit_record = {
                "task_id": task_id,
                "full_video_acc": full_acc,
                "text_only_acc": text_acc,
                "single_frame_acc": single_acc,
                "shuffled_frame_acc": shuf_acc,
                "is_temporal_order_task": False,
                "leave_one_slot_out_acc": slot_accs,
                "student_pass_rate": full_acc,
            }
            cand_verdict = evaluate_causal_audit(cand_audit_record)

            cand_bundle = {
                "attempt": attempt + 1,
                "chosen": cand_sub,
                "cert_spans": cand_spans,
                "temp_sig": cand_sig,
                "question": cand_q,
                "options": cand_opts,
                "gt_answer": cand_ans,
                "qa_obj": qa_obj,
                "audit_record": cand_audit_record,
                "audit_verdict": cand_verdict,
            }

            if best_candidate is None or (
                cand_verdict["certified"] and not best_candidate["audit_verdict"]["certified"]
            ) or (
                len(cand_verdict["failures"]) < len(best_candidate["audit_verdict"]["failures"])
            ):
                best_candidate = cand_bundle

            if cand_verdict["certified"]:
                break

        assert best_candidate is not None
        chosen = best_candidate["chosen"]
        cert_spans = best_candidate["cert_spans"]
        question = best_candidate["question"]
        options = best_candidate["options"]
        gt_answer = best_candidate["gt_answer"]
        qa_obj = best_candidate["qa_obj"]
        audit_record = best_candidate["audit_record"]
        audit_verdict = best_candidate["audit_verdict"]
        attempts_tried = best_candidate["attempt"]

        # Step 5: Export Harbor Task (certified tasks -> harbor_dataset_vt2; rejected -> harbor_rejected_diag)
        oracle_evidence = [
            {
                "start": node_map[sid]["bounding_interval"][0],
                "end": node_map[sid]["bounding_interval"][1],
                "caption": node_map[sid]["caption"],
            }
            for sid in chosen
        ]
        task_spec = {
            "task_id": task_id,
            "video_id": video_id,
            "video_uri": str(video_path),
            "duration_sec": duration,
            "num_overview_frames": 16,
            "task_type": "mcq",
            "route": audit_verdict["route"],
            "capability_tags": ["coin_procedural", "multi_hop", "visual_conjunction_2x2", "observability_contract"],
            "question": question,
            "options": options,
            "answer": gt_answer,
            "certified_evidence_spans": cert_spans,
            "evidence_captions": {sid: node_map[sid]["caption"] for sid in chosen},
            "causal_audit": audit_verdict,
            "oracle_solution": {
                "evidence": oracle_evidence,
                "reasoning": str(qa_obj.get("reasoning", "Integrated grounded visual evidence.")),
                "answer": gt_answer,
            },
        }

        target_dataset = (
            checkpoint_dir / "harbor_dataset_vt2"
            if audit_verdict["certified"]
            else checkpoint_dir / "harbor_rejected_diag"
        )
        task_dir = export_harbor_task(task_spec, target_dataset, zoom_clip_src)

        # Populate real 16 overview JPEG frames into Harbor task workspace
        overview_ts = [round(i * duration / 15.0, 2) for i in range(16)]
        overview_frames = extract_frames_at_timestamps(
            video_path, overview_ts, task_dir / "environment/workspace/overview", duration_sec=duration
        )

        # Oracle CI verification
        with tempfile.TemporaryDirectory() as ci_tmp:
            ci_ws = Path(ci_tmp) / "workspace"
            ci_rew = Path(ci_tmp) / "verifier"
            shutil.copytree(task_dir / "environment/workspace", ci_ws)
            env = os.environ.copy()
            env["VT2_WORKSPACE"] = str(ci_ws)
            env["VT2_REWARD_DIR"] = str(ci_rew)
            subprocess.run(["bash", str(task_dir / "solution/solve.sh")], env=env, check=True)
            subprocess.run(["bash", str(task_dir / "tests/test.sh")], env=env, check=True)
            oracle_reward = json.loads((ci_rew / "reward.json").read_text(encoding="utf-8"))

        # Step 6: Real Qwen3-VL-8B multi-turn student rollout with audited zoom_clip.py (isolated from Steps 1-5)
        try:
            student_rollout = run_student_harbor_rollout(engine, task_dir, video_path, overview_frames, max_zoom_turns=2)
            rollout_error = None
        except Exception as exc:
            rollout_error = str(exc)
            student_rollout = {
                "verifier_reward": {
                    "reward": 0.0,
                    "answer_acc": 0.0,
                    "format_ok": 0.0,
                    "span_f1": 0.0,
                    "vis_ok": 0.0,
                    "e_combined": 0.0,
                    "zoom_calls": 0,
                },
                "final_output": None,
                "turns": [],
                "total_images": len(overview_frames),
            }

        elapsed = round(time.time() - t0, 2)
        return {
            "task_id": task_id,
            "video_id": video_id,
            "duration_sec": round(duration, 2),
            "elapsed_sec": elapsed,
            "attempts_tried": attempts_tried,
            "graph_stats": {
                "raw_segments": len(segments),
                "canonical_nodes": len(graph["canonical_nodes"]),
                "entailment_edges": len(graph["entailment_edges"]),
                "valid_k_subsets": len(subsets),
                "chosen_slots": chosen,
            },
            "question": question,
            "options": options,
            "answer": gt_answer,
            "counterfactual_clauses": {
                "fact_1": qa_obj.get("fact_1"),
                "foil_1": qa_obj.get("foil_1"),
                "fact_2": qa_obj.get("fact_2"),
                "foil_2": qa_obj.get("foil_2"),
            },
            "causal_audit_raw": audit_record,
            "causal_audit_verdict": audit_verdict,
            "harbor_task_dir": str(task_dir),
            "oracle_ci_reward": oracle_reward,
            "student_rollout_reward": student_rollout["verifier_reward"],
            "student_rollout_output": student_rollout["final_output"],
            "student_rollout_total_images": student_rollout.get("total_images", 0),
            "student_rollout_error": rollout_error,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Video-Thinker v2 real H200 smoke pipeline.")
    parser.add_argument("--model-dir", default="/opt/ml/input/data/model")
    parser.add_argument("--media-dir", default="/opt/ml/input/data/data/media")
    parser.add_argument("--checkpoint-dir", default="/opt/ml/checkpoints")
    parser.add_argument("--output-dir", default="/opt/ml/output/data")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--k-slots", type=int, default=2)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    per_vid_dir = ckpt_dir / "per_video"
    per_vid_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(Path(args.media_dir).glob("*.mp4"))[: args.limit]
    if not videos:
        raise FileNotFoundError(f"No .mp4 videos found in {args.media_dir}")
    print(f"[vt2-h200] Found {len(videos)} videos in {args.media_dir}", flush=True)

    engine = LocalVllmRunner(model_path=args.model_dir, tp=args.tp)
    zoom_clip_src = Path(__file__).resolve().parent / "tools/zoom_clip.py"

    all_results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for idx, vp in enumerate(videos, start=1):
        vid = vp.stem
        done_file = per_vid_dir / f"{vid}.json"
        if done_file.exists():
            print(f"[vt2-h200] [{idx}/{len(videos)}] Resuming cached result for {vid}", flush=True)
            all_results.append(json.loads(done_file.read_text(encoding="utf-8")))
            continue

        print(f"[vt2-h200] [{idx}/{len(videos)}] Processing {vid} ...", flush=True)
        try:
            res = process_single_video(engine, vp, ckpt_dir, zoom_clip_src, k_slots=args.k_slots)
            atomic_write_json(done_file, res)
            all_results.append(res)
            print(
                f"[vt2-h200] DONE {vid} ({res['elapsed_sec']}s) | certified={res['causal_audit_verdict']['certified']} "
                f"route={res['causal_audit_verdict']['route']} | "
                f"student_acc={res['student_rollout_reward']['answer_acc']} "
                f"span_f1={res['student_rollout_reward']['span_f1']} "
                f"vis_ok={res['student_rollout_reward']['vis_ok']} "
                f"zooms={res['student_rollout_reward']['zoom_calls']}",
                flush=True,
            )
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[vt2-h200] ERROR on {vid}: {exc}\n{tb}", flush=True)
            errors.append({"video_id": vid, "error": str(exc), "traceback": tb})
            atomic_write_json(ckpt_dir / "errors.json", errors)

        # Write rolling summary after every single video for Spot resilience
        _write_aggregates(ckpt_dir, all_results, errors)

    summary = _write_aggregates(ckpt_dir, all_results, errors)
    # Mirror compact summaries into /opt/ml/output/data
    for fname in ("summary.json", "smoke_results.jsonl", "errors.json"):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    print("=== FINAL SMOKE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _write_aggregates(ckpt_dir: Path, results: List[Dict[str, Any]], errors: List[Dict[str, Any]]) -> Dict[str, Any]:
    jsonl_tmp = ckpt_dir / "smoke_results.jsonl.tmp"
    with jsonl_tmp.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(jsonl_tmp, ckpt_dir / "smoke_results.jsonl")

    n = len(results)
    certified_n = sum(1 for r in results if r["causal_audit_verdict"]["certified"])
    oracle_pass = sum(1 for r in results if r["oracle_ci_reward"]["e_combined"] >= 0.99)
    avg = lambda vals: round(sum(vals) / len(vals), 4) if vals else 0.0

    summary = {
        "processed_videos": n,
        "error_videos": len(errors),
        "certified_count": certified_n,
        "certified_rate": round(certified_n / n, 4) if n else 0.0,
        "oracle_ci_pass_count": oracle_pass,
        "audit_means": {
            "full_video_acc": avg([r["causal_audit_raw"]["full_video_acc"] for r in results]),
            "text_only_acc": avg([r["causal_audit_raw"]["text_only_acc"] for r in results]),
            "single_frame_acc": avg([r["causal_audit_raw"]["single_frame_acc"] for r in results]),
            "shuffled_frame_acc": avg([r["causal_audit_raw"]["shuffled_frame_acc"] for r in results]),
            "mean_slot_drop": avg(
                [
                    d
                    for r in results
                    for d in r["causal_audit_verdict"].get("slot_drops", {}).values()
                ]
            ),
        },
        "student_rollout_means": {
            "answer_acc": avg([r["student_rollout_reward"]["answer_acc"] for r in results]),
            "format_ok": avg([r["student_rollout_reward"]["format_ok"] for r in results]),
            "span_f1": avg([r["student_rollout_reward"]["span_f1"] for r in results]),
            "vis_ok": avg([r["student_rollout_reward"]["vis_ok"] for r in results]),
            "e_combined": avg([r["student_rollout_reward"]["e_combined"] for r in results]),
            "mean_zoom_calls": avg([r["student_rollout_reward"]["zoom_calls"] for r in results]),
        },
        "routes": {
            route: sum(1 for r in results if r["causal_audit_verdict"]["route"] == route)
            for route in ("reject", "drop_too_easy", "route_rl", "route_sft_bootstrap")
        },
    }
    atomic_write_json(ckpt_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()

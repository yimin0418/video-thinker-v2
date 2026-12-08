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
) -> List[Tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Tuple[float, Path]] = []
    for idx, ts in enumerate(timestamps):
        out_jpg = out_dir / f"frame_{idx:03d}_{ts:.2f}s.jpg"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, ts):.3f}",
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
            extracted.append((round(float(ts), 2), out_jpg))
    return extracted


class LocalVllmRunner:
    """In-process vLLM engine matching vla-mt H200 conventions (file:// image paths)."""

    def __init__(self, model_path: str, tp: int = 2, max_model_len: int = 32768) -> None:
        from vllm import LLM

        print(f"[vllm] Loading model from {model_path} with TP={tp}, max_model_len={max_model_len}", flush=True)
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tp,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": 24},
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


def evaluate_mcq_permuted(
    engine: LocalVllmRunner,
    question: str,
    options: Dict[str, str],
    gt_letter: str,
    frames: Sequence[Tuple[float, Path]],
    num_trials: int = 4,
    temperature: float = 0.7,
    seed: int = 42,
) -> float:
    """Evaluate MCQ accuracy across option-permuted batched trials."""
    rng = random.Random(seed)
    letters = ["A", "B", "C", "D"]
    gt_text = options[gt_letter]
    opt_texts = [options[l] for l in letters]

    convs: List[List[Dict[str, Any]]] = []
    expected_letters: List[str] = []

    for _ in range(num_trials):
        perm = list(opt_texts)
        rng.shuffle(perm)
        perm_map = {letters[i]: perm[i] for i in range(4)}
        expected = [k for k, v in perm_map.items() if v == gt_text][0]
        expected_letters.append(expected)

        opt_str = "\n".join(f"{k}. {v}" for k, v in perm_map.items())
        prompt = (
            f"Question: {question}\n\nOptions:\n{opt_str}\n\n"
            "Select the single best option and wrap only the letter in <answer>X</answer>."
        )
        content: List[Dict[str, Any]] = []
        for ts, fpath in frames:
            content.append({"type": "text", "text": f"[t={ts:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"file://{fpath}"}})
        content.append({"type": "text", "text": prompt})
        convs.append(
            [
                {"role": "system", "content": "You are a precise video reasoning evaluator."},
                {"role": "user", "content": content},
            ]
        )

    responses = engine.chat_batch(convs, temperature=temperature, max_tokens=128)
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

        content: List[Dict[str, Any]] = []
        for ts, fpath in overview_frames:
            content.append({"type": "text", "text": f"[Overview frame t={ts:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"file://{fpath}"}})
        content.append({"type": "text", "text": instruction})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ]

        trace_turns: List[Dict[str, Any]] = []
        final_obj: Optional[Dict[str, Any]] = None

        for turn in range(max_zoom_turns + 1):
            raw = engine.chat_batch([messages], temperature=0.2, max_tokens=768)[0]
            parsed = extract_json_object(raw) or {}
            trace_turns.append({"turn": turn, "raw_response": raw, "parsed": parsed})
            messages.append({"role": "assistant", "content": raw})

            action = str(parsed.get("action", "")).lower()
            if action == "zoom" and turn < max_zoom_turns:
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
                    new_frames = [Path(p) for p in zoom_res.get("new_frames", [])][:6]
                    obs_content: List[Dict[str, Any]] = [
                        {"type": "text", "text": f"Zoomed clip [{s:.1f}s, {e:.1f}s] extracted {len(new_frames)} frames:"}
                    ]
                    for idx, fp in enumerate(new_frames):
                        if fp.exists():
                            est_t = s + idx / fps
                            obs_content.append({"type": "text", "text": f"[Zoom frame t={est_t:.1f}s]"})
                            obs_content.append({"type": "image_url", "image_url": {"url": f"file://{fp}"}})
                    obs_content.append(
                        {"type": "text", "text": "Continue reasoning. Either zoom again or return the final answer JSON."}
                    )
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
        return {"verifier_reward": reward, "final_output": final_obj, "turns": trace_turns}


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

        for idx in range(num_segs):
            s = round(idx * seg_len, 2)
            e = round(min(duration, (idx + 1) * seg_len), 2)
            seg_bounds.append((s, e))
            t_mid1 = s + 0.30 * (e - s)
            t_mid2 = s + 0.70 * (e - s)
            frames = extract_frames_at_timestamps(video_path, [t_mid1, t_mid2], tmp_dir / f"seg_{idx+1}")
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

        # Pick a widely separated non-redundant evidence subset for strong multi-hop reasoning
        node_map = {n["id"]: n for n in graph["canonical_nodes"]}
        subsets.sort(
            key=lambda sub: abs(
                node_map[sub[-1]]["bounding_interval"][0] - node_map[sub[0]]["bounding_interval"][0]
            ),
            reverse=True,
        )
        chosen = subsets[0]
        cert_spans = certified_evidence_spans(graph, chosen)
        temp_sig = induced_temporal_signature(graph, chosen)

        # Step 3: Counterfactual Slot-Omission MCQ generation
        chosen_desc = "\n".join(
            f"- {sid} ({node_map[sid]['bounding_interval'][0]:.1f}s-{node_map[sid]['bounding_interval'][1]:.1f}s): {node_map[sid]['caption']}"
            for sid in chosen
        )
        sig_desc = json.dumps(temp_sig)
        qa_prompt = (
            f"Given these {len(chosen)} non-redundant video events and their Allen temporal relations, write ONE challenging "
            "4-option multiple-choice reasoning question that STRICTLY requires integrating ALL listed events.\n"
            "Rules:\n"
            "1. Do NOT mention timestamps or 'first/second clip' in the question.\n"
            "2. Option A is the ground-truth answer integrating ALL events.\n"
            "3. Options B and C must be plausible slot-omission distractors reachable if one of the events were missed.\n"
            "4. Option D must be a plausible non-entailing distractor balanced in length.\n"
            "5. Avoid absurd distractors eliminable by commonsense alone.\n"
            "Return strictly valid JSON: "
            "{\"question\": \"...\", \"options\": {\"A\": \"...\", \"B\": \"...\", \"C\": \"...\", \"D\": \"...\"}, \"answer\": \"A\", \"reasoning\": \"...\"}\n\n"
            f"[Events]\n{chosen_desc}\n[Temporal Signature]\n{sig_desc}"
        )
        qa_raw = engine.chat_one("You synthesize rigorous counterfactual video reasoning questions.", qa_prompt, temperature=0.3, max_tokens=768)
        qa_obj = extract_json_object(qa_raw)
        if not qa_obj or not isinstance(qa_obj.get("options"), dict) or len(qa_obj["options"]) != 4:
            raise RuntimeError(f"Failed to parse valid 4-option QA JSON: {qa_raw[:300]}")

        question = str(qa_obj["question"])
        options = {k: str(qa_obj["options"][k]) for k in ["A", "B", "C", "D"]}
        gt_answer = parse_mcq_letter(str(qa_obj.get("answer", "A")))
        if gt_answer not in options:
            gt_answer = "A"

        # Step 4: Real Three-Blind + Real ffmpeg Visual Leave-One-Slot-Out Causal Audit
        uniform_12_ts = [round(i * duration / 11.0, 2) for i in range(12)]
        full_frames = extract_frames_at_timestamps(video_path, uniform_12_ts, tmp_dir / "audit_full")
        mid_frame = [full_frames[len(full_frames) // 2]] if full_frames else []
        shuffled_frames = list(full_frames)
        random.Random(123).shuffle(shuffled_frames)

        text_acc = evaluate_mcq_permuted(engine, question, options, gt_answer, [], num_trials=4, seed=11)
        single_acc = evaluate_mcq_permuted(engine, question, options, gt_answer, mid_frame, num_trials=4, seed=22)
        shuf_acc = evaluate_mcq_permuted(engine, question, options, gt_answer, shuffled_frames, num_trials=4, seed=33)
        full_acc = evaluate_mcq_permuted(engine, question, options, gt_answer, full_frames, num_trials=4, seed=44)

        slot_accs: Dict[str, float] = {}
        for slot_id, spans in cert_spans.items():
            masked_mp4 = tmp_dir / f"masked_{slot_id}.mp4"
            mask_cmd = build_ffmpeg_mask_command(str(video_path), str(masked_mp4), spans)
            subprocess.run(mask_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            masked_frames = extract_frames_at_timestamps(masked_mp4, uniform_12_ts, tmp_dir / f"audit_mask_{slot_id}")
            slot_accs[slot_id] = evaluate_mcq_permuted(
                engine, question, options, gt_answer, masked_frames, num_trials=4, seed=55
            )

        task_id = f"vt2_{video_id}_q01"
        audit_record = {
            "task_id": task_id,
            "full_video_acc": full_acc,
            "text_only_acc": text_acc,
            "single_frame_acc": single_acc,
            "shuffled_frame_acc": shuf_acc,
            "is_temporal_order_task": True,
            "leave_one_slot_out_acc": slot_accs,
            "student_pass_rate": full_acc,
        }
        audit_verdict = evaluate_causal_audit(audit_record)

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
            "capability_tags": ["coin_procedural", "multi_hop", "observability_contract"],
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
            video_path, overview_ts, task_dir / "environment/workspace/overview"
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

        # Step 6: Real Qwen3-VL-8B multi-turn student rollout with audited zoom_clip.py
        student_rollout = run_student_harbor_rollout(engine, task_dir, video_path, overview_frames, max_zoom_turns=2)

        elapsed = round(time.time() - t0, 2)
        return {
            "task_id": task_id,
            "video_id": video_id,
            "duration_sec": round(duration, 2),
            "elapsed_sec": elapsed,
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
            "causal_audit_raw": audit_record,
            "causal_audit_verdict": audit_verdict,
            "harbor_task_dir": str(task_dir),
            "oracle_ci_reward": oracle_reward,
            "student_rollout_reward": student_rollout["verifier_reward"],
            "student_rollout_output": student_rollout["final_output"],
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

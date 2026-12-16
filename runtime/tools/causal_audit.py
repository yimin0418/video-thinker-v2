#!/usr/bin/env python3
"""Causal Intervention (Leave-One-Slot-Out) & Three-Blind Auditor + pass@k Router.

Generates deterministic ffmpeg slot-masking commands and evaluates audit results
to certify question-level causal necessity and route verified tasks to SFT or RL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence


def build_ffmpeg_mask_command(
    input_video: str,
    output_video: str,
    masked_intervals: Sequence[Sequence[float]],
) -> List[str]:
    """Build deterministic ffmpeg command that blacks out all intervals in a slot closure."""
    if not masked_intervals:
        raise ValueError("masked_intervals must be non-empty.")
    cond = "+".join(f"between(t,{float(s):.3f},{float(e):.3f})" for s, e in masked_intervals)
    vf = f"drawbox=x=0:y=0:w=iw:h=ih:color=black@1.0:t=fill:enable='{cond}'"
    return [
        "ffmpeg",
        "-y",
        "-i",
        input_video,
        "-vf",
        vf,
        "-c:a",
        "copy",
        output_video,
    ]


def evaluate_causal_audit(
    audit_record: Dict,
    num_options: int = 4,
    min_full_acc: float = 0.5,
    min_slot_drop: float = 0.20,
    max_single_frame_acc: float = 0.35,
    max_shuffled_acc: float = 0.45,
    rl_pass_min: float = 0.20,
    rl_pass_max: float = 0.70,
) -> Dict:
    """Certify a candidate QA task across Three-Blind + Visual Leave-One-Slot-Out checks,
    then assign training split based on student pass@k.
    """
    chance = 1.0 / max(1, num_options)
    full_acc = float(audit_record["full_video_acc"])
    text_blind = float(audit_record["text_only_acc"])
    one_frame = float(audit_record["single_frame_acc"])
    shuffled = float(audit_record.get("shuffled_frame_acc", 0.0))
    slot_accs: Dict[str, float] = {
        k: float(v) for k, v in audit_record.get("leave_one_slot_out_acc", {}).items()
    }
    # The screening model's accuracy is not a measurement of student difficulty.
    observed = audit_record.get("student_pass_rate")
    student_pass_rate = None if observed is None else float(observed)
    if student_pass_rate is not None and not 0 <= student_pass_rate <= 1:
        raise ValueError("student_pass_rate must lie in [0, 1]")

    failures: List[str] = []
    if text_blind > chance + 1e-6:
        failures.append(f"text_blind_leak({text_blind:.3f} > {chance:.3f})")
    if one_frame > max_single_frame_acc:
        failures.append(f"single_frame_shortcut({one_frame:.3f} > {max_single_frame_acc:.3f})")
    if audit_record.get("is_temporal_order_task", True) and shuffled > max_shuffled_acc:
        failures.append(f"shuffled_order_shortcut({shuffled:.3f} > {max_shuffled_acc:.3f})")
    if full_acc < min_full_acc:
        failures.append(f"unsolvable_on_full_video({full_acc:.3f} < {min_full_acc:.3f})")

    slot_drops: Dict[str, float] = {}
    for slot_id, acc_without_slot in slot_accs.items():
        drop = full_acc - acc_without_slot
        slot_drops[slot_id] = round(drop, 4)
        if drop < min_slot_drop:
            failures.append(
                f"slot_not_causally_necessary({slot_id}: drop={drop:.3f} < {min_slot_drop:.3f})"
            )

    certified = len(failures) == 0

    if not certified:
        route = "reject"
    elif student_pass_rate is None:
        route = "unrouted"
    elif student_pass_rate > rl_pass_max:
        route = "drop_too_easy"
    elif student_pass_rate >= rl_pass_min:
        route = "route_rl"
    else:
        route = "route_sft_bootstrap"

    return {
        "task_id": audit_record.get("task_id", "unknown"),
        "certified": certified,
        "route": route,
        "failures": failures,
        "slot_drops": slot_drops,
        "student_pass_rate": round(student_pass_rate, 4) if student_pass_rate is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate causal & three-blind audit record.")
    parser.add_argument("--audit-json", required=True, help="Path to audit record JSON.")
    args = parser.parse_args()
    record = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    result = evaluate_causal_audit(record)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

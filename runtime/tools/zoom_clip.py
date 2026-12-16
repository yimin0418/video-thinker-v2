#!/usr/bin/env python3
"""Audited on-demand video clip inspection tool for Harbor containers.

Enforces the Video-Thinker v2 Observability Contract:
- Extracts high-FPS frames (and optional spatial crop) for [start, end] via ffmpeg.
- Appends each extracted interval to the audit log (.viewed_log.json).
- Emits structured JSON containing {"new_frames": [...]} for Multimodal Harbor Adapters
  and Claude Code's native image reader.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


def _append_audit_log(audit_path: Path, entry: Dict) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []
    if audit_path.exists():
        try:
            records = json.loads(audit_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []
    records.append(entry)
    audit_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def inspect_clip(
    video_path: str,
    start: float,
    end: float,
    fps: float = 2.0,
    crop: Optional[str] = None,
    out_dir: str = "/workspace/clips",
    audit_log: str = "/workspace/.viewed_log.json",
    dry_run: bool = False,
) -> Dict:
    if end <= start:
        raise ValueError(f"end ({end}) must be greater than start ({start})")
    if fps <= 0.0 or fps > 30.0:
        raise ValueError(f"fps ({fps}) must be in (0, 30]")

    clip_tag = f"clip_{start:.2f}_{end:.2f}_fps{fps:.1f}".replace(".", "p")
    target_dir = Path(out_dir) / clip_tag
    target_dir.mkdir(parents=True, exist_ok=True)

    duration = end - start
    expected_count = max(1, int(round(duration * fps)))
    frame_paths: List[str] = []

    if not dry_run:
        if not Path(video_path).is_file():
            raise FileNotFoundError(f"Video not mounted: {video_path}")
        if not shutil.which("ffmpeg"):
            raise FileNotFoundError("ffmpeg required for live extraction")
        vf_parts = [f"fps={fps}"]
        if crop:
            # crop format: w:h:x:y
            vf_parts.append(f"crop={crop}")
        vf_expr = ",".join(vf_parts)
        pattern = str(target_dir / "frame_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            video_path,
            "-vf",
            vf_expr,
            "-q:v",
            "3",
            pattern,
        ]
        subprocess.run(cmd, check=True)
        frame_paths = sorted(str(p) for p in target_dir.glob("frame_*.jpg"))
        if not frame_paths:
            raise ValueError("No frames extracted for this interval")
        mode = "ffmpeg_live"
    else:
        # An explicit dry run is reserved for testing the task package.
        for idx in range(expected_count):
            t_stamp = round(start + idx / fps, 3)
            stub = target_dir / f"frame_{idx + 1:04d}_{t_stamp:.2f}s.mock.json"
            stub.write_text(
                json.dumps(
                    {
                        "mock_frame": True,
                        "video_path": video_path,
                        "timestamp_sec": t_stamp,
                        "crop": crop,
                    }
                ),
                encoding="utf-8",
            )
            frame_paths.append(str(stub))
        mode = "dry_run_mock"

    entry = {
        "timestamp_utc": round(time.time(), 3),
        "video_path": video_path,
        "interval": [round(start, 3), round(end, 3)],
        "fps": fps,
        "crop": crop,
        "num_frames": len(frame_paths),
        "mode": mode,
    }
    _append_audit_log(Path(audit_log), entry)

    return {
        "status": "ok",
        "mode": mode,
        "interval": [round(start, 3), round(end, 3)],
        "fps": fps,
        "crop": crop,
        "new_frames": frame_paths,
        "audit_log": str(audit_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audited video clip inspector (Video-Thinker v2).")
    parser.add_argument("--video", required=True, help="Path to read-only source video.")
    parser.add_argument("--start", type=float, required=True, help="Start timestamp in seconds.")
    parser.add_argument("--end", type=float, required=True, help="End timestamp in seconds.")
    parser.add_argument("--fps", type=float, default=2.0, help="Sampling rate (default: 2.0).")
    parser.add_argument("--crop", default=None, help="Optional ffmpeg crop filter w:h:x:y.")
    parser.add_argument("--out-dir", default="/workspace/clips", help="Output directory for extracted frames.")
    parser.add_argument("--audit-log", default="/workspace/.viewed_log.json", help="Audit log path.")
    parser.add_argument("--dry-run", action="store_true", help="Run without ffmpeg/video for local CI.")
    args = parser.parse_args()

    try:
        res = inspect_clip(
            video_path=args.video,
            start=args.start,
            end=args.end,
            fps=args.fps,
            crop=args.crop,
            out_dir=args.out_dir,
            audit_log=args.audit_log,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

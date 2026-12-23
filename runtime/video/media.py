"""Video probing and frame extraction shared by smoke and production workflows."""

import math
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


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
    duration = float(out)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {out}")
    return duration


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
        out_jpg.unlink(missing_ok=True)
        if subprocess.run(cmd, check=False).returncode:
            continue
        if out_jpg.exists() and out_jpg.stat().st_size > 0:
            extracted.append((round(safe_ts, 3), out_jpg))
    return extracted

"""Fingerprint active code and locate read-only recordings from the two previous layouts."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from runtime.models.model_calls import digest, file_hash, read_json
from workflows.configuration import ROOT, input_path

# Values are digest(source.json["versions"]) for clean exports of these commits.
# A different build, even with the same config, must not be silently substituted.
_PREVIOUS = {
    "5d6b1cfa3262473e070a028467aa1ff63b277bc9e44db8930f0730b6486b6472": "73bfc14",
    "6e633b8a6d5c7241b8ac32ac5e11b758e7642179d333967be1d0e7153bdc28bd": "c97a9d6",
}


def versions(root=ROOT):
    """Keep legacy scripts and downstream training independent of synthesis."""
    patterns = [
        "prompts/**/*.txt", "prompts/**/*.py", "workflows/**/*.py", "runtime/__init__.py",
        *(f"runtime/{part}/**/*.py" for part in ("models", "video", "reasoning", "evaluation", "export")),
    ]
    return {p.relative_to(root).as_posix(): file_hash(p)
            for pattern in patterns for p in sorted(root.glob(pattern)) if p.is_file()}


def item_key(source_id, run_info, path):
    return digest([source_id, run_info, str(path)])[:24]


class PreviousRecordings:
    """Index old metadata once, only on an offline replay miss.

    Match the original run key, input hashes, resolved path and full settings.
    Never copy recordings to a new run or combine them with fresh responses.
    """

    def __init__(self, items, current_versions):
        self.items = items
        self.prompts = {Path(p).name: sha for p, sha in current_versions.items() if p.endswith(".txt")}

    @cached_property
    def index(self):
        entries = {}
        for meta in self.items.glob("?" * 24 + "/source.json"):
            if meta.parent.is_symlink():
                continue
            try:
                old = read_json(meta)
                files = old["versions"]
                revision = _PREVIOUS.get(digest(files))
                if not revision:
                    continue
                if any(self.prompts.get(Path(p).name) != sha for p, sha in files.items() if p.endswith(".txt")):
                    continue
                config = old["config"]
                identity = {"annotation": old["annotation"], "video": old["video"]}
                source_id = digest(identity)
                path = Path(old["source"])
                key = item_key(source_id, {"versions": files, "config": config}, path)
                if key != old["item"] or key != meta.parent.name or not path.is_absolute():
                    continue
                signature = (revision, source_id, input_path(path), digest(config))
            except (KeyError, TypeError, ValueError, OSError):
                continue  # Unrelated partial runs must not break this input's replay.
            entries.setdefault(signature, []).append(key)
        return entries

    def find(self, source_id, path, config):
        for revision in _PREVIOUS.values():
            settings = config
            if revision == "c97a9d6":
                if config["mode"] != "workflow" or config["mode_version"] != "1":
                    continue
                settings = {k: v for k, v in config.items() if k not in {"mode", "control", "mode_version"}}
            keys = self.index.get((revision, source_id, path, digest(settings)), [])
            if len(keys) > 1:
                raise ValueError("Multiple matching archived inputs. Replay from the original checkout.")
            if keys:
                return keys[0], settings, revision
        return None

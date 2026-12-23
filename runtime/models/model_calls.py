"""Fixed, schema-checked model calls. Replay reads only recorded responses."""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from runtime.models.vlm_client import (
    LocalVllmRunner,
    OpenAICompatVLMClient,
    encode_image_b64,
)


def is_deepseek_flash(config):
    return (config["backend"] == "http" and config["model"] == "deepseek-flash"
            and config["base_url"].rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"})


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def save_json(path: Path, obj, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for value in obj if lines else [obj]:
                json.dump(value, f, indent=None if lines else 2, ensure_ascii=False, allow_nan=False)
                f.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_response(raw):
    # Accept an optional single JSON fence, never a prose fragment or multiple answers.
    fenced = re.fullmatch(r"\s*`{3}(?:json)?\s*(.*?)\s*`{3}\s*", raw, re.S | re.I)
    result = json.loads(fenced.group(1) if fenced else raw)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


class Backend:
    """Lazily load the engine. Prompts receive images in order without file metadata."""

    def __init__(self, config: dict, *, api_key=None):
        self.config = config
        self._api_key = api_key
        self.client = None

    def generate(self, prompt, frames, sampling):
        cfg = self.config
        local = cfg["backend"] == "vllm"
        if self.client is None:
            if local:
                self.client = LocalVllmRunner(cfg["model"], tp=cfg["tp"])
            elif cfg["backend"] == "http":
                flash = is_deepseek_flash(cfg)
                key = self._api_key or (os.environ.get("DEEPSEEK_API_KEY") if flash else None)
                key = key or os.environ.get("VT2_API_KEY")
                if flash and not key:
                    raise ValueError("DeepSeek Flash requires DEEPSEEK_API_KEY or VT2_API_KEY")
                self.client = OpenAICompatVLMClient(
                    cfg["base_url"], cfg["model"], key or "EMPTY", flash_json=flash
                )
            else:
                raise ValueError("No model configured. Supply observations or use --backend http/vllm.")
        content = []
        for frame in frames:
            uri = frame.resolve().as_uri() if local else encode_image_b64(frame)
            content.append({"type": "image_url", "image_url": {"url": uri}})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if local:
            return self.client.chat_batch([messages], **sampling)[0]
        return self.client.chat(messages, retries=1, **sampling)


class ModelCalls:
    """A cache miss in replay mode is an error, even if a live backend is available."""

    def __init__(self, directory: Path, backend: Backend, config: dict, replay: bool):
        self.directory = directory
        self.backend = backend
        self.config = config
        self.replay = replay
        self.hits = self.requests = 0
        self._frame_hashes = {}

    def __call__(self, key, prompt, frames, validate):
        cfg = self.config
        if cfg["backend"] == "offline":
            raise ValueError(f"{key} needs a model. Supply observations or use --backend http/vllm.")
        audit = key.startswith("audit_")
        # Match decoding seeds across views of the same trial, regardless of call order.
        trial_id = key.rsplit("_", 1)[-1] if audit else key
        seed = int(digest([cfg["seed"], trial_id])[:7], 16)
        for frame in frames:
            if frame not in self._frame_hashes:
                self._frame_hashes[frame] = file_hash(frame)
        request = {
            "key": key, "prompt": prompt, "frames": [self._frame_hashes[p] for p in frames],
            "seed": seed, "temperature": cfg["audit_temperature"] if audit else 0.0,
            "max_tokens": 128 if audit else 4096,
        }
        path = self.directory / (digest(request) + ".json")
        if path.is_file():
            record = read_json(path)
            if record["request"] != request:
                raise ValueError(f"Invalid checkpoint for {key}")
            result = parse_response(record["attempts"][-1]["response"])
            validate(result)
            self.hits += 1
            return result
        if self.replay:
            raise FileNotFoundError(f"Missing recorded response for {key}: {path.name}")
        attempts = []
        for i in range(cfg["retries"] + 1):
            sampling = dict(temperature=request["temperature"], max_tokens=request["max_tokens"], seed=seed+i)
            attempt = {"sampling": sampling}
            attempts.append(attempt)
            try:
                self.requests += 1
                raw = self.backend.generate(prompt, frames, sampling)
                usage = getattr(getattr(self.backend, "client", None), "last_usage", None)
                if isinstance(usage, dict) and usage:
                    attempt["usage"] = usage
                attempt["response"] = raw
                result = parse_response(raw)
                validate(result)
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                attempt["error"] = str(exc)
                if i == cfg["retries"]:
                    save_json(self.directory / "failed" / path.name, {"request": request, "attempts": attempts})
                    raise RuntimeError(f"{key} failed after {i+1} attempts: {exc}") from exc
            else:
                save_json(path, {"request": request, "attempts": attempts})
                return result

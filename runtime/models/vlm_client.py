#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible VLM client for local vLLM / Qwen3-VL-8B.

Uses pure Python 3.9+ stdlib (`urllib.request`) so it works identically inside
the H200 vLLM container, Harbor verifiers, or local Mac dev machines.
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward an authenticated model request to a redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def encode_image_b64(image_path: Path) -> str:
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the first valid JSON object from model output."""
    text = text.strip()
    # Strip markdown code fences if present
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced + [text]
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback: scan balanced braces
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        return None
    return None


class OpenAICompatVLMClient:
    """Client for local vLLM (`http://127.0.0.1:8000/v1`) or OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen3-VL-8B-Instruct",
        api_key: str = "EMPTY",
        timeout_sec: int = 180,
        flash_json: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.flash_json = flash_json
        self.last_usage = {}
        self._opener = urllib.request.build_opener(_NoRedirect()) if flash_json else None

    def health_check(self) -> bool:
        url = self.base_url[:-3] + "/health" if self.base_url.endswith("/v1") else f"{self.base_url}/health"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def wait_until_ready(self, max_wait_sec: int = 600, poll_sec: int = 5) -> None:
        deadline = time.time() + max_wait_sec
        while time.time() < deadline:
            if self.health_check():
                return
            time.sleep(poll_sec)
        raise TimeoutError(f"VLM server at {self.base_url} did not become ready within {max_wait_sec}s.")

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        retries: int = 3,
        seed: Optional[int] = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.flash_json:
            # The audit expects one short JSON answer within 128 output tokens.
            payload.update(thinking={"type": "disabled"}, response_format={"type": "json_object"})
        self.last_usage = {}
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Optional[Exception] = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                request = self._opener.open if self._opener else urllib.request.urlopen
                with request(req, timeout=self.timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                    self.last_usage = {
                        k: v for k, v in (parsed.get("usage") or {}).items()
                        if k in {"prompt_tokens", "completion_tokens", "total_tokens",
                                 "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"}
                        and type(v) is int
                    }
                    return parsed["choices"][0]["message"]["content"] or ""
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(min(10, 2 * (attempt + 1)))
        raise RuntimeError(f"VLM chat request failed after {retries} retries: {last_err}")

    def ask_with_frames(
        self,
        system_prompt: str,
        user_prompt: str,
        frame_paths: Sequence[Path] = (),
        frame_labels: Optional[Sequence[str]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        content: List[Dict[str, Any]] = []
        for idx, fpath in enumerate(frame_paths):
            if not fpath.exists():
                continue
            if frame_labels and idx < len(frame_labels):
                content.append({"type": "text", "text": frame_labels[idx]})
            content.append({"type": "image_url", "image_url": {"url": encode_image_b64(fpath)}})
        content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)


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
        seed: Optional[int] = None,
    ) -> List[str]:
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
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

"""Keep an exhausted, malformed blind answer from cancelling unrelated questions."""

from __future__ import annotations

from runtime.models.model_calls import digest, file_hash, parse_response, read_json
from runtime.evaluation.audit import audit_candidate


class _UnusableTrial(Exception):
    pass


def _malformed_record(calls, key, prompt, frames, validate):
    """Only accept a trace of exhausted schema failures for this exact request."""
    if not hasattr(calls, "directory"):
        return False
    cfg = calls.config
    trial_id = key.rsplit("_", 1)[-1]
    seed = int(digest([cfg["seed"], trial_id])[:7], 16)
    request = dict(
        key=key,
        prompt=prompt,
        frames=[file_hash(p) for p in frames],
        seed=seed,
        temperature=cfg["audit_temperature"],
        max_tokens=128,
    )
    failed = calls.directory / "failed" / (digest(request) + ".json")
    if not failed.is_file():
        return False
    record = read_json(failed)
    attempts = record.get("attempts", [])
    if record.get("request") != request or len(attempts) != cfg["retries"] + 1:
        raise ValueError(f"Invalid failure record for {key}")
    for i, attempt in enumerate(attempts):
        if (
            "response" not in attempt
            or "error" not in attempt
            or attempt.get("sampling")
            != dict(temperature=cfg["audit_temperature"], max_tokens=128, seed=seed + i)
        ):
            return False
        try:
            validate(parse_response(attempt["response"]))
        except (TypeError, ValueError):
            continue
        raise ValueError(f"Failure record contains a valid response for {key}")
    return True


def checked_audit(task, frames, calls, config):
    def ask(key, prompt, images, validate):
        # Reuse the documented rejection on resume and replay. Never turn an invalid
        # answer into a low shortcut score or a passing answer.
        if hasattr(calls, "directory") and (calls.directory / "failed").is_dir():
            if _malformed_record(calls, key, prompt, images, validate):
                raise _UnusableTrial(key)
        try:
            return calls(key, prompt, images, validate)
        except RuntimeError:
            if _malformed_record(calls, key, prompt, images, validate):
                raise _UnusableTrial(key) from None
            raise

    try:
        return audit_candidate(task, frames, ask, config)
    except _UnusableTrial as exc:
        return dict(
            passed=False,
            complete=False,
            failures=["invalid_solver_response"],
            invalid_trial=str(exc),
            conditions={},
        )

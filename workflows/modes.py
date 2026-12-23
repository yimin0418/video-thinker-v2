"""Registry of trusted synthesis controllers. Configuration only selects a registered name."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict

from workflows.agent_control import agent, hybrid
from workflows.control import ControlContext


@dataclass(frozen=True)
class Mode:
    name: str
    control: str
    description: str
    version: str
    run: Callable[[ControlContext], None]

    @property
    def uses_agent(self):
        return self.control != "workflow"


_registry: Dict[str, Mode] = {}


def register_mode(name: str, *, control: str, description: str, version: str):
    """Register a controller at import time. Bump version for changes outside the repo."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", name):
        raise ValueError("Invalid synthesis mode name")
    if control not in ("workflow", "hybrid", "agent"):
        raise ValueError("Expected workflow, hybrid or agent control")
    if not all(isinstance(v, str) and v.strip() for v in (description, version)):
        raise ValueError("Mode description and version must be nonempty strings")

    def register(fn):
        if not callable(fn):
            raise TypeError("A controller must be callable")
        if name in _registry:
            raise ValueError(f"Mode already registered: {name}")
        _registry[name] = Mode(name, control, description, version, fn)
        return fn

    return register


def get_mode(name: str) -> Mode:
    if not isinstance(name, str) or name not in _registry:
        raise ValueError(f"Unknown synthesis mode {name!r}. Choose from {', '.join(_registry)}")
    return _registry[name]


def list_modes():
    return tuple(_registry.values())


@register_mode("workflow", control="workflow", version="1",
               description="Python generates and submits every eligible candidate.")
def workflow(ctx: ControlContext):
    for candidate in ctx.generate():
        ctx.submit(candidate["id"])
    ctx.stop("completed")


register_mode("hybrid", control="hybrid", version="1",
              description="Python generates candidates. The agent inspects events and selects a batch.")(hybrid)
register_mode("agent", control="agent", version="1",
              description="The agent plans generation, inspects events and adapts to audit feedback.")(agent)

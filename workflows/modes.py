"""Compatibility imports for the mode registry, now in workflows.registry."""

from workflows.base import ControlContext
from workflows.registry import (
    Mode,
    _registry as _registry,
    agent,
    get_mode,
    hybrid,
    list_modes,
    register_mode,
    workflow,
)

__all__ = ["Mode", "ControlContext", "get_mode", "list_modes", "register_mode", "workflow", "hybrid", "agent"]

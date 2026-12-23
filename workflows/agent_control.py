"""Compatibility imports for the agent-enabled workflows in workflows.pipelines."""

from workflows.pipelines._controller import (
    AgentController,
    _preview as _preview,
    _target as _target,
    _validate as _validate,
)
from workflows.pipelines.agent import agent
from workflows.pipelines.hybrid import hybrid

_Controller = AgentController
__all__ = ["agent", "hybrid"]

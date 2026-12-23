"""Registered workflows and the shared video synthesis runner."""
import sys

# Archived study scripts import these modules from workflows.
from runtime.evaluation import audit, checked_audit, confirmation
from runtime.export import export

for _module in (audit, checked_audit, confirmation, export):
    sys.modules[f"{__name__}.{_module.__name__.split('.')[-1]}"] = _module

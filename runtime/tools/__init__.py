"""Pre-reorganization imports used by archived studies.

Expose the original module identities, including private helper functions.
Executable tools have thin wrappers so python -m still works.
"""
import sys
from importlib import import_module

_GROUPS = {
    "models": ("vlm_client",),
    "video": ("extraction", "grounding", "keyframes", "landmarks", "locate", "media", "moments", "onset"),
    "reasoning": ("authoring", "changes", "relations", "triples"),
    "evaluation": ("options",),
    "training": ("metrics", "multimodal_adapter"),
}
for group, names in _GROUPS.items():
    for name in names:
        module = import_module(f"runtime.{group}.{name}")
        globals()[name] = sys.modules[f"{__name__}.{name}"] = module

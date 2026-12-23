"""Compatibility for previously recorded experiments importing runtime.model_calls."""
import sys

from runtime.models import model_calls

sys.modules[__name__] = model_calls

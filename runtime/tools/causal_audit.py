"""Compatibility entry point. New commands use python -m runtime.legacy.causal_audit."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime.legacy import causal_audit

if __name__ == "__main__":
    causal_audit.main()
else:
    sys.modules[__name__] = causal_audit

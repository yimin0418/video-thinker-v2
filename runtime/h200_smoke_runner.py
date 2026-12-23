"""Compatibility entry point. New commands use python -m runtime.legacy.h200_smoke_runner."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.legacy import h200_smoke_runner

if __name__ == "__main__":
    h200_smoke_runner.main()
else:
    sys.modules[__name__] = h200_smoke_runner

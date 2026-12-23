"""Compatibility entry point. New commands use python -m runtime.legacy.batch_runner."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.legacy import batch_runner

if __name__ == "__main__":
    batch_runner.main()
else:
    sys.modules[__name__] = batch_runner

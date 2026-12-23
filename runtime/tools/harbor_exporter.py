"""Compatibility entry point. New commands use python -m runtime.export.harbor_exporter."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime.export import harbor_exporter

if __name__ == "__main__":
    harbor_exporter.main()
else:
    sys.modules[__name__] = harbor_exporter

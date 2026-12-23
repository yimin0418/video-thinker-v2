"""Compatibility entry point. New commands use python -m runtime.reasoning.graph_builder."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime.reasoning import graph_builder

if __name__ == "__main__":
    graph_builder.main()
else:
    sys.modules[__name__] = graph_builder

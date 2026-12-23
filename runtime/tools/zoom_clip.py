"""Compatibility entry point. New commands use python -m runtime.export.zoom_clip."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime.export import zoom_clip

if __name__ == "__main__":
    zoom_clip.main()
else:
    sys.modules[__name__] = zoom_clip

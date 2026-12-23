"""Look up Video-Thinker prompt templates by their unique file stems."""

from pathlib import Path


def _catalog(root: Path) -> dict[str, Path]:
    paths = {}
    for path in sorted(root.glob("*/*.txt")):
        if not path.is_file():
            continue
        if path.stem in paths:
            raise ValueError(f"duplicate prompt name {path.stem!r}: {paths[path.stem]} and {path}")
        paths[path.stem] = path
    return paths


_PROMPTS = _catalog(Path(__file__).resolve().parent)


def prompt_path(name: str) -> Path:
    """Resolve an exact stem such as 'caption' without interpreting paths or globs."""
    if not isinstance(name, str) or name not in _PROMPTS:
        raise ValueError(f"unknown prompt name: {name!r}")
    return _PROMPTS[name]


def load_prompt(name: str) -> str:
    """Read the UTF-8 template, leaving whitespace intact for the caller."""
    return prompt_path(name).read_text(encoding="utf-8")

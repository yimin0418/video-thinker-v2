"""Public CLI and compatibility imports for existing synthesis scripts."""
import json
import sys

from workflows.configuration import DEFAULT_CONFIG, ROOT, configuration, parse_args
from workflows.runner import prepare, process, read_source, run, sample_annotation, sources

__all__ = [
    "DEFAULT_CONFIG", "ROOT", "configuration", "parse_args", "prepare",
    "process", "read_source", "run", "sample_annotation", "sources", "main",
]


def main(argv=None):
    args = parse_args(argv)
    try:
        info = run(args)
    except (ValueError, OSError) as exc:
        print(f"Synthesis error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return int(info["errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())

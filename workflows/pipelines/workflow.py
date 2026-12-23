"""Generate and submit all eligible candidates in their original order."""

from workflows.base import ControlContext


def workflow(ctx: ControlContext) -> None:
    for candidate in ctx.generate():
        ctx.submit(candidate["id"])
    ctx.stop("completed")

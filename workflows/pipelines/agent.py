"""Plan generation and review candidates one at a time."""

from workflows.base import ControlContext
from workflows.pipelines._controller import AgentController


def agent(ctx: ControlContext) -> None:
    """Choose generation and submissions incrementally, with feedback after each review."""
    controller = AgentController(ctx, "agent")
    remaining = list(ctx.families)
    pending = {}
    feedback = []
    for steps_left in range(ctx.max_steps, 0, -1):
        decision = controller.decide(
            steps_left, pending.values(), remaining_families=remaining, feedback=feedback,
        )
        action = decision["action"]
        if action == "finish":
            ctx.stop("finished")
            return
        if action == "inspect":
            controller.inspect(decision["event_id"])
        elif action == "generate":
            family = decision["family"]
            remaining.remove(family)
            for candidate in ctx.generate(family):
                pending[candidate["id"]] = candidate
        elif action == "submit":
            candidate_id = decision["id"]
            candidate = pending.pop(candidate_id)
            review = ctx.submit(candidate_id)
            feedback.append(dict(
                id=candidate_id, family=candidate["family"],
                status=review["status"], failures=review["failures"],
            ))
    ctx.stop("step_limit")

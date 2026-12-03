"""Langfuse labels for the runners: one labelled trace per message.
The graphs trace their own steps; this adds who asked, the case and turn, and how it ended."""

from contextlib import contextmanager
from datetime import datetime

from langfuse import get_client, propagate_attributes

import maya.config  # noqa: F401  (loads the LANGFUSE_* keys from .env first)

# Names this run, in the record file and in Langfuse, so its traces can be found.
RUN_STAMP = f"{datetime.now():%Y%m%d-%H%M%S}"

langfuse = get_client()


def require_langfuse() -> None:
    """Stop before any model call if Langfuse rejects the keys: it would record nothing,
    silently."""
    if not langfuse.auth_check():
        raise SystemExit("Langfuse rejected the keys in .env, so this run would record nothing.")


@contextmanager
def traced_turn(name: str, message: str, *, conversation: str, user_id: str, tags: list[str],
                metadata: dict):
    """One trace for one message. Use as `with traced_turn(...) as root:`.
    session_id groups a conversation's turns; user_id, tags and metadata go on every step inside."""
    with propagate_attributes(
        session_id=f"{conversation}-{RUN_STAMP}",
        user_id=user_id,
        tags=tags,
        metadata={**metadata, "run": RUN_STAMP},
    ):
        with langfuse.start_as_current_observation(as_type="agent", name=name, input=message) as root:
            yield root


def finish_turn(root, answer: str, metadata: dict) -> str | None:
    """Put the answer and the outcome on the root span; return the trace's link."""
    root.update(output=answer, metadata=metadata)
    return langfuse.get_trace_url()


def turn_status(webex_results: list) -> str:
    """Where the turn got to, in the spec's words (completed, blocked, pending, needs_human,
    failed): Webex's own status if Webex ran; a Maya answer or refusal is completed."""
    return webex_results[-1].status if webex_results else "completed"


def turn_outcome(refused: bool, webex_results: list) -> str:
    """What the user got, kept apart from the status: "webex", "refused" or "answered"."""
    if webex_results:
        return "webex"
    return "refused" if refused else "answered"

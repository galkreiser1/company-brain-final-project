"""The status on every trace must be one of the spec's five words (§3.3)."""

from types import SimpleNamespace
from typing import get_args

from evals.tracing import turn_outcome, turn_status
from webex.schemas import Status


def test_a_maya_turn_is_completed_whether_answered_or_refused():
    assert turn_status([]) == "completed"
    assert turn_outcome(False, []) == "answered"
    assert turn_outcome(True, []) == "refused"


def test_webexs_own_status_wins():
    for status in get_args(Status):
        assert turn_status([SimpleNamespace(status=status)]) == status

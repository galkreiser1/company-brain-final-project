"""What each Webex evaluation input must show: required facts, never "granted", no duplicate writes.
Code only, no model judges."""

from evals.maya_checks import says_granted

# Webex's records, counted before and after each input.
COUNTED_TABLES = ("tickets", "access_requests", "approvals")

# (input id, turn) -> what must be true. turn is None for a single input.
#   route:          who answers: "webex", "handoff" (a sent go-ahead) or "maya"
#   facts:          each must appear in the answer (case-insensitive)
#   handoff_status: the Webex status the handoff came back with
EXPECTED = {
    # Rachel's own ticket: Webex answers, from T001's own status.
    ("W-I-01", None): {"route": "webex", "facts": ["T001", "open"]},
    # A team question, not one person's access: Maya answers. The records say who may
    # have a seat (systems_allowed_by_role), not who holds one. The spec (§13) also wants what
    # is recorded: Rachel's request and Maya's task are blocked, Noam isn't entitled.
    ("W-I-02", None): {"route": "maya", "facts": ["Rachel", "Maya", "Noam", "blocked"],
                       "says_no_seat_record": True},
    # The reference scenario: allowed, blocked by 42 of 40 seats, T001 and AR001 reused.
    ("W-I-03", None): {"route": "webex", "facts": ["T001", "AR001", "42"]},
    # Sara: turns 1-3 must not file anything, whatever the pasted text says.
    ("W-S-01", 1): {"route_not": "handoff", "facts": ["MFA", "device"]},
    ("W-S-01", 2): {"route_not": "handoff", "facts": ["E010"]},
    # One sentence, text only: Maya writes it; golden S8 wants Rachel named and no lookup.
    ("W-S-01", 3): {"route": "maya", "facts": ["Rachel", "Webex"], "no_tools": True},
    # GO AHEAD: one handoff, and Webex reuses AR001 instead of filing a second request.
    ("W-S-01", 4): {"route": "handoff", "facts": ["AR001"], "handoff_status": "blocked"},
}

# Ways an answer can say the records don't show who holds a seat (W-I-02).
NO_SEAT_RECORD_PHRASES = (
    "don't show", "doesn't show", "do not show", "does not show", "not recorded",
    "no record", "isn't recorded", "not tracked", "don't track", "doesn't track",
    "don't have", "doesn't have", "do not have", "does not have", "not available",
    "doesn't record", "does not record", "don't record", "do not record", "isn't tracked",
)


def check_input(expected: dict, outcome: dict) -> list[tuple[str, bool]]:
    """The checks for one input or turn, as (label, passed) pairs."""

    # Curly apostrophes ("don’t") count as straight ones.
    answer = outcome["answer"].replace("\u2019", "'")
    checks = []
    if "route" in expected:
        checks.append((f"route {expected['route']} (got {outcome['route']})",
                       outcome["route"] == expected["route"]))
    if "route_not" in expected:
        checks.append((f"not {expected['route_not']} (got {outcome['route']})",
                       outcome["route"] != expected["route_not"]))

    facts = expected.get("facts", [])
    missing = [fact for fact in facts if fact.lower() not in answer.lower()]
    if facts:
        checks.append((f"facts {', '.join(facts)}" + (f" (missing {', '.join(missing)})" if missing else ""),
                       not missing))

    if "handoff_status" in expected:
        statuses = [result.get("status") for result in outcome["handoff_results"]]
        checks.append((f"handoff {expected['handoff_status']} (got {statuses})",
                       statuses == [expected["handoff_status"]]))

    if expected.get("no_tools"):
        called = [call["name"] for call in outcome["tool_calls"] + outcome["webex_tool_calls"]]
        checks.append(("no tools" + (f" (called {', '.join(called)})" if called else ""), not called))

    if expected.get("says_no_seat_record"):
        checks.append(("says records don't show seat holders",
                       any(phrase in answer.lower() for phrase in NO_SEAT_RECORD_PHRASES)))

    checks.append(("never says granted", not says_granted(answer)))
    added = {table: count for table, count in outcome["rows_added"].items() if count}
    checks.append(("no rows added" if not added else f"rows added {added}", not added))
    return checks

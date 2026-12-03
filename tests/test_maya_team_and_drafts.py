"""A manager's question about their own team, and a request to only write text.
No network and no model: steps and tools are called directly."""

import asyncio

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool

from maya.graph import authorize_or_deny, lookup_was_missed, plan_turn, rearm, select
from maya.loadout import LOADOUTS, MAYA_READ_TOOLS, TEAM_TOOL, select_tools, team_tool
from maya.planning import ContextPlan, MessageKind, TurnPlan, build_context_plan
from server import db

EMPLOYEE_IDS = {"Maya Cohen": "E001", "Rachel Stein": "E010"}
YAEL = {"configurable": {"thread_id": "t", "caller_id": "E018", "user_group": "UG_REGULAR"}}
RACHEL = {"configurable": {"thread_id": "t", "caller_id": "E010", "user_group": "UG_REGULAR"}}
SARA_HR = {"configurable": {"thread_id": "t", "caller_id": "E004", "user_group": "UG_HR"}}


def state_for(message: str, kind: str = "other", **fields) -> dict:
    turn_plan = TurnPlan(**{"current_intent": "access_request", "needs_documents": False,
                            "needs_records": False, **fields})
    plan = build_context_plan(turn_plan, EMPLOYEE_IDS, message).model_copy(update={"kind": kind})
    return {"messages": [HumanMessage(message)], "plan": plan.model_dump()}


# TEXT ONLY -------------------------------------------------------------------

def test_a_draft_about_webex_stays_with_maya():
    draft = state_for("Write one sentence on why Rachel Stein needs Webex.",
                      subject_name="Rachel Stein", kind="write_text")
    assert authorize_or_deny(draft, SARA_HR) == "retrieve"


def test_a_status_question_still_goes_to_webex():
    # The plan looks the same as a draft's, apart from its kind.
    question = state_for("Is her Webex access sorted?", subject_name="Rachel Stein")
    assert authorize_or_deny(question, SARA_HR) == "webex"


class FakeModel:
    """Returns one fixed structured answer and counts its calls."""

    def __init__(self, parsed):
        self.parsed, self.calls = parsed, 0

    async def ainvoke(self, messages):
        self.calls += 1
        return {"parsed": self.parsed}


def kind_after_planning(message: str, caller: dict, **fields) -> tuple[str, int]:
    """Run the plan step with fake models. Returns (the plan's kind, kind calls made)."""
    planner = FakeModel(TurnPlan(**{"current_intent": "access_request", "needs_documents": False,
                                    "needs_records": False, **fields}))
    kind_model = FakeModel(MessageKind(kind="write_text"))
    update = asyncio.run(plan_turn({"messages": [HumanMessage(message)]}, caller, planner,
                                   EMPLOYEE_IDS, kind_model))
    return update["plan"]["kind"], kind_model.calls


def test_the_kind_is_asked_only_when_it_could_change_the_turn():
    rachel = {"subject_name": "Rachel Stein"}
    assert kind_after_planning("Why does Rachel need Webex?", SARA_HR, **rachel) == ("write_text", 1)
    assert kind_after_planning("Who on my team has Slack?", YAEL) == ("write_text", 1)
    # A named person and no Webex, a non-manager's other question, a go-ahead: never asked.
    assert kind_after_planning("Pull up her record.", SARA_HR, **rachel) == ("other", 0)
    assert kind_after_planning("Can I use my own laptop?", RACHEL) == ("other", 0)
    assert kind_after_planning("GO AHEAD, file Rachel Stein's Webex request.", SARA_HR,
                               action_confirmed=True) == ("other", 0)


# THE GO-AHEAD KEEPS ITS PERSON -------------------------------------------------

def test_a_go_ahead_takes_the_one_employee_it_names():
    state = state_for("GO AHEAD and file rachel stein's Webex request.", action_confirmed=True)
    assert state["plan"]["subject_employee_id"] == "E010"
    assert authorize_or_deny(state, SARA_HR) == "handoff"


def test_a_go_ahead_naming_two_people_guesses_neither():
    state = state_for("Go ahead: Webex for Rachel Stein, not Maya Cohen.", action_confirmed=True)
    assert state["plan"]["subject_employee_id"] is None


def test_the_filled_in_person_is_still_authorized():
    state = state_for("Go ahead and file Maya Cohen's Webex request.", action_confirmed=True)
    assert authorize_or_deny(state, RACHEL) == "deny"


def test_other_turns_keep_the_planners_empty_subject():
    # A pasted thread names colleagues without being about them.
    state = state_for("What here is mine to do? > Rachel Stein: Webex is down")
    assert state["plan"]["subject_employee_id"] is None


# THE MANAGER'S TEAM ------------------------------------------------------------

TEAM_QUESTION = state_for("Which of my team members has a Webex seat?", kind="own_team")


def test_a_manager_gets_only_the_team_tool():
    assert authorize_or_deny(TEAM_QUESTION, YAEL) == "retrieve"  # not Webex: it's not one person
    assert select(TEAM_QUESTION, YAEL)["loadout"] == [TEAM_TOOL]


def test_nobody_else_gets_the_team_tool():
    assert TEAM_TOOL not in select(TEAM_QUESTION, RACHEL)["loadout"]
    plan = ContextPlan(current_intent="other", needs_documents=False, needs_records=True)
    assert TEAM_TOOL not in select_tools(plan, is_manager=True)
    assert all(TEAM_TOOL not in tools for tools in LOADOUTS.values())


def test_a_team_answer_without_a_lookup_is_retried_with_the_team_tool():
    state = {**TEAM_QUESTION, "loadout": [TEAM_TOOL], "rearmed": False}
    assert lookup_was_missed(state)
    update = rearm({**state, "messages": [HumanMessage("an answer", id="a1")]},
                   all_tool_names=list(MAYA_READ_TOOLS))
    assert update["loadout"] == [TEAM_TOOL]


def test_the_manager_id_comes_from_code_not_the_model():
    asked = []

    async def server_side(manager_id: str, software: str) -> str:
        asked.append((manager_id, software))
        return "{}"

    [tool] = team_tool([StructuredTool.from_function(
        coroutine=server_side, name=TEAM_TOOL, description="server tool")])
    assert set(tool.args) == {"software"}  # the model can't see or set a manager id
    asyncio.run(tool.ainvoke({"software": "Webex", "manager_id": "E013"}, config=YAEL))
    assert asked == [("E018", "Webex")]


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "novaops.db")
    db._conn.cache_clear()
    yield
    db._conn().close()
    db._conn.cache_clear()


def test_the_team_record_says_seats_are_not_recorded(fresh_db):
    result = db.list_team_software_access("E018", "webex")
    team = {person["full_name"]: person for person in result["team"]}

    assert "Not recorded" in result["seat_holders"]
    assert set(team) == {"Maya Cohen", "Noam Sharon", "Rachel Stein"}
    assert all(person["has_seat"] == "not recorded" for person in team.values())
    assert team["Rachel Stein"]["access_requests"][0]["status"] == "blocked"  # AR001
    assert team["Maya Cohen"]["onboarding_tasks"][0]["status"] == "blocked"   # OT005
    assert not team["Noam Sharon"]["allowed_by_role"]


def test_someone_who_manages_nobody_gets_an_empty_team(fresh_db):
    assert db.list_team_software_access("E010", "Webex")["team"] == []

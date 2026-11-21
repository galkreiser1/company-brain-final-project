"""A person's equipment question gets both lookups from code: tasks and inventory. (No model.)"""

from maya.graph import equipment_lookups
from maya.planning import TurnPlan, build_context_plan

EMPLOYEE_IDS = {"Maya Cohen": "E001"}


def plan_for(intent: str, subject: str = ""):
    turn_plan = TurnPlan(current_intent=intent, needs_documents=False, needs_records=True,
                         subject_name=subject)
    return build_context_plan(turn_plan, EMPLOYEE_IDS)


def names(calls: list[dict]) -> list[str]:
    return [call["name"] for call in calls]


def test_a_question_about_her_laptop_runs_both_lookups_for_her():
    calls = equipment_lookups(plan_for("onboarding_status", "Maya Cohen"), "E004",
                              "Back to Maya: is there a laptop ready for her?")
    assert names(calls) == ["list_onboarding_tasks", "check_asset_inventory"]
    assert calls[0]["args"] == {"employee_id": "E001"}  # her, not the HR caller


def test_my_laptop_uses_the_callers_id():
    calls = equipment_lookups(plan_for("equipment_request"), "E001",
                              "Am I getting a laptop before the 1st?")
    assert calls[0]["args"] == {"employee_id": "E001"}


def test_no_lookups_for_other_topics_or_pasted_threads():
    assert equipment_lookups(plan_for("policy_question"), "E010",
                             "Can I use my personal laptop for work?") == []
    assert equipment_lookups(plan_for("onboarding_status"), "E001",
                             "What's mine?\n\n---------- Forwarded message ----------\n"
                             "From: Sara\nSign the equipment form.") == []
    assert equipment_lookups(plan_for("onboarding_status", "Maya Cohen"), "E004",
                             "What's on her checklist?") == []

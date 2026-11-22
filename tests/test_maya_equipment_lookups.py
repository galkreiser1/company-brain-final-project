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


# THE ASSETS THE MODEL SEES ---------------------------------------------------

from maya.graph import assets_for  # noqa: E402

ASSETS = [
    {"asset_id": "A001", "model": "ThinkPad T14", "status": "assigned", "employee_id": "E002",
     "notes": "Engineering laptop."},
    {"asset_id": "A003", "model": "Dell Latitude", "status": "assigned", "employee_id": "E010",
     "notes": "CS laptop."},
    {"asset_id": "A005", "model": "MacBook Pro 14", "status": "available", "employee_id": None,
     "notes": "Reserved for Maya Cohen onboarding."},
    {"asset_id": "A006", "model": "Dell U2723QE", "status": "available", "employee_id": None,
     "notes": "Remote equipment pool."},
]


def asset_ids(assets: list[dict]) -> list[str]:
    return [asset["asset_id"] for asset in assets]


def test_she_sees_her_reserved_laptop_and_free_devices_never_someone_elses():
    assert asset_ids(assets_for("E001", "Maya Cohen", ASSETS)) == ["A005", "A006"]


def test_an_assigned_device_is_shown_to_its_owner():
    assert "A003" in asset_ids(assets_for("E010", "Rachel Stein", ASSETS))
    assert "A001" not in asset_ids(assets_for("E010", "Rachel Stein", ASSETS))


# THE PLAN FOR AN EQUIPMENT QUESTION ------------------------------------------

from maya.graph import needs_equipment_evidence  # noqa: E402


def test_an_equipment_question_always_searches_the_policy():
    # The planner often decided "no lookup" for "does she get a monitor and a headset?".
    turn_plan = TurnPlan(current_intent="onboarding_status", needs_documents=False,
                         needs_records=False, subject_name="Maya Cohen")
    plan = needs_equipment_evidence(build_context_plan(turn_plan, EMPLOYEE_IDS), "E004",
                                    "Does she get a monitor and a headset as well?")
    assert plan.needs_documents and plan.needs_records
    assert "policies" in plan.required_evidence


def test_other_questions_keep_the_planners_choice():
    turn_plan = TurnPlan(current_intent="onboarding_status", needs_documents=False,
                         needs_records=False, subject_name="Maya Cohen")
    plan = needs_equipment_evidence(build_context_plan(turn_plan, EMPLOYEE_IDS), "E004",
                                    "Remind me which start date I gave you.")
    assert not plan.needs_documents and not plan.needs_records

"""Which tools Maya loads (the five database reads), and which each turn may see: the loadout.
Plain code picks a small set from the plan's topic, since every attached schema costs tokens."""

from maya.planning import TurnPlan


# The only tools Maya loads: an allowlist (name what's allowed, block the rest), so a
# new tool on the server stays out until it's added here. Order is fixed.
MAYA_READ_TOOLS = (
    "get_employee",
    "list_onboarding_tasks",
    "check_asset_inventory",
    "check_software_subscription",
    "list_employee_tickets",
)

# Never loaded. Named here so tests can check that none of them gets through.
WRITE_TOOLS = {"create_access_request"}  # changes a real system
DOCUMENT_TOOLS = {  # return documents without checking who is asking
    "search_hr_documents", "search_knowledge_base", "list_policies", "get_policy",
}


def maya_tools(tools: list) -> list:
    """The tools Maya may load: those in MAYA_READ_TOOLS, in that order; all others are dropped."""

    by_name = {tool.name: tool for tool in tools}
    return [by_name[name] for name in MAYA_READ_TOOLS if name in by_name]


# For each topic, the read tools whose schemas the model gets. Lists are a little wide in
# case the planner picks a nearby topic; "other" gets all five, policy_question none.
LOADOUTS: dict[str, list[str]] = {
    "policy_question": [],
    "employee_lookup": ["get_employee"],
    "onboarding_status": [
        "get_employee", "list_onboarding_tasks", "check_asset_inventory",
        "check_software_subscription",
    ],
    # Not only the stock: someone's own equipment (e.g. "am I getting a laptop before
    # the 1st?") is an onboarding task, whose record holds the planned date.
    "equipment_request": ["get_employee", "list_onboarding_tasks", "check_asset_inventory"],
    "subscription_review": ["check_software_subscription"],
    "access_request": ["get_employee", "check_software_subscription"],
    "ticket_status": ["get_employee", "list_employee_tickets"],
    "other": list(MAYA_READ_TOOLS),
}


def select_tools(plan: TurnPlan) -> list[str]:
    """Turn the plan into the tools this turn may see ([] if no records are needed).
    Returns a copy, so LOADOUTS itself is never changed."""

    if not plan.needs_records:
        return []
    return list(LOADOUTS.get(plan.current_intent, MAYA_READ_TOOLS))

"""Which tools Maya loads (five database reads, plus one for managers), and which each turn
may see: the loadout.
Plain code picks a small set from the plan's topic, since every attached schema costs tokens."""

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from maya.planning import ContextPlan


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


# Only for a manager asking about their own team, so it's in no topic's list below.
TEAM_TOOL = "list_team_software_access"


def team_tool(tools: list) -> list:
    """The server's team tool, for the caller's own team only ([] if the server has none).
    The model gives the software; code gives the manager's id, so it can't name another team."""

    server_tool = next((tool for tool in tools if tool.name == TEAM_TOOL), None)
    if server_tool is None:
        return []

    async def list_team_software_access(software: str, config: RunnableConfig):
        manager_id = config["configurable"]["caller_id"]
        return await server_tool.ainvoke({"manager_id": manager_id, "software": software})

    return [StructuredTool.from_function(
        coroutine=list_team_software_access, name=TEAM_TOOL,
        description=("The user's own direct reports and one software (e.g. 'Webex'): who is "
                     "allowed it by role, and each person's access requests and onboarding tasks "
                     "for it. Who holds a seat is not recorded; the result says so. In the "
                     "answer, give each request's and task's exact status and id."),
    )]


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


def select_tools(plan: ContextPlan, is_manager: bool = False) -> list[str]:
    """Turn the plan into the tools this turn may see ([] if no records are needed).
    A manager's question about their own team gets only the team tool."""

    if is_manager and getattr(plan, "kind", "other") == "own_team":
        return [TEAM_TOOL]
    if not plan.needs_records:
        return []
    return list(LOADOUTS.get(plan.current_intent, MAYA_READ_TOOLS))

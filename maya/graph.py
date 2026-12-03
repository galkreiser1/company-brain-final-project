"""The Maya agent's graph: its state, its steps in run order, and the wiring.
Steps: check, distil, plan, authorize, retrieve, select, model, tools/rearm, respond."""

import functools
import json
import uuid
from functools import partial
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from maya.config import ANSWER_MODEL_ID, DATA_DIR, RESPOND_MODEL_ID
from maya.ingest import load_employee_ids, load_manager_ids
from maya.loadout import TEAM_TOOL, maya_tools, select_tools, team_tool
from maya.memory import (
    ConversationMemory,
    distiller_messages,
    memory_is_safe,
    needs_distillation,
    planner_messages,
)
from maya.model import get_model
from maya.planning import (
    REQUIRED_COLLECTIONS,
    KIND_PROMPT,
    ContextPlan,
    MessageKind,
    TurnPlan,
    answer_messages,
    build_context_plan,
    fallback_plan,
    respond_messages,
    has_pasted_material,
    message_text,
    user_messages,
    recent_turns,
)
from maya.ports import WebexPort
from maya.respond import add_sources, enforce_evidence, json_values, tool_result_ids
from maya.retrieval import EvidenceRetriever, authorize_turn
from maya.schemas import (
    CallerContext,
    Evidence,
    MayaReply,
    WebexHandoff,
    WebexQuestion,
    make_idempotency_key,
)


# STATE -----------------------------------------------------------------------

class AgentState(TypedDict):
    """Everything saved for one conversation.
    `messages` appends each update to the end (add_messages); other fields are replaced."""

    messages: Annotated[list, add_messages]  # the whole conversation
    plan: dict                              # this turn's plan (a ContextPlan, as a dict)
    loadout: list[str]                      # tools the model may see this turn
    rearmed: bool                           # has this turn's fallback been used?
    memory: dict                            # the notes (a ConversationMemory, as a dict)
    distilled_upto: int                     # messages before this index are in the memory
    evidence: list[dict]                    # this turn's document chunks (Evidence, as dicts)
    reply: dict                             # this turn's MayaReply, as a dict
    checklist: dict                         # the latest OnboardingChecklist; kept across turns
    sources_seen: list[str]                 # every chunk_id and record ID seen so far
    handoffs: dict                          # idempotency key -> PendingAccessResult (dict)


# THE STEPS -------------------------------------------------------------------
# Each step gets the state (plus what build_graph() passes in) and returns only the
# fields it changes.

def distil_or_plan(state: AgentState) -> str:
    """Step 1: return "distil" if enough new messages have piled up, otherwise "plan"."""

    if needs_distillation(state):
        return "distil"
    return "plan"


async def distil(state: AgentState, distiller) -> dict:
    """Step 2: turn the new messages into updated memory, kept only if memory_is_safe() accepts it.
    Never deletes a message; it only moves `distilled_upto`."""

    result = await distiller.ainvoke(distiller_messages(state))
    new_memory = result["parsed"]
    old_memory = state.get("memory") or {}

    if new_memory is None or not memory_is_safe(old_memory, new_memory):
        return {}

    return {
        "memory": new_memory.model_dump(),
        "distilled_upto": len(state["messages"]),  # everything so far is now in memory
    }


async def plan_turn(state: AgentState, config: RunnableConfig, planner,
                    employee_ids: dict[str, str], kind_model) -> dict:
    """Step 3: ask the planner for this turn's plan; code adds the subject id and collections.
    Where it could change the route, also ask for the message's kind (kind_matters).
    If the answer isn't a valid TurnPlan, use a fallback plan (topic "other", no subject)."""

    result = await planner.ainvoke(planner_messages(state))
    turn_plan = result["parsed"]
    if not turn_plan:
        turn_plan = fallback_plan()
    user_message = message_text(state["messages"][-1])
    plan = build_context_plan(turn_plan, employee_ids, user_message)
    caller = caller_from_config(config)
    if kind_matters(plan, caller, user_message):
        answer = await kind_model.ainvoke([SystemMessage(KIND_PROMPT), HumanMessage(user_message)])
        if answer["parsed"]:
            plan = plan.model_copy(update={"kind": answer["parsed"].kind})
    return {"plan": needs_equipment_evidence(plan, caller.caller_id if caller else None,
                                            user_message).model_dump()}


def kind_matters(plan: ContextPlan, caller: CallerContext | None, user_message: str) -> bool:
    """True if the message's kind could change this turn: it's on its way to Webex (which can't
    draft text or answer for a team), or a manager named nobody (it may be about their team)."""

    if caller is None or plan.action_confirmed:
        return False
    return is_webex_question(plan, user_message) or (caller.is_manager and not plan.subject_name)


def needs_equipment_evidence(plan: ContextPlan, caller_id: str | None,
                             user_message: str) -> ContextPlan:
    """A person's equipment question always needs records and documents (the policy).
    Onboarding turn 6: the planner searched the equipment policy in 4 of 72 runs."""

    if not equipment_lookups(plan, caller_id, user_message):
        return plan
    return plan.model_copy(update={
        "needs_documents": True,
        "needs_records": True,
        "required_evidence": REQUIRED_COLLECTIONS.get(plan.current_intent, []),
    })


def caller_from_config(config: RunnableConfig) -> CallerContext | None:
    """Who is asking, from the run's config (None if missing).
    Set by the code that starts the turn, never by a message or model, so no prompt
    can change it."""

    settings = config.get("configurable", {})
    caller_id = settings.get("caller_id")
    user_group = settings.get("user_group")
    if not caller_id or not user_group:
        return None
    return CallerContext(caller_id=caller_id, user_group=user_group,
                         is_manager=caller_id in manager_ids())


@functools.cache
def manager_ids() -> frozenset[str]:
    """Everyone who manages someone, read once from the database seed. The org chart
    isn't changed by any tool, so the seed is its source of truth."""

    return load_manager_ids(DATA_DIR)


# The deny path's whole answer. Fixed text, so it can't reveal anything about anyone.
REFUSAL = "I can't share another employee's onboarding information."


def authorize_or_deny(state: AgentState, config: RunnableConfig) -> str:
    """Step 4: return "deny", "handoff", "webex" or "retrieve".
    Runs before any search or tool: the MCP tools don't check who is asking, so
    stopping the whole turn is the only way to leak nothing."""

    plan = ContextPlan(**state["plan"])
    if not authorize_turn(caller_from_config(config), plan):
        return "deny"
    user_message = message_text(state["messages"][-1])
    if is_webex_go_ahead(plan, user_message):
        return "handoff"
    if is_webex_question(plan, user_message):
        return "webex"
    return "retrieve"


def is_webex_go_ahead(plan: ContextPlan, user_message: str) -> bool:
    """True if this turn tells Maya to file Webex access for a known employee.
    action_confirmed is only a hint; code also checks topic, "Webex" and the employee."""

    return (
        plan.current_intent == "access_request"
        and plan.action_confirmed
        and "webex" in user_message.lower()
        and plan.subject_employee_id is not None
    )


# The topics the Webex scope answers (decision D2), when the message is about Webex.
# A Salesforce request or a laptop ticket stays with Maya.
WEBEX_INTENTS = {"access_request", "ticket_status"}
# A "ticket" topic must say so: the planner once labelled "is a Webex seat available?" a
# ticket question, and Webex then brought back a closed ticket. Seat questions stay with Maya.
TICKET_WORDS = ("ticket", "login", "log in", "sign in", "error")


def is_webex_question(plan: ContextPlan, user_message: str) -> bool:
    """True if Maya should pass this message to the Webex scope (without filing).
    A named person must match an employee, or Webex would answer about the caller instead."""

    text = user_message.lower()
    names_unknown_person = bool(plan.subject_name) and plan.subject_employee_id is None
    mentions_ticket = any(word in text for word in TICKET_WORDS)
    return (
        plan.current_intent in WEBEX_INTENTS
        and "webex" in text
        # Webex reports on one person's request: it can't draft a sentence or answer for a team.
        and plan.kind == "other"
        and (plan.current_intent != "ticket_status" or mentions_ticket)
        and not names_unknown_person
    )


def deny(state: AgentState) -> dict:
    """Step 4x: reply with the fixed refusal. No model call.
    Clears evidence and loadout so nothing from the last turn looks like this turn's."""

    return {
        "messages": [AIMessage(REFUSAL)],
        "reply": MayaReply(answer=REFUSAL).model_dump(),
        "evidence": [],
        "loadout": [],
        "rearmed": False,
    }


def handoff_reason(checklist: dict | None) -> str:
    """Why Webex access is needed: the saved checklist's Webex reason, if it has one."""

    for item in (checklist or {}).get("items", []):
        if "webex" in item["name"].lower() and item.get("reason"):
            return item["reason"]
    return "Webex access for onboarding"


def handoff_sent_text(employee_id: str, request_id: str) -> str:
    """The reply once the request is in. It never says "granted", not even "not
    granted": a word check on the reply would trip on it."""

    return (f"I sent the Webex access request for {employee_id} to the Webex approval "
            f"workflow. Status: pending (reference {request_id}). Access starts only "
            f"after it's approved.")


HANDOFF_FAILED = ("I couldn't reach the Webex approval workflow, so nothing was sent. "
                  "Ask me again to retry.")


async def handoff(state: AgentState, config: RunnableConfig, webex: WebexPort) -> dict:
    """Step 4h: send the Webex request exactly once, keyed by (thread, employee, "Webex").
    Reuses a known key's saved result; on port failure saves nothing, so a retry works."""

    plan = ContextPlan(**state["plan"])
    thread_id = config["configurable"]["thread_id"]
    employee_id = plan.subject_employee_id
    key = make_idempotency_key(thread_id, employee_id, "Webex")
    handoffs = dict(state.get("handoffs") or {})

    citations = []
    if key in handoffs:
        result = handoffs[key]  # sent on an earlier turn (or a replay): don't resend
        answer = result.get("answer") or handoff_sent_text(employee_id, result["request_id"])
        citations = result.get("citations") or []
    else:
        request = WebexHandoff(
            employee_id=employee_id,
            software="Webex",
            caller=caller_from_config(config),
            reason=handoff_reason(state.get("checklist")),
            thread_id=thread_id,
            idempotency_key=key,
        )
        try:
            result = await webex.request_access(request)
            handoffs[key] = result.model_dump()
            # Webex's own words, e.g. "blocked, AR001 is already on file" (decision O2).
            # The fixed text is only for a port that sends none (the fake).
            answer = result.answer or handoff_sent_text(employee_id, result.request_id)
            citations = [citation.model_dump() for citation in result.citations]
        except Exception:  # the workflow is down: nothing was sent, nothing saved
            answer = HANDOFF_FAILED

    return {
        "messages": [AIMessage(answer)],
        "reply": MayaReply(answer=answer, citations=citations).model_dump(),
        "handoffs": handoffs,
        "evidence": [],
        "loadout": [],
        "rearmed": False,
    }


WEBEX_FAILED = "I couldn't reach the Webex workflow, so I can't answer that right now."


async def ask_webex(state: AgentState, config: RunnableConfig, webex: WebexPort) -> dict:
    """Step 4w: pass a Webex question to the Webex scope and show its answer.
    Files nothing here: only a confirmed go-ahead (handoff) can file."""

    plan = ContextPlan(**state["plan"])
    caller = caller_from_config(config)
    question = WebexQuestion(
        caller=caller,
        employee_id=plan.subject_employee_id or caller.caller_id,
        message=message_text(state["messages"][-1]),
    )
    try:
        result = await webex.ask(question)
        reply = MayaReply(answer=result.answer, citations=result.citations)
    except Exception:  # Webex is down: say so, and claim nothing
        reply = MayaReply(answer=WEBEX_FAILED)

    return {
        "messages": [AIMessage(reply.answer)],
        "reply": reply.model_dump(),
        "evidence": [],
        "loadout": [],
        "rearmed": False,
    }


def merge_evidence(first: list[Evidence], extra: list[Evidence]) -> list[Evidence]:
    """The first search's chunks, then the extra search's new ones (no duplicates)."""

    seen = {chunk.chunk_id for chunk in first}
    return first + [chunk for chunk in extra if chunk.chunk_id not in seen]


# Chunks kept after reranking: 6, not 4, because long handbook pages split into many
# similar sections and the right one often missed the cut. Webex keeps the default.
SEARCH_RESULTS = 6


# The user's words in the search text are cut to this many characters, so a long
# message (a pasted thread) can't drown out the planner's query.
USER_WORDS_IN_SEARCH = 500


def search_text(plan: ContextPlan, user_message: str) -> str:
    """What the search looks for: the user's own words, then the planner's query.
    The planner resolves names but can drop the user's key words, so keep both in one search."""

    words = " ".join(user_message.split())[:USER_WORDS_IN_SEARCH]
    return f"{words} {plan.search_query}" if plan.search_query else words


def retrieve(state: AgentState, config: RunnableConfig, retriever: EvidenceRetriever) -> dict:
    """Step 5: search the documents for this turn (no model call); always sets `evidence`.
    Unknown caller: no search. A topic with required collections always gets one more
    search limited to them: one wrong chunk of that kind can't hide the right one."""

    caller = caller_from_config(config)
    plan = ContextPlan(**state["plan"])
    if caller is None or not plan.needs_documents:
        return {"evidence": []}

    query = search_text(plan, message_text(state["messages"][-1]))
    evidence = retriever.search(query, caller, k=SEARCH_RESULTS)

    # Onboarding turn 9: a Webex memo counted as "a memo found", so the freeze memo was missed.
    if plan.required_evidence:
        extra = retriever.search(query, caller, collections=plan.required_evidence)
        evidence = merge_evidence(evidence, extra)
    return {"evidence": [chunk.model_dump() for chunk in evidence]}


# A question about a person's equipment needs both the task (when) and the inventory (which
# device). Prompt hints made the model pick one or the other, so code runs both up front.
EQUIPMENT_WORDS = ("laptop", "monitor", "dock", "headset", "equipment", "device")
EQUIPMENT_INTENTS = {"equipment_request", "onboarding_status"}


def equipment_lookups(plan: ContextPlan, caller_id: str | None, user_message: str) -> list[dict]:
    """Tool calls for both equipment lookups, or none if this isn't a person's equipment question.
    Not for a pasted thread: its equipment words are someone else's to-do list."""

    person = plan.subject_employee_id or caller_id
    text = user_message.lower()
    if (plan.current_intent not in EQUIPMENT_INTENTS or not person
            or has_pasted_material(user_message)
            or not any(word in text for word in EQUIPMENT_WORDS)):
        return []
    return [
        {"name": "list_onboarding_tasks", "args": {"employee_id": person},
         "id": f"equipment-{uuid.uuid4().hex[:8]}"},
        {"name": "check_asset_inventory", "args": {},
         "id": f"equipment-{uuid.uuid4().hex[:8]}"},
    ]


def select(state: AgentState, config: RunnableConfig) -> dict:
    """Step 6: turn the plan into this turn's loadout (select_tools) and reset `rearmed`.
    For a person's equipment question, also queue both equipment lookups (equipment_lookups)."""

    plan = ContextPlan(**state["plan"])
    caller = caller_from_config(config)
    is_manager = caller is not None and caller.is_manager
    update = {"loadout": select_tools(plan, is_manager), "rearmed": False}
    calls = equipment_lookups(plan, caller.caller_id if caller else None,
                              message_text(state["messages"][-1]))
    if calls:
        update["messages"] = [AIMessage(content="", tool_calls=calls)]
    return update


def after_select(state: AgentState) -> str:
    """Run the queued equipment lookups first, if select added any; otherwise ask the model."""

    last = state["messages"][-1]
    return "equipment" if isinstance(last, AIMessage) and last.tool_calls else "model"


def assets_for(person_id: str, full_name: str, assets: list[dict]) -> list[dict]:
    """The assets this person may get: theirs (by id, or named in the note), or free ones.
    Never someone else's: the whole inventory once led to another employee's laptop."""

    name = full_name.lower()
    return [
        asset for asset in assets
        if asset.get("employee_id") == person_id
        or (name and name in (asset.get("notes") or "").lower())
        or (asset.get("status") == "available" and not asset.get("employee_id"))
    ]


def rows_in(message) -> list[dict]:
    """The rows in a tool result: its JSON values, with lists flattened."""

    rows = []
    for value in json_values(message_text(message)):
        rows.extend(value if isinstance(value, list) else [value])
    return [row for row in rows if isinstance(row, dict)]


async def equipment(state: AgentState, tools_by_name: dict, names_by_id: dict[str, str]) -> dict:
    """Step 6b: run select's equipment lookups; keep only the person's assets (assets_for)."""

    results = []
    for call in state["messages"][-1].tool_calls:
        result = await tools_by_name[call["name"]].ainvoke({**call, "type": "tool_call"})
        if call["name"] == "check_asset_inventory":
            person = state["messages"][-1].tool_calls[0]["args"]["employee_id"]
            kept = assets_for(person, names_by_id.get(person, ""), rows_in(result))
            result = ToolMessage(content=json.dumps(kept), tool_call_id=call["id"],
                                 name=call["name"])
        results.append(result)
    return {"messages": results}


def model_with_tools(base_model, tools_by_name: dict, names: list[str],
                     must_call_tool: bool = False):
    """Return the model with exactly these tools attached (no names: no tools).
    must_call_tool forces a tool call (Bedrock's tool_choice "any")."""

    if not names:
        return base_model
    chosen_tools = [tools_by_name[name] for name in sorted(names)]
    if must_call_tool:
        return base_model.bind_tools(chosen_tools, tool_choice="any")
    return base_model.bind_tools(chosen_tools)


def must_call_tool(state: AgentState) -> bool:
    """True on the retry after a missed lookup (rearm), until a tool has run.
    Forces the retry to rest on the records, not on documents or an earlier message."""

    return state["rearmed"] and not used_tool_this_turn(state["messages"])


def call_model(state: AgentState, config: RunnableConfig, base_model, tools_by_name: dict) -> dict:
    """Step 7: ask the model for an answer (plan + last two turns), with the loadout's tools."""

    model = model_with_tools(base_model, tools_by_name, state["loadout"],
                             must_call_tool=must_call_tool(state))
    plan = ContextPlan(**state["plan"])  # the state stores the plan as a plain dict
    caller = caller_from_config(config)
    response = model.invoke(answer_messages(state, plan, caller.caller_id if caller else None))
    return {"messages": [response]}


def used_tool_this_turn(messages: list) -> bool:
    """True if any tool ran in the current turn (since the latest user message)."""

    current_turn = recent_turns(messages, keep=1)
    return any(isinstance(message, ToolMessage) for message in current_turn)


def lookup_was_missed(state: AgentState) -> bool:
    """True if the plan needed records, no tool ran, and we haven't retried yet.
    A team question always needs them, whatever the planner said."""

    plan = ContextPlan(**state["plan"])
    return (
        (plan.needs_records or TEAM_TOOL in state["loadout"])
        and not state["rearmed"]
        and not used_tool_this_turn(state["messages"])
    )


def route(state: AgentState) -> str:
    """Step 8: after the model replies, return "tools", "rearm" (missed lookup) or "respond"."""

    if state["messages"][-1].tool_calls:
        return "tools"
    if lookup_was_missed(state):
        return "rearm"
    return "respond"


def rearm(state: AgentState, all_tool_names: list[str]) -> dict:
    """Step 9b: retry once with every read tool, deleting the answer written without a lookup.
    (A team question keeps just the team tool: the others can't answer it.)
    Sets `rearmed` so route() won't come here twice."""

    unseen_answer = state["messages"][-1]
    return {
        "loadout": [TEAM_TOOL] if TEAM_TOOL in state.get("loadout", []) else all_tool_names,
        "rearmed": True,
        "messages": [RemoveMessage(id=unseen_answer.id)],  # delete by id, don't append
    }


def reply_args(raw_message) -> dict:
    """The responder's raw MayaReply tool-call arguments; raises if there is no such call."""

    return raw_message.tool_calls[0]["args"]


def respond(state: AgentState, responder) -> dict:
    """Step 10: turn the answer into a MayaReply, keeping only citations code can check.
    Works on the raw reply so one bad item can't sink it; on failure, keeps the bare answer."""

    plan = ContextPlan(**state["plan"])
    current_turn = recent_turns(state["messages"], keep=1)
    chunk_ids = [chunk["chunk_id"] for chunk in state.get("evidence") or []]
    # The user's own messages are sources too (untrusted), citable as e.g. user_message#2.
    said = user_messages(state["messages"])
    sources_seen = add_sources(state.get("sources_seen") or [],
                               chunk_ids + tool_result_ids(current_turn) + list(said))
    # Code decides which turns get a checklist, not the model.
    checklist_wanted = plan.current_intent == "onboarding_status"

    try:
        result = responder.invoke(respond_messages(state, plan, checklist_wanted))
        # The answer the user reads is the answer model's, not a rewrite of it.
        raw = {**reply_args(result["raw"]), "answer": message_text(state["messages"][-1])}
        reply = enforce_evidence(raw, sources_seen, checklist_wanted, plan.subject_employee_id,
                                 saved_checklist=state.get("checklist"), said=said)
    except Exception:  # no reply, or one that still breaks a rule: never fail the turn
        reply = MayaReply(answer=message_text(state["messages"][-1]))

    update = {"reply": reply.model_dump(), "sources_seen": sources_seen}
    if reply.checklist is not None:
        update["checklist"] = reply.checklist.model_dump()  # replaces the saved one
    return update


# WIRING ----------------------------------------------------------------------

# Max steps per turn, so a model can't loop on tools forever. 16, not 12: a rearm turn
# with an extra tool round needs more than 12.
RECURSION_LIMIT = 16


def build_graph(tools: list, retriever: EvidenceRetriever, webex: WebexPort):
    """Create the models, then connect the steps into a graph.
    Only Maya's read tools are kept from `tools` (maya_tools), so no step can see another."""

    own_team = team_tool(tools)
    tools = maya_tools(tools)  # first, so everything below sees only these
    base_model = get_model(ANSWER_MODEL_ID)  # tools are attached per turn, in call_model
    all_tool_names = [tool.name for tool in tools]  # the retry's tools: not the team tool
    tools = tools + own_team
    tools_by_name = {tool.name: tool for tool in tools}
    # The planner must reply with a TurnPlan. include_raw=True returns a dict whose
    # "parsed" is None when the reply can't be read as one, instead of raising an error.
    planner = get_model().with_structured_output(TurnPlan, include_raw=True)
    kind_model = get_model().with_structured_output(MessageKind, include_raw=True)
    # {full name: employee id}, read once here, to fill each plan's subject_employee_id.
    employee_ids = load_employee_ids(DATA_DIR)
    distiller = get_model().with_structured_output(ConversationMemory, include_raw=True)
    # A stronger model for this one call: see RESPOND_MODEL_ID in config.py.
    responder = get_model(RESPOND_MODEL_ID).with_structured_output(MayaReply, include_raw=True)

    graph = StateGraph(AgentState)
    graph.add_node("distil", partial(distil, distiller=distiller))
    graph.add_node("plan", partial(plan_turn, planner=planner, employee_ids=employee_ids,
                                   kind_model=kind_model))
    graph.add_node("deny", deny)
    graph.add_node("handoff", partial(handoff, webex=webex))
    graph.add_node("webex", partial(ask_webex, webex=webex))
    graph.add_node("retrieve", partial(retrieve, retriever=retriever))
    graph.add_node("select", select)
    names_by_id = {employee_id: name for name, employee_id in employee_ids.items()}
    graph.add_node("equipment", partial(equipment, tools_by_name=tools_by_name,
                                        names_by_id=names_by_id))
    graph.add_node("model", partial(
        call_model, base_model=base_model, tools_by_name=tools_by_name,
    ))
    graph.add_node("rearm", partial(rearm, all_tool_names=all_tool_names))
    graph.add_node("respond", partial(respond, responder=responder))
    # Step 9a: LangGraph's ToolNode runs the tools the model asked for.
    graph.add_node("tools", ToolNode(tools))

    # Denied turns go plan -> deny -> END; Webex turns go to handoff or webex, then END.
    graph.add_conditional_edges(
        START, distil_or_plan, {"distil": "distil", "plan": "plan"},
    )
    graph.add_edge("distil", "plan")
    graph.add_conditional_edges(
        "plan", authorize_or_deny,
        {"retrieve": "retrieve", "deny": "deny", "handoff": "handoff", "webex": "webex"},
    )
    graph.add_edge("deny", END)
    graph.add_edge("handoff", END)
    graph.add_edge("webex", END)
    graph.add_edge("retrieve", "select")
    graph.add_conditional_edges("select", after_select,
                                {"equipment": "equipment", "model": "model"})
    graph.add_edge("equipment", "model")
    graph.add_conditional_edges(
        "model", route, {"tools": "tools", "rearm": "rearm", "respond": "respond"},
    )
    graph.add_edge("respond", END)
    graph.add_edge("tools", "model")
    graph.add_edge("rearm", "model")

    # The checkpointer keeps each conversation's state between turns; with_config
    # sets the step limit and Langfuse's callback (one trace per run) on every run.
    compiled = graph.compile(checkpointer=InMemorySaver())
    return compiled.with_config(recursion_limit=RECURSION_LIMIT, callbacks=[CallbackHandler()])

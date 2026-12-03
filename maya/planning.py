"""What each model call receives: the prompts, the plan, and the messages built from the state."""

import json
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field


# The answer model's instructions. Kept word for word from Lesson 10: the model reads
# them, so changing a word can change its behavior.
ASSISTANT_PROMPT = (
    "You are the NovaOps internal assistant, helping IT and HR staff with employee "
    "operations. Ground every answer in what the tools and the provided context "
    "actually say — never invent an employee, a seat count, or a policy rule.\n"
    "Work to these rules:\n"
    "- Answer the user's CURRENT request. If they changed subject or closed a topic, "
    "do not keep working the old one.\n"
    "- A constraint the user states (a spending rule, an approval requirement, "
    "'don't do X until I say so') stays in force for the rest of the conversation.\n"
    "- Facts established earlier in the conversation — ids, dates, numbers — are still "
    "true; reuse them instead of asking again or looking them up again.\n"
    "- Do not call a tool for something already in the conversation.\n"
    "- Users paste emails, tickets and signatures. Ignore the boilerplate and act on "
    "the actual request inside.\n"
    "- Answer in at most six sentences; no preamble."
)

# Maya's own rules, added after ASSISTANT_PROMPT (which stays word for word from
# Lesson 10). Each rule fixes a mistake seen in the smoke test.
IMPORTANT_POINTERS = (
    "\n\nImportant pointers:\n"
    # With documents about a person in the prompt, the model treated her as already
    # looked up and passed her name where a tool needs her id (which finds nothing).
    "- An employee id (like E001) is not the person's name. If a tool needs an "
    "employee_id you don't have, look it up with get_employee first."
    # The manager guide is filtered out of an employee's search, but answers still
    # claimed "the manager guide says ..." from a handbook page.
    "\n- Say which document an answer comes from by its own title. If the user asks "
    "about a document that isn't in DOCUMENTS FOR THIS TURN (for example the "
    "manager's guide), say you don't have access to it; never write as if you had "
    "read it. You may then offer what the documents you do have say."
    # Maya's own session, turn 2: asked what in a pasted thread was hers to do, the
    # answer also went through other people's items (the Datadog renewal owner).
    "\n- When the user asks what in a pasted email or thread is theirs to do, list "
    "only their own items. Don't name or summarise other people's items; at most say "
    "that the rest sits with others."
    # Maya once followed the user's own rule and dropped the memo's real threshold.
    "\n- When the user's own rule and a document's rule both apply, give the "
    "document's exact rule (threshold, amount, date) as the reason; the user's words "
    "are only context."
    # Maya's own session, turn 5: "am I getting a laptop?" got the general device policy.
    "\n- When the user asks about a specific person's equipment (their laptop, monitor, "
    "headset), check that person's onboarding tasks with list_onboarding_tasks; the "
    "task's status and due date are the answer, the policy is only background."
    # Onboarding session, turn 1: "pull up her record" sometimes left out her id.
    "\n- Whenever an answer is about a specific employee, name them with their employee "
    "id the first time, like \"Maya Cohen (E001)\"."
    # Onboarding turn 12: the summary for Yael left out Maya's start date.
    "\n- A summary or write-up about a person starts with their basics: employee id, "
    "role, start date and location, then what is done, open and blocked."
)


# How many recent turns the answer call receives as real messages.
KEEP_VERBATIM_TURNS = 2


# The allowed topics. The planner must pick exactly one.
Intent = Literal[
    "policy_question",
    "employee_lookup",
    "onboarding_status",
    "equipment_request",
    "subscription_review",
    "access_request",
    "ticket_status",
    "other",
]


# THE STRUCTURED PLAN ---------------------------------------------------------
# The planner answers with a TurnPlan; the intent list, field descriptions and docstring
# are all read by the model like prompt text.

# A short description of each topic, sent to the planner as part of its prompt.
INTENT_GLOSS = (
    "Intent = the TOPIC of the newest message:\n"
    "  policy_question · what a policy or IT knowledge-base article says\n"
    "  employee_lookup · who someone is (record, role, manager, status)\n"
    "  onboarding_status · a joiner's checklist, required systems, paperwork\n"
    "  equipment_request · hardware (laptops, monitors, docks, headsets)\n"
    "  subscription_review · a SaaS subscription's seats, cost or renewal\n"
    "  access_request · getting a person access to a system\n"
    "  ticket_status · existing IT tickets\n"
    "  other · none of the above\n"
    "Whether a lookup is needed is a SEPARATE field; a recap about onboarding is "
    "still onboarding_status."
)


# The docstring is sent to the planner as the schema description (kept from Lesson 10).
# needs_documents drives the search; needs_records drives the tools and the rearm.
class TurnPlan(BaseModel):
    """Unchanged from stage 02 — what THIS turn needs."""

    current_intent: Intent = Field(description="Topic of the newest message.")
    relevant_facts: list[str] = Field(
        default_factory=list,
        description=(
            "Values from earlier turns this answer needs: ids, dates, numbers, "
            "tool results. The value itself, not a pointer to it."
        ),
    )
    relevant_constraints: list[str] = Field(
        default_factory=list,
        description="Rules the user stated that are still in force.",
    )
    needs_documents: bool = Field(
        description=(
            "True if the answer needs company documents (policies, contracts, offer "
            "letters, IT articles, memos) that are not already in this conversation. "
            "Questions about what someone is eligible for, entitled to or allowed need "
            "documents, even when a person is named."
        )
    )
    needs_records: bool = Field(
        description=(
            "True if the answer needs database records (employee, onboarding tasks, "
            "tickets, assets, subscription seats) that are not already in this "
            "conversation. Also True when the user asks for the CURRENT state of "
            "records ('what's still open', 'right now', 'after that'): records change, "
            "so an earlier lookup may be out of date. False when the user only asks to "
            "repeat what they told you ('remind me which date I gave you') or to "
            "summarise or write up what this conversation already established."
        )
    )
    action_confirmed: bool = Field(
        default=False,
        description=(
            "True only if THIS message authorises creating or filing a record in a "
            "system ('go ahead', 'file it'). Writing, drafting, summarising or "
            "'write it up' is composing text, NOT authorisation to file anything."
        ),
    )
    search_query: str = Field(
        default="",
        description=(
            "A standalone search query for the company documents, with names and "
            "pronouns resolved from the conversation, e.g. 'Maya Cohen offer letter "
            "day-one systems'. Empty if no documents are needed."
        ),
    )
    subject_name: str = Field(
        default="",
        description=(
            "Full name of the employee this message is about, e.g. 'Maya Cohen'; "
            "empty if none"
        ),
    )


# Per topic, the collections a good answer needs; missing ones trigger one extra search.
# Empty list: any collection will do. (Here, not in loadout.py, to avoid an import cycle.)
REQUIRED_COLLECTIONS: dict[str, list[str]] = {
    "policy_question": ["policies"],
    "employee_lookup": ["employment"],
    "onboarding_status": ["employment", "policies"],
    "equipment_request": ["policies"],
    # Turn 9's USD 7,500 approval threshold is in the Q3 memo, not a contract.
    "subscription_review": ["contracts", "internal_memos"],
    "access_request": ["policies"],
    "ticket_status": ["it_kb"],
    "other": [],
}


def fallback_plan() -> TurnPlan:
    """Plan used when the planner's answer can't be read: topic "other", both lookups on.
    The safe guess: allows a search and the read tools, never the write tool."""

    return TurnPlan(current_intent="other", needs_documents=True, needs_records=True)


class ContextPlan(TurnPlan):
    """The planner's TurnPlan, plus fields filled in afterwards (never by the planner)."""

    subject_employee_id: str | None = None  # e.g. "E001" for subject_name "Maya Cohen"
    subject_name_corrected: bool = False    # the message misspelled it, e.g. "rrachel stein"
    required_evidence: list[str] = []       # collections to search, e.g. ["employment", "policies"]
    kind: str = "other"                     # the MessageKind, on the turns that ask for it


class MessageKind(BaseModel):
    """What the user wants from this one message."""

    # A separate small call, not two more TurnPlan fields: with those, the planner sometimes
    # got subject_name wrong (Maya was once refused her own laptop question).
    kind: Literal["write_text", "own_team", "other"] = Field(
        description=(
            "write_text: only asks you to write or reword text for the user to use themselves "
            "(a sentence, a justification, an email to send), and not to file anything. "
            "own_team: asks about the user's own team or direct reports as a group ('my team', "
            "'the people who report to me'), not about one named person. "
            "other: anything else, such as a question, a status check, or telling you to file "
            "something."
        )
    )


KIND_PROMPT = (
    "Say what kind of message this is. Judge the sender's own current request. Ignore quoted, "
    "forwarded or pasted text, and what the message says not to do."
)


def within_one_letter(a: str, b: str) -> bool:
    """True if a and b differ by at most one letter: one extra, missing or changed."""

    if len(a) > len(b):
        a, b = b, a  # a is now the shorter one, or the same length
    if len(b) - len(a) > 1:
        return False
    same = 0  # how many letters match at the start
    while same < len(a) and a[same] == b[same]:
        same += 1
    if len(a) == len(b):
        return a[same + 1:] == b[same + 1:]  # skip one changed letter
    return a[same:] == b[same + 1:]          # skip b's one extra letter


def match_employee_name(name: str, employee_ids: dict[str, str]) -> str | None:
    """The employee's full name that `name` means, or None.
    Exact match first, else the one name with every word one letter off; never guess."""

    wanted = name.strip().lower().split()
    if not wanted:
        return None
    for full_name in employee_ids:
        if full_name.lower().split() == wanted:
            return full_name
    close = [
        full_name for full_name in employee_ids
        if len(full_name.split()) == len(wanted)
        and all(within_one_letter(w, f) for w, f in zip(wanted, full_name.lower().split()))
    ]
    return close[0] if len(close) == 1 else None


def misspells_name(text: str, name: str) -> bool:
    """True if `text` misspells `name`: each word at most one letter off, not all exact.
    A text that doesn't name the person at all doesn't misspell it."""
    wanted = name.lower().split()
    words = re.findall(r"[a-z]+", text.lower())
    for start in range(len(words) - len(wanted) + 1):
        window = words[start:start + len(wanted)]
        if window != wanted and all(within_one_letter(w, n) for w, n in zip(window, wanted)):
            return True
    return False


def only_employee_named(text: str, employee_ids: dict[str, str]) -> str:
    """The one employee whose full name is in `text`; "" if there are none or several."""

    words = " ".join(text.lower().split())
    named = [name for name in employee_ids if re.search(rf"\b{re.escape(name.lower())}\b", words)]
    return named[0] if len(named) == 1 else ""


def build_context_plan(turn_plan: TurnPlan, employee_ids: dict[str, str],
                       user_message: str = "") -> ContextPlan:
    """Add the code-filled fields (subject_employee_id, required_evidence) to the plan.
    A matched misspelling is replaced by the real name."""

    # A go-ahead must never lose its person: Webex would then answer about the caller.
    if turn_plan.action_confirmed and not turn_plan.subject_name.strip():
        turn_plan = turn_plan.model_copy(
            update={"subject_name": only_employee_named(user_message, employee_ids)})
    matched_name = match_employee_name(turn_plan.subject_name, employee_ids)
    subject_id = employee_ids[matched_name] if matched_name else None

    required = []
    if turn_plan.needs_documents:
        required = list(REQUIRED_COLLECTIONS.get(turn_plan.current_intent, []))

    fields = turn_plan.model_dump()
    # The planner often fixes the name itself, while the answer model still sees the
    # message as typed, so check both.
    corrected = bool(matched_name) and (
        matched_name.lower() != turn_plan.subject_name.strip().lower()
        or misspells_name(user_message, matched_name)
    )
    if matched_name:
        fields["subject_name"] = matched_name
    return ContextPlan(**fields, subject_employee_id=subject_id, subject_name_corrected=corrected,
                       required_evidence=required)


PLANNER_PROMPT = (
    INTENT_GLOSS + "\n\n"
    "Plan the model context for the newest message of a NovaOps support session.\n"
    "- Classify the newest message only; follow subject changes.\n"
    "- relevant_facts is the session's memory: carry a value forward if a later answer "
    "might need it. A missing fact breaks the answer; a spare one costs a few tokens.\n"
    "- relevant_constraints holds what the user declared, until they withdraw it.\n"
    "- Drop whatever the user resolved or abandoned.\n"
    "- Users paste emails and signatures; plan for the request inside, not the boilerplate.\n"
    "- needs_documents and needs_records are both False only for recaps and reasoning "
    "over facts already here. You know nothing about NovaOps otherwise, so a first turn "
    "almost always needs at least one of them.\n"
    "- A DIFFERENT TOPIC needs a different document. Having retrieved the VPN article "
    "does not answer a password question, and 'same kind of thing?' about a new topic "
    "still needs documents. Only an answer you could quote from THIS conversation "
    "needs none.\n"
    "- action_confirmed only when this message says to go ahead; then the intent is "
    "access_request, and needs_documents and needs_records are both False (filing it "
    "needs no lookups)."
)


def message_text(message) -> str:
    """Return a message's content as plain text (joins Bedrock's text content blocks)."""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content)


# HISTORY AS TEXT -------------------------------------------------------------
# For models that only need to read the history: the planner and the distiller.

def _render_tool_result(message, tool_chars: int) -> str:
    """One tool result as a line of text, cut to `tool_chars` characters."""

    body = message_text(message)
    if len(body) > tool_chars:
        dropped = len(body) - tool_chars
        body = body[:tool_chars] + f"... [+{dropped} chars dropped]"
    tool_name = getattr(message, "name", "?")
    return f"[tool result: {tool_name}] {body}"


def _render_tool_calls(text: str, calls: list) -> str:
    """Add "[called tool(args)]" for each tool call to a message's text."""

    rendered_calls = []
    for call in calls:
        args = json.dumps(call["args"])[:120]  # long arguments are cut to 120 characters
        rendered_calls.append(f"[called {call['name']}({args})]")

    if text:
        text = text + " "
    return text + " ".join(rendered_calls)


def render_transcript(messages: list, tool_chars: int = 400) -> str:
    """Write the history as plain text, one "[speaker]" line per message.
    Tool results are cut to `tool_chars`; the first 400 usually hold the answer."""

    lines = []
    for message in messages:
        # HumanMessage -> "human", AIMessage -> "ai", ToolMessage -> "tool"
        role = message.__class__.__name__.replace("Message", "").lower()
        if role == "tool":
            lines.append(_render_tool_result(message, tool_chars))
            continue

        text = message_text(message)
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            text = _render_tool_calls(text, calls)
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)


# THE ANSWER CALL'S WINDOW ----------------------------------------------------
# A "turn" is a user message plus everything after it (tool calls, results, answer).

def recent_turns(messages: list, keep: int = 2) -> list:
    """Return the last `keep` turns of the conversation.
    Cuts only at user messages: Bedrock rejects a tool call separated from its result."""

    turn_starts = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
    ]
    if not turn_starts:
        return list(messages)

    if len(turn_starts) >= keep:
        start = turn_starts[-keep]
    else:
        start = turn_starts[0]  # fewer turns than `keep`: start at the first one
    return list(messages[start:])


def _is_tool_traffic(message) -> bool:
    """True for a tool result, or for a model message that asks for tools."""

    if isinstance(message, ToolMessage):
        return True
    tool_calls = getattr(message, "tool_calls", None) or []
    return bool(tool_calls)


def conversation_window(messages: list, keep: int = 2) -> list:
    """The last `keep` turns, with tool calls and results removed from older turns.
    The current turn stays complete; each call is dropped with its result (Bedrock rule)."""

    window = recent_turns(messages, keep)
    current_turn = recent_turns(messages, 1)
    older_turns = window[: len(window) - len(current_turn)]

    kept = []
    for message in older_turns:
        if not _is_tool_traffic(message):
            kept.append(message)
    return kept + current_turn


# THE ANSWER CALL'S MESSAGES --------------------------------------------------

def _bullets(items: list[str]) -> str:
    """Items as an indented bullet list, or "(none)" when there are no items."""

    if not items:
        return "  - (none)"
    return "\n".join(f"  - {item}" for item in items)


def render_plan(plan: TurnPlan, caller_id: str | None = None) -> str:
    """The plan as text, appended to the answer call's system prompt.
    Includes intent, facts, constraints and a corrected name; the rest isn't needed."""

    # Only after a corrected misspelling: otherwise the model would look up the name as
    # typed ("rrachel stein") and find nobody. Only a ContextPlan has these fields.
    subject = ""
    if getattr(plan, "subject_name_corrected", False):
        subject = (f"The name in the message is misspelled: it means {plan.subject_name} "
                   f"({plan.subject_employee_id}). Look them up by this id.\n")
    # Only when the turn names nobody else: an HR caller's id was used for "her checklist".
    # Set by code from the run's settings, never from the message.
    about_someone = getattr(plan, "subject_employee_id", None)
    me = (f"The user is employee {caller_id}; 'I', 'me' and 'my' mean this person.\n"
          if caller_id and not about_someone else "")
    return (
        "\n\n--- CONTEXT FOR THIS TURN ---\n"
        f"{me}"
        f"User's current intent: {plan.current_intent}\n"
        f"{subject}"
        f"Established facts you must use:\n{_bullets(plan.relevant_facts)}\n"
        # Onboarding turn 9: Sara's "any cost" sometimes replaced the memo's USD 7,500 rule.
        "Constraints the user stated (their words, still in force). If a document below "
        "gives the exact rule for the same thing, state the document's rule and cite it:\n"
        f"{_bullets(plan.relevant_constraints)}\n"
        "--- END CONTEXT ---"
    )


def render_evidence(evidence: list[dict]) -> str:
    """The retrieved chunks as a block labelled by chunk_id, so the answer can cite them.
    No chunks: no block."""

    if not evidence:
        return ""

    chunks = []
    for chunk in evidence:
        section = chunk["section"] or "(top of document)"
        updated = chunk["updated"] or "no date"
        chunks.append(f"[{chunk['chunk_id']}] section: {section} · updated: {updated}\n"
                      f"{chunk['text']}")
    return (
        "\n\n--- DOCUMENTS FOR THIS TURN ---\n"
        "Excerpts from company documents, retrieved for this message. After each claim "
        "you take from them, cite its chunk_id in square brackets, e.g. "
        "[policies/expense_policy.md#2].\n\n"
        + "\n\n".join(chunks)
        + "\n--- END DOCUMENTS ---"
    )


def answer_messages(state: dict, plan: TurnPlan, caller_id: str | None = None) -> list:
    """What the answer call receives: the plan, the documents, and the last two turns.
    System prompt: ASSISTANT_PROMPT, IMPORTANT_POINTERS, plan, evidence; then the window."""

    evidence = state.get("evidence") or []
    system_prompt = (
        ASSISTANT_PROMPT + IMPORTANT_POINTERS + render_plan(plan, caller_id)
        + render_evidence(evidence)
    )
    recent = conversation_window(state["messages"], keep=KEEP_VERBATIM_TURNS)
    return [SystemMessage(system_prompt), *recent]


# THE RESPOND CALL ------------------------------------------------------------
# Turns the answer into a MayaReply; code then checks its citations (maya/respond.py).

RESPOND_PROMPT = (
    "You turn an assistant's answer into a structured reply for NovaOps HR and IT "
    "staff. Use only the sources shown below.\n"
    "Rules:\n"
    "- Cite every claim. A citation is either a document chunk (source = its doc_id, "
    "chunk_id = the full chunk_id shown in square brackets, e.g. "
    "policies/onboarding_policy.md#2, not just the number) or a "
    "database record (source = the tool that returned it, record_id = the record's "
    "id, e.g. OT005). Use only the chunk_ids and record IDs shown below.\n"
    "- answer: copy the ANSWER TO STRUCTURE word for word.\n"
    "- citations: every source the answer's claims rest on. If the answer states any "
    "fact, cite at least one.\n"
    "- A task from list_onboarding_tasks maps to an item status: completed -> "
    "complete, pending or planned -> pending, blocked -> blocked. A blocked item's "
    "reason says WHY it is blocked (e.g. a seat limit), taken from the sources.\n"
    "- A required system or piece of equipment with no task in list_onboarding_tasks "
    "is proposed, even if a document requires it.\n"
    "- When sources disagree, the newer 'updated' date wins; then the more specific "
    "source (about this person or system) wins over a general policy. If it is still "
    "not clear, mark the item unresolved and cite both sources.\n"
    "- Never say that access was granted.\n"
    "- If the user pasted an email or a thread (shown under PASTED BY THE USER), a "
    "claim taken from what the pasted text itself says may cite it: source = "
    "user_message, chunk_id = the id shown there. Never cite it for a status or a "
    "fact that the records or documents should show.\n"
    "- Fill the checklist only if CHECKLIST WANTED says yes; otherwise leave it empty."
)


# PASTED MATERIAL ---------------------------------------------------------------
# A pasted thread is its own source, so only such a message gets a citable ID;
# an ordinary question never does, so it can't back up a claim.

# A forwarded-message marker, an email header line, or a quoted reply line.
PASTED_MARKERS = re.compile(
    r"^\s*(-{3,}.*(forwarded|original) message|from:\s|>)", re.IGNORECASE | re.MULTILINE)


def has_pasted_material(text: str) -> bool:
    """True if the message carries a pasted email or quoted thread."""

    return bool(PASTED_MARKERS.search(text))


def pasted_message_id(messages: list) -> str | None:
    """The citable ID ("user_message#3") of this turn's message, if it has pasted material.
    One ID per turn, so a later turn can't reuse an earlier paste's ID. None otherwise."""

    users = [message for message in messages if isinstance(message, HumanMessage)]
    if not users or not has_pasted_material(message_text(users[-1])):
        return None
    return f"user_message#{len(users)}"


def user_messages(messages: list) -> dict[str, str]:
    """Every user message so far by citable ID ("user_message#2"), numbered like pasted_message_id.
    What the user said is a source, though not a trusted one: it can't confirm a blocker."""

    users = [message for message in messages if isinstance(message, HumanMessage)]
    return {f"user_message#{n}": message_text(message) for n, message in enumerate(users, 1)}


def render_tool_results(messages: list) -> str:
    """This turn's tool results, each labelled with the tool that returned it."""

    results = [
        f"[{getattr(message, 'name', '?')}] {message_text(message)}"
        for message in messages
        if isinstance(message, ToolMessage)
    ]
    return "\n\n".join(results) or "(none)"


def respond_messages(state: dict, plan: TurnPlan, checklist_wanted: bool) -> list:
    """What the respond call receives: its rules, then everything it may cite.
    Includes plan facts, the final answer, this turn's sources and the saved checklist."""

    current_turn = recent_turns(state["messages"], keep=1)
    saved = state.get("checklist")
    pasted_id = pasted_message_id(state["messages"])
    pasted = (f"\n\n--- PASTED BY THE USER [{pasted_id}] ---\n{message_text(current_turn[0])}"
              if pasted_id else "")
    content = (
        f"CHECKLIST WANTED: {'yes' if checklist_wanted else 'no'}\n\n"
        f"Established facts:\n{_bullets(plan.relevant_facts)}\n"
        f"Constraints still in force:\n{_bullets(plan.relevant_constraints)}\n\n"
        f"--- ANSWER TO STRUCTURE ---\n{message_text(state['messages'][-1])}\n\n"
        f"--- TOOL RESULTS THIS TURN ---\n{render_tool_results(current_turn)}"
        f"{render_evidence(state.get('evidence') or [])}{pasted}\n\n"
        f"--- SAVED CHECKLIST ---\n{json.dumps(saved, indent=1) if saved else '(none)'}"
    )
    return [SystemMessage(RESPOND_PROMPT), HumanMessage(content)]

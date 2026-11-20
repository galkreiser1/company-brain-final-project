"""The respond step's code checks: a citation survives only if it points at an ID seen
this conversation. Runs on the raw reply, so one bad item can't sink every citation."""

import json
import re

from langchain_core.messages import ToolMessage

from maya.planning import message_text
from maya.schemas import MayaReply


# The reason given to a checklist item whose citations were all dropped.
NO_EVIDENCE = "no supporting evidence found"
# Added to the reason of a "blocked" item no record backs: it becomes unresolved.
NOT_CONFIRMED = "not confirmed by a record"


# 1. WHICH SOURCES ARE REAL ---------------------------------------------------

def ids_in(value) -> list[str]:
    """Every value of a key ending in "_id", anywhere inside a JSON value (nested too)."""

    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("_id") and isinstance(item, str):
                found.append(item)
            else:
                found.extend(ids_in(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(ids_in(item))
    return found


def json_values(text: str) -> list:
    """Every JSON value in a text, even several in a row like '{...}{...}'; non-JSON is skipped."""

    decoder = json.JSONDecoder()
    values, position = [], 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break  # the rest isn't JSON (an error message, say): stop here
        values.append(value)
    return values


def tool_result_ids(messages: list) -> list[str]:
    """The record IDs in these messages' tool results (e.g. "OT005", "E001")."""

    found = []
    for message in messages:
        if isinstance(message, ToolMessage):
            for value in json_values(message_text(message)):
                found.extend(ids_in(value))
    return found


def add_sources(seen: list[str], new: list[str]) -> list[str]:
    """`seen` plus the new IDs, in order, each only once. It only ever grows."""

    return seen + [source for source in dict.fromkeys(new) if source not in seen]


# 2. WHICH CITATIONS STAY -----------------------------------------------------

def cleaned_citation(citation: dict, sources_seen: set[str]) -> dict | None:
    """The citation in its proper shape, or None if it points at nothing seen.
    Fixes split chunk ids and IDs in the wrong field; safe: the ID must still be in sources_seen."""

    source = citation.get("source") or ""
    for raw_id in (citation.get("chunk_id"), citation.get("record_id"), source):
        if not raw_id:
            continue
        if raw_id.isdigit():
            raw_id = f"{source}#{raw_id}"
        if raw_id in sources_seen:
            if "#" in raw_id:  # every chunk_id has a "#", no record ID does
                return {"source": raw_id.split("#")[0], "chunk_id": raw_id,
                        "section": citation.get("section")}
            return {"source": source, "record_id": raw_id}
    return None


def real_citations(citations: list[dict], sources_seen: set[str]) -> list[dict]:
    """Only the citations that point at a chunk or record this conversation has seen."""

    cleaned = [cleaned_citation(citation, sources_seen) for citation in citations or []]
    return [citation for citation in cleaned if citation is not None]


def cited_in_answer(answer: str, sources_seen: set[str]) -> list[dict]:
    """Citations for the [chunk_id]s the answer itself writes, if this conversation saw them."""

    found = re.findall(r"\[([^\[\]\s]+#\d+)\]", answer)
    return [
        {"source": chunk_id.split("#")[0], "chunk_id": chunk_id}
        for chunk_id in dict.fromkeys(found)
        if chunk_id in sources_seen
    ]


def merge_citations(first: list[dict], extra: list[dict]) -> list[dict]:
    """The first citations, then the extra ones not already there."""

    seen = {c.get("chunk_id") or c.get("record_id") for c in first}
    return first + [c for c in extra if (c.get("chunk_id") or c.get("record_id")) not in seen]


def name_words(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (name or "").lower()))


def same_item(name: str, other: str) -> bool:
    """True if two checklist item names are the same item: one's words all appear in the other's."""

    words, other_words = name_words(name), name_words(other)
    return bool(words and other_words) and (words <= other_words or other_words <= words)


def earlier_citations(item: dict, saved_checklist: dict | None) -> list[dict]:
    """The citations the same item had in the saved checklist (last checklist turn)."""

    for saved in (saved_checklist or {}).get("items") or []:
        if same_item(item.get("name", ""), saved.get("name", "")):
            return saved.get("citations") or []
    return []


def said_by_user(item: dict, said: dict[str, str]) -> list[dict]:
    """A citation of the latest user message holding all the item's words, or none."""

    words = name_words(item.get("name", ""))
    for message_id, text in reversed(list((said or {}).items())):
        if words and words <= name_words(text):
            return [{"source": "user_message", "chunk_id": message_id}]
    return []


def checked_item(item: dict, sources_seen: set[str], saved_checklist: dict | None = None,
                 said: dict[str, str] | None = None) -> dict:
    """The item with its fake citations dropped; unresolved if none are left.
    An uncited item reuses the saved checklist's citations, else the user's own words.
    A blocked item needs a record behind it: only live data shows it's blocked right now."""

    citations = real_citations(item.get("citations"), sources_seen)
    if not citations:
        citations = real_citations(earlier_citations(item, saved_checklist), sources_seen)
    if not citations:
        citations = real_citations(said_by_user(item, said), sources_seen)
    if not citations and item.get("status") != "unresolved":
        # Its claim (complete, blocked, ...) has nothing behind it.
        return {**item, "status": "unresolved", "reason": NO_EVIDENCE, "citations": []}
    if item.get("status") == "blocked" and not any(c.get("record_id") for c in citations):
        reason = f"{item['reason']}; {NOT_CONFIRMED}" if item.get("reason") else f"blocked, {NOT_CONFIRMED}"
        item = {**item, "status": "unresolved", "reason": reason}
    if item.get("status") in ("blocked", "unresolved") and not item.get("reason"):
        item = {**item, "reason": NO_EVIDENCE}  # these must say why; we can't invent it
    return {**item, "citations": citations}


def enforce_evidence(raw: dict, sources_seen: list[str], checklist_wanted: bool,
                     subject_employee_id: str | None,
                     saved_checklist: dict | None = None,
                     said: dict[str, str] | None = None) -> MayaReply:
    """The model's raw reply as a MayaReply, keeping only citations code can back up.
    Items left uncited become unresolved; the checklist is None if not wanted.
    Raises pydantic's ValidationError if the reply still breaks a rule."""

    seen = set(sources_seen)
    checklist = raw.get("checklist")
    if not checklist_wanted or not isinstance(checklist, dict):
        checklist = None
    else:
        items = [checked_item(item, seen, saved_checklist, said) for item in checklist.get("items") or []]
        employee_id = subject_employee_id or checklist.get("employee_id")
        checklist = {**checklist, "employee_id": employee_id, "items": items}

    answer = raw.get("answer", "")
    citations = merge_citations(real_citations(raw.get("citations"), seen),
                                cited_in_answer(answer, seen))
    return MayaReply.model_validate({
        "answer": answer,
        "citations": citations,
        "checklist": checklist,
    })

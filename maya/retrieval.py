"""Retrieval over the NovaOps documents, limited to what the caller may see (from Lesson 7).
Access by chunk audience: "hr_or_subject" -> HR and that employee; "manager" -> managers;
"all" -> everyone; anything else -> nobody (fail closed). Applied inside the search
itself, so a hidden chunk never reaches the reranker or the model."""

from typing import Protocol

from opensearchpy import OpenSearch

from maya.config import MODEL_ID, OPENSEARCH_INDEX
from maya.opensearch import bedrock, embed_text, opensearch_client
from maya.planning import ContextPlan
from maya.schemas import CallerContext, Evidence


HR_GROUP = "UG_HR"

# How many chunks a search returns, after reranking.
TOP_K = 4
# The vector search fetches this many candidates; the reranker then keeps the best few.
CANDIDATES = 20
# The fields each hit returns. The vector itself isn't needed after the search.
SOURCE_FIELDS = ["doc_id", "chunk_id", "collection", "section", "subject_employee_id",
                 "audience", "updated", "text"]


# 1. WHO MAY SEE WHAT ---------------------------------------------------------

def authorize(caller: CallerContext, subject_employee_id: str | None) -> bool:
    """May this caller see a document about this employee?
    True if it has no subject, the caller is in HR, or the caller is the subject."""

    if subject_employee_id is None:
        return True
    if caller.user_group == HR_GROUP:
        return True
    return caller.caller_id == subject_employee_id


def authorize_turn(caller: CallerContext | None, plan: ContextPlan) -> bool:
    """May this caller ask about the employee this message is about?
    Deny with no caller, or a name the caller may not ask about (unknown names too, unless HR)."""

    if caller is None:
        return False  # fail closed: nobody to check
    if caller.user_group == HR_GROUP:
        return True
    if not plan.subject_name:
        return True
    if plan.subject_employee_id is None:
        return False  # fail closed: a name we can't match could be anyone
    return authorize(caller, plan.subject_employee_id)


def may_read(caller: CallerContext, chunk: dict) -> bool:
    """May this caller read this chunk? The module docstring's rules in Python.
    A missing or unknown audience is always False."""

    audience = chunk.get("audience")
    if audience == "all":
        return True
    if audience == "hr_or_subject":
        return authorize(caller, chunk.get("subject_employee_id"))
    if audience == "manager":
        return caller.is_manager
    return False


def access_filter(caller: CallerContext) -> list[dict]:
    """The same rules as may_read(), written as one OpenSearch filter clause."""

    allowed = [{"term": {"audience": "all"}}]
    if caller.user_group == HR_GROUP:
        allowed.append({"term": {"audience": "hr_or_subject"}})
    else:
        allowed.append({"term": {"subject_employee_id": caller.caller_id}})
    if caller.is_manager:
        allowed.append({"term": {"audience": "manager"}})
    return [{"bool": {"should": allowed, "minimum_should_match": 1}}]


# 2. FILTERED VECTOR SEARCH ---------------------------------------------------

def knn_body(vector: list[float], caller: CallerContext, n: int,
             collections: list[str] | None = None) -> dict:
    """The k-NN search request, with the filters inside the k-NN block.
    Filtering inside k-NN still returns `n` allowed chunks; filtering after could leave fewer."""

    knn = {"vector": vector, "k": n}
    clauses = access_filter(caller)
    if collections:
        clauses = clauses + [{"terms": {"collection": collections}}]  # any of these
    knn["filter"] = {"bool": {"filter": clauses}}
    return {"size": n, "query": {"knn": {"vector": knn}}, "_source": SOURCE_FIELDS}


def knn_candidates(client: OpenSearch, query: str, caller: CallerContext,
                   n: int = CANDIDATES, collections: list[str] | None = None) -> list[dict]:
    """The `n` chunks closest in meaning to the query, among those the caller may see."""

    body = knn_body(embed_text(query), caller, n, collections)
    hits = client.search(index=OPENSEARCH_INDEX, body=body)["hits"]["hits"]
    return [hit["_source"] for hit in hits]


# 3. RERANK -------------------------------------------------------------------
# The reranker reads the question with each of ~20 candidates and scores the fit.
# The "rank" tool call is forced; its description and prompt are kept from Lesson 7.

RERANK_TOOL = {
    "toolSpec": {
        "name": "rank",
        "description": "Score every candidate passage for relevance to the query.",
        "inputSchema": {"json": {
            "type": "object", "additionalProperties": False, "required": ["scores"],
            "properties": {"scores": {
                "type": "array",
                "description": "One entry per candidate, referenced by the [index] shown.",
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["index", "score"],
                    "properties": {
                        "index": {"type": "integer", "description": "The candidate's [index]."},
                        "score": {"type": "number", "description": "Relevance from 0.0 to 1.0."},
                    },
                },
            }},
        }},
    }
}


def rerank_prompt(query: str, candidates: list[dict]) -> str:
    """The reranker's prompt: the query, then every whole candidate labelled [0], [1], ..."""

    listing = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(candidates))
    return (
        f"Query: {query}\n\nScore each candidate passage from 0.0 to 1.0 for how "
        f"well it helps answer the query. Use the exact [index] shown for each."
        f"\n\n{listing}"
    )


def read_scores(response: dict, count: int) -> dict[int, float]:
    """The scores {index: score} from the model's "rank" tool call.
    Bad indexes are ignored and scores clamped to 0-1: the model could echo anything."""

    scores = {}
    for block in response["output"]["message"]["content"]:
        if "toolUse" not in block:
            continue
        for entry in block["toolUse"]["input"].get("scores", []):
            index = entry.get("index")
            if isinstance(index, int) and 0 <= index < count:
                scores[index] = max(0.0, min(1.0, float(entry.get("score", 0.0))))
    return scores


def blend(candidates: list[dict], rerank_scores: dict[int, float]) -> list[tuple[dict, float]]:
    """Combine both stages into one score (half reranker, half vector position), best first.
    The reranker alone sometimes dropped the answering passage, so neither stage decides alone."""

    count = len(candidates)
    scores = {
        i: (rerank_scores.get(i, 0.0) + (count - i) / count) / 2
        for i in range(count)
    }
    order = sorted(range(count), key=lambda i: scores[i], reverse=True)
    return [(candidates[i], scores[i]) for i in order]


def rerank(query: str, candidates: list[dict]) -> list[tuple[dict, float]]:
    """Score all candidates in one Nova call, then blend with the vector search's order.
    A candidate the model skipped gets 0.0 from the reranker."""

    response = bedrock.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": rerank_prompt(query, candidates)}]}],
        toolConfig={"tools": [RERANK_TOOL], "toolChoice": {"tool": {"name": "rank"}}},
    )
    return blend(candidates, read_scores(response, len(candidates)))


# 4. THE RETRIEVER ------------------------------------------------------------

class EvidenceRetriever(Protocol):
    """Anything that can search the documents for a caller (lets tests pass a fake)."""

    def search(self, query: str, caller: CallerContext, k: int = TOP_K,
               collections: list[str] | None = None) -> list[Evidence]:
        ...


def to_evidence(chunk: dict, score: float) -> Evidence:
    """One reranked chunk as Evidence (without subject_employee_id)."""

    return Evidence(
        doc_id=chunk["doc_id"],
        chunk_id=chunk["chunk_id"],
        collection=chunk["collection"],
        section=chunk["section"],
        updated=chunk.get("updated"),
        text=chunk["text"],
        score=score,
    )


class OpenSearchRetriever:
    """The real retriever: filtered k-NN search on OpenSearch, then the Nova reranker."""

    def __init__(self, client: OpenSearch | None = None):
        self.client = client or opensearch_client()

    def search(self, query: str, caller: CallerContext, k: int = TOP_K,
               collections: list[str] | None = None) -> list[Evidence]:
        """The `k` chunks that best answer the query, among those the caller may see.
        The caller is set by code, never by the model."""

        candidates = knn_candidates(self.client, query, caller, collections=collections)
        # A second check, in Python, in case the filter is ever wrong: a chunk the
        # caller may not see never reaches the reranker or the agent.
        allowed = [c for c in candidates if may_read(caller, c)]
        if not allowed:
            return []

        ranked = rerank(query, allowed)
        return [to_evidence(chunk, score) for chunk, score in ranked[:k]]


# 5. SEARCHING ABOUT ONE EMPLOYEE ---------------------------------------------

def search_about(retriever: EvidenceRetriever, query: str, caller: CallerContext,
                 subject_employee_id: str | None, k: int = TOP_K) -> list[Evidence]:
    """Search, but only if the caller may see documents about this employee.
    On deny, returns [] without searching, so nothing leaks, not even via the reranker."""

    if not authorize(caller, subject_employee_id):
        return []
    return retriever.search(query, caller, k=k)

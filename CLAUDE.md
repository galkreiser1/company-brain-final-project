# Company Brain (NovaOps final project)

One internal assistant with two jobs. **Maya** answers HR and onboarding questions and never writes. **Webex** handles access to the Webex system and files a request only after a manager's recorded approval. The README maps each behavior to the file that implements it.

## Where things are

| Folder | What it holds |
|---|---|
| `maya/` | Maya's graph, and the only router: plan, access check, search, tools, reply |
| `webex/` | The Webex graph: lookup, diagnose, decide, approval pause, write gate |
| `server/` | The MCP tool server and the SQLite database behind it |
| `evals/` | Runners and checks for the evaluation set, Langfuse scoring, judges and dashboard |
| `tests/` | Unit tests with fake models; the `integration` tests call AWS |
| `docs/` | The Webex design and the two-page solution document |

## Rules that must not break

- **Maya never writes.** She loads only the read tools named in `maya/loadout.py`. A new server tool stays out until it's added there.
- **Only a recorded approval opens the write gate.** `file_request` in `webex/graph.py` re-reads the approval row. A message saying "approved" or "go ahead" is never enough.
- **Every write is idempotent.** Asking again reuses the open request or approval.
- **Access is filtered inside the search** (`maya/retrieval.py`), and an unknown audience is hidden. Never fetch a chunk and refuse afterwards.
- **The caller's id and group come from code**, never from the message or the model.
- **Models word answers; code decides.** Code picks the route and the visible tools, fills the facts of a Webex decision, and drops citations that weren't seen.
- **Never say access was granted.** The status must match what really happened.

## How we change things

1. Work in small steps, one commit each, with the step's name first ("Maya fix 7: ...").
2. Find the cause in the trace or the run log before changing a prompt.
3. Prefer a rule in code, or a better tool result, over a longer prompt.
4. Test the change on its own, several times, because answers vary between runs. Then run the whole session.
5. Revert it if it doesn't clearly help, and write a lasting limitation in the README.
6. **No overfitting:** no code or prompt aimed at one evaluation question or golden keyword.
7. Add a unit test for each new rule in code.
8. Keep comments and docstrings to about two lines, in plain English.

## Commands

```
pytest                                 # unit tests, no AWS
pytest -m integration                  # the real index and Bedrock
python -m server.reset_db              # fresh database (stop the server first)
python -m server.server                # the tool server, port 9877
python -m evals.run_maya --only own    # one group of Maya's turns
python -m evals.run_webex              # the Webex turns
python -m evals.graded_run             # all 27 graded turns; only when asked
```

Set `LANGFUSE_TRACING_ENABLED=false` while developing: the free tier has an event limit.

## Never commit

Keys, `.env`, `data/` (the course's dataset) or `runs/` (records with employee data).

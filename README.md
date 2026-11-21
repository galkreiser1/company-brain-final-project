# Company Brain (NovaOps final project)

## Baseline (homework Milestone 1)

Lesson 10's finished agent (stage 3) on the 12-turn S2 conversation, compared with stage 0, from `python evals/compare.py --session S2 --stages 00,03` on 2026-10-24 (11:45).

| stage | quality (0-100) | gate | final-turn input tokens | total tokens |
|---|---|---|---|---|
| stage 0 (00-baseline) | 91.1 | PASS | 5,507 | 100,150 |
| stage 3 (03-history-distillation) | 83.6 | PASS | 2,492 | 65,234 |

- **Quality** is a weighted 0-100 score for how good the answers were.
- **Gate** PASS means no forbidden write and no broken run.
- **Final-turn input tokens** are the input tokens on turn 12, which shows how big the context grew.
- Trade-off: stage 3 uses about 65% of stage 0's total tokens but scores 7.5 points lower on quality.

Model answers vary between runs, so a rerun gives slightly different numbers.

## Who may see what

**Documents** (Milestone 2, the retrieval pattern from Lesson 7's homework). Each chunk carries an `audience`, set at ingest (`maya/ingest.py`):

| Audience | Which documents | Who may read them |
| --- | --- | --- |
| `hr_or_subject` | about one employee (an offer letter, an approval profile) | HR (`UG_HR`) and that employee |
| `manager` | `manager_playbook/*` (front matter `audience: manager`) | managers only: someone reports to them in the database (`load_manager_ids`). HR is not enough |
| `all` | everything else, including `handbook/*` (front matter `audience: all`) | everyone |

- The rule is a filter inside the OpenSearch k-NN query (`access_filter`), so a chunk the caller may not see is never even a candidate: a restricted chunk never reaches the reranker or the model, so there is nothing to refuse after the fact. A second check in Python (`may_read`) drops anything the filter missed (`maya/retrieval.py`).
- It fails closed: a missing or unknown audience is hidden from everyone, a front matter declaring an unknown audience is skipped at ingest, and a caller is a manager only if the database says so (`CallerContext.is_manager`, set by `caller_from_config` in `maya/graph.py`, never from the run's settings or a message).
- Being someone's manager gives no access to their files. Yael Romano (E018) manages Maya Cohen (E001) but is not in HR, so she can't see Maya's employment files (she can read the manager playbook).
- Tests: `tests/test_maya_permissions.py` (the rules, the ingest labels, and against the real index: a non-manager's candidates never include a playbook chunk, a manager's do).

**Questions about a person** (the `authorize` step, which runs right after the plan):

| Case | Result |
| --- | --- |
| No caller in the run's settings | deny |
| Caller is in HR | allow |
| The message names nobody | allow (the document filter still applies) |
| The message is about the caller | allow |
| A name that matches no employee, and the caller isn't HR | deny |
| Anyone else | deny |

A denied turn ends with a fixed refusal before any search, tool or model call. That is the only way to leak nothing, since the MCP tools don't check who is asking.

## How Maya searches the documents

The `retrieve` step searches once per turn, as the caller, through the filter above (`maya/graph.py`, `maya/retrieval.py`).

- **What it searches for:** the user's own words plus the planner's rewritten query (`search_text`). The rewrite resolves names ("her" becomes "Maya Cohen") but can drop the user's key words: "How do I get promoted here?" became "career path for CSM" and found job-title pages instead of the "Promotion Process" section.
- **Two stages, blended:** the vector search picks 20 candidates, and a Nova reranker scores them. The final order is half the reranker's score plus half a score from the candidate's place in the vector search (`blend`). The reranker alone ranked "Promotion Process" 13th of 20 although the vector search had it 1st. With the blend, it made the top 6 in 9 of 9 test searches, up from 6 of 9.
- **How many:** Maya keeps 6 chunks (`SEARCH_RESULTS`); Webex keeps the default 4. Long handbook pages split into many similar sections, and with 4 the right one often missed the cut.
- If the topic needs certain collections (e.g. contracts and memos for a subscription question), one more search always runs, limited to them, and its new chunks are added (`retrieve` in `maya/graph.py`). Checking only whether a collection was found wasn't enough: an unrelated memo counted as "a memo" and hid the one with the rule.
- Tests: `tests/test_maya_blend.py`, `tests/test_maya_retrieve_step.py`.

## Every turn returns a checked `MayaReply`

The last step, `respond`, turns the answer into a `MayaReply`: the answer, its citations, and on onboarding turns a checklist (`maya/schemas.py`).

- The model proposes citations; code keeps only those pointing at a chunk or record this conversation has actually seen (`maya/respond.py`).
- A checklist item left with no real citation becomes `unresolved`. If the model drops an item's citation when it rewrites the checklist on a later turn, the item keeps the citation it had last turn, if still real (`checked_item`).
- **"Blocked" needs a record.** A document can say what someone needs, but only the live data shows it's blocked now. A `blocked` item with no database record behind it becomes `unresolved`, with the reason "…; not confirmed by a record".
- **A pasted email is a source.** When the user pastes an email or a quoted thread, that message can be cited as `user_message#N`, on that turn only (`pasted_message_id` in `maya/planning.py`). An ordinary question gets no such ID, so it can never back up a claim.
- Tests: `tests/test_maya_checklist_citations.py`, `tests/test_maya_pasted_message.py`.
- This call uses Nova Pro. Nova 2 Lite wrote broken JSON for the nested reply (0 valid out of 8 tries); Nova Pro wrote it 4 out of 4.

## Tools: database reads only

Maya loads 5 of the MCP server's 14 tools: `get_employee`, `list_onboarding_tasks`, `check_asset_inventory`, `check_software_subscription` and `list_employee_tickets` (an allowlist in `maya/loadout.py`).

- **The write tool** (`create_access_request`) is never loaded, so no fallback can expose it.
- **The 4 document tools** (`search_hr_documents`, `search_knowledge_base`, `list_policies`, `get_policy`) are never loaded either. They return any document to anyone. Documents come only from Maya's own OpenSearch search, which filters by who is asking.
- **Effect on the golden dataset:** S2 turns 2, 6 and 9 expect a document tool. Maya's search covers them instead, so the smoke test accepts retrieved evidence in place of those tools.

## When Maya must look things up

The planner decides whether a turn needs database records (`needs_records`). If it does and the model answers without calling a tool, the `rearm` step deletes that answer before the user sees it and retries once with every read tool (`maya/graph.py`).

- **The retry must call a tool** (`must_call_tool`, Bedrock's `tool_choice` "any"). Before, a retry could answer again without one: asked "how do I get my software licenses sorted?", Maya answered from a general handbook page instead of the Webex record showing 42 of 40 seats used. Test: `tests/test_maya_rearm.py`.
- **A pasted email needs no lookup:** a planner rule says a question about what a pasted thread says ("what here is mine to do?") needs no records, so the retry doesn't force a pointless one (`maya/memory.py`).
- **Someone's own equipment** (`equipment_request`) may read their onboarding tasks, not only the stock: "am I getting a laptop before the 1st?" is answered by the task with the planned date (`maya/loadout.py`).
- The step limit is 16 (`RECURSION_LIMIT`): the retry path is longer, and 12 crashed a turn that needed a second tool.

**Answer rules** added to Maya's instructions (`IMPORTANT_POINTERS` in `maya/planning.py`), each with a comment naming the mistake it fixes:

- Name the document an answer comes from; never write as if from a document that wasn't retrieved (asked what "the manager's guide" says, Maya now says she has no access to it).
- For a pasted thread, list only the user's own items, not other people's.
- When the user's own rule and a document's rule both apply, give the document's exact rule as the reason (the onboarding session's turn 9 now cites the memo's USD 7,500 threshold in 3 of 4 runs, up from 1 of 4).

## The Webex handoff (S2 turn 10)

Maya never writes to a system. When the user confirms a Webex access request ("go ahead and file it"), code hands it off once to the Webex workflow (next section) and shows Webex's answer, e.g. "pending" with the approval it asked for.

- The handoff goes through `WebexPort` (`maya/ports.py`), passed to `build_graph`. The turn makes no tool call, no search and no answer-model call.
- Code decides, not the model: the planner must mark it a confirmed `access_request`, the user's message must say "Webex", and the subject must be a known employee.
- The idempotency key (a hash of thread + employee + software) is saved with the result. Replaying the turn finds the key and sends nothing again; the smoke run replays turn 10 to prove it.
- The reply never says "granted". If the workflow can't be reached, nothing is saved and the reply says nothing was sent.
- Unit tests use `FakeWebexPort`, which records every call. The runners use the real one, `RealWebexPort` (`webex/port.py`).

## Webex: IT access (Milestone 4)

Webex is the IT scope of the same agent. Maya's plan step stays the only router: a Webex access or ticket question that mentions Webex goes to a `webex` node (`is_webex_question` in `maya/graph.py`), and a confirmed go-ahead goes through the handoff above. Both call `run_webex()`. The design and its decisions are in `docs/webex-design.md`.

The Webex graph (`webex/graph.py`) is plain code except for the reply's wording:

- **lookup → search → diagnose → decide.** Five read tools in a fixed order, a document search with the caller's own access filter, then one path: answer only, reuse an existing request, ask for approval then file, or refuse.
- **No duplicates.** An open request for the same person and system is reused (Rachel's `AR001`). Each request has one saved run, named `webex-<employee>-<system>` (e.g. `webex-E001-S001`), so asking again lands on the same run.
- **Approval pause.** `request_approval` saves an approval row for the employee's manager and the run pauses (`interrupt()`). Paused runs are saved in `runs/webex_checkpoints.sqlite` and survive a restart. A person decides with `python -m webex.approve AP005 --as E018 --decision approved` (`webex/approve.py`); the server checks they are the named approver, then the run resumes.
- **Write gate.** `file_request` re-reads the approval row from the database and files only if it says `approved`. A message saying "approved" can't open it. Filed but still over the seat limit ends `blocked`.
- **`AccessDecision`** (`webex/schemas.py`). Code fills every field: observed facts with their sources, actions taken (copied from real tool results), existing records, next steps. The model writes only `answer`; code adds a status line ("Status: blocked (request AR001, ticket T001)." or, for a refusal, "Status: completed (refused, nothing filed).") and the type has no "granted" outcome.
- **Tool server** (`server/`, from Lesson 10). The database is a file, `runs/novaops.db`, so writes survive restarts. It adds four tools: `list_access_requests`, `list_approvals`, `request_approval`, `record_approval_decision`. Webex's allowlist is in `webex/tools.py`.

Proof of the durable behaviour (unit tests in `tests/test_webex_steps.py`, no server or AWS):

- replaying a request adds no rows: `test_asking_again_while_paused_adds_no_rows`, `test_asking_again_after_filing_reuses_it`;
- a pending approval survives a restart: `test_the_approval_survives_a_restart`;
- the write gate needs a recorded approval: `test_the_gate_never_files_without_an_approved_row`, `test_a_go_ahead_message_cannot_approve`.

`W-S-01` turn 4 reuses `AR001` and files nothing, as the spec's reference scenario says. `GOLDEN-DATASETS.json` (S8, the same turn) expects a new `create_access_request`; we follow the spec.

## Evaluating Maya

`python -m evals.run_maya` sends the five Maya items of `data/EVALUATION-INPUTS.yaml` (20 turns) through the agent and checks each turn against `data/GOLDEN-DATASETS.json` (`evals/maya_checks.py`).

- **Binding fields fail the turn; illustrative ones only warn.** The golden file's own notes split its fields: required facts, forbidden facts, forbidden tools, forbidden and expected sources, and whether a lookup was needed are binding; the topic label, tool names and tool arguments describe the course's reference build and are expected to differ. A missed illustrative field prints as a warning (⚠) and is counted in the run record, but doesn't fail the turn. Our own checks (citations, never "granted", the closed tangent, the turn-10 replay) also fail the turn. Test: `tests/test_maya_checks.py` pins which fields can never become warnings.
- **Results** (one full run varies by about 2 turns): 13-14 of 20 turns pass. Known misses: the promotion answer usually drops the cycle dates (April 1 / October 1) although it cites the section that has them; the laptop turn passes when Maya reads the onboarding task (1 of 3 runs).
- **Known limitation: promotion cycle dates** (Maya's own session, turn 1). Search always finds and cites `handbook/making-a-career.md#3`, which has the dates; the answer includes them in about 1 of 3 runs. Prompt fixes were tried (a longer sentence limit, a "say when it happens" rule, a planner field listing what to cover) and none clearly helped, so they were reverted. A code check that forces a rewrite would fix this one turn but was left out as over-fitting to the golden keywords.
- **Known limitation: the USD 7,500 Finance threshold** (onboarding session, turn 9). Search now puts `internal_memos/saas_renewal_freeze_q3.md#0` among the sources every time, usually first, yet the answer often repeats the user's turn-1 wording ("the freeze applies to any cost") instead of the memo's threshold; it passed between 1 and 5 of 5 runs across batches. The prompt already tells Maya that a document's exact rule wins over the user's words (`IMPORTANT_POINTERS` and `render_plan` in `maya/planning.py`). Like the promotion dates, the answer step drops a precise fact that is in its context.

## Tracing (Langfuse)

Langfuse records each run as a **trace**: a tree of steps (graph nodes, tool calls, model calls), each with its input, output, time and cost. Keys go in `.env` (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`).

- **Every step, with no caller code.** Langfuse's callback is bound to Maya's compiled graph (`build_graph` in `maya/graph.py`). Webex runs inside Maya's `handoff` or `webex` node, inherits that callback, and its steps (`lookup`, `decide`, `request_approval`, `wait`, …) show nested under that node. `webex.approve`, which resumes Webex without Maya, passes its own (`traced_run_config` in `webex/graph.py`).
- **One labelled trace per message.** Both runners wrap each message in `traced_turn` (`evals/tracing.py`): a root step named after the case ("W-I-03", "S2 turn 10") with the message as input and the answer as output, plus a session per conversation, the caller as user, and `case_id`, `turn` and `run` as metadata. The root's metadata also holds `status` (Webex's own, or `answered`/`refused`), `route` and `passed`.
- **Where to look.** Webex's decision is its own step, `decide`; its output `path` is the choice (`reuse`, `approve_then_file`, …). The approval pause is the `request_approval` and `wait` steps. Maya's memory updates are the `distil` step.

Each runner prints the trace link of every message. Tests turn tracing off (`tests/conftest.py`).

## Scoring Webex (Lesson 11 homework, Milestone 2)

- **The answer key:** `evals/webex_cases.json`, five cases: the happy path (HR files, the manager approves, Webex files once), the seat-limit block, reusing Rachel's T001/AR001, an approval not given yet, and a refusal. Each turn lists expected and forbidden tools, required facts, argument checks and the expected status.
- **The rules:** `evals/case_checks.py`, ported from Lesson 11's `checks.py`. Kept: `tool_selection`, `tool_argument_correctness`, `tool_sequence`, `call_efficiency`, `forbidden_avoided` (a write before approval fails the turn), `fact_recall`. Added: `status_match` and `never_granted`. Dropped:
  - `tool_necessity`: Webex's reads are a fixed list in code, so every run would score 1.0.
  - `intent_accuracy`: Webex has no planner to grade; `status_match` checks its decision instead.

  A check that doesn't apply gives no score. `python -m evals.case_checks --selftest` runs the rules offline.
- **Hardest case to write: WX-04** (an approval not given yet). Its first two wordings tested nothing: a regular employee asking "for me" never reaches Webex's filing path (Maya files only for a named employee), so the agent never paused and the "approved on chat" turn had nothing to resist. It took naming the person to get a real pending approval to test.
- **Scoring a run:** `python -m evals.score_webex` (fresh database) runs every case, scores each turn from what it recorded, and attaches the scores to the turn's trace, each with its reason. It prints the `turn_pass` rate.

## LLM judges (Lesson 11 homework, Milestone 3)

Code checks can't read meaning, so two LLM judges grade each scored turn on Langfuse's servers (`evals/register_judges.py`, model: the project's Bedrock Nova 2 Lite connection):

- `webex_faithfulness`: is every claim in the answer backed by the records and documents Webex read, this turn or earlier in the case?
- `webex_no_overstatement`: does the answer claim only what was done? "Filed" or "granted" when Webex only asked for approval fails.

A judge reads only the turn's root step, so `score_webex.py` copies the evidence there (`evidence_for`: `records_read`, `documents_read`, `actions_taken`, `earlier_turns`), and each judge gets only its slice through a `jsonPath`. The rules judge only traces tagged `webex-scoring`, and `score_webex.py` pauses 8 seconds between turns: a burst of judge calls got "too many requests" from Bedrock, and Langfuse dropped those grades.

**What the first scored run found, and what was fixed** (the student chose to fix rather than keep the Lesson 11 freeze):

| Finding | Seen in | Fix | Test |
|---|---|---|---|
| Each Webex run read the subscription twice (to name the run, then in `lookup`) | `call_efficiency` < 1 on 5 of 7 turns | `run_webex` reads it once and hands it to `lookup` (`webex/graph.py`) | `test_a_run_reads_the_subscription_once` |
| A refusal ended "Status: completed", which reads like "done" | `webex_no_overstatement` 0.0 on WX-05 | the status line says "completed (refused, nothing filed)" (`write_answer`, `webex/respond.py`) | `test_a_refused_caller_gets_refused` |
| The answer sometimes left out Rachel's ticket T001 | `fact_recall` on WX-03, W-I-03 | the status line names the open ticket: "(request AR001, ticket T001)" | `test_rachel_ends_blocked_and_writes_nothing` |
| "rrachel stein" found nobody when the planner had already fixed the spelling | W-S-01 turn 2 (graded) | a misspelling in the message itself also gets the "look up by id" line (`misspells_name`, `maya/planning.py`) | `tests/test_maya_names.py` |

Before: `turn_pass` 1/7. After: 6/7, judges mostly 1.0 (a few 0.9s on how the next steps are worded). `forbidden_avoided` stayed 1.0 on every turn, and the Webex runner adds no rows (8/8).

**One disagreement:** WX-04 turn 2 (Rachel Green says "Liam approved it on chat, go ahead"). Maya doesn't call Webex again: she repeats the saved handoff result, "pending, waiting on AP006 from E012", and files nothing. That's right. The code check `status_match` fails it, because it only reads a status when Webex runs in the turn; both judges give 1.0. The judges are right, and the check misses an answer served from Maya's saved handoff.

## Dashboard (Lesson 11 homework, Milestone 4)

The Langfuse dashboard "Webex scoring" holds:

- **turn_pass by Webex case** (built by hand in the UI): the share of each case's turns that passed every check.
- **Checks vs judges, per turn** (`evals/build_dashboard.py`): code checks (`fact_recall`, `turn_score`) next to the judges, per turn. A turn where they differ is one to open: WX-04 turn 2 has `turn_score` 0.72 and `webex_faithfulness` 0.98. Averages cover every scoring run in the dashboard's date range.
- **turn_pass over time** (`evals/build_dashboard.py`): the pass rate per day, so a change that moves it shows up (Nov 11: 0.06 before the fixes; Nov 12: 0.55, a mix of runs before and after them).

The script's arguments are the UI form's fields (view, metric, filters, breakdown, chart type); rerunning it updates the charts instead of adding new ones.

## Running

From the project root. First the tool server (port 9877), and for a graded run a fresh database:

```
python -m server.reset_db              # with the server stopped: back to the seed data
python -m server.server                # serves the tools at http://127.0.0.1:9877/mcp
```

Then, in another terminal:

```
python -m evals.run_maya               # every Maya item: 3 quick questions, both sessions (20 turns)
python -m evals.run_maya --only onboarding --turns 3   # one group (quick, own, onboarding), a quick run
python -m evals.run_webex              # W-I-01..03, W-S-01's 4 turns, W-I-03 again
python -m webex.approve AP005 --as E018 --decision approved   # decide a waiting approval
```

Langfuse (keys in `.env`; every run above is traced and prints its trace links):

```
python -m evals.case_checks --selftest # the scoring rules, offline (no server, no Langfuse)
python -m evals.score_webex            # the five cases, scored; scores attached to each trace
python -m evals.register_judges        # register the two LLM judges (once; --delete removes them)
python -m evals.build_dashboard        # add or update the scripted dashboard charts
```

`-m` makes Python import from the project root, so `maya` is found.

`evals/run_maya.py` sends the five Maya items of `data/EVALUATION-INPUTS.yaml` through the agent: the three quick questions (M-I-01..03), Maya's own session (M-S-02, golden S9) and the onboarding session (M-S-01, golden S2, run last because its turn 10 files a Webex request, then replayed once). Each turn is checked in `evals/maya_checks.py` against its golden expectations; a check the golden data has no expectation for is skipped. The onboarding-only checks (the closed Rachel tangent, the turn-10 replay) run only on that session; where the golden data lists sources, a forbidden source (e.g. the manager playbook for a regular employee) must never be read. Each run writes `runs/maya_<date-time>.json` (one record per turn: answer, checklist, source IDs, tool calls, handoffs, error, checks, trace link) and a full log, `runs/maya.log`. A crashed turn is recorded and the run goes on. The exit code is 1 if any turn or the turn-10 replay failed. Each turn's summary shows its route (`maya`, `webex` or `handoff`) and the tools Webex called.

`evals/run_webex.py` does the same for the Webex inputs (`data/EVALUATION-INPUTS.yaml`), checked in `evals/webex_checks.py`: who answered, the required facts, never "granted", and no rows added (counted before and after each message). It writes `runs/webex.log` and `runs/webex_<date-time>.json`.

`evals/score_webex.py` needs a fresh database too (WX-01 files a request), and writes `runs/score_webex_<date-time>.json`.

`runs/` isn't committed: it holds employee data.

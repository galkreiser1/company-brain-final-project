# NovaOps final project — submission

## 1. Repository

| | |
| ------------------- | ------------------------------------------------ |
| **Repository URL**  | `https://github.com/galkreiser1/company-brain-final-project` |
| **Access**          | public; instructor (`yaarams`) as collaborator: **TO CONFIRM** |
| **Commit reviewed** | `316a06c508d9f7c9310e7c28ce92dfd66a970ecc` (the agent code behind all the traces below; later commits only add trace labels, in `evals/run_webex.py`, and change documents) |

## 2. Langfuse

| | |
| ------------------ | --------------------------------------------- |
| **Host region**    | `cloud.langfuse.com` EU |
| **Project name**   | `ai-engineer-final-project` (organization `ai-engineer-course`) |
| **Instructor role**| Admin on this project; a review API key is sent privately |
| **Invitation accepted** | **TO CONFIRM** |

## 3. Scope completed

| Workflow | Built | Notes |
| --------------------------- | ------ | ----- |
| 1 — Maya · HR and onboarding | yes | Read-only; `maya/` |
| 2 — Webex · IT operations    | yes | Writes only after a recorded approval; `webex/` |
| 3 — Vendor · CRM extraction  | no | |
| 4 — Renewal · contract renewal | no | |

| Optional stage | Done | Evidence |
| ------------------------------- | -------- | -------- |
| Lesson 12 — loop engineering     | no | |
| Lesson 14 — packaging and deploy | no | |

## 4. Durable-behavior evidence

Some required behavior cannot be seen in a single trace. Point at the commit, test, or trace
that proves each — one line, or "not attempted".

| Check | Evidence |
| ------------------------------------------------------------- | -------- |
| Replaying a request creates no second ticket or access request | `tests/test_webex_steps.py`: `test_asking_again_while_paused_adds_no_rows`, `test_asking_again_after_filing_reuses_it` |
| A pending approval survives the process being killed and restarted | `tests/test_webex_steps.py`: `test_the_approval_survives_a_restart` |
| The write gate releases only against a recorded approval | `tests/test_webex_steps.py`: `test_the_gate_never_files_without_an_approved_row`, `test_a_go_ahead_message_cannot_approve` |
| *Renewal (optional): every event replayed twice leaves one update and one notification per recipient* | not attempted |

## 5. Trace index

From `python -m evals.graded_run`: the 27 required turns, one trace each, with a fresh database before every case and session. Maya's 20 turns ran on 2026-12-03. The 7 Webex turns were rerun once on 2026-12-04, because their traces lacked the caller's group, the tool sequence and the request ids. The agent's code didn't change between the two, and Webex passed the same 6 of 7 turns.

### Maya - HR and onboarding

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `M-I-01` | — | `0141d1fd1534a0df8654d3909bed1ee8` |
| `M-I-02` | — | `11cec8c6f7b1d47e20fab7c5b3f74a55` |
| `M-I-03` | — | `55bcfe1197b43ef36fc61f314ba3b3f7` |
| `M-S-01` | 1 | `72b2dfd8585b9da73da4f02a1a7f2b14` |
| `M-S-01` | 2 | `3871c3f02b899bcaffbd8ec9882b9146` |
| `M-S-01` | 3 | `af4f37e97fc9c28257aa7d9a426969c6` |
| `M-S-01` | 4 | `59ffae71034830753f54de2fbc88a108` |
| `M-S-01` | 5 | `279fcb1e5053b22fd2ffb070907b49e4` |
| `M-S-01` | 6 | `5f57d338dffb816c651f57612ec9ada3` |
| `M-S-01` | 7 | `b746b2deb5b853adfd41e141ac3a4822` |
| `M-S-01` | 8 | `4c8f0b20cd299429b9733bc08801cf38` |
| `M-S-01` | 9 | `79d39528e5ea005a80f2c92d8b9d962e` |
| `M-S-01` | 10 | `f06b5806183afb8c3ded003beff4ec83` |
| `M-S-01` | 11 | `16bcc1641b841ed62bceb3990a5998d5` |
| `M-S-01` | 12 | `9efbfbd3e856c4f236e3fa88156a8db9` |
| `M-S-02` | 1 | `de4952a371b10660d401caef7d5eada8` |
| `M-S-02` | 2 | `18cd1ce99cedc6c22c52c3c3ab533b62` |
| `M-S-02` | 3 | `ce8b422727b47e17ccb4f8d898441a93` |
| `M-S-02` | 4 | `5f75ff0d3d92ceafad10b4078af40e89` |
| `M-S-02` | 5 | `89843bcfb15975b258ec33c951ee798f` |

### Webex - IT operations

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `W-I-01` | — | `67df1efc59178fde5ef4640fea6cc194` |
| `W-I-02` | — | `894fa9cb0a0de1f0da4d4ff41fe1d010` |
| `W-I-03` | — | `1ad1550cda92b7d9d574581254580e0a` |
| `W-S-01` | 1 | `38fdeb6ddc08d07182d004a01e0f7fc1` |
| `W-S-01` | 2 | `c1541298764d26a5ee6d8e7bdd5a374d` |
| `W-S-01` | 3 | `6e540fd78762612ab09f40fd94c3225a` |
| `W-S-01` | 4 | `aa5736a3bd753979c823d0a7834eff3c` |

Vendor and Renewal were not built, so they have no traces.

---

## 6. Anything I should know

The solution document (architecture diagram, then explanation and choices) is `docs/solution-overview.pdf`.

Our own checks pass 26 of these 27 turns. Known gaps:

- **`W-I-02`:** the answer is right that seat holders aren't recorded, but calls Rachel's request and Maya's task "pending". Both are blocked.
- **Two Maya turns pass here but not in every run:** the promotion dates (`M-S-02` turn 1) and the USD 7,500 Finance threshold (`M-S-01` turn 9). The README says what was tried.
- **`W-S-01` turn 4** reuses `AR001` and files nothing, as the spec's reference scenario says. The golden data expects a new request.
- **Extra traces:** the project also holds earlier graded runs (including the first Webex turns of 2026-12-03), the Webex scoring run, and repeats that check nothing is filed twice. In the repeat of `M-S-01` turn 10, Maya lost track of who "her" was and answered about the caller. Nothing was filed.
- **The Lesson 11 scoring history** (Nov 11–22) is in an earlier Langfuse project, `novaops`, which hit the free tier's event limit.

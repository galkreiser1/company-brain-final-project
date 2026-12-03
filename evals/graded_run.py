"""The graded run: every required item in EVALUATION-INPUTS.yaml, traced, then the trace-id table.
Run: `python -m evals.graded_run`. Every case or session starts on a fresh database (spec §13)."""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from maya.config import REPO_ROOT

RUNS_DIR = REPO_ROOT / "runs"  # not committed: the records hold employee data
CHECKPOINTS = RUNS_DIR / "webex_checkpoints.sqlite"  # Webex's paused approvals
SERVER_PORT = 9877
START_SECONDS = 180
PYTHON = sys.executable

# Each independent item, in SUBMISSION.md's order, and how many graded turns it has.
ITEMS = {"M-I-01": 1, "M-I-02": 1, "M-I-03": 1, "M-S-01": 12, "M-S-02": 5,
         "W-I-01": 1, "W-I-02": 1, "W-I-03": 1, "W-S-01": 4}


# THE SERVER ------------------------------------------------------------------

def stop_server() -> None:
    subprocess.run(["pkill", "-f", "[Pp]ython.* -m server.server"], check=False)
    for _ in range(50):  # wait until the port is free
        if not port_open():
            return
        time.sleep(0.2)
    raise RuntimeError(f"the MCP server on port {SERVER_PORT} didn't stop")


def port_open() -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", SERVER_PORT)) == 0


def fresh_server(log_path: Path) -> subprocess.Popen:
    """Stop the server, put the database back to its seed data, start the server again."""

    stop_server()
    CHECKPOINTS.unlink(missing_ok=True)
    subprocess.run([PYTHON, "-m", "server.reset_db"], cwd=REPO_ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    server = subprocess.Popen([PYTHON, "-m", "server.server"], cwd=REPO_ROOT,
                              stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    # It embeds its documents through Bedrock before opening the port, which can be slow.
    started = time.time()
    while server.poll() is None and time.time() - started < START_SECONDS:
        if port_open():
            print(f"server up after {time.time() - started:.0f}s", flush=True)
            return server
        time.sleep(0.2)
    server.kill()
    server.wait()
    raise RuntimeError(f"the MCP server didn't start; see {log_path}")


# THE RUN ---------------------------------------------------------------------

def run_item(item: str, out_dir: Path) -> dict | None:
    """One case or session on a fresh database. Returns its run record, or None if it wrote none.
    Its log and the server's are kept in `out_dir`, as the runners overwrite their own."""

    name = "maya" if item.startswith("M") else "webex"
    print(f"\n{'#' * 78}\n# {item}: fresh database\n{'#' * 78}", flush=True)
    started = time.time()
    server = fresh_server(out_dir / f"{item}.server.log")
    try:
        # A failed check exits 1; the run still counts, so the code isn't an error here.
        subprocess.run([PYTHON, "-m", f"evals.run_{name}", "--item", item], cwd=REPO_ROOT)
    finally:
        server.terminate()
        server.wait()
    records = [p for p in RUNS_DIR.glob(f"{name}_*.json") if p.stat().st_mtime >= started]
    if not records:
        return None
    shutil.copy(RUNS_DIR / f"{name}.log", out_dir / f"{item}.log")
    record = max(records, key=lambda p: p.stat().st_mtime)
    shutil.copy(record, out_dir / f"{item}.json")
    return json.loads(record.read_text())


# THE TABLE -------------------------------------------------------------------

def trace_id(url: str | None) -> str:
    """The id at the end of a Langfuse trace link."""
    return url.rstrip("/").rsplit("/", 1)[-1] if url else ""


def maya_rows(record: dict) -> list[tuple[str, str, str]]:
    """(item, turn, trace id). Quick questions have no turn number: "—", as SUBMISSION.md."""

    rows = []
    for item in record["items"]:
        session = len(item["turns"]) > 1 or item["id"].startswith("M-S")
        for turn in item["turns"]:
            rows.append((item["id"], str(turn["turn"]) if session else "—",
                         trace_id(turn.get("trace_url"))))
    return rows


def webex_rows(record: dict) -> list[tuple[str, str, str]]:
    """(item, turn, trace id). The replay ("(again)") is an extra trace, not a graded row."""

    rows = []
    for case in record["cases"]:
        match = re.fullmatch(r"(\S+)(?: turn (\d+))?( \(again\))?", case["case"])
        if match and not match.group(3):
            rows.append((match.group(1), match.group(2) or "—", trace_id(case.get("trace_url"))))
    return rows


def table(rows: list[tuple[str, str, str]]) -> str:
    """Rows in SUBMISSION.md's order: by item id, then turn (Maya runs M-S-01 last, as it writes)."""
    rows = sorted(rows, key=lambda row: (row[0], int(row[1]) if row[1].isdigit() else 0))
    lines = ["| Item | Turn | Trace ID |", "| ---- | ---- | -------- |"]
    return "\n".join(lines + [f"| `{item}` | {turn} | {tid} |" for item, turn, tid in rows])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The graded run, traced in Langfuse.")
    parser.add_argument("--item", choices=list(ITEMS), action="append",
                        help="run only this item (repeatable), for a test")
    return parser.parse_args()


def main() -> int:
    """Run the items, save the table, and return 1 if a turn has no trace id (when tracing)."""

    items = parse_args().item or list(ITEMS)
    tracing = os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() != "false"
    print(f"Graded run · {len(items)} items · "
          f"tracing {'ON' if tracing else 'OFF (a test: no trace ids)'}")
    out_dir = RUNS_DIR / f"graded_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)

    rows, passed, problems = [], 0, []
    for item in items:
        try:
            record = run_item(item, out_dir)
        except RuntimeError as error:  # keep the other items' traces and the table
            problems.append(f"{item}: {error}")
            continue
        if record is None:
            problems.append(f"{item}: no run record was written")
            continue
        new = maya_rows(record) if item.startswith("M") else webex_rows(record)
        rows += new
        passed += record["totals"].get("turns_passed", record["totals"].get("passed", 0))
        if len(new) != ITEMS[item]:
            problems.append(f"{item}: {len(new)} turns, expected {ITEMS[item]}")
        if tracing:
            problems += [f"{item} turn {turn}: no trace id" for _, turn, tid in new if not tid]
    stop_server()

    out = out_dir / "trace_table.md"
    out.write_text(table(rows) + "\n")
    print(f"\n{table(rows)}\n\n{len(rows)} graded turns · "
          f"{passed} turns passed, counting W-I-03's ungraded repeat\nTrace table: {out.relative_to(REPO_ROOT)}")
    if problems:
        print("\nPROBLEMS\n  " + "\n  ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

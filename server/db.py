"""The database tools' engine: plain SQLite functions over the NovaOps seed data.
The DB is a file (runs/novaops.db), so writes survive restarts; server.reset_db resets it."""

import functools
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "data" / "novaops" / "database"
# runs/ is git-ignored: this file holds employee data.
DB_PATH = PROJECT_ROOT / "runs" / "novaops.db"

# The statuses create_access_request may file a request with.
FILED_STATUSES = ("pending_approval", "blocked", "approved")

# Only non-sensitive profile columns (HR-only fields exist).
EMPLOYEE_FIELDS = (
    "employee_id, full_name, email, role, department_id, "
    "manager_id, location, employment_type, status, systems_allowed_by_role"
)


def reset_database() -> None:
    """Delete runs/novaops.db and rebuild it from the seed SQL.
    Stop the server first: it keeps its connection open to the deleted file."""
    DB_PATH.parent.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript((DB_DIR / "schema.sql").read_text(encoding="utf-8"))
    conn.executescript((DB_DIR / "seed.sql").read_text(encoding="utf-8"))
    conn.commit()
    conn.close()


@functools.lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    """Open the database file once, building it from the seed if it's missing.
    check_same_thread=False: FastMCP runs sync tools in a worker thread."""
    if not DB_PATH.exists():
        reset_database()
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_employee(query: str) -> list[dict]:
    """Look up employees by id, email, or (partial) name.
    Returns every match: the seed has duplicate first names on purpose."""
    like = f"%{query}%"
    rows = _conn().execute(
        f"SELECT {EMPLOYEE_FIELDS} FROM employees "
        "WHERE employee_id = ? OR lower(email) = lower(?) OR lower(full_name) LIKE lower(?) "
        "ORDER BY full_name",
        (query, query, like),
    ).fetchall()
    return [dict(row) for row in rows]


def check_software_subscription(software: str) -> list[dict]:
    """Look up a SaaS subscription's seat usage by software or vendor name.
    Adds `over_limit`; includes `annual_cost` because approval thresholds are in money."""
    like = f"%{software}%"
    rows = _conn().execute(
        "SELECT sub.subscription_id, sub.system_id, sys.system_name, v.vendor_name, "
        "       sub.seat_limit, sub.active_seats, "
        "       sub.status, sub.renewal_date, sub.annual_cost "
        "FROM software_subscriptions sub "
        "JOIN systems sys ON sub.system_id = sys.system_id "
        "JOIN vendors  v  ON sub.vendor_id = v.vendor_id "
        "WHERE lower(sys.system_name) LIKE lower(?) OR lower(v.vendor_name) LIKE lower(?) "
        "ORDER BY sys.system_name",
        (like, like),
    ).fetchall()
    results = []
    for row in rows:
        sub = dict(row)
        sub["seats_available"] = sub["seat_limit"] - sub["active_seats"]
        sub["over_limit"] = sub["active_seats"] >= sub["seat_limit"]
        results.append(sub)
    return results


def list_team_software_access(manager_id: str, software: str) -> dict:
    """What the records say about a manager's direct reports and one system.
    No table links a person to a seat, so it says that outright: being allowed isn't having one."""
    conn = _conn()
    system = conn.execute(
        "SELECT system_id, system_name FROM systems "
        "WHERE lower(system_name) LIKE lower(?) ORDER BY system_name LIMIT 1",
        (f"%{software}%",),
    ).fetchone()
    if system is None:
        raise ValueError(f"No system matching {software!r}.")

    team = []
    for person in conn.execute(
        "SELECT employee_id, full_name, role, systems_allowed_by_role FROM employees "
        "WHERE manager_id = ? ORDER BY full_name", (manager_id,),
    ).fetchall():
        of_person = (person["employee_id"], system["system_id"])
        requests = conn.execute(
            "SELECT request_id, status, decision_reason FROM access_requests "
            "WHERE employee_id = ? AND system_id = ? ORDER BY request_id", of_person).fetchall()
        tasks = conn.execute(
            "SELECT task_id, description, status FROM onboarding_tasks "
            "WHERE employee_id = ? AND related_system_id = ? ORDER BY task_id", of_person).fetchall()
        team.append({
            "employee_id": person["employee_id"], "full_name": person["full_name"],
            "role": person["role"],
            "allowed_by_role": system["system_name"] in json.loads(person["systems_allowed_by_role"]),
            "has_seat": "not recorded",
            "access_requests": [dict(row) for row in requests],
            "onboarding_tasks": [dict(row) for row in tasks],
        })
    return {
        "system_name": system["system_name"],
        "seat_holders": "Not recorded: the database counts seats but doesn't link them to people.",
        "subscription": check_software_subscription(system["system_name"]),
        "team": team,
    }


def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """Return one employee's onboarding checklist, earliest due date first.
    The system of record for onboarding: a task is done only when this table says so."""
    rows = _conn().execute(
        "SELECT task_id, task_type, description, owner_group, status, due_date "
        "FROM onboarding_tasks WHERE employee_id = ? ORDER BY due_date, task_id",
        (employee_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Return hardware assets, optionally filtered by type and/or location (substring)."""
    rows = _conn().execute(
        "SELECT asset_id, asset_type, model, status, location, employee_id, notes "
        "FROM assets "
        "WHERE lower(asset_type) LIKE lower(?) AND lower(location) LIKE lower(?) "
        "ORDER BY asset_type, asset_id",
        (f"%{asset_type}%", f"%{location}%"),
    ).fetchall()
    return [dict(row) for row in rows]


def list_employee_tickets(employee_id: str, status: str = "") -> list[dict]:
    """Return an employee's IT tickets, newest first; optionally filter by status."""
    rows = _conn().execute(
        "SELECT ticket_id, category, subcategory, priority, status, subject, "
        "       created_at, assigned_team, related_system_id "
        "FROM tickets WHERE employee_id = ? AND lower(status) LIKE lower(?) "
        "ORDER BY created_at DESC",
        (employee_id, f"%{status}%"),
    ).fetchall()
    return [dict(row) for row in rows]


def create_access_request(
    employee_id: str,
    software: str,
    business_justification: str,
    access_level: str = "standard_user",
    status: str = "pending_approval",
    approver_id: str | None = None,
    decision_reason: str | None = None,
) -> dict:
    """File a new access request for an employee to a system and return the row.
    Default status is pending_approval; Webex passes status, approver and reason."""
    if status not in FILED_STATUSES:
        raise ValueError(f"status must be one of {FILED_STATUSES}, got {status!r}.")
    conn = _conn()

    if conn.execute(
        "SELECT 1 FROM employees WHERE employee_id = ?", (employee_id,)
    ).fetchone() is None:
        raise ValueError(f"No employee {employee_id!r}. Look them up with get_employee first.")

    system = conn.execute(
        "SELECT system_id, system_name FROM systems "
        "WHERE lower(system_name) LIKE lower(?) ORDER BY system_name LIMIT 1",
        (f"%{software}%",),
    ).fetchone()
    if system is None:
        raise ValueError(f"No system matching {software!r}.")

    # Human-readable ids (AR005, AR006, ...) continuing the seed's scheme, so demo
    # output reads cleanly — a real system would use a uuid or DB sequence.
    last = conn.execute(
        "SELECT request_id FROM access_requests ORDER BY request_id DESC LIMIT 1"
    ).fetchone()
    next_num = int(last["request_id"][2:]) + 1 if last else 1
    request_id = f"AR{next_num:03d}"

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    conn.execute(
        "INSERT INTO access_requests "
        "(request_id, employee_id, system_id, access_level, business_justification, "
        " status, approver_id, created_at, decision_reason) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (request_id, employee_id, system["system_id"], access_level,
         business_justification, status, approver_id, created_at, decision_reason),
    )
    conn.commit()
    return {
        "request_id": request_id,
        "employee_id": employee_id,
        "system_id": system["system_id"],
        "system_name": system["system_name"],
        "access_level": access_level,
        "status": status,
        "approver_id": approver_id,
        "decision_reason": decision_reason,
        "created_at": created_at,
    }


# --- Webex tools -------------------------------------------------------------
# A new request's approval is saved before the request exists, so it points at the
# Webex run key (e.g. "webex-E001-S001") with its own request_type.
NEW_REQUEST_TYPE = "new_access_request"
OPEN_APPROVAL_STATUSES = ("needed", "pending")
DECISIONS = ("approved", "rejected")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def list_access_requests(employee_id: str) -> list[dict]:
    """Return one employee's access requests (any status), oldest first."""
    rows = _conn().execute(
        "SELECT ar.request_id, ar.employee_id, ar.system_id, sys.system_name, "
        "       ar.access_level, ar.status, ar.approver_id, ar.created_at, "
        "       ar.decision_reason "
        "FROM access_requests ar JOIN systems sys ON ar.system_id = sys.system_id "
        "WHERE ar.employee_id = ? ORDER BY ar.created_at, ar.request_id",
        (employee_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def list_approvals(employee_id: str) -> list[dict]:
    """Return every approval about one employee, oldest first.
    Matches seed approvals by access request id and new ones by run key."""
    rows = _conn().execute(
        "SELECT approval_id, request_type, request_id, approver_id, status, "
        "       decision_reason, created_at "
        "FROM approvals "
        "WHERE request_id IN (SELECT request_id FROM access_requests WHERE employee_id = ?) "
        "   OR request_id LIKE ? "
        "ORDER BY created_at, approval_id",
        (employee_id, f"%-{employee_id}-%"),
    ).fetchall()
    return [dict(row) for row in rows]


def request_approval(request_key: str, approver_id: str, reason: str) -> dict:
    """WRITE: ask one person to approve a new access request (status 'needed').
    Idempotent: an existing non-rejected approval for the run key is returned instead."""
    conn = _conn()
    if conn.execute(
        "SELECT 1 FROM employees WHERE employee_id = ?", (approver_id,)
    ).fetchone() is None:
        raise ValueError(f"No employee {approver_id!r} to approve.")

    existing = conn.execute(
        "SELECT * FROM approvals WHERE request_id = ? AND status != 'rejected' "
        "ORDER BY created_at LIMIT 1",
        (request_key,),
    ).fetchone()
    if existing is not None:
        return dict(existing)

    # Same id scheme as the seed (AP001...). The seed already has AP001-AP004.
    last = conn.execute(
        "SELECT approval_id FROM approvals ORDER BY approval_id DESC LIMIT 1"
    ).fetchone()
    approval_id = f"AP{int(last['approval_id'][2:]) + 1:03d}"

    conn.execute(
        "INSERT INTO approvals (approval_id, request_type, request_id, approver_id, "
        " status, decision_reason, created_at) VALUES (?, ?, ?, ?, 'needed', ?, ?)",
        (approval_id, NEW_REQUEST_TYPE, request_key, approver_id, reason, _now()),
    )
    conn.commit()
    return dict(conn.execute(
        "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
    ).fetchone())


def record_approval_decision(
    approval_id: str, approver_id: str, decision: str, reason: str = ""
) -> dict:
    """WRITE: save a person's decision on an open approval.
    Only the named approver may decide, and only once."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}.")

    conn = _conn()
    row = conn.execute(
        "SELECT approver_id, status FROM approvals WHERE approval_id = ?", (approval_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"No approval {approval_id!r}.")
    if row["approver_id"] != approver_id:
        raise ValueError(f"{approval_id} must be decided by {row['approver_id']}, not {approver_id}.")
    if row["status"] not in OPEN_APPROVAL_STATUSES:
        raise ValueError(f"{approval_id} is already {row['status']}.")

    conn.execute(
        "UPDATE approvals SET status = ?, decision_reason = ? WHERE approval_id = ?",
        (decision, reason or None, approval_id),
    )
    conn.commit()
    return dict(conn.execute(
        "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
    ).fetchone())

"""Appointment slot lookup, SQLite booking persistence, and callback logging."""

from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BOOKING_LOCK = threading.Lock()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone TEXT NOT NULL DEFAULT '',
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'booked',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bookings_date_status ON bookings (date, status);
CREATE TABLE IF NOT EXISTS callbacks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL DEFAULT '',
    phone TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_paths(
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> tuple[Path, Path]:
    slots = Path(slots_file or os.getenv("SLOTS_FILE", "data/slots.json"))
    bookings = Path(bookings_file or os.getenv("BOOKINGS_FILE", "data/bookings.db"))
    return slots, bookings


def _read_slots(slots_path: Path) -> dict[str, Any]:
    if not slots_path.exists():
        return {}
    return json.loads(slots_path.read_text(encoding="utf-8"))


def _slots_for_date(slots_path: Path, norm_date: str) -> list[str]:
    data = _read_slots(slots_path)
    if norm_date in data and isinstance(data[norm_date], list):
        return [str(t) for t in data[norm_date]]
    weekly = data.get("weekly")
    if isinstance(weekly, dict):
        weekday = datetime.strptime(norm_date, "%Y-%m-%d").strftime("%A").lower()
        slots = weekly.get(weekday)
        if slots is None:
            slots = weekly.get("default", [])
        if isinstance(slots, list):
            return [str(t) for t in slots]
    return []


def _normalize_date(date_str: str) -> str:
    return datetime.strptime(date_str.strip(), "%Y-%m-%d").strftime("%Y-%m-%d")


def _normalize_time(time_str: str) -> str:
    return datetime.strptime(time_str.strip(), "%H:%M").strftime("%H:%M")


def _phone_digits(phone: str) -> str:
    return re.sub(r"\D", "", phone or "")


def _phone_matches(stored: str, target: str) -> bool:
    a, b = _phone_digits(stored), _phone_digits(target)
    if not a or not b:
        return False
    return a == b or (len(a) >= 7 and len(b) >= 7 and a[-10:] == b[-10:])


def _migrate_legacy_csv(conn: sqlite3.Connection, db_path: Path) -> None:
    count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    if count > 0:
        return
    csv_path = db_path.parent / "bookings.csv"
    if not csv_path.exists():
        return
    rows_to_insert: list[tuple[str, str, str, str, str, str, str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = " ".join((row.get("name") or "").strip().split())
            raw_date = (row.get("date") or "").strip()
            raw_time = (row.get("time") or "").strip()
            if not (name and raw_date and raw_time):
                continue
            try:
                norm_date = _normalize_date(raw_date)
                norm_time = _normalize_time(raw_time)
            except ValueError:
                continue
            created = (row.get("created_at") or "").strip() or _now_iso()
            rows_to_insert.append((name, "", norm_date, norm_time, "booked", "", created, created))
    if rows_to_insert:
        conn.executemany(
            "INSERT INTO bookings (name, phone, date, time, status, notes, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows_to_insert,
        )


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA_SQL)
    _migrate_legacy_csv(conn, db_path)
    conn.commit()
    return conn


def _row_to_booking(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "phone": row["phone"],
        "date": row["date"],
        "time": row["time"],
        "status": row["status"],
        "notes": row["notes"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _read_booked_times(conn: sqlite3.Connection, norm_date: str) -> set[str]:
    rows = conn.execute(
        "SELECT time FROM bookings WHERE date = ? AND status = 'booked'",
        (norm_date,),
    ).fetchall()
    return {str(r["time"]) for r in rows}


def _find_active_bookings(
    conn: sqlite3.Connection,
    *,
    name: str = "",
    phone: str = "",
    date: str = "",
    time: str = "",
    booking_id: int | None = None,
) -> list[dict[str, Any]]:
    clauses = ["status = 'booked'"]
    params: list[Any] = []
    if booking_id is not None:
        clauses.append("id = ?")
        params.append(int(booking_id))
    if date.strip():
        clauses.append("date = ?")
        params.append(_normalize_date(date))
    if time.strip():
        clauses.append("time = ?")
        params.append(_normalize_time(time))
    clean_name = " ".join(name.strip().split())
    if clean_name:
        clauses.append("LOWER(name) LIKE ?")
        params.append(f"%{clean_name.lower()}%")

    sql = f"SELECT * FROM bookings WHERE {' AND '.join(clauses)} ORDER BY date ASC, time ASC, id ASC"
    rows = [_row_to_booking(r) for r in conn.execute(sql, params).fetchall()]
    if phone.strip():
        rows = [r for r in rows if _phone_matches(r["phone"], phone)]
    return rows


def check_slots(
    date: str,
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """List open appointment times for a YYYY-MM-DD date."""
    try:
        norm_date = _normalize_date(date)
    except ValueError:
        return {"error": "Invalid date format. Use YYYY-MM-DD.", "available_slots": []}

    slots_path, db_path = _resolve_paths(slots_file, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        all_slots = _slots_for_date(slots_path, norm_date)
        booked = _read_booked_times(conn, norm_date)
        available = [t for t in all_slots if t not in booked]

    return {"date": norm_date, "available_slots": available}


def book_appointment(
    name: str,
    date: str,
    time: str,
    phone: str = "",
    notes: str = "",
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """Save a confirmed appointment to SQLite."""
    clean_name = " ".join(name.strip().split())
    if not clean_name:
        return {"booked": False, "error": "Caller name is required."}

    try:
        norm_date = _normalize_date(date)
    except ValueError:
        return {"booked": False, "error": "Invalid date format. Use YYYY-MM-DD."}

    try:
        norm_time = _normalize_time(time)
    except ValueError:
        return {"booked": False, "error": "Invalid time format. Use HH:MM in 24-hour time."}

    clean_phone = phone.strip()
    clean_notes = notes.strip()
    slots_path, db_path = _resolve_paths(slots_file, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        all_slots = _slots_for_date(slots_path, norm_date)
        booked = _read_booked_times(conn, norm_date)
        available = [t for t in all_slots if t not in booked]

        if norm_time not in all_slots:
            return {
                "booked": False,
                "error": f"{norm_time} is not a valid slot on {norm_date}.",
                "available_slots": available,
            }
        if norm_time in booked:
            return {
                "booked": False,
                "error": f"{norm_time} on {norm_date} is already booked.",
                "available_slots": available,
            }

        now = _now_iso()
        cur = conn.execute(
            "INSERT INTO bookings (name, phone, date, time, status, notes, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'booked', ?, ?, ?)",
            (clean_name, clean_phone, norm_date, norm_time, clean_notes, now, now),
        )
        conn.commit()
        booking_id = cur.lastrowid

    result: dict[str, Any] = {
        "booked": True,
        "booking_id": booking_id,
        "name": clean_name,
        "date": norm_date,
        "time": norm_time,
    }
    if clean_phone:
        result["phone"] = clean_phone
    return result


def lookup_appointment(
    name: str = "",
    phone: str = "",
    date: str = "",
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """Find active appointments by caller name, phone, and/or date."""
    if not (name.strip() or phone.strip() or date.strip()):
        return {"found": False, "appointments": [], "error": "Provide caller name, phone, or date."}

    try:
        norm_date = _normalize_date(date) if date.strip() else ""
    except ValueError:
        return {"found": False, "appointments": [], "error": "Invalid date format. Use YYYY-MM-DD."}

    _, db_path = _resolve_paths(None, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        matches = _find_active_bookings(conn, name=name, phone=phone, date=norm_date)

    return {"found": bool(matches), "appointments": matches}


def cancel_appointment(
    name: str = "",
    phone: str = "",
    date: str = "",
    time: str = "",
    booking_id: int | None = None,
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """Cancel an active appointment and release its time slot."""
    if booking_id is None and not (name.strip() or phone.strip() or date.strip()):
        return {"cancelled": False, "error": "Provide caller name, phone, date, or booking_id."}

    try:
        if date.strip():
            _normalize_date(date)
        if time.strip():
            _normalize_time(time)
    except ValueError:
        return {"cancelled": False, "error": "Invalid date (YYYY-MM-DD) or time (HH:MM) format."}

    _, db_path = _resolve_paths(None, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        matches = _find_active_bookings(
            conn, name=name, phone=phone, date=date, time=time, booking_id=booking_id
        )
        if not matches:
            return {"cancelled": False, "error": "No matching active appointment found."}
        if len(matches) > 1:
            return {
                "cancelled": False,
                "error": "Multiple active appointments match. Ask caller which date and time to cancel.",
                "matches": matches,
            }

        target = matches[0]
        conn.execute(
            "UPDATE bookings SET status = 'cancelled', updated_at = ? WHERE id = ?",
            (_now_iso(), target["id"]),
        )
        conn.commit()

    return {
        "cancelled": True,
        "booking_id": target["id"],
        "name": target["name"],
        "date": target["date"],
        "time": target["time"],
    }


def reschedule_appointment(
    new_date: str,
    new_time: str,
    name: str = "",
    phone: str = "",
    old_date: str = "",
    old_time: str = "",
    booking_id: int | None = None,
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """Move an existing active appointment to another open date/time slot."""
    if booking_id is None and not (name.strip() or phone.strip() or old_date.strip()):
        return {"rescheduled": False, "error": "Provide caller name, phone, old_date, or booking_id."}

    try:
        norm_new_date = _normalize_date(new_date)
        norm_new_time = _normalize_time(new_time)
        if old_date.strip():
            _normalize_date(old_date)
        if old_time.strip():
            _normalize_time(old_time)
    except ValueError:
        return {"rescheduled": False, "error": "Invalid date (YYYY-MM-DD) or time (HH:MM) format."}

    slots_path, db_path = _resolve_paths(slots_file, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        matches = _find_active_bookings(
            conn, name=name, phone=phone, date=old_date, time=old_time, booking_id=booking_id
        )
        if not matches:
            return {"rescheduled": False, "error": "No matching active appointment found."}
        if len(matches) > 1:
            return {
                "rescheduled": False,
                "error": "Multiple active appointments match. Ask caller which old date/time to move.",
                "matches": matches,
            }

        target = matches[0]
        all_slots = _slots_for_date(slots_path, norm_new_date)
        booked = _read_booked_times(conn, norm_new_date)
        if target["date"] == norm_new_date:
            booked.discard(target["time"])
        available = [t for t in all_slots if t not in booked]

        if norm_new_time not in all_slots:
            return {
                "rescheduled": False,
                "error": f"{norm_new_time} is not a valid slot on {norm_new_date}.",
                "available_slots": available,
            }
        if norm_new_time in booked:
            return {
                "rescheduled": False,
                "error": f"{norm_new_time} on {norm_new_date} is already booked.",
                "available_slots": available,
            }

        conn.execute(
            "UPDATE bookings SET date = ?, time = ?, updated_at = ? WHERE id = ?",
            (norm_new_date, norm_new_time, _now_iso(), target["id"]),
        )
        conn.commit()

    return {
        "rescheduled": True,
        "booking_id": target["id"],
        "name": target["name"],
        "old_date": target["date"],
        "old_time": target["time"],
        "new_date": norm_new_date,
        "new_time": norm_new_time,
    }


def request_human_handoff(
    reason: str,
    name: str = "",
    phone: str = "",
    bookings_file: str | Path | None = None,
) -> dict[str, Any]:
    """Record a staff callback/handoff request when the caller asks for a person."""
    clean_reason = " ".join(reason.strip().split()) or "Caller requested human assistance"
    clean_name = " ".join(name.strip().split())
    clean_phone = phone.strip()
    _, db_path = _resolve_paths(None, bookings_file)

    with _BOOKING_LOCK, _connect(db_path) as conn:
        now = _now_iso()
        cur = conn.execute(
            "INSERT INTO callbacks (name, phone, reason, status, created_at) VALUES (?, ?, ?, 'open', ?)",
            (clean_name, clean_phone, clean_reason, now),
        )
        conn.commit()
        callback_id = cur.lastrowid

    return {
        "logged": True,
        "callback_id": callback_id,
        "name": clean_name,
        "phone": clean_phone,
        "reason": clean_reason,
    }


def list_bookings(
    bookings_file: str | Path | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return bookings for the local admin view."""
    _, db_path = _resolve_paths(None, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM bookings WHERE status = ? ORDER BY date ASC, time ASC, id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM bookings ORDER BY date ASC, time ASC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_booking(r) for r in rows]


def list_callbacks(
    bookings_file: str | Path | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return human handoff/callback requests for the local admin view."""
    _, db_path = _resolve_paths(None, bookings_file)
    with _BOOKING_LOCK, _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM callbacks ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

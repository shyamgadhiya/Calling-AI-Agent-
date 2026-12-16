"""Appointment slot lookup and CSV booking persistence."""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_BOOKING_LOCK = threading.Lock()
_CSV_HEADERS = ["name", "date", "time", "created_at"]


def _resolve_paths(
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> tuple[Path, Path]:
    slots = Path(slots_file or os.getenv("SLOTS_FILE", "data/slots.json"))
    bookings = Path(bookings_file or os.getenv("BOOKINGS_FILE", "data/bookings.csv"))
    return slots, bookings


def _read_slots(slots_path: Path) -> dict[str, list[str]]:
    if not slots_path.exists():
        return {}
    return json.loads(slots_path.read_text(encoding="utf-8"))


def _read_booked_times(bookings_path: Path, date: str) -> set[str]:
    if not bookings_path.exists():
        return set()
    booked: set[str] = set()
    with bookings_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("date") == date and row.get("time"):
                booked.add(row["time"])
    return booked


def _normalize_date(date_str: str) -> str:
    return datetime.strptime(date_str.strip(), "%Y-%m-%d").strftime("%Y-%m-%d")


def _normalize_time(time_str: str) -> str:
    return datetime.strptime(time_str.strip(), "%H:%M").strftime("%H:%M")


def check_slots(
    date: str,
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> dict:
    """List open appointment times for a YYYY-MM-DD date."""
    try:
        norm_date = _normalize_date(date)
    except ValueError:
        return {"error": "Invalid date format. Use YYYY-MM-DD.", "available_slots": []}

    slots_path, bookings_path = _resolve_paths(slots_file, bookings_file)
    with _BOOKING_LOCK:
        all_slots = _read_slots(slots_path).get(norm_date, [])
        booked = _read_booked_times(bookings_path, norm_date)
        available = [t for t in all_slots if t not in booked]

    return {"date": norm_date, "available_slots": available}


def book_appointment(
    name: str,
    date: str,
    time: str,
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> dict:
    """Save a confirmed appointment to the bookings CSV file."""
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

    slots_path, bookings_path = _resolve_paths(slots_file, bookings_file)
    with _BOOKING_LOCK:
        all_slots = _read_slots(slots_path).get(norm_date, [])
        booked = _read_booked_times(bookings_path, norm_date)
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

        bookings_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not bookings_path.exists() or bookings_path.stat().st_size == 0
        with bookings_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(_CSV_HEADERS)
            writer.writerow(
                [
                    clean_name,
                    norm_date,
                    norm_time,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ]
            )

    return {
        "booked": True,
        "name": clean_name,
        "date": norm_date,
        "time": norm_time,
    }

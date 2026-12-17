"""Reminders, timers and the settings that go with them.

One table of reminders for every user, in the auth database (so the scheduler can ask "what is due?" with one query).

How a reminder is described (the `when` part of Gizmo's [REMIND | when | text] line). Gizmo never does clock arithmetic;
he writes one of these and the code works out the moment:
    in 20m            in 2h        in 3d        in 1h30m          a timer / "in a while"
    2026-12-18 15:00                                              a specific local time
    daily 08:00       weekdays 08:00      weekly mon 18:30      monthly 15 09:00
    every 2h          every 45m                                   (at least every 30 minutes)

Times are the user's own local time. Their timezone is stored with each reminder, so a repeating one stays at
08:00 their time through daylight saving.
"""
from __future__ import annotations

import re
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import auth
from core.log import log_error

MAX_ACTIVE = 50
MAX_REPEATING = 15
MAX_TEXT = 300
MAX_AHEAD = 366 * 86400
MIN_EVERY = 30 * 60
MAX_ATTEMPTS = 5

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_DAYNAMES = {"mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1, "wed": 2, "weds": 2, "wednesday": 2,
             "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "fri": 4, "friday": 4, "sat": 5, "saturday": 5,
             "sun": 6, "sunday": 6}


_ready = False


def _ensure() -> None:
    """Create the tables the first time anything needs them (the agent can run without the server's startup)."""
    global _ready
    if not _ready:
        init_db()
        _ready = True


def init_db() -> None:
    with auth.db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS reminders (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id   TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            text       TEXT NOT NULL,
            due_at     REAL NOT NULL,
            repeat     TEXT,
            tz         TEXT NOT NULL DEFAULT 'UTC',
            status     TEXT NOT NULL DEFAULT 'active',      -- active | done | cancelled | failed
            attempts   INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            fired_at   REAL
        );
        CREATE INDEX IF NOT EXISTS idx_rem_due   ON reminders(status, due_at);
        CREATE INDEX IF NOT EXISTS idx_rem_owner ON reminders(owner_id, status);
        CREATE TABLE IF NOT EXISTS notify_settings (
            owner_id         TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            tz               TEXT,
            ntfy_on          INTEGER NOT NULL DEFAULT 0,
            ntfy_topic       TEXT,
            proactive        INTEGER NOT NULL DEFAULT 1,
            quiet_start      INTEGER NOT NULL DEFAULT 22,
            quiet_end        INTEGER NOT NULL DEFAULT 8,
            last_guest_alert REAL NOT NULL DEFAULT 0,
            last_proactive   TEXT,
            proactive_log    TEXT NOT NULL DEFAULT '[]'
        );
        """)


# ── time helpers ──────────────────────────────────────────────────────────────

def zone(tz: str):
    """A tzinfo for the name, or UTC if it is missing or unknown."""
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(tz) if tz else timezone.utc
    except Exception:
        return timezone.utc


def valid_tz(tz: str) -> bool:
    try:
        from zoneinfo import ZoneInfo
        return bool(tz) and len(tz) <= 64 and bool(ZoneInfo(tz))
    except Exception:
        return False


def _clock(dt: datetime) -> str:
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'AM' if dt.hour < 12 else 'PM'}"


def fmt_time(ts: float, tz: str, now: Optional[float] = None) -> str:
    """'3:00 PM' today, 'tomorrow 3:00 PM', or 'Thu Dec 18, 3:00 PM'."""
    z = zone(tz)
    dt = datetime.fromtimestamp(ts, z)
    today = datetime.fromtimestamp(now or time.time(), z).date()
    if dt.date() == today:
        return _clock(dt)
    if dt.date() == today + timedelta(days=1):
        return f"tomorrow {_clock(dt)}"
    return f"{dt.strftime('%a %b')} {dt.day}, {_clock(dt)}" + (f" {dt.year}" if dt.year != today.year else "")


def describe_repeat(rep: str) -> str:
    if not rep:
        return ""
    p = rep.split()
    try:
        if p[0] == "daily":
            return f"every day at {_hhmm(p[1])}"
        if p[0] == "weekdays":
            return f"every weekday at {_hhmm(p[1])}"
        if p[0] == "weekly":
            return f"every {['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'][DAYS.index(p[1])]} at {_hhmm(p[2])}"
        if p[0] == "monthly":
            return f"on day {int(p[1])} of every month at {_hhmm(p[2])}"
        if p[0] == "every":
            return f"every {p[1]}"
    except Exception:
        pass
    return rep


def _hhmm(s: str) -> str:
    h, m = s.split(":")
    return _clock(datetime(2000, 1, 1, int(h), int(m)))


_HHMM = r"([01]?\d|2[0-3]):([0-5]\d)"
_DUR = re.compile(r"(\d+(?:\.\d+)?)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m)(?![a-z])", re.I)


def _seconds(text: str) -> Optional[int]:
    parts = _DUR.findall(text)
    if not parts or _DUR.sub("", text).strip(" ,and"):
        return None
    total = 0.0
    for n, u in parts:
        u = u.lower()
        total += float(n) * (86400 if u.startswith("d") else 3600 if u.startswith("h") else 60)
    return int(total)


def next_after(rep: str, after: float, tz: str) -> Optional[float]:
    """The first moment of a repeating rule that is strictly after `after`."""
    p = rep.split()
    z = zone(tz)
    if p[0] == "every":
        secs = _seconds(p[1]) if len(p) > 1 else None
        return after + secs if secs else None
    kind = p[0]
    hh, mm = map(int, p[-1].split(":"))
    start = datetime.fromtimestamp(after, z).date()
    for i in range(0, 400):
        d = start + timedelta(days=i)
        if kind == "weekdays" and d.weekday() >= 5:
            continue
        if kind == "weekly" and d.weekday() != DAYS.index(p[1]):
            continue
        if kind == "monthly" and d.day != int(p[1]):
            continue
        ts = datetime(d.year, d.month, d.day, hh, mm, tzinfo=z).timestamp()
        if ts > after:
            return ts
    return None


def parse_when(spec: str, tz: str, now: Optional[float] = None) -> tuple[float, Optional[str]]:
    """-> (first due time, repeat rule or None). Raises ValueError with a message fit for the user."""
    now = now or time.time()
    s = re.sub(r"\s+", " ", (spec or "").strip().lower())
    if not s:
        raise ValueError("no time was given")

    m = re.fullmatch(r"in (.+)", s)
    if m:
        secs = _seconds(m.group(1))
        if not secs or secs < 30:
            raise ValueError("I didn't understand that length of time")
        if secs > MAX_AHEAD:
            raise ValueError("that is more than a year away")
        return now + secs, None

    m = re.fullmatch(r"every (.+)", s)
    if m:
        secs = _seconds(m.group(1))
        if not secs:
            raise ValueError("I didn't understand how often")
        if secs < MIN_EVERY:
            raise ValueError("repeating reminders can't be more often than every 30 minutes")
        rule = "every " + re.sub(r"\s+", "", m.group(1))
        return now + secs, rule

    m = re.fullmatch(r"(daily|weekdays) " + _HHMM, s)
    if m:
        rule = f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}"
        return _first(rule, now, tz), rule

    m = re.fullmatch(r"weekly ([a-z]+) " + _HHMM, s)
    if m and m.group(1) in _DAYNAMES:
        rule = f"weekly {DAYS[_DAYNAMES[m.group(1)]]} {int(m.group(2)):02d}:{m.group(3)}"
        return _first(rule, now, tz), rule

    m = re.fullmatch(r"monthly (\d{1,2}) " + _HHMM, s)
    if m and 1 <= int(m.group(1)) <= 28:
        rule = f"monthly {int(m.group(1))} {int(m.group(2)):02d}:{m.group(3)}"
        return _first(rule, now, tz), rule
    if re.fullmatch(r"monthly (29|30|31) .*", s):
        raise ValueError("monthly reminders can use days 1 to 28 only")

    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})[ t]" + _HHMM, s)
    if m:
        try:
            dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)),
                          tzinfo=zone(tz))
        except ValueError:
            raise ValueError("that date doesn't exist")
        ts = dt.timestamp()
        if ts < now - 60:
            raise ValueError("that time has already passed")
        if ts > now + MAX_AHEAD:
            raise ValueError("that is more than a year away")
        return max(ts, now + 5), None

    raise ValueError("I didn't understand that time")


def _first(rule: str, now: float, tz: str) -> float:
    ts = next_after(rule, now, tz)
    if ts is None:
        raise ValueError("I couldn't work out when that falls")
    return ts


# ── storage ───────────────────────────────────────────────────────────────────

def add(owner_id: str, text: str, spec: str, tz: str, now: Optional[float] = None) -> dict:
    """Create a reminder. Raises ValueError (message fit to show) when it can't."""
    _ensure()
    now = now or time.time()
    text = re.sub(r"\s+", " ", (text or "").replace("|", "/")).strip()[:MAX_TEXT]
    if not text:
        raise ValueError("there was nothing to remind about")
    due, rule = parse_when(spec, tz, now)
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        dup = db.execute("SELECT * FROM reminders WHERE owner_id=? AND status='active' AND text=? AND ABS(due_at-?)<60",
                         (owner_id, text, due)).fetchone()
        if dup:
            return dict(dup)
        n, rep = db.execute("SELECT COUNT(*), COALESCE(SUM(repeat IS NOT NULL),0) FROM reminders "
                            "WHERE owner_id=? AND status='active'", (owner_id,)).fetchone()
        if n >= MAX_ACTIVE:
            raise ValueError("you already have 50 reminders waiting; cancel a few first")
        if rule and rep >= MAX_REPEATING:
            raise ValueError("you already have 15 repeating reminders; cancel one first")
        cur = db.execute("INSERT INTO reminders(owner_id, text, due_at, repeat, tz, created_at) VALUES(?,?,?,?,?,?)",
                         (owner_id, text, due, rule, tz or "UTC", now))
        row = db.execute("SELECT * FROM reminders WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)


def upcoming(owner_id: str, limit: int = 30) -> list[dict]:
    _ensure()
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM reminders WHERE owner_id=? AND status='active' ORDER BY due_at LIMIT ?",
                          (owner_id, limit)).fetchall()
    return [dict(r) for r in rows]


def cancel(owner_id: str, rid: int) -> Optional[dict]:
    _ensure()
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM reminders WHERE id=? AND owner_id=? AND status='active'", (rid, owner_id)).fetchone()
        if not row:
            return None
        db.execute("UPDATE reminders SET status='cancelled' WHERE id=?", (rid,))
    return dict(row)


def due(now: Optional[float] = None, limit: int = 50) -> list[dict]:
    _ensure()
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM reminders WHERE status='active' AND due_at<=? ORDER BY due_at LIMIT ?",
                          (now or time.time(), limit)).fetchall()
    return [dict(r) for r in rows]


def mark_fired(r: dict, now: Optional[float] = None) -> None:
    """One-off reminders are done. Repeating ones move to their next time, skipping any that were missed
    (a server that was off all weekend doesn't fire twenty copies)."""
    now = now or time.time()
    nxt = None
    if r.get("repeat"):
        nxt = next_after(r["repeat"], max(r["due_at"], now), r["tz"])
    with auth.db() as db:
        if nxt:
            db.execute("UPDATE reminders SET due_at=?, fired_at=?, attempts=0 WHERE id=?", (nxt, now, r["id"]))
        else:
            db.execute("UPDATE reminders SET status='done', fired_at=? WHERE id=?", (now, r["id"]))


def mark_failed_attempt(r: dict) -> None:
    with auth.db() as db:
        db.execute("UPDATE reminders SET attempts=attempts+1, status=CASE WHEN attempts+1>=? THEN 'failed' ELSE status END "
                   "WHERE id=?", (MAX_ATTEMPTS, r["id"]))
        db.execute("DELETE FROM reminders WHERE status IN ('done','cancelled','failed') AND COALESCE(fired_at, created_at) < ?",
                   (time.time() - 30 * 86400,))


def describe(r: dict, now: Optional[float] = None) -> str:
    when = describe_repeat(r["repeat"]) if r.get("repeat") else fmt_time(r["due_at"], r["tz"], now)
    if r.get("repeat"):
        when += f" (next {fmt_time(r['due_at'], r['tz'], now)})"
    return when


# ── per-user settings ─────────────────────────────────────────────────────────

def settings(owner_id: str) -> dict:
    _ensure()
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM notify_settings WHERE owner_id=?", (owner_id,)).fetchone()
        if not row:
            db.execute("INSERT OR IGNORE INTO notify_settings(owner_id, ntfy_topic) VALUES(?,?)",
                       (owner_id, "gizmo-" + secrets.token_hex(12)))
            row = db.execute("SELECT * FROM notify_settings WHERE owner_id=?", (owner_id,)).fetchone()
        elif not row["ntfy_topic"]:
            db.execute("UPDATE notify_settings SET ntfy_topic=? WHERE owner_id=?", ("gizmo-" + secrets.token_hex(12), owner_id))
            row = db.execute("SELECT * FROM notify_settings WHERE owner_id=?", (owner_id,)).fetchone()
    return dict(row)


def update_settings(owner_id: str, **fields) -> None:
    _ensure()
    allowed = {"tz", "ntfy_on", "proactive", "quiet_start", "quiet_end", "last_guest_alert", "last_proactive", "proactive_log"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    settings(owner_id)
    with auth.db() as db:
        db.execute(f"UPDATE notify_settings SET {', '.join(k + '=?' for k in fields)} WHERE owner_id=?",
                   [*fields.values(), owner_id])


def remember_tz(owner_id: str, tz: str) -> str:
    """Keep the timezone the browser last reported (reminders can fire while the page is closed). Returns the one to use."""
    s = settings(owner_id)
    if tz and valid_tz(tz) and tz != s.get("tz"):
        update_settings(owner_id, tz=tz)
        return tz
    return s.get("tz") or (tz if valid_tz(tz) else "UTC")


def in_quiet_hours(s: dict, now: Optional[float] = None) -> bool:
    h = datetime.fromtimestamp(now or time.time(), zone(s.get("tz") or "UTC")).hour
    a, b = int(s.get("quiet_start", 22)), int(s.get("quiet_end", 8))
    return (h >= a or h < b) if a > b else (a <= h < b)

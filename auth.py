"""
auth.py
Accounts, sessions, email flows and daily quotas for Gizmo.

SQLite (on the persistent disk) + scrypt password hashing + HttpOnly cookie
sessions. No dependencies beyond aiohttp.

Public surface used by server.py:
    init_db()
    register_routes(app)
    get_user(request)            -> dict | None   (sync)
    session_alive(token_hash)    -> bool
    origin_ok(request)           -> bool
    user_dir(user_id)            -> str           (per-user data root)
    consume_message(user_id)     -> dict          (quota + verification gate)
    refund_message(user_id)      -> None

Environment:
    DATA_DIR                    default ./data
    APP_URL                     e.g. https://gizmo.example.com (used in emails)
    RESEND_API_KEY, EMAIL_FROM  transactional email (Resend). Unset = dev mode:
                                emails are logged instead of sent, and email
                                verification is not required.
    REQUIRE_EMAIL_VERIFICATION  "1"/"0" (default: "1" if RESEND_API_KEY is set)
    FREE_DAILY_MESSAGES         default 30
    PRO_DAILY_MESSAGES          default 1000
    ALLOWED_ORIGINS             extra comma-separated origins (optional)
    ADMIN_EMAILS                comma-separated; may remove public items
    COOKIE_SECURE               "1" to force the Secure flag
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import re
import secrets
import shutil
import sqlite3
import time
from contextlib import contextmanager
from typing import Optional
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from core.log import log_event, log_error

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR       = os.getenv("DATA_DIR", "./data")
DB_PATH        = os.path.join(DATA_DIR, "gizmo.db")
COOKIE_NAME    = "gizmo_auth"
SESSION_TTL    = 30 * 24 * 3600
VERIFY_TTL     = 48 * 3600
RESET_TTL      = 3600

RESEND_API_KEY = os.getenv("RESEND_API_KEY", "")
EMAIL_FROM     = os.getenv("EMAIL_FROM", "Gizmo <noreply@example.com>")
APP_URL        = os.getenv("APP_URL", "").rstrip("/")
REQUIRE_VERIFIED = os.getenv(
    "REQUIRE_EMAIL_VERIFICATION", "1" if RESEND_API_KEY else "0"
) == "1"

# Message quota is a rolling window that starts at a user's first message (default 3 hours), not a calendar day.
QUOTA_WINDOW_HOURS = float(os.getenv("QUOTA_WINDOW_HOURS", "3"))
QUOTA_WINDOW_SECS  = max(1, int(QUOTA_WINDOW_HOURS * 3600))
PLAN_LIMITS = {
    "free": int(os.getenv("FREE_WINDOW_MESSAGES", os.getenv("FREE_DAILY_MESSAGES", "1000"))),
    "pro":  int(os.getenv("PRO_WINDOW_MESSAGES", os.getenv("PRO_DAILY_MESSAGES", "3000"))),
}

ADMIN_EMAILS = {
    e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()
}

# Dev switch: DEV_NO_AUTH=1 treats every request as one fixed local user. Never set this on a public host.
DEV_NO_AUTH = os.getenv("DEV_NO_AUTH") == "1"
DEV_USER_ID = "u_0000000000000000"

HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{3,24}$")
RESERVED_HANDLES = {"admin", "administrator", "gizmo", "support", "staff", "system",
                    "moderator", "mod", "official", "anonymous"}

ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
UID_RE   = re.compile(r"^u_[0-9a-f]{16}$")

# ── Database ──────────────────────────────────────────────────────────────────

@contextmanager
def _db():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


db = _db   # public alias for other modules (library.py, server.py)


def _migrate(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    for name, ddl in (("handle", "TEXT"),
                      ("show_mature", "INTEGER NOT NULL DEFAULT 0"),
                      ("adult_confirmed_at", "REAL")):
        if name not in cols:
            conn.execute(f"ALTER TABLE users ADD COLUMN {name} {ddl}")
    ucols = {r[1] for r in conn.execute("PRAGMA table_info(usage)")}
    for name in ("llm_calls", "approx_tokens"):
        if name not in ucols:
            conn.execute(f"ALTER TABLE usage ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_handle "
                 "ON users(handle COLLATE NOCASE) WHERE handle IS NOT NULL")


def init_db() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id                TEXT PRIMARY KEY,
            email             TEXT NOT NULL UNIQUE COLLATE NOCASE,
            pw_hash           TEXT NOT NULL,
            email_verified    INTEGER NOT NULL DEFAULT 0,
            plan              TEXT NOT NULL DEFAULT 'free',
            created_at        REAL NOT NULL,
            last_login        REAL,
            terms_accepted_at REAL
        );
        CREATE TABLE IF NOT EXISTS auth_sessions (
            token_hash TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
        CREATE TABLE IF NOT EXISTS email_tokens (
            token_hash TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            purpose    TEXT NOT NULL,
            expires_at REAL NOT NULL,
            used       INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS usage (
            user_id  TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            day      TEXT NOT NULL,
            messages INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day)
        );
        CREATE TABLE IF NOT EXISTS quota_window (
            user_id    TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            started_at REAL NOT NULL,
            messages   INTEGER NOT NULL DEFAULT 0
        );
        """)
        _migrate(conn)
        if DEV_NO_AUTH:
            now = time.time()
            conn.execute(
                "INSERT OR IGNORE INTO users(id, email, pw_hash, email_verified, plan, created_at, "
                "handle, adult_confirmed_at) VALUES(?,?,?,?,?,?,?,?)",
                (DEV_USER_ID, "dev@localhost", "x", 1, "pro", now, "alastor", now))
        conn.commit()
    finally:
        conn.close()


# ── Passwords ─────────────────────────────────────────────────────────────────

_N, _R, _P = 2 ** 14, 8, 1


def _hash_pw(pw: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${dk.hex()}"


def _check_pw(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        dk = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt),
                            n=int(n), r=int(r), p=int(p), dklen=len(h) // 2)
        return hmac.compare_digest(dk.hex(), h)
    except Exception:
        return False


_DUMMY_HASH = _hash_pw("not-a-real-password")   # equalises timing for unknown emails


def _password_problem(pw: str, email: str) -> Optional[str]:
    if len(pw) < 10:
        return "password must be at least 10 characters"
    if len(pw) > 128:
        return "password must be 128 characters or fewer"
    if pw.lower() == email.lower():
        return "password can't be your email"
    return None


# ── Small helpers ─────────────────────────────────────────────────────────────

def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _err(message: str, status: int = 400, **extra) -> web.Response:
    return web.json_response({"error": message, **extra}, status=status)


async def _json(request: web.Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def client_ip(request: web.Request) -> str:
    # Behind Render's proxy the real client IP is the last X-Forwarded-For hop.
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        return xff.split(",")[-1].strip()
    return request.remote or "?"


_hits: dict[str, list[float]] = {}


def _rate_ok(key: str, limit: int, window: float) -> bool:
    now = time.time()
    q = [t for t in _hits.get(key, []) if now - t < window]
    if len(q) >= limit:
        _hits[key] = q
        return False
    q.append(now)
    _hits[key] = q
    if len(_hits) > 10000:
        for k in [k for k, v in _hits.items() if not v or now - v[-1] > 3600]:
            del _hits[k]
    return True


def origin_ok(request: web.Request) -> bool:
    """Reject cross-site browser requests. No Origin header = non-browser client."""
    origin = request.headers.get("Origin")
    if not origin:
        return True
    origin = origin.rstrip("/")
    if origin in ALLOWED_ORIGINS:
        return True
    host = request.headers.get("X-Forwarded-Host") or request.host
    return urlparse(origin).netloc == host


def _base_url(request: web.Request) -> str:
    if APP_URL:
        return APP_URL
    proto = request.headers.get("X-Forwarded-Proto") or request.scheme
    return f"{proto}://{request.host}"


def user_dir(user_id: str) -> str:
    if not UID_RE.match(user_id or ""):
        raise ValueError("invalid user id")
    path = os.path.join(DATA_DIR, "users", user_id)
    os.makedirs(path, exist_ok=True)
    return path


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


# ── Sessions ──────────────────────────────────────────────────────────────────

def _create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _db() as db:
        db.execute("DELETE FROM auth_sessions WHERE user_id=? AND expires_at<?", (user_id, now))
        db.execute(
            "INSERT INTO auth_sessions(token_hash, user_id, created_at, expires_at) VALUES(?,?,?,?)",
            (_sha(token), user_id, now, now + SESSION_TTL),
        )
    return token


def _set_cookie(request: web.Request, resp: web.Response, token: str) -> None:
    secure = (
        request.secure
        or request.headers.get("X-Forwarded-Proto", "") == "https"
        or os.getenv("COOKIE_SECURE") == "1"
    )
    resp.set_cookie(COOKIE_NAME, token, max_age=SESSION_TTL, httponly=True,
                    secure=secure, samesite="Lax", path="/")


def _load_user(user_id: str) -> Optional[dict]:
    with _db() as db:
        r = db.execute(
            "SELECT id, email, plan, email_verified, handle, show_mature, adult_confirmed_at "
            "FROM users WHERE id=?", (user_id,)).fetchone()
    if not r:
        return None
    return {"id": r[0], "email": r[1], "plan": r[2], "verified": bool(r[3]),
            "handle": r[4], "show_mature": bool(r[5]), "adult": r[6] is not None}


def is_admin(user: Optional[dict]) -> bool:
    return bool(user and user.get("verified") and user["email"].lower() in ADMIN_EMAILS)


def get_user(request: web.Request) -> Optional[dict]:
    if DEV_NO_AUTH:
        user = _load_user(DEV_USER_ID)
        if user:
            user["token_hash"] = "dev"
        return user
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    th = _sha(token)
    with _db() as db:
        row = db.execute(
            "SELECT s.user_id, s.expires_at FROM auth_sessions s WHERE s.token_hash=?", (th,)).fetchone()
    if not row or row[1] < time.time():
        return None
    user = _load_user(row[0])
    if not user:
        return None
    user["token_hash"] = th
    return user


def session_alive(token_hash: str) -> bool:
    if DEV_NO_AUTH:
        return True
    with _db() as db:
        row = db.execute("SELECT expires_at FROM auth_sessions WHERE token_hash=?",
                         (token_hash,)).fetchone()
    return bool(row and row[0] >= time.time())


# ── Quotas ────────────────────────────────────────────────────────────────────

def _limit_for(plan: str) -> int:
    return PLAN_LIMITS.get(plan, PLAN_LIMITS["free"])


def _window(db, user_id: str, now: float):
    """(started_at, messages) of the user's current quota window, or (None, 0) when none is running."""
    r = db.execute("SELECT started_at, messages FROM quota_window WHERE user_id=?", (user_id,)).fetchone()
    if r and now < r[0] + QUOTA_WINDOW_SECS:
        return r[0], r[1]
    return None, 0


def _resets_in(seconds: float) -> str:
    m = max(1, int(-(-seconds // 60)))
    return f"{m // 60}h {m % 60}m" if m >= 60 else f"{m}m"


def get_usage(user_id: str) -> dict:
    now = time.time()
    with _db() as db:
        u = db.execute("SELECT plan FROM users WHERE id=?", (user_id,)).fetchone()
        start, used = _window(db, user_id, now)
    return {"used": used, "limit": _limit_for(u[0] if u else "free"),
            "resets_at": (start + QUOTA_WINDOW_SECS) if start else None, "window_hours": QUOTA_WINDOW_HOURS}


def consume_message(user_id: str) -> dict:
    """Gate + count one message. The window starts at the first message after the last one ended.
    Returns {ok, code, message, used, limit, resets_at}."""
    now = time.time()
    with _db() as db:
        u = db.execute("SELECT plan, email_verified FROM users WHERE id=?", (user_id,)).fetchone()
        if not u:
            return {"ok": False, "code": "auth", "message": "account not found", "used": 0, "limit": 0, "resets_at": None}
        plan, verified = u
        limit = _limit_for(plan)
        if REQUIRE_VERIFIED and not verified:
            return {"ok": False, "code": "unverified",
                    "message": "Verify your email to start chatting. Check your inbox, or resend the link from the account menu.",
                    "used": 0, "limit": limit, "resets_at": None}
        start, used = _window(db, user_id, now)
        if start is None:
            db.execute("INSERT INTO quota_window(user_id, started_at, messages) VALUES(?,?,1) "
                       "ON CONFLICT(user_id) DO UPDATE SET started_at=excluded.started_at, messages=1", (user_id, now))
            start, used = now, 1
        else:
            cur = db.execute("UPDATE quota_window SET messages = messages + 1 WHERE user_id=? AND messages < ?",
                             (user_id, limit))
            if cur.rowcount == 0:
                return {"ok": False, "code": "quota",
                        "message": f"You've used all {limit} messages for this window. It resets in "
                                   f"{_resets_in(start + QUOTA_WINDOW_SECS - now)}.",
                        "used": used, "limit": limit, "resets_at": start + QUOTA_WINDOW_SECS}
            used += 1
    return {"ok": True, "code": "", "message": "", "used": used, "limit": limit,
            "resets_at": start + QUOTA_WINDOW_SECS}


def refund_message(user_id: str) -> None:
    with _db() as db:
        db.execute("UPDATE quota_window SET messages = messages - 1 WHERE user_id=? AND messages > 0 AND started_at > ?",
                   (user_id, time.time() - QUOTA_WINDOW_SECS))


# ── Email ─────────────────────────────────────────────────────────────────────

async def send_email(to: str, subject: str, text: str) -> bool:
    if not RESEND_API_KEY:
        # Dev mode: no provider configured, so the email lands in the log.
        log_event("Auth", "EMAIL_DEV", to=to, subject=subject, body=text)
        return True
    try:
        async with aiohttp.ClientSession() as s:
            async with s.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
                json={"from": EMAIL_FROM, "to": [to], "subject": subject, "text": text},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as r:
                if r.status >= 300:
                    log_error("Auth", f"email send failed: HTTP {r.status}", exc=None)
                    return False
                return True
    except Exception as e:
        log_error("Auth", "email send failed", exc=e)
        return False


def _issue_email_token(db, user_id: str, purpose: str, ttl: float) -> str:
    token = secrets.token_urlsafe(32)
    db.execute("DELETE FROM email_tokens WHERE user_id=? AND purpose=?", (user_id, purpose))
    db.execute("INSERT INTO email_tokens(token_hash, user_id, purpose, expires_at) VALUES(?,?,?,?)",
               (_sha(token), user_id, purpose, time.time() + ttl))
    return token


def _consume_email_token(db, token: str, purpose: str) -> Optional[str]:
    row = db.execute(
        "SELECT user_id, expires_at, used FROM email_tokens WHERE token_hash=? AND purpose=?",
        (_sha(token), purpose)).fetchone()
    if not row or row[2] or row[1] < time.time():
        return None
    db.execute("UPDATE email_tokens SET used=1 WHERE token_hash=?", (_sha(token),))
    return row[0]


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)


async def _send_verification(request: web.Request, email: str, token: str) -> None:
    link = f"{_base_url(request)}/auth/verify?token={token}"
    await send_email(email, "Verify your Gizmo email",
                     f"Confirm your email to start chatting with Gizmo:\n\n{link}\n\n"
                     f"The link works for 48 hours. If you didn't sign up, ignore this message.")


# ── Handlers ──────────────────────────────────────────────────────────────────

def _public(u: dict) -> dict:
    return {"id": u["id"], "email": u["email"], "plan": u["plan"], "verified": u["verified"],
            "handle": u.get("handle"), "show_mature": u.get("show_mature", False),
            "adult": u.get("adult", False), "admin": is_admin(u)}


async def handle_register(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    if not _rate_ok(f"reg:{client_ip(request)}", 5, 3600):
        return _err("Too many sign-up attempts. Try again in an hour.", 429)

    body  = await _json(request)
    email = str(body.get("email", "")).strip().lower()
    pw    = str(body.get("password", ""))

    if not EMAIL_RE.match(email) or len(email) > 254:
        return _err("Enter a valid email address.")
    problem = _password_problem(pw, email)
    if problem:
        return _err(problem.capitalize() + ".")
    if body.get("accepted_terms") is not True or body.get("confirmed_adult") is not True:
        return _err("Confirm you're 18 or older and accept the terms to create an account.")

    pw_hash  = await asyncio.to_thread(_hash_pw, pw)
    uid      = "u_" + secrets.token_hex(8)
    now      = time.time()
    verified = 0 if REQUIRE_VERIFIED else 1
    vtoken   = None
    try:
        with _db() as db:
            db.execute(
                "INSERT INTO users(id, email, pw_hash, email_verified, plan, created_at, terms_accepted_at, adult_confirmed_at) "
                "VALUES(?,?,?,?, 'free', ?, ?, ?)", (uid, email, pw_hash, verified, now, now, now))
            if not verified:
                vtoken = _issue_email_token(db, uid, "verify", VERIFY_TTL)
    except sqlite3.IntegrityError:
        return _err("An account with that email already exists. Sign in instead.", 409)

    if vtoken:
        _spawn(_send_verification(request, email, vtoken))

    token = _create_session(uid)
    user  = _load_user(uid)
    resp  = web.json_response({"user": _public(user), "usage": get_usage(uid)})
    _set_cookie(request, resp, token)
    log_event("Auth", "REGISTERED", user=uid)
    return resp


async def handle_login(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    body  = await _json(request)
    email = str(body.get("email", "")).strip().lower()
    pw    = str(body.get("password", ""))

    if not _rate_ok(f"login-ip:{client_ip(request)}", 20, 900) or not _rate_ok(f"login-em:{email}", 8, 900):
        return _err("Too many sign-in attempts. Try again in a few minutes.", 429)

    with _db() as db:
        row = db.execute("SELECT id, pw_hash, plan, email_verified FROM users WHERE email=?",
                         (email,)).fetchone()
    stored = row[1] if row else _DUMMY_HASH
    good   = await asyncio.to_thread(_check_pw, pw, stored)
    if not row or not good:
        return _err("Incorrect email or password.", 401)

    uid = row[0]
    with _db() as db:
        db.execute("UPDATE users SET last_login=? WHERE id=?", (time.time(), uid))
    token = _create_session(uid)
    user  = _load_user(uid)
    resp  = web.json_response({"user": _public(user), "usage": get_usage(uid)})
    _set_cookie(request, resp, token)
    return resp


async def handle_logout(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    token = request.cookies.get(COOKIE_NAME)
    if token:
        with _db() as db:
            db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (_sha(token),))
    resp = web.json_response({"ok": True})
    resp.del_cookie(COOKIE_NAME, path="/")
    return resp


async def handle_me(request: web.Request) -> web.Response:
    user = get_user(request)
    if not user:
        return _err("not signed in", 401)
    return web.json_response({"user": _public(user), "usage": get_usage(user["id"])})


async def handle_verify(request: web.Request) -> web.Response:
    token = request.query.get("token", "")
    ok = False
    if token:
        with _db() as db:
            uid = _consume_email_token(db, token, "verify")
            if uid:
                db.execute("UPDATE users SET email_verified=1 WHERE id=?", (uid,))
                ok = True
    raise web.HTTPFound(f"/?verified={'1' if ok else '0'}")


async def handle_resend_verification(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    user = get_user(request)
    if not user:
        return _err("not signed in", 401)
    if user["verified"]:
        return web.json_response({"ok": True})
    if not _rate_ok(f"resend:{user['id']}", 3, 3600):
        return _err("Too many requests. Try again later.", 429)
    with _db() as db:
        vtoken = _issue_email_token(db, user["id"], "verify", VERIFY_TTL)
    _spawn(_send_verification(request, user["email"], vtoken))
    return web.json_response({"ok": True})


async def handle_forgot(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    body  = await _json(request)
    email = str(body.get("email", "")).strip().lower()
    if not _rate_ok(f"forgot-ip:{client_ip(request)}", 5, 3600) or not _rate_ok(f"forgot-em:{email}", 3, 3600):
        return _err("Too many requests. Try again later.", 429)

    with _db() as db:
        row = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        rtoken = _issue_email_token(db, row[0], "reset", RESET_TTL) if row else None
    if rtoken:
        link = f"{_base_url(request)}/?reset={rtoken}"
        _spawn(send_email(email, "Reset your Gizmo password",
                          f"Reset your password here:\n\n{link}\n\n"
                          f"The link works for one hour. If you didn't ask for this, ignore this message."))
    # Same answer whether or not the account exists.
    return web.json_response({"ok": True})


async def handle_reset(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    if not _rate_ok(f"reset-ip:{client_ip(request)}", 10, 3600):
        return _err("Too many attempts. Try again later.", 429)
    body  = await _json(request)
    token = str(body.get("token", ""))
    pw    = str(body.get("password", ""))

    with _db() as db:
        row = db.execute(
            "SELECT u.email FROM email_tokens t JOIN users u ON u.id=t.user_id "
            "WHERE t.token_hash=? AND t.purpose='reset' AND t.used=0 AND t.expires_at>?",
            (_sha(token), time.time())).fetchone()
    if not row:
        return _err("This reset link is invalid or has expired.", 400)
    problem = _password_problem(pw, row[0])
    if problem:
        return _err(problem.capitalize() + ".")

    pw_hash = await asyncio.to_thread(_hash_pw, pw)
    with _db() as db:
        uid = _consume_email_token(db, token, "reset")
        if not uid:
            return _err("This reset link is invalid or has expired.", 400)
        # Proving control of the inbox also verifies the email.
        db.execute("UPDATE users SET pw_hash=?, email_verified=1 WHERE id=?", (pw_hash, uid))
        db.execute("DELETE FROM auth_sessions WHERE user_id=?", (uid,))   # sign out everywhere
    log_event("Auth", "PASSWORD_RESET", user=uid)
    return web.json_response({"ok": True})


async def handle_delete_account(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    user = get_user(request)
    if not user:
        return _err("not signed in", 401)
    if not _rate_ok(f"delete:{user['id']}", 5, 3600):
        return _err("Too many attempts. Try again later.", 429)
    body = await _json(request)
    with _db() as db:
        row = db.execute("SELECT pw_hash FROM users WHERE id=?", (user["id"],)).fetchone()
    if not row or not await asyncio.to_thread(_check_pw, str(body.get("password", "")), row[0]):
        return _err("Incorrect password.", 401)

    try:                                    # never keep charging someone whose account is gone
        import billing
        await billing.cancel_for_user(user["id"])
    except ImportError:
        pass
    except Exception as e:
        log_error("Auth", "could not cancel subscription before delete", exc=e)
        return _err("We couldn't cancel your subscription, so your account was not deleted. Try again in a moment.", 502)
    with _db() as db:
        db.execute("DELETE FROM users WHERE id=?", (user["id"],))   # cascades sessions/tokens/usage
    shutil.rmtree(user_dir(user["id"]), ignore_errors=True)
    log_event("Auth", "ACCOUNT_DELETED", user=user["id"])
    resp = web.json_response({"ok": True})
    resp.del_cookie(COOKIE_NAME, path="/")
    return resp


async def handle_profile(request: web.Request) -> web.Response:
    if not origin_ok(request):
        return _err("bad origin", 403)
    user = get_user(request)
    if not user:
        return _err("not signed in", 401)
    body   = await _json(request)
    fields = {}
    if "handle" in body:
        h = str(body["handle"] or "").strip()
        if not HANDLE_RE.match(h) or h.lower() in RESERVED_HANDLES:
            return _err("Handles are 3 to 24 letters, numbers or underscores.")
        fields["handle"] = h
    if body.get("confirm_adult") is True and not user["adult"]:
        fields["adult_confirmed_at"] = time.time()
    if "show_mature" in body:
        want = bool(body["show_mature"])
        if want and not (user["adult"] or "adult_confirmed_at" in fields):
            return _err("Confirm you're 18 or older first.")
        fields["show_mature"] = int(want)
    if fields:
        try:
            with _db() as db:
                sets = ", ".join(f"{k}=?" for k in fields)
                db.execute(f"UPDATE users SET {sets} WHERE id=?", (*fields.values(), user["id"]))
        except sqlite3.IntegrityError:
            return _err("That handle is taken.", 409)
    return web.json_response({"user": _public(_load_user(user["id"]))})


def record_llm_usage(user_id: str, calls: int, tokens: int) -> None:
    """Meter real LLM cost per user per day (for plan limits and pricing later)."""
    if calls <= 0:
        return
    day = _today()
    with _db() as db:
        db.execute("INSERT OR IGNORE INTO usage(user_id, day, messages) VALUES(?,?,0)", (user_id, day))
        db.execute("UPDATE usage SET llm_calls = llm_calls + ?, approx_tokens = approx_tokens + ? "
                   "WHERE user_id=? AND day=?", (calls, tokens, user_id, day))


def register_routes(app: web.Application) -> None:
    app.router.add_post("/auth/profile",             handle_profile)
    app.router.add_post("/auth/register",            handle_register)
    app.router.add_post("/auth/login",               handle_login)
    app.router.add_post("/auth/logout",              handle_logout)
    app.router.add_get ("/auth/me",                  handle_me)
    app.router.add_get ("/auth/verify",              handle_verify)
    app.router.add_post("/auth/resend-verification", handle_resend_verification)
    app.router.add_post("/auth/forgot",              handle_forgot)
    app.router.add_post("/auth/reset",               handle_reset)
    app.router.add_post("/auth/delete",              handle_delete_account)

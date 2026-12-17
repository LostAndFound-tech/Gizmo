"""Guest access: the owner invites an email, that person signs in and asks Gizmo about the owner's system.

Flow
  1. Owner:  POST /api/guests {email}  -> an invite is emailed (a one-time link, valid 7 days).
  2. Guest:  opens /guest?invite=TOKEN, signs in or signs up with THAT email, and the invite binds to their account.
             The emailed token is the proof they own the address, so this stays safe even when the app
             auto-verifies sign-ups (no email provider configured).
  3. Guest:  chats at /guest/ws. Every answer is read-only from the owner's memory (core/guest.py). Their chat lives
             in RAM; only the questions are kept (guest_questions), and any Gizmo couldn't answer are raised with the owner.
  4. Owner:  DELETE /api/guests/{id} revokes access. It is re-checked on every message, so it bites immediately.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
import time
import traceback
from collections import defaultdict
from pathlib import Path

from aiohttp import web, WSMsgType

import auth
from core.log import log_event, log_error
from core import guest as guestview

INVITE_TTL = 7 * 86400
MAX_INVITES = 25
MAX_GUEST_MESSAGE = 1500
MAX_GUEST_CONNS = 2
CHUNK = 8

_conns: dict[str, int] = defaultdict(int)


def init_db() -> None:
    with auth.db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS guest_invites (
            id          TEXT PRIMARY KEY,
            owner_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            email       TEXT NOT NULL COLLATE NOCASE,
            token_hash  TEXT NOT NULL,
            created_at  REAL NOT NULL,
            expires_at  REAL NOT NULL,
            guest_id    TEXT REFERENCES users(id) ON DELETE SET NULL,
            redeemed_at REAL,
            revoked_at  REAL
        );
        CREATE INDEX IF NOT EXISTS idx_guest_owner ON guest_invites(owner_id);
        CREATE INDEX IF NOT EXISTS idx_guest_guest ON guest_invites(guest_id);
        CREATE TABLE IF NOT EXISTS guest_questions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            invite_id   TEXT NOT NULL REFERENCES guest_invites(id) ON DELETE CASCADE,
            owner_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            guest_email TEXT NOT NULL,
            question    TEXT NOT NULL,
            topic       TEXT,
            answered    INTEGER NOT NULL DEFAULT 1,
            asked_at    REAL NOT NULL,
            raised_at   REAL,
            status      TEXT NOT NULL DEFAULT 'new',   -- new | offered | resolved | dismissed
            offered_at  REAL
        );
        CREATE INDEX IF NOT EXISTS idx_gq_invite ON guest_questions(invite_id, asked_at);
        """)
        cols = {r[1] for r in db.execute("PRAGMA table_info(guest_questions)")}
        if "status" not in cols:                       # upgrade from the first version of this table
            db.execute("ALTER TABLE guest_questions ADD COLUMN status TEXT NOT NULL DEFAULT 'new'")
            db.execute("UPDATE guest_questions SET status='dismissed' WHERE raised_at IS NOT NULL")
        if "offered_at" not in cols:
            db.execute("ALTER TABLE guest_questions ADD COLUMN offered_at REAL")
        db.execute("CREATE INDEX IF NOT EXISTS idx_gq_owner ON guest_questions(owner_id, status, asked_at)")


def _status(r) -> str:
    if r["revoked_at"]:
        return "revoked"
    if r["redeemed_at"]:
        return "active"
    return "expired" if r["expires_at"] < time.time() else "pending"


def _public(r) -> dict:
    return {"id": r["id"], "email": r["email"], "status": _status(r), "invited_at": r["created_at"],
            "joined_at": r["redeemed_at"]}


def _owner_name(owner_id: str) -> str:
    u = auth._load_user(owner_id) or {}
    return (u.get("handle") or "the account owner")


def _grant_for(guest_id: str, grant_id: str):
    """The active invite row for this guest, or None."""
    with auth.db() as db:
        db.row_factory = __import__("sqlite3").Row
        r = db.execute("SELECT * FROM guest_invites WHERE id=? AND guest_id=? AND redeemed_at IS NOT NULL "
                       "AND revoked_at IS NULL", (grant_id, guest_id)).fetchone()
    return r


# ── what guests asked ─────────────────────────────────────────────────────────
# Questions are kept apart from Gizmo's memory of the owner: a question is never a fact about them.
# The only thing that reaches the owner's own chat is "this guest asked something I couldn't answer".

KEEP_DAYS = 90


def _log_question(g, guest_email: str, question: str, unknown: list[str]) -> None:
    now = time.time()
    with auth.db() as db:
        db.execute("INSERT INTO guest_questions(invite_id, owner_id, guest_email, question, topic, answered, asked_at) "
                   "VALUES(?,?,?,?,?,?,?)",
                   (g["id"], g["owner_id"], guest_email, question[:400], "; ".join(unknown)[:300] or None,
                    0 if unknown else 1, now))
        db.execute("DELETE FROM guest_questions WHERE asked_at < ?", (now - KEEP_DAYS * 86400,))


def _earlier_questions(invite_id: str, limit: int = 8) -> list[str]:
    with auth.db() as db:
        rows = db.execute("SELECT question FROM guest_questions WHERE invite_id=? ORDER BY asked_at DESC LIMIT ?",
                          (invite_id, limit)).fetchall()
    return [r[0] for r in rows]


REOFFER_AFTER = 6 * 3600          # an unfinished review comes back after this long, not sooner
MAX_PER_REVIEW = 5
_COLS = "q.id, q.guest_email, q.question, q.topic, q.asked_at"
_LIVE = "JOIN guest_invites i ON i.id=q.invite_id AND i.revoked_at IS NULL"


def start_review(owner_id: str, limit: int = MAX_PER_REVIEW) -> list[dict]:
    """Called when the owner starts a new conversation. If guests asked things Gizmo couldn't answer, mark up to
    `limit` of them as offered and return them; Gizmo then opens the chat by asking to go over them.
    Returns [] when there is nothing to raise, or a review is already open (no nagging)."""
    now = time.time()
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        db.execute("UPDATE guest_questions SET status='new' WHERE owner_id=? AND status='offered' AND offered_at<?",
                   (owner_id, now - REOFFER_AFTER))                    # an abandoned review lapses
        if db.execute("SELECT 1 FROM guest_questions WHERE owner_id=? AND status='offered'", (owner_id,)).fetchone():
            return []
        rows = db.execute(f"SELECT {_COLS} FROM guest_questions q {_LIVE} "
                          "WHERE q.owner_id=? AND q.status='new' AND q.answered=0 "
                          "AND (q.offered_at IS NULL OR q.offered_at<?) ORDER BY q.asked_at ASC LIMIT ?",
                          (owner_id, now - REOFFER_AFTER, limit)).fetchall()
        if rows:
            db.execute("UPDATE guest_questions SET status='offered', offered_at=? WHERE id IN (%s)"
                       % ",".join("?" * len(rows)), [now, *[r["id"] for r in rows]])
    return [dict(r) for r in rows]


def review_items(owner_id: str) -> list[dict]:
    """The questions still being gone over, in order. The first is the one Gizmo is asking right now."""
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(f"SELECT {_COLS} FROM guest_questions q {_LIVE} "
                          "WHERE q.owner_id=? AND q.status='offered' ORDER BY q.asked_at ASC", (owner_id,)).fetchall()
    return [dict(r) for r in rows]


def advance_review(owner_id: str, outcome: str) -> None:
    """answered / skipped: the current question is done. later: the rest come back after a while.
    stop: the owner doesn't want them, so they are dropped for good."""
    now = time.time()
    with auth.db() as db:
        if outcome in ("answered", "skipped"):
            db.execute("UPDATE guest_questions SET status='resolved' WHERE id=(SELECT id FROM guest_questions "
                       "WHERE owner_id=? AND status='offered' ORDER BY asked_at ASC LIMIT 1)", (owner_id,))
        elif outcome == "later":
            db.execute("UPDATE guest_questions SET status='new', offered_at=? WHERE owner_id=? AND status='offered'",
                       (now, owner_id))
        elif outcome == "stop":
            db.execute("UPDATE guest_questions SET status='dismissed' WHERE owner_id=? AND status='offered'", (owner_id,))


def opener_text(n: int) -> str:
    if n == 1:
        return "Hey, someone was asking about you. They had a question I couldn't answer. Can we go over it?"
    return "Hey, someone was asking about you. They had some questions I couldn't answer. Can we go over them?"


# ── owner side ────────────────────────────────────────────────────────────────

def _need_owner(request, write=False):
    if write and not auth.origin_ok(request):
        return None, web.json_response({"error": "bad origin"}, status=403)
    user = auth.get_user(request)
    if not user:
        return None, web.json_response({"error": "not signed in"}, status=401)
    return user, None


async def invite_list(request):
    user, err = _need_owner(request)
    if err:
        return err
    with auth.db() as db:
        db.row_factory = __import__("sqlite3").Row
        rows = db.execute("SELECT * FROM guest_invites WHERE owner_id=? ORDER BY created_at DESC", (user["id"],)).fetchall()
    return web.json_response({"guests": [_public(r) for r in rows]})


async def invite_create(request):
    user, err = _need_owner(request, write=True)
    if err:
        return err
    if not auth._rate_ok(f"invite:{user['id']}", 10, 3600):
        return web.json_response({"error": "Too many invites. Try again in an hour."}, status=429)
    body = await auth._json(request)
    email = str(body.get("email", "")).strip().lower()
    if not auth.EMAIL_RE.match(email) or len(email) > 254:
        return web.json_response({"error": "Enter a valid email address."}, status=400)
    if email == user["email"].lower():
        return web.json_response({"error": "That's your own email."}, status=400)

    token = secrets.token_urlsafe(24)
    gid = "g_" + secrets.token_hex(8)
    now = time.time()
    with auth.db() as db:
        n = db.execute("SELECT COUNT(*) FROM guest_invites WHERE owner_id=? AND revoked_at IS NULL", (user["id"],)).fetchone()[0]
        if n >= MAX_INVITES:
            return web.json_response({"error": "Revoke an existing guest first."}, status=400)
        if db.execute("SELECT 1 FROM guest_invites WHERE owner_id=? AND email=? AND redeemed_at IS NOT NULL "
                      "AND revoked_at IS NULL", (user["id"], email)).fetchone():
            return web.json_response({"error": "They already have access."}, status=400)
        # a fresh invite replaces any unused one for the same email (the old link stops working)
        db.execute("UPDATE guest_invites SET revoked_at=? WHERE owner_id=? AND email=? AND revoked_at IS NULL "
                   "AND redeemed_at IS NULL", (now, user["id"], email))
        db.execute("INSERT INTO guest_invites(id, owner_id, email, token_hash, created_at, expires_at) VALUES(?,?,?,?,?,?)",
                   (gid, user["id"], email, auth._sha(token), now, now + INVITE_TTL))

    link = f"{auth._base_url(request)}/guest?invite={token}"
    owner = user.get("handle") or user["email"]
    text = (f"{owner} has invited you to ask Gizmo about them and their system.\n\n"
            f"Open this link and sign in (or create an account) with this email address:\n{link}\n\n"
            f"The link works for 7 days. If you weren't expecting this, ignore this email.")
    sent = await auth.send_email(email, f"{owner} invited you to Gizmo", text)
    log_event("Guest", "INVITED", owner=user["id"], invite=gid)
    out = {"id": gid, "email": email, "status": "pending", "emailed": bool(auth.RESEND_API_KEY) and sent}
    if not auth.RESEND_API_KEY:
        out["dev_link"] = link          # no email provider: show the link to the owner so it can be tested locally
    return web.json_response(out)


async def invite_revoke(request):
    user, err = _need_owner(request, write=True)
    if err:
        return err
    gid = request.match_info["id"]
    with auth.db() as db:
        cur = db.execute("UPDATE guest_invites SET revoked_at=? WHERE id=? AND owner_id=? AND revoked_at IS NULL",
                         (time.time(), gid, user["id"]))
    if cur.rowcount == 0:
        return web.json_response({"error": "not found"}, status=404)
    log_event("Guest", "REVOKED", owner=user["id"], invite=gid)
    return web.json_response({"ok": True})


# ── guest side ────────────────────────────────────────────────────────────────

async def guest_redeem(request):
    if not auth.origin_ok(request):
        return web.json_response({"error": "bad origin"}, status=403)
    user = auth.get_user(request)
    if not user:
        return web.json_response({"error": "not signed in"}, status=401)
    if not auth._rate_ok(f"redeem:{user['id']}", 10, 3600):
        return web.json_response({"error": "Too many attempts. Try again later."}, status=429)
    token = str((await auth._json(request)).get("token", ""))
    if not token:
        return web.json_response({"error": "That invite link isn't valid."}, status=400)
    with auth.db() as db:
        db.row_factory = __import__("sqlite3").Row
        r = db.execute("SELECT * FROM guest_invites WHERE token_hash=?", (auth._sha(token),)).fetchone()
        bad = (not r or r["revoked_at"] or r["expires_at"] < time.time()
               or (r["guest_id"] and r["guest_id"] != user["id"]))
        if bad:
            return web.json_response({"error": "That invite link has expired or was cancelled. Ask for a new one."}, status=400)
        if r["email"].lower() != user["email"].lower():
            return web.json_response({"error": f"This invite was sent to a different email. Sign in as {r['email']}."}, status=403)
        if auth.REQUIRE_VERIFIED and not user.get("verified"):
            return web.json_response({"error": "Verify your email first, then open the link again."}, status=403)
        if not r["redeemed_at"]:
            db.execute("UPDATE guest_invites SET guest_id=?, redeemed_at=? WHERE id=?", (user["id"], time.time(), r["id"]))
    log_event("Guest", "JOINED", invite=r["id"], guest=user["id"])
    return web.json_response({"ok": True, "grant": r["id"], "owner": _owner_name(r["owner_id"])})


def _voice(owner_id: str, owner_name: str) -> str:
    """The owner's chosen personality for guest answers: tone only, the guest rules still win. Never breaks an answer."""
    try:
        from core import personality
        return personality.voice_block(owner_id, owner_name, guest=True)
    except Exception:
        return ""


async def guest_owners(request):
    user = auth.get_user(request)
    if not user:
        return web.json_response({"error": "not signed in"}, status=401)
    with auth.db() as db:
        db.row_factory = __import__("sqlite3").Row
        rows = db.execute("SELECT id, owner_id FROM guest_invites WHERE guest_id=? AND redeemed_at IS NOT NULL "
                          "AND revoked_at IS NULL ORDER BY redeemed_at DESC", (user["id"],)).fetchall()
    return web.json_response({"user": {"email": user["email"]},
                              "usage": auth.get_usage(user["id"]),
                              "owners": [{"grant": r["id"], "name": _owner_name(r["owner_id"])} for r in rows]})


async def guest_ws(request):
    if not auth.origin_ok(request):
        return web.Response(status=403, text="bad origin")
    user = auth.get_user(request)
    if not user:
        return web.Response(status=401, text="not signed in")
    grant_id = request.query.get("grant", "")
    g = _grant_for(user["id"], grant_id)
    if not g:
        return web.Response(status=403, text="no access")
    if _conns[user["id"]] >= MAX_GUEST_CONNS:
        return web.Response(status=429, text="too many connections")

    ws = web.WebSocketResponse(heartbeat=15.0, max_msg_size=16 * 1024)
    await ws.prepare(request)
    _conns[user["id"]] += 1
    owner_id = g["owner_id"]
    owner_name = _owner_name(owner_id)
    guest_name = user["email"].split("@")[0]
    history: list[dict] = []                       # this chat: RAM only, gone when the socket closes
    try:
        earlier = _earlier_questions(grant_id)         # what this guest asked on past visits
    except Exception:
        earlier = []
    busy = False

    async def send(d):
        try:
            await ws.send_str(json.dumps(d))
        except Exception:
            pass

    log_event("Guest", "CONNECTED", invite=grant_id, guest=user["id"])
    try:
        async for m in ws:
            if m.type != WSMsgType.TEXT:
                continue
            try:
                msg = json.loads(m.data)
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("type") == "ping":
                await send({"type": "pong"})
                continue
            if msg.get("type") != "message":
                continue
            # access is re-checked on every message, so revoking takes effect at once
            if not auth.session_alive(user["token_hash"]) or not _grant_for(user["id"], grant_id):
                await send({"type": "error", "message": "Your access has ended."})
                await ws.close(code=4403)
                break
            content = str(msg.get("content") or "").strip()
            if not content or busy:
                continue
            if len(content) > MAX_GUEST_MESSAGE:
                await send({"type": "error", "message": "That message is too long."})
                continue
            gate = auth.consume_message(user["id"])
            if not gate["ok"]:
                await send({"type": "error", "message": gate["message"], "code": gate["code"]})
                continue
            busy = True
            try:
                await send({"type": "thinking"})
                text, tokens, unknown = await guestview.answer(
                    auth.user_dir(owner_id), owner_name, guest_name, history, content, earlier, voice=_voice(owner_id, owner_name))
                auth.record_llm_usage(user["id"], 1, tokens)
                try:
                    _log_question(g, user["email"], content, unknown)
                    earlier.insert(0, content)
                except Exception as e:                       # a failed log must never cost the guest their answer
                    log_error("Guest", "could not log question", exc=e)
                history += [{"role": "user", "content": content}, {"role": "assistant", "content": text}]
                del history[:-guestview.MAX_HISTORY]
                parts = guestview.split_messages(text)
                for n, part in enumerate(parts):
                    if n:                                   # the next message: a short pause, like someone typing
                        await send({"type": "part"})
                        await send({"type": "thinking"})
                        await asyncio.sleep(min(1.6, 0.5 + len(part) / 350))
                    for i in range(0, len(part), CHUNK):
                        await send({"type": "chunk", "content": part[i:i + CHUNK]})
                        await asyncio.sleep(0)
                await send({"type": "done", "usage": auth.get_usage(user["id"])})
            except Exception as e:
                traceback.print_exc()                        # shows in the server terminal
                try:
                    log_error("Guest", "answer failed", exc=e)
                except Exception:
                    pass
                auth.refund_message(user["id"])
                await send({"type": "error", "message": "Something went wrong. Try again."})
            finally:
                busy = False
    finally:
        _conns[user["id"]] = max(0, _conns[user["id"]] - 1)
        log_event("Guest", "DISCONNECTED", invite=grant_id, guest=user["id"])
    return ws


def register_routes(app: web.Application, here: Path) -> None:
    init_db()

    async def page(request):
        p = here / "guest.html"
        if not p.exists():
            raise web.HTTPNotFound()
        return web.Response(text=p.read_text(encoding="utf-8"), content_type="text/html")

    app.router.add_get   ("/api/guests",        invite_list)
    app.router.add_post  ("/api/guests",        invite_create)
    app.router.add_delete("/api/guests/{id}",   invite_revoke)
    app.router.add_post  ("/api/guest/redeem",  guest_redeem)
    app.router.add_get   ("/api/guest/owners",  guest_owners)
    app.router.add_get   ("/guest/ws",          guest_ws)
    app.router.add_get   ("/guest",             page)

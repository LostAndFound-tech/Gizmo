"""Things Gizmo sends on his own: reminders and timers, "someone asked me something" alerts, and a once-a-day nudge.

server.py starts one Scheduler. Every few seconds it asks the database what is due and hands each message to
`deliver(user_id, text, kind)`, which puts it in the user's latest conversation and pushes it to any open page.
This module also sends the same text to the user's phone through ntfy when they have turned that on.

    reminder    something they asked for ("remind me at 3", "timer 20 minutes"). Always delivered on time.
    notice      guests asked questions he couldn't answer. At most once per 6 hours, never in quiet hours.
    proactive   at most one message a day, only about something time-relevant they told him (an event today or
                tomorrow, or one that just passed). Skipped in quiet hours and when they haven't been around for 2 weeks.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import time
from datetime import datetime
from typing import Awaitable, Callable, Optional

import aiohttp
from aiohttp import web

import auth
from core import reminders as rem
from core.log import log_error, log_event

TICK = float(os.getenv("SCHEDULER_TICK", "15"))
NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
PUBLIC_URL = os.getenv("PUBLIC_URL", "")           # optional: tapping a phone alert opens this
LATE_NOTE_AFTER = 180                              # a reminder this many seconds late says when it was due
GUEST_ALERT_DELAY = 600                            # wait for a guest to finish before alerting
GUEST_ALERT_EVERY = 6 * 3600
PROACTIVE_FROM, PROACTIVE_TO = 9, 20               # local hours a daily nudge may be sent
ACTIVE_WITHIN = 14 * 86400

Deliver = Callable[[str, str, str], Awaitable[None]]


# ── phone push (ntfy) ─────────────────────────────────────────────────────────

async def ntfy(topic: str, title: str, message: str) -> bool:
    """Publish to the user's private topic. JSON publishing keeps emoji and accents intact."""
    if not topic:
        return False
    payload = {"topic": topic, "title": title[:100], "message": message[:1000], "tags": ["bell"]}
    if PUBLIC_URL:
        payload["click"] = PUBLIC_URL
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.post(NTFY_SERVER, json=payload) as r:
                if r.status >= 300:
                    log_error("Scheduler", f"ntfy answered {r.status}", exc=None)
                return r.status < 300
    except Exception as e:
        log_error("Scheduler", "ntfy failed", exc=e)
        return False


# ── the loop ──────────────────────────────────────────────────────────────────

PROACTIVE_SYS = """You are Gizmo. You are deciding whether to send {name} ONE short unprompted message today.
Today is {today}.
Below are plans and events they told you about, with the day they told you. Send a message ONLY when one is clearly relevant right now:
- it happens today or tomorrow (a friendly heads-up), or
- it was due in the last two days and a quick follow-up is natural ("How did the dentist go?").
Rules: one thing only; one or two plain sentences; warm, not gushing; no advice, no lecture, no questions about their feelings. Skip vague or undated items. Do not repeat anything under "already sent".
If nothing fits, answer exactly: NONE
Reply with only the message, or NONE.

Already sent:
{sent}

Plans and events:
{items}"""


def _voice(uid: str, name: str) -> str:
    """Their chosen personality, so an unprompted nudge sounds like the Gizmo they set up. Never blocks a nudge."""
    try:
        from core import personality
        return personality.voice_block(uid, name)
    except Exception:
        return ""


class Scheduler:
    def __init__(self, deliver: Deliver, last_active: Callable[[str], float]):
        self.deliver = deliver
        self.last_active = last_active
        self._stop = False
        self._slow = 0.0

    async def run(self) -> None:
        log_event("Scheduler", "STARTED", tick=TICK)
        while not self._stop:
            try:
                await self.tick()
            except Exception as e:
                log_error("Scheduler", "tick failed", exc=e)
            await asyncio.sleep(TICK)

    def stop(self) -> None:
        self._stop = True

    async def tick(self, now: Optional[float] = None) -> None:
        now = now or time.time()
        await self._reminders(now)
        if now - self._slow >= 60:                      # the slower checks run about once a minute
            self._slow = now
            await self._guest_alerts(now)
            await self._proactive(now)

    # reminders ----------------------------------------------------------------

    async def _reminders(self, now: float) -> None:
        for r in rem.due(now):
            late = now - r["due_at"]
            text = r["text"]
            if late > LATE_NOTE_AFTER and not r.get("repeat"):
                text += f" (this was due {rem.fmt_time(r['due_at'], r['tz'], now)})"
            try:
                await self._send(r["owner_id"], f"⏰ {text}", "reminder", "Reminder")
            except Exception as e:                      # keep it, try again next tick, give up after a few tries
                log_error("Scheduler", f"reminder {r['id']} not delivered", exc=e)
                rem.mark_failed_attempt(r)
                continue
            rem.mark_fired(r, now)
            log_event("Scheduler", "REMINDER_SENT", id=r["id"], repeat=bool(r.get("repeat")), late=int(late))

    async def _send(self, uid: str, text: str, kind: str, title: str) -> None:
        await self.deliver(uid, text, kind)
        s = rem.settings(uid)
        if s["ntfy_on"]:
            await ntfy(s["ntfy_topic"], title, text)

    # guests asked something he couldn't answer ----------------------------------

    async def _guest_alerts(self, now: float) -> None:
        with auth.db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT q.owner_id, COUNT(*) n, MAX(q.asked_at) latest FROM guest_questions q "
                "JOIN guest_invites i ON i.id=q.invite_id AND i.revoked_at IS NULL "
                "WHERE q.status='new' AND q.answered=0 AND q.asked_at < ? GROUP BY q.owner_id", (now - GUEST_ALERT_DELAY,)
            ).fetchall()
        for row in rows:
            uid = row["owner_id"]
            s = rem.settings(uid)
            if rem.in_quiet_hours(s, now) or now - s["last_guest_alert"] < GUEST_ALERT_EVERY:
                continue
            with auth.db() as db:
                n = db.execute("SELECT COUNT(*) FROM guest_questions q JOIN guest_invites i ON i.id=q.invite_id "
                               "AND i.revoked_at IS NULL WHERE q.owner_id=? AND q.status='new' AND q.answered=0 "
                               "AND q.asked_at>? AND q.asked_at<?", (uid, s["last_guest_alert"], now - GUEST_ALERT_DELAY)).fetchone()[0]
            if not n:
                continue
            rem.update_settings(uid, last_guest_alert=now)
            what = "a question" if n == 1 else f"{n} questions"
            await self._send(uid, f"Someone asked me {what} I couldn't answer. Start a new chat when you have a minute "
                                  "and I'll go over " + ("it" if n == 1 else "them") + " with you.", "notice", "Gizmo")
            log_event("Scheduler", "GUEST_ALERT", user=uid, n=n)

    # one nudge a day ------------------------------------------------------------

    async def _proactive(self, now: float) -> None:
        with auth.db() as db:
            owners = [r[0] for r in db.execute("SELECT owner_id FROM notify_settings WHERE proactive=1").fetchall()]
        for uid in owners:
            try:
                await self._proactive_for(uid, now)
            except Exception as e:
                log_error("Scheduler", "proactive check failed", exc=e)

    async def _proactive_for(self, uid: str, now: float) -> None:
        s = rem.settings(uid)
        local = datetime.fromtimestamp(now, rem.zone(s.get("tz") or "UTC"))
        today = local.strftime("%Y-%m-%d")
        if s["last_proactive"] == today or not (PROACTIVE_FROM <= local.hour < PROACTIVE_TO) or rem.in_quiet_hours(s, now):
            return
        if now - self.last_active(uid) > ACTIVE_WITHIN:
            return
        rem.update_settings(uid, last_proactive=today)       # one look per day, whatever the outcome
        items = self._plans(uid, now)
        if not items:
            return
        try:
            sent = json.loads(s.get("proactive_log") or "[]")
        except Exception:
            sent = []
        from core.llm import call
        name = (_user_name(uid) or "the user")
        r = await call(system=PROACTIVE_SYS.format(name=name, today=local.strftime("%A %B %d, %Y"),
                                                   sent="\n".join(f"- {t}" for t in sent[-8:]) or "(nothing yet)",
                                                   items="\n".join(items)) + _voice(uid, name),
                       messages=[{"role": "user", "content": "Decide now."}], max_tokens=150, temperature=0.3, full=True)
        text = re.sub(r"\[[^\]]*\]", "", (r.text or "")).strip().strip('"')
        if not text or text.upper().startswith("NONE") or len(text) > 320:
            return
        rem.update_settings(uid, proactive_log=json.dumps((sent + [text])[-12:]))
        await self._send(uid, text, "proactive", "Gizmo")
        log_event("Scheduler", "PROACTIVE_SENT", user=uid)

    def _plans(self, uid: str, now: float) -> list[str]:
        path = os.path.join(auth.user_dir(uid), "memory.db")
        if not os.path.exists(path):
            return []
        try:
            conn = sqlite3.connect(path, timeout=5)
            conn.execute("PRAGMA query_only=ON")
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT text, created_at, event_date FROM memories WHERE kind IN ('plan','event') "
                                "AND superseded_by IS NULL AND created_at > ? ORDER BY created_at DESC LIMIT 25",
                                (now - 60 * 86400,)).fetchall()
            conn.close()
        except sqlite3.Error:
            return []
        return [f"- (told {datetime.fromtimestamp(r['created_at']).strftime('%b %d')}"
                f"{'; when: ' + r['event_date'] if r['event_date'] else ''}) {r['text']}" for r in rows]


def _user_name(uid: str) -> str:
    try:
        with auth.db() as db:
            row = db.execute("SELECT handle FROM users WHERE id=?", (uid,)).fetchone()
        return (row[0] or "").strip() if row else ""
    except Exception:
        return ""


# ── routes for the page ───────────────────────────────────────────────────────

def register_routes(app: web.Application) -> None:
    rem.init_db()

    def need_user(request, write=False):
        if write and not auth.origin_ok(request):
            return None, web.json_response({"error": "bad origin"}, status=403)
        user = auth.get_user(request)
        if not user:
            return None, web.json_response({"error": "not signed in"}, status=401)
        return user, None

    def view(uid: str) -> dict:
        s = rem.settings(uid)
        now = time.time()
        return {
            "reminders": [{"id": r["id"], "text": r["text"], "when": rem.describe(r, now), "repeat": bool(r["repeat"])}
                          for r in rem.upcoming(uid)],
            "ntfy": {"on": bool(s["ntfy_on"]), "topic": s["ntfy_topic"], "server": NTFY_SERVER},
            "proactive": bool(s["proactive"]),
        }

    async def get_all(request):
        user, err = need_user(request)
        return err or web.json_response(view(user["id"]))

    async def cancel_one(request):
        user, err = need_user(request, write=True)
        if err:
            return err
        try:
            rid = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "bad id"}, status=400)
        if not rem.cancel(user["id"], rid):
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response({"ok": True})

    async def set_settings(request):
        user, err = need_user(request, write=True)
        if err:
            return err
        body = await auth._json(request)
        fields = {}
        if "ntfy" in body:
            fields["ntfy_on"] = 1 if body["ntfy"] else 0
        if "proactive" in body:
            fields["proactive"] = 1 if body["proactive"] else 0
        rem.update_settings(user["id"], **fields)
        return web.json_response(view(user["id"]))

    async def test_push(request):
        user, err = need_user(request, write=True)
        if err:
            return err
        if not auth._rate_ok(f"ntfytest:{user['id']}", 5, 3600):
            return web.json_response({"error": "Try again later."}, status=429)
        s = rem.settings(user["id"])
        ok = await ntfy(s["ntfy_topic"], "Gizmo", "This is a test. If you can read it, phone alerts work.")
        return web.json_response({"ok": ok})

    app.router.add_get   ("/api/reminders",          get_all)
    app.router.add_delete("/api/reminders/{id}",     cancel_one)
    app.router.add_post  ("/api/reminders/settings", set_settings)
    app.router.add_post  ("/api/reminders/test",     test_push)

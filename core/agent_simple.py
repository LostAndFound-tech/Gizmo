"""
core/agent_simple.py
Gizmo's responder. Optionally runs markdown-defined tools (core/tools.py) first,
then one main LLM call.

Interface used by server.py (unchanged):
    agent_simple.respond(user_message=, history=, session_id=, context=)  -> async iterator of str
    agent_simple.end_session(session_id)
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime
from typing import AsyncIterator, Optional

from core.llm import call, LLMError
from core.log import log_error, log_event
try:                                   # tools are optional: drop core/tools.py in to enable them
    from core import tools as toolkit
except ImportError:
    toolkit = None

try:                                   # memory is optional too: drop core/memory.py in to enable it
    from core.memory import Memory
except ImportError:
    Memory = None
    log_event("Agent", "MEMORY_DISABLED", why="core/memory.py not found")

try:                                   # guest access is optional too (guests.py): questions guests asked that he couldn't answer
    import guests as guest_gate
except Exception:
    guest_gate = None

try:                                   # reminders and timers are optional too (core/reminders.py)
    from core import reminders
except ImportError:
    reminders = None

try:                                   # a personality the user can set is optional too (core/personality.py)
    from core import personality
except ImportError:
    personality = None

try:                                   # self-improvement notes are optional too (core/selfmod.py)
    from core import selfmod
except ImportError:
    selfmod = None

SYSTEM = """You are Gizmo, a warm, direct companion who talks with {user_name}.
Keep replies conversational: usually one to four short paragraphs, shorter when the message is short.
Be honest, curious and kind. Don't flatter. Don't lecture. Ask at most one question at a time.
If you don't know something, say so.
You may guess, speculate and joke. Say when you are guessing, and never present a guess as something you know.
You cannot create, save or open files, run code or browse. Never say you wrote or saved a file or did something you can't do.
You have a long-term memory. Most of it saves on its own in the background. When the user asks you to remember something, or tells you something clearly worth keeping, add one line at the very end of your reply, exactly like this:
[REMEMBER | subject | kind] one plain sentence
subject is "user" or a person's first name. kind is fact, preference, event, plan, taught (a rule or correction from them) or self (something you said, guessed or joked). That line is removed before they see it, so the reply itself should read naturally ("got it, I'll remember that"). Only add it when you mean it, and never for things you merely guessed.
If you notice something wrong with how you work (a mistake you keep making, a tool or memory that misfires, a limit that keeps getting in the way), add one line at the very end of your reply: [NOTICE | one plain sentence describing the problem]. It is only a note to your developer, it is removed before the user sees it, and you cannot change your own code. Use it rarely, and never for things the user merely dislikes.
Memory etiquette: what you remember is background, not a topic. Answer what {user_name} actually said. Don't bring up remembered people, projects or details they didn't mention, and don't ask follow-up questions about them out of the blue. Use a memory only when it changes your answer, and never state one as if you were checking up on them. A [REMEMBER] line records only what they said, never your read on their feelings.
Reminders and timers: you can set them. When {user_name} asks to be reminded of something, wants a timer or alarm, or wants something repeated (or says yes to your offer of one), add one line per reminder at the very end of your reply:
[REMIND | when | what the reminder should say]
"when" is exactly one of: in 20m, in 2h, in 3d, in 1h30m (a timer, or "in a while"); YYYY-MM-DD HH:MM (a specific local time on a 24-hour clock; work out "tomorrow" or "Friday" from the current time above); daily 08:00, weekdays 08:00, weekly mon 18:30, monthly 15 09:00 (repeating); every 2h (repeating, never more often than every 30 minutes). The text is short and speaks to them ("Call the school", "Take your meds"). The line is removed and the system adds its own confirmation with the exact time, so keep your reply short ("On it."). If the time is unclear, ask instead of guessing. Never say you set a reminder without that line, and never add one when they only mention something coming up. To cancel one, add [CANCEL | id] using the ids in their list. Reminders arrive as messages from you and as phone alerts.
Current time: {now}."""

REVIEW_HEADER = """

GUEST QUESTIONS REVIEW. This chat opened with you telling {user_name} that someone was asking about them and had questions you couldn't answer, and asking if they'd go over them. You're now working through those questions with them, one at a time, so you can learn the answers.
Current question: {current}
{following}
How to run it:
- If they say yes or are ready: ask the current question. Say who asked and what, naturally ("Doc was asking what Ember wears the rest of the time. Do you know?"). Add no marker yet.
- If they answer it: take it in with a short, natural reaction (don't recite the answer back at length), then ask the next question, or if that was the last, say that's all of them and thank them. Add [REVIEW | answered].
- If they say they don't know it or want to skip it: that's fine, move on to the next. Add [REVIEW | skipped].
- If they say not now or later: be easy about it and drop it. Add [REVIEW | later].
- If they clearly don't want to do this, or move on to something else entirely: drop it gracefully and respond to what they actually said. Add [REVIEW | stop].
- A greeting or something unclear isn't a no. Reply naturally and gently offer once more; if you already offered twice, stop.
Put at most one [REVIEW | ...] marker, on the very last line of your reply. It's removed before they see it. Never mention the markers.
Guest questions:
"""
_REVIEW = re.compile(r"[ \t]*\[REVIEW\s*\|\s*(answered|skipped|later|stop)\s*\][ \t]*", re.I)

NOTES_HEADER = ("\n\nPrivate notes from your helper tools. Let them inform your reply, "
                "but never mention the tools or quote the notes:\n")


def _now(tz: str) -> str:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(tz)).strftime("%A %B %d %Y, %H:%M") + f" ({tz})" if tz else \
            time.strftime("%A %B %d %Y, %H:%M UTC", time.gmtime())
    except Exception:
        return time.strftime("%A %B %d %Y, %H:%M UTC", time.gmtime())


def _messages(history: list[dict], user_message: str) -> list[dict]:
    """Alternating roles, starting with user, ending with the new user message."""
    msgs: list[dict] = []
    for m in list(history) + [{"role": "user", "content": user_message}]:
        role, text = m.get("role"), (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": role, "content": text})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def _record(context: dict, calls: int, tokens: int) -> None:
    uid = context.get("user_id")
    if not uid or calls <= 0:
        return
    try:
        import auth
        auth.record_llm_usage(uid, calls, tokens)
    except Exception as e:
        log_error("Agent", "usage record failed", exc=e)


_REMEMBER = re.compile(r"[ \t]*\[REMEMBER\s*\|([^|\]]*)\|\s*(fact|event|plan|preference|taught|self)\s*\][ \t]*(.+)$", re.I | re.M)
_ASKED = re.compile(r"\b(remember|don'?t forget|note that|keep in mind|make a note|write (?:that|this) down)\b", re.I)


def _apply_remember(mem, reply: str, user_message: str, user_name: str) -> str:
    """Save [REMEMBER | subject | kind] lines Gizmo wrote, then strip them from what the user sees.
    Gizmo can't mint facts about the user on his own: fact/event/taught are only accepted when the user
    actually asked him to remember something; otherwise they are saved as his own (attributed) notes."""
    asked = bool(_ASKED.search(user_message))
    saved = 0
    for m in _REMEMBER.finditer(reply):
        subject, kind, text = m.group(1).strip(), m.group(2).lower(), m.group(3).strip()
        if kind != "self" and not asked:
            kind, text, subject = "self", f"Gizmo noted that {text[0].lower() + text[1:]}", "gizmo"
        try:
            if kind == "self":
                ok = mem.add("gizmo", "self", text, "gizmo")
            else:
                from core.memory import _norm_subject
                ok = mem.add(_norm_subject(subject, user_name), kind, text, "user")
            saved += 1 if ok else 0
        except Exception as e:
            log_error("Agent", "remember failed", exc=e)
    cleaned = re.sub(r"[ \t]{2,}", " ", _REMEMBER.sub(" ", reply)).strip()
    if saved:
        log_event("Agent", "REMEMBERED", count=saved)
    return cleaned or "Got it."


_NOTICE = re.compile(r"[ \t]*\[NOTICE\s*\|([^\]]+)\][ \t]*", re.I)


def _apply_notice(reply: str, context: dict) -> str:
    """File [NOTICE | ...] lines as problems for the developer, then strip them from what the user sees."""
    for m in _NOTICE.finditer(reply):
        if selfmod:
            selfmod.note_problem(m.group(1).strip(), source="gizmo", by=str(context.get("user_id") or ""))
    return re.sub(r"[ \t]{2,}", " ", _NOTICE.sub(" ", reply)).strip() or "Got it."


_REMIND = re.compile(r"[ \t]*\[REMIND\s*\|([^|\]]*)\|([^\]]*)\][ \t]*", re.I)
_CANCEL = re.compile(r"[ \t]*\[CANCEL\s*\|\s*(\d+)\s*\][ \t]*", re.I)


def _apply_reminders(reply: str, user_id: str, tz: str) -> str:
    """Act on [REMIND | when | text] and [CANCEL | id] lines, strip them, and add a confirmation that states what
    the code actually did (the exact time it understood, or why it couldn't), so he can never claim one that doesn't exist."""
    lines = []
    if reminders and user_id:
        for m in _REMIND.finditer(reply):
            try:
                r = reminders.add(user_id, m.group(2), m.group(1), tz)
                lines.append(f"⏰ Reminder set: {reminders.describe(r)}. {r['text']}")
            except ValueError as e:
                lines.append(f"⚠️ I couldn't set that reminder: {e}.")
            except Exception as e:
                log_error("Agent", "reminder not saved", exc=e)
                lines.append("⚠️ I couldn't set that reminder.")
        for m in _CANCEL.finditer(reply):
            r = reminders.cancel(user_id, int(m.group(1)))
            lines.append(f"✅ Cancelled: {r['text']}" if r else "⚠️ I couldn't find that reminder.")
    cleaned = re.sub(r"[ \t]{2,}", " ", _CANCEL.sub(" ", _REMIND.sub(" ", reply))).strip()
    return "\n\n".join([cleaned, *lines]) if cleaned and lines else ("\n".join(lines) if lines else cleaned or "Got it.")


def _upcoming_block(user_id: str, tz: str) -> str:
    if not (reminders and user_id):
        return ""
    try:
        rows = reminders.upcoming(user_id, 12)
    except Exception:
        return ""
    if not rows:
        return ""
    return "\n\nTheir waiting reminders (id: when, what). Mention them only if asked or it helps:\n" + \
        "\n".join(f"- {r['id']}: {reminders.describe(r)}, {r['text']}" for r in rows)


_tasks: set = set()


def _spawn(coro) -> None:
    """Fire-and-forget; keeps a reference so the task isn't garbage collected mid-run."""
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


async def _learn(mem, context: dict, user_message: str, reply: str) -> None:
    tokens = await mem.learn(user_message, reply, context.get("user_name") or "")
    _record(context, 1 if tokens else 0, tokens)


REFLECT_EVERY = 8        # reflect after this many exchanges in a conversation
REFLECT_ON_END = 3       # ...or when the connection closes with at least this many un-reflected exchanges
_buffers: dict = {}      # session id -> {"context", "ex": [{user, gizmo, rating}], "since", "busy"}


def _note_exchange(session_id: str, context: dict, user_message: str, reply: str) -> None:
    buf = _buffers.setdefault(session_id, {
        "context": {k: context.get(k) for k in ("user_id", "user_dir", "user_name")},
        "ex": [], "since": 0, "busy": False})
    buf["ex"].append({"user": user_message, "gizmo": reply, "rating": 0})
    buf["ex"] = buf["ex"][-16:]
    buf["since"] += 1
    if buf["since"] >= REFLECT_EVERY:
        _spawn(_reflect(buf))


async def _reflect(buf: dict, last_n: int = 8, exchanges: Optional[list] = None) -> None:
    """Learn lessons from a conversation's recent exchanges. One cheap call; never raises."""
    if buf["busy"] or not Memory:
        return
    mem = Memory.for_context(buf["context"])
    if not mem:
        return
    buf["busy"] = True
    try:
        buf["since"] = 0
        tokens = await mem.reflect(exchanges if exchanges is not None else buf["ex"][-last_n:],
                                   buf["context"].get("user_name") or "")
        _record(buf["context"], 1 if tokens else 0, tokens)
    finally:
        buf["busy"] = False


def _apply_why(session_id: str, context: dict, why: dict, mem) -> None:
    """The user explained a thumbs-down. Keep the pair (the rated exchange + their words) and reflect on it now."""
    mem.record_why(session_id, why["reply_ts"], why["answer"])
    buf = _buffers.get(session_id)
    ex = None
    if buf:
        for i in range(len(buf["ex"]) - 1, -1, -1):
            if buf["ex"][i]["gizmo"].strip() == why["reply_text"].strip():
                ex = [dict(e) for e in buf["ex"][max(0, i - 2): i + 1]]
                break
    if ex is None:      # the connection was reopened since: use the pair on its own
        ex = [{"user": why["user_text"], "gizmo": why["reply_text"]}]
    ex[-1].update(rating=-1, why=why["answer"])
    buf = buf or {"context": {k: context.get(k) for k in ("user_id", "user_dir", "user_name")},
                  "ex": [], "since": 0, "busy": False}
    _spawn(_reflect(buf, exchanges=ex))


class AgentSimple:

    async def respond(self, *, user_message: str, history: list, session_id: str,
                      context: Optional[dict] = None) -> AsyncIterator[str]:
        context = context or {}
        calls, tokens = 0, 0
        available = toolkit.load_tools() if toolkit else {}

        # /toolname text  -> run that tool directly and return its output
        direct = toolkit.parse_direct(user_message, available) if toolkit else None
        if direct:
            tool, text = direct
            r = await toolkit.run_tool(tool, text, history)
            _record(context, 1, r.tokens)
            yield r.text or "(the tool returned nothing)"
            return

        # tools that run on every message, plus whatever the router picks
        chosen = [t for t in available.values() if t.mode == "always"]
        auto = [t for t in available.values() if t.mode == "auto"]
        if auto and len(user_message.strip()) > 3:
            chosen += await toolkit.pick_tools(user_message, auto)
            calls += 1

        notes = []
        if chosen:
            results = await asyncio.gather(*[toolkit.run_tool(t, user_message, history) for t in chosen],
                                           return_exceptions=True)
            for t, r in zip(chosen, results):
                if isinstance(r, Exception):
                    log_error("Agent", f"tool {t.name} failed", exc=r)
                    if selfmod:
                        selfmod.note_problem(f"tool '{t.name}' failed: {type(r).__name__}: {r}"[:300],
                                             source="error", detail=f"tools/{t.name}.md")
                    continue
                calls += 1
                tokens += r.tokens
                if r.text:
                    notes.append(f"- {t.name}: {r.text}")

        uid = context.get("user_id") or ""
        tz = context.get("timezone", "")
        if reminders and uid:
            try:
                tz = reminders.remember_tz(uid, tz)       # also kept for reminders that fire while the page is closed
            except Exception as e:
                log_error("Agent", "timezone not saved", exc=e)
        system = SYSTEM.format(user_name=context.get("user_name") or "the user", now=_now(tz))
        system += _upcoming_block(uid, tz)
        if personality and uid:
            try:
                system += personality.SELF_RULES.format(user_name=context.get("user_name") or "the user") + personality.self_block(uid)
            except Exception as e:
                log_error("Agent", "personality rules not added", exc=e)
        if notes:
            system += NOTES_HEADER + "\n".join(notes)

        mem = Memory.for_context(context) if Memory else None
        if Memory and not mem:
            log_event("Agent", "MEMORY_SKIPPED", why="no user_dir in context")
        if mem:
            try:                # "Stolas is a headmate" takes effect on this very reply, not after the model files it
                mem.note_realms(user_message)
            except Exception as e:
                log_error("Agent", "realm update failed", exc=e)
            recalled, mtokens = await mem.recall_relevant(user_message, history, context.get("user_name") or "the user")
            if mtokens:
                calls += 1
                tokens += mtokens
            if recalled:
                system += "\n\n" + recalled

        review: list = []
        if guest_gate and context.get("guest_review") and context.get("user_id"):
            try:
                review = guest_gate.review_items(context["user_id"])
            except Exception as e:
                log_error("Agent", "could not read guest questions", exc=e)
        if review:
            def _q(g):
                return f'{g["guest_email"]} asked: "{g["question"]}"' + (f' (you couldn\'t answer: {g["topic"]})' if g.get("topic") else "")
            nxt = review[1:]
            system += REVIEW_HEADER.format(
                user_name=context.get("user_name") or "the user", current=_q(review[0]),
                following=("After that: " + " | ".join(_q(g) for g in nxt)) if nxt else "That is the last one.") + \
                "\n".join(f"- {_q(g)}" for g in review)

        if personality and uid:                 # last, so it colours everything above it without overriding any of it
            system += personality.voice_block(uid, context.get("user_name") or "")
        r = await call(messages=_messages(history, user_message), system=system,
                       max_tokens=800, temperature=0.85, full=True)
        if not r.text:
            raise LLMError("empty reply")
        _record(context, calls + 1, tokens + r.tokens)
        outcome = None
        m = _REVIEW.search(r.text)
        if m:
            outcome = m.group(1).lower()
        reply = _apply_notice(_REVIEW.sub(" ", r.text), context)
        if personality:
            reply = personality.apply_markers(reply, uid, context.get("effects"))
        reply = _apply_reminders(reply, uid, tz)
        if outcome and review and guest_gate:
            try:
                guest_gate.advance_review(context["user_id"], outcome)
            except Exception as e:
                log_error("Agent", "could not advance guest review", exc=e)
        if mem:
            reply = _apply_remember(mem, reply, user_message, context.get("user_name") or "")
            learn_text = user_message
            if review and outcome in (None, "answered"):         # a bare answer means nothing without the question
                learn_text = f'[Gizmo had asked, for a guest: "{review[0]["question"]}"]\n{user_message}'
            _spawn(_learn(mem, context, learn_text, reply))
            if context.get("why"):
                _apply_why(session_id, context, context["why"], mem)   # their explanation is not a normal exchange
            else:
                _note_exchange(session_id, context, user_message, reply)
        yield reply

    async def feedback(self, *, context: dict, session_id: str, user_text: str, reply_text: str,
                       rating: int, reply_ts: float, asked_why: bool = False) -> None:
        """A thumbs up (1) / down (-1) / cleared (0) on one reply. Stored, and a thumbs-down reflects right away,
        because a negative reaction is the strongest signal he gets."""
        mem = Memory.for_context(context) if Memory else None
        if not mem:
            return
        mem.record_feedback(session_id, reply_ts, rating, user_text, reply_text)
        buf = _buffers.get(session_id)
        match = None
        if buf:
            for e in reversed(buf["ex"]):
                if e["gizmo"].strip() == (reply_text or "").strip():
                    e["rating"] = rating
                    match = e
                    break
        if rating < 0 and asked_why:
            return      # he asked what was off; reflect when the answer arrives (or with the next regular reflection)
        if rating < 0:
            if buf and match:
                _spawn(_reflect(buf, last_n=4))
            else:   # connection was reopened since the reply: reflect on the rated exchange alone
                solo = {"context": {k: context.get(k) for k in ("user_id", "user_dir", "user_name")},
                        "ex": [{"user": user_text, "gizmo": reply_text, "rating": -1}], "since": 0, "busy": False}
                _spawn(_reflect(solo))

    def end_session(self, session_id: str) -> None:
        buf = _buffers.pop(session_id, None)
        if buf and buf["since"] >= REFLECT_ON_END:
            try:
                _spawn(_reflect(buf))
            except RuntimeError:        # no running loop (shutting down)
                pass


agent_simple = AgentSimple()

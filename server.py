"""
server.py
Gizmo's server: accounts, re-enterable conversations, and a companion chat.

Every REST call and WebSocket is tied to an authenticated account (auth.py). The user id
always comes from the cookie. All data lives under DATA_DIR/users/{user_id}/.

WebSocket protocol:
  in : {"type": "message", "content": str, "session_id": str, "context": {"timezone": str}}
       {"type": "ping"} | {"type": "check_unsent", "session_id": str} | {"type": "received", "session_id": str}
  out: {"type": "thinking"}
       {"type": "chunk", "content": str}
       {"type": "done", "session_id", "usage", "ts"}      ts identifies the reply for feedback
       {"type": "feedback", "session_id": str, "ts": float, "value": 1 | -1 | 0}   thumbs up / down / clear
       {"type": "error", "message": str, "code"?: str}   {"type": "pong"}
  The socket closes with code 4401 when the auth session ends.

Responder: core/agent_simple.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from aiohttp import web, WSMsgType

from core.log import log, log_event, log_error
import auth
import billing
import guests
import scheduler
try:
    from core import personality     # the personality a user can set (optional)
except ImportError:
    personality = None

DEDUP_WINDOW        = 5.0
THINKING_DELAY      = 0.3
CHUNK_SIZE          = 8
MAX_MESSAGE_LEN     = 8000
HISTORY_LIMIT       = 12
MAX_CONNS_PER_USER  = 5
MAX_WS_BYTES        = 256 * 1024
MAX_CONVERSATIONS   = 200
WHY_TTL             = 20 * 60     # how long his "what was off?" question waits for an answer
WHY_QUESTIONS = (
    "Sorry, that one missed. What was off about it?",
    "Noted. What should I have done differently?",
    "Thanks for telling me. What didn't work there?",
)

# ── Session persistence (per user) ────────────────────────────────────────────

def _sessions_dir(user_id: str) -> str:
    path = os.path.join(auth.user_dir(user_id), "sessions")
    os.makedirs(path, exist_ok=True)
    return path


def _safe_sid(session_id: str) -> Optional[str]:
    safe = "".join(c for c in str(session_id) if c.isalnum() or c in "-_")[:64]
    return safe or None


def _session_path(user_id: str, session_id: str) -> Optional[str]:
    safe = _safe_sid(session_id)
    return os.path.join(_sessions_dir(user_id), f"{safe}.json") if safe else None


def _load_session(user_id: str, session_id: str) -> Optional[dict]:
    path = _session_path(user_id, session_id)
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        log_error("Sessions", f"load failed {session_id[:8]}", exc=e)
        return None


def _save_session(user_id: str, session_id: str, data: dict) -> None:
    path = _session_path(user_id, session_id)
    if not path:
        return
    try:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception as e:
        log_error("Sessions", f"save failed {session_id[:8]}", exc=e)


def _new_session(session_id: str) -> dict:
    now = time.time()
    return {"session_id": session_id, "opened_at": now, "last_active": now,
            "config": {"kind": "gizmo", "title": "Gizmo"}, "messages": []}


def _title_of(d: dict) -> str:
    cfg = d.get("config") or {}
    if cfg.get("title"):
        return cfg["title"]
    for m in d.get("messages", []):
        if m.get("role") == "user" and m.get("content"):
            return m["content"][:48]
    return "Conversation"


def _list_conversations(user_id: str) -> list[dict]:
    results = []
    folder = _sessions_dir(user_id)
    for fname in os.listdir(folder):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                d = json.load(f)
            results.append({
                "id": d.get("session_id", fname[:-5]), "title": _title_of(d),
                "opened_at": d.get("opened_at", 0), "last_active": d.get("last_active", 0),
                "count": len(d.get("messages", [])),
            })
        except Exception:
            continue
    results.sort(key=lambda x: x["last_active"], reverse=True)
    return results


# ── In-memory state (always keyed by user + session) ──────────────────────────

_seen_messages: dict[str, float] = {}
_live_sockets: dict[tuple, object] = {}
_server_to_client_sid: dict[str, str] = {}


def _agent_sid(user_id: str, session_id: str) -> str:
    return f"{user_id}_{session_id}"


def _is_duplicate(user_id: str, session_id: str, content: str) -> bool:
    key = hashlib.md5(f"{user_id}:{session_id}:{content}".encode()).hexdigest()
    now = time.time()
    if key in _seen_messages and now - _seen_messages[key] < DEDUP_WINDOW:
        return True
    _seen_messages[key] = now
    for k in [k for k, t in _seen_messages.items() if now - t > DEDUP_WINDOW * 2]:
        del _seen_messages[k]
    return False


def _history_from_saved(saved: Optional[dict]) -> list[dict]:
    if not saved:
        return []
    out = []
    for m in saved.get("messages", [])[-HISTORY_LIMIT * 2:]:
        if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip():
            out.append({"role": m["role"], "content": m["content"]})
    return out[-HISTORY_LIMIT:]


def _clean_name(s: str) -> str:
    return re.sub(r"[\[\]|\n\r]", "", str(s or "")).strip()[:30] or "You"


# ── Server ────────────────────────────────────────────────────────────────────

# ── Messages Gizmo starts himself (reminders, alerts) ──────────────────────────

async def _push(uid: str, event: dict) -> None:
    """Send one event to every open page of this user (all their devices)."""
    done = set()
    for (u, _), ws in list(_live_sockets.items()):
        if u == uid and id(ws) not in done and not getattr(ws, "closed", True):
            done.add(id(ws))
            await server._send(ws, event)


async def _deliver(uid: str, text: str, kind: str = "reminder") -> None:
    """Put a message from Gizmo into the user's most recent conversation and push it to every open page.
    It is also parked in `pending_notify` until a page confirms it arrived, so a phone that was asleep still gets it."""
    convs = _list_conversations(uid)
    if convs:
        sid = convs[0]["id"]
        saved = _load_session(uid, sid) or _new_session(sid)
    else:
        sid = "conv_" + secrets.token_hex(8)
        saved = _new_session(sid)
    now = time.time()
    saved["messages"].append({"role": "assistant", "speaker": "gizmo", "kind": kind, "content": text, "ts": now})
    saved["last_active"] = now
    saved["pending_notify"] = (saved.get("pending_notify", []) + [{"ts": now, "content": text, "kind": kind}])[-20:]
    _save_session(uid, sid, saved)
    event = {"type": "notify", "session_id": sid, "content": text, "kind": kind, "ts": now}
    done = set()
    for (u, _), ws in list(_live_sockets.items()):
        if u == uid and id(ws) not in done and not getattr(ws, "closed", True):
            done.add(id(ws))
            await server._send(ws, event)


def _last_active(uid: str) -> float:
    convs = _list_conversations(uid)
    return convs[0]["last_active"] if convs else 0.0


class GizmoServer:

    def __init__(self):
        self._connections: dict[str, object] = {}
        self._conn_counts: dict[str, int] = defaultdict(int)
        self._locks: dict[tuple, asyncio.Lock] = {}
        log("GizmoServer", "initialised")

    async def start(self, host: str = "0.0.0.0", port: int = 10000) -> None:
        auth.init_db()

        @web.middleware
        async def security_headers(request, handler):
            resp = await handler(request)
            resp.headers.setdefault("X-Content-Type-Options", "nosniff")
            resp.headers.setdefault("X-Frame-Options", "DENY")
            resp.headers.setdefault("Referrer-Policy", "same-origin")
            return resp

        app = web.Application(client_max_size=256 * 1024, middlewares=[security_headers])
        here = Path(__file__).parent

        async def handle_index(request):
            p = here / "index.html"
            if p.exists():
                return web.Response(text=p.read_text(encoding="utf-8"), content_type="text/html")
            return web.Response(text="<h1>Gizmo</h1>", content_type="text/html")

        def static_page(filename: str):
            async def handler(request):
                p = here / filename
                if p.exists():
                    return web.Response(text=p.read_text(encoding="utf-8"), content_type="text/html")
                raise web.HTTPNotFound()
            return handler

        async def handle_health(request):
            return web.json_response({"status": "ok"})

        # ── Conversations (REST) ──

        def need_user(request, write=False):
            if write and not auth.origin_ok(request):
                return None, web.json_response({"error": "bad origin"}, status=403)
            user = auth.get_user(request)
            if not user:
                return None, web.json_response({"error": "not signed in"}, status=401)
            return user, None

        async def conv_list(request):
            user, err = need_user(request)
            if err:
                return err
            return web.json_response({"conversations": _list_conversations(user["id"])})

        async def conv_get(request):
            user, err = need_user(request)
            if err:
                return err
            cid = request.match_info["id"]
            d = _load_session(user["id"], cid)
            if not d:
                return web.json_response({"error": "not found"}, status=404)
            if d.pop("pending_notify", None):          # the page is about to show them
                _save_session(user["id"], cid, d)
            return web.json_response({
                "id": cid, "title": _title_of(d),
                "total": len(d.get("messages", [])), "messages": d.get("messages", [])[-150:],
            })

        async def conv_create(request):
            user, err = need_user(request, write=True)
            if err:
                return err
            uid = user["id"]
            if len(_list_conversations(uid)) >= MAX_CONVERSATIONS:
                return web.json_response({"error": "You have too many conversations. Delete some first."}, status=400)
            cid = "conv_" + secrets.token_hex(8)
            saved = _new_session(cid)
            try:                                    # guests asked things he couldn't answer: he opens the chat about it
                items = guests.start_review(uid)
                if items:
                    saved["messages"].append({"role": "assistant", "speaker": "gizmo", "kind": "review",
                                              "content": guests.opener_text(len(items)), "ts": time.time()})
                    saved["guest_review"] = True
            except Exception as e:
                log_error("GizmoServer", "guest review check failed", exc=e)
            _save_session(uid, cid, saved)
            return web.json_response({"id": cid, "title": saved["config"]["title"], "messages": []})

        async def conv_patch(request):
            user, err = need_user(request, write=True)
            if err:
                return err
            cid = request.match_info["id"]
            d = _load_session(user["id"], cid)
            if not d:
                return web.json_response({"error": "not found"}, status=404)
            try:
                body = await request.json()
            except Exception:
                body = {}
            title = re.sub(r"[\n\r]", " ", str(body.get("title") or "")).strip()[:80]
            if title:
                d.setdefault("config", {"kind": "gizmo"})["title"] = title
                _save_session(user["id"], cid, d)
            return web.json_response({"ok": True})

        async def conv_delete(request):
            user, err = need_user(request, write=True)
            if err:
                return err
            cid = request.match_info["id"]
            path = _session_path(user["id"], cid)
            if not path or not os.path.exists(path):
                return web.json_response({"error": "not found"}, status=404)
            os.remove(path)
            return web.json_response({"ok": True})

        # ── WebSocket ──

        async def handle_ws(request):
            if not auth.origin_ok(request):
                return web.Response(status=403, text="bad origin")
            user = auth.get_user(request)
            if not user:
                return web.Response(status=401, text="not signed in")
            uid = user["id"]
            if self._conn_counts[uid] >= MAX_CONNS_PER_USER:
                return web.Response(status=429, text="too many connections")

            ws = web.WebSocketResponse(heartbeat=15.0, max_msg_size=MAX_WS_BYTES)
            await ws.prepare(request)
            server_sid = f"sess_{id(ws):016x}"
            self._connections[server_sid] = ws
            self._conn_counts[uid] += 1
            log_event("GizmoServer", "CONNECTION_OPENED", session=server_sid[:8], user=uid)
            try:
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        await self._handle_message(ws, server_sid, user, msg.data)
                    elif msg.type == WSMsgType.ERROR:
                        log_error("GizmoServer", f"ws error: {ws.exception()}", exc=None)
            finally:
                self._connections.pop(server_sid, None)
                self._conn_counts[uid] = max(0, self._conn_counts[uid] - 1)
                client_sid = _server_to_client_sid.pop(server_sid, None)
                if client_sid and _live_sockets.get((uid, client_sid)) is ws:
                    _live_sockets.pop((uid, client_sid), None)
                try:
                    from core.agent_simple import agent_simple
                    agent_simple.end_session(_agent_sid(uid, client_sid or server_sid))
                except Exception:
                    pass
                log_event("GizmoServer", "CONNECTION_CLOSED", session=server_sid[:8], user=uid)
            return ws

        app.router.add_get   ("/",                      handle_index)
        app.router.add_get   ("/terms",                 static_page("terms.html"))
        app.router.add_get   ("/privacy",               static_page("privacy.html"))
        app.router.add_get   ("/health",                handle_health)
        app.router.add_get   ("/api/conversations",     conv_list)
        app.router.add_post  ("/api/conversations",     conv_create)
        app.router.add_get   ("/api/conversations/{id}", conv_get)
        app.router.add_patch ("/api/conversations/{id}", conv_patch)
        app.router.add_delete("/api/conversations/{id}", conv_delete)
        app.router.add_get   ("/ws",                    handle_ws)
        auth.register_routes(app)
        guests.register_routes(app, here)
        scheduler.register_routes(app)
        billing.register_routes(app)
        if personality:
            personality.register_routes(app, push=_push)

        log_event("GizmoServer", "STARTING", host=host, port=port)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, host, port).start()
        log_event("GizmoServer", "LISTENING", host=host, port=port)
        if os.getenv("SCHEDULER", "1") != "0":
            self._scheduler = scheduler.Scheduler(_deliver, _last_active)
            self._scheduler_task = asyncio.create_task(self._scheduler.run())
        await asyncio.Future()

    # ── Message routing ───────────────────────────────────────────────────────

    async def _handle_message(self, websocket, server_sid: str, user: dict, raw_msg: str) -> None:
        uid = user["id"]
        if not auth.session_alive(user["token_hash"]):
            await websocket.close(code=4401, message=b"session ended")
            return
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            await self._send(websocket, {"type": "error", "message": "invalid JSON"})
            return
        if not isinstance(msg, dict):
            return

        msg_type = msg.get("type", "message")
        sid = _safe_sid(msg.get("session_id") or "") or server_sid
        _live_sockets[(uid, sid)] = websocket
        _server_to_client_sid[server_sid] = sid

        if msg_type == "ping":
            await self._send(websocket, {"type": "pong"})
        elif msg_type == "message":
            await self._handle_chat_message(websocket, user, sid, msg)
        elif msg_type == "check_unsent":
            await self._handle_check_unsent(websocket, user, sid)
        elif msg_type == "feedback":
            await self._handle_feedback(websocket, user, sid, msg)
        elif msg_type == "notify_ack":
            saved = _load_session(uid, sid)
            try:
                ts = float(msg.get("ts"))
            except (TypeError, ValueError):
                return
            if saved and saved.get("pending_notify"):
                saved["pending_notify"] = [n for n in saved["pending_notify"] if abs(float(n.get("ts", 0)) - ts) > 0.001]
                _save_session(uid, sid, saved)
        elif msg_type == "received":
            saved = _load_session(uid, sid)
            if saved:
                saved.pop("pending_response", None)
                saved.pop("pending_response_ts", None)
                _save_session(uid, sid, saved)
        else:
            log_event("GizmoServer", "MSG_TYPE_IGNORED", type=msg_type, session=sid[:8])

    # ── Chat ──────────────────────────────────────────────────────────────────

    async def _handle_chat_message(self, websocket, user: dict, session_id: str, msg: dict) -> None:
        uid     = user["id"]
        context = msg.get("context") if isinstance(msg.get("context"), dict) else {}
        raw     = msg.get("content", "")
        content = raw.strip() if isinstance(raw, str) else ""

        saved = _load_session(uid, session_id)
        if not saved:
            await self._send(websocket, {"type": "error", "message": "conversation not found"})
            return
        if not content:
            return
        if len(content) > MAX_MESSAGE_LEN:
            await self._send(websocket, {"type": "error", "message": "message too long"})
            return
        if _is_duplicate(uid, session_id, content):
            return

        lock = self._locks.setdefault((uid, session_id), asyncio.Lock())
        if lock.locked():
            await self._send(websocket, {"type": "error", "message": "Still working on your last message."})
            return
        async with lock:
            gate = auth.consume_message(uid)
            if not gate["ok"]:
                await self._send(websocket, {"type": "error", "code": gate["code"], "message": gate["message"]})
                return
            usage = {"used": gate["used"], "limit": gate["limit"], "resets_at": gate.get("resets_at")}
            tz = str(context.get("timezone") or "")[:64]
            await self._gizmo_turn(websocket, user, session_id, saved, content, usage, tz)

    async def _gizmo_turn(self, websocket, user: dict, session_id: str, saved: dict, content: str,
                          usage: dict, tz: str = "") -> None:
        uid = user["id"]
        name = _clean_name(user.get("handle") or "You")
        context = {"user_name": name, "effects": []}       # effects: things the agent did that the pages should hear about
        if tz:
            context["timezone"] = tz
        log_event("GizmoServer", "MESSAGE_RECEIVED", session=session_id[:8], user=uid,
                  words=len(content.split()))

        history = _history_from_saved(saved)
        if saved.get("guest_review"):
            context["guest_review"] = True
        why = saved.pop("awaiting_why", None)       # consumed by this message, or expired
        if why and time.time() - why.get("asked_at", 0) < WHY_TTL:
            context["why"] = {**{k: why[k] for k in ("reply_ts", "user_text", "reply_text")}, "answer": content}
        now = time.time()
        saved["last_active"] = now
        saved["pipeline_running"] = True
        saved["messages"].append({"role": "user", "speaker": name, "content": content, "ts": now})
        _save_session(uid, session_id, saved)

        await asyncio.sleep(THINKING_DELAY)
        await self._send(websocket, {"type": "thinking"})

        try:
            response = await self._run_agent(content, uid, session_id, context, history)
        except Exception as e:
            log_error("GizmoServer", "agent failed", exc=e)
            auth.refund_message(uid)
            saved = _load_session(uid, session_id) or saved
            saved.pop("pipeline_running", None)
            _save_session(uid, session_id, saved)
            await self._send(websocket, {"type": "error", "message": f"{type(e).__name__}: {e}"})
            return

        saved = _load_session(uid, session_id) or saved
        saved.pop("pipeline_running", None)
        saved["last_active"] = time.time()
        reply_ts = time.time()
        saved["messages"].append({"role": "assistant", "speaker": "gizmo", "content": response, "ts": reply_ts})
        saved["pending_response"]    = response
        saved["pending_response_ts"] = reply_ts
        _save_session(uid, session_id, saved)

        live_ws = _live_sockets.get((uid, session_id), websocket)
        await self._stream(live_ws, response)
        await self._send(live_ws, {"type": "done", "session_id": session_id, "usage": usage, "ts": reply_ts})
        for ev in context.get("effects") or []:             # a personality suggestion waiting for a tap
            await _push(uid, ev)
        log_event("GizmoServer", "RESPONSE_SENT", session=session_id[:8], user=uid, words=len(response.split()))

    async def _handle_feedback(self, websocket, user: dict, session_id: str, msg: dict) -> None:
        """Thumbs up/down on one of Gizmo's replies. Saved on the message and handed to the agent to learn from."""
        uid = user["id"]
        try:
            value = int(msg.get("value", 0))
            ts = float(msg.get("ts"))
        except (TypeError, ValueError):
            return
        if value not in (-1, 0, 1):
            return
        saved = _load_session(uid, session_id)
        if not saved:
            return
        msgs = saved.get("messages", [])
        idx = next((i for i, m in enumerate(msgs)
                    if m.get("role") == "assistant" and abs(float(m.get("ts") or 0) - ts) < 0.001), None)
        if idx is None:
            return
        was = msgs[idx].get("feedback", 0)
        if value:
            msgs[idx]["feedback"] = value
        else:
            msgs[idx].pop("feedback", None)
        user_text = next((m.get("content", "") for m in reversed(msgs[:idx]) if m.get("role") == "user"), "")

        # A thumbs-down: ask what was off (once per reply), unless he is busy answering something.
        asked = False
        lock = self._locks.get((uid, session_id))
        if value < 0 and was >= 0 and ts not in saved.get("why_asked", []) \
                and not saved.get("pipeline_running") and not (lock and lock.locked()):
            question = WHY_QUESTIONS[int(ts) % len(WHY_QUESTIONS)]
            now = time.time()
            saved["awaiting_why"] = {"reply_ts": ts, "user_text": user_text[:1500],
                                     "reply_text": msgs[idx].get("content", "")[:3000], "asked_at": now}
            saved["why_asked"] = (saved.get("why_asked", []) + [ts])[-50:]
            msgs.append({"role": "assistant", "speaker": "gizmo", "kind": "why", "content": question, "ts": now})
            saved["last_active"] = now
            asked = True
        elif value >= 0 and (saved.get("awaiting_why") or {}).get("reply_ts") == ts:
            saved.pop("awaiting_why", None)      # they took the thumbs-down back
        _save_session(uid, session_id, saved)
        if asked:
            await self._stream(websocket, question)
            await self._send(websocket, {"type": "done", "session_id": session_id})
        try:
            from core.agent_simple import agent_simple
            await agent_simple.feedback(
                context={"user_id": uid, "user_dir": auth.user_dir(uid),
                         "user_name": _clean_name(user.get("handle") or "You")},
                session_id=_agent_sid(uid, session_id), user_text=user_text,
                reply_text=msgs[idx].get("content", ""), rating=value, reply_ts=ts, asked_why=asked)
            log_event("GizmoServer", "FEEDBACK", session=session_id[:8], user=uid, value=value)
        except Exception as e:
            log_error("GizmoServer", "feedback failed", exc=e)

    async def _handle_check_unsent(self, websocket, user: dict, session_id: str) -> None:
        """Deliver a response the client missed, or re-run an unanswered message."""
        uid   = user["id"]
        saved = _load_session(uid, session_id)
        if not saved:
            return

        for n in saved.get("pending_notify") or []:       # reminders that fired while the page was away
            await self._send(websocket, {"type": "notify", "session_id": session_id, "content": n.get("content", ""),
                                         "kind": n.get("kind", "reminder"), "ts": n.get("ts")})

        pending = (saved.get("pending_response") or "").strip()
        if pending:
            await self._stream(websocket, pending)
            last = (saved.get("messages") or [{}])[-1]
            await self._send(websocket, {"type": "done", "session_id": session_id, "usage": auth.get_usage(uid),
                                         "ts": last.get("ts") if last.get("role") == "assistant" else None})
            return

        messages = saved.get("messages", [])
        if not messages or messages[-1].get("role") != "user":
            return
        last_text = messages[-1].get("content", "")
        if not last_text:
            return

        lock = self._locks.setdefault((uid, session_id), asyncio.Lock())
        if lock.locked():
            return
        async with lock:
            log_event("GizmoServer", "RESENDING_UNSENT", session=session_id[:8], user=uid)
            await self._send(websocket, {"type": "thinking"})
            history = [{"role": m["role"], "content": m["content"]} for m in messages[:-1][-HISTORY_LIMIT:]
                       if m.get("role") in ("user", "assistant")]
            try:
                response = await self._run_agent(last_text, uid, session_id,
                                                 {"user_name": _clean_name(user.get("handle") or "You")}, history)
            except Exception as e:
                log_error("GizmoServer", "resend failed", exc=e)
                return
            if not response:
                return

            saved = _load_session(uid, session_id) or saved
            saved["messages"].append({"role": "assistant", "speaker": "gizmo", "content": response, "ts": time.time()})
            saved["last_active"] = time.time()
            saved.pop("pipeline_running", None)
            _save_session(uid, session_id, saved)
            await self._stream(websocket, response)
            await self._send(websocket, {"type": "done", "session_id": session_id, "usage": auth.get_usage(uid)})

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _run_agent(self, message: str, user_id: str, session_id: str, context: dict, history: list) -> str:
        from core.agent_simple import agent_simple
        agent_sid = _agent_sid(user_id, session_id)
        context = {**context, "user_id": user_id, "user_dir": auth.user_dir(user_id),
                   "session_id": agent_sid, "client_session_id": session_id}
        parts = []
        async for chunk in agent_simple.respond(user_message=message, history=history,
                                                session_id=agent_sid, context=context):
            parts.append(chunk)
        return "".join(parts)

    async def _stream(self, websocket, text: str) -> None:
        for i in range(0, len(text), CHUNK_SIZE):
            await self._send(websocket, {"type": "chunk", "content": text[i:i + CHUNK_SIZE]})
            await asyncio.sleep(0)

    async def _send(self, websocket, data: dict) -> None:
        try:
            await websocket.send_str(json.dumps(data))
        except Exception:
            pass


server = GizmoServer()


async def main():
    await server.start(host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "10000")))


if __name__ == "__main__":
    asyncio.run(main())

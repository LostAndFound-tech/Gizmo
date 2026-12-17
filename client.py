"""
client.py
Terminal client for texting Gizmo.

Gizmo now has accounts, so the client signs in first and sends the session cookie
with the WebSocket request. Credentials come from --email plus a password prompt,
or from the GIZMO_EMAIL / GIZMO_PASSWORD environment variables.

Usage:
    python client.py --email you@example.com                       # local server on :10000
    python client.py --host wss://your-app.onrender.com/ws --email you@example.com
    python client.py --email you@example.com --list                # show your conversations
    python client.py --email you@example.com --conv conv_ab12...   # open a character or world conversation
    python client.py --email you@example.com --new                 # fresh Gizmo session

In a character or world conversation:
    *waves*             something you do (never read as speech)
    (be suspicious)     a hint only the story sees; characters don't discuss it

Without --conv, you get a Gizmo session named after your email, so history resumes between runs.
"""

import argparse
import asyncio
import datetime
import getpass
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from urllib.parse import urlparse

WS_HOST = "ws://localhost:10000/ws"
COOKIE = "gizmo_auth"


def local_tz() -> str:
    try:
        from tzlocal import get_localzone
        return str(get_localzone())
    except Exception:
        return datetime.datetime.now().astimezone().tzname() or "UTC"


# ── HTTP (standard library only) ──────────────────────────────────────────────

def http_base(ws_url: str) -> str:
    u = urlparse(ws_url)
    return f"{'https' if u.scheme == 'wss' else 'http'}://{u.netloc}"


def request(base: str, path: str, body=None, token: str = ""):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Cookie"] = f"{COOKIE}={token}"
    req = urllib.request.Request(base + path, data=data, headers=headers,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read() or b"{}"), r.headers
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read() or b"{}")
        except Exception:
            payload = {}
        return e.code, payload, e.headers


def login(base: str, email: str, password: str) -> str:
    status, data, headers = request(base, "/auth/login", {"email": email, "password": password})
    if status != 200:
        sys.exit(f"Sign-in failed: {data.get('error', status)}")
    for line in headers.get_all("Set-Cookie") or []:
        m = re.match(rf"{COOKIE}=([^;]+)", line)
        if m:
            return m.group(1)
    sys.exit("Signed in, but the server didn't send a session cookie.")


def list_conversations(base: str, token: str) -> None:
    status, data, _ = request(base, "/api/conversations", token=token)
    if status != 200:
        sys.exit(f"Could not list conversations: {data.get('error', status)}")
    rows = data.get("conversations", [])
    if not rows:
        print("No conversations yet. Start one from the web app (Explore or New).")
    for c in rows:
        cast = f" · {', '.join(c['cast'])}" if c.get("cast") else ""
        print(f"{c['id']}  [{c['kind']}]  {c['title']}{cast}  ({c['count']} messages)")


# ── Chat ──────────────────────────────────────────────────────────────────────

def ws_headers(websockets, token: str) -> dict:
    """websockets 14+ calls this additional_headers; older versions call it extra_headers."""
    major = int(websockets.__version__.split(".")[0])
    key = "additional_headers" if major >= 14 else "extra_headers"
    return {key: {"Cookie": f"{COOKIE}={token}"}}


def show_beat(msg: dict) -> None:
    kind, who, text = msg.get("kind"), msg.get("speaker", ""), msg.get("content", "")
    if kind == "narration":
        print(f"\n  {text}")
    elif kind == "action":
        print(f"\n  *{who} {text}*")
    else:
        print(f"\n{who}: {text}")


async def chat(host: str, token: str, session_id: str):
    try:
        import websockets
    except ImportError:
        print("pip install websockets")
        sys.exit(1)

    tz = local_tz()

    print(f"\nConnecting to Gizmo at {host}...")
    print(f"Session: {session_id[:16]}")
    print("Type your message and press Enter. Ctrl+C to exit.\n")

    try:
        conn = websockets.connect(host, ping_interval=20, **ws_headers(websockets, token))
        ws = await conn.__aenter__()
    except websockets.exceptions.InvalidHandshake as e:
        print(f"The server refused the connection ({e}). Is your sign-in still valid?")
        return

    try:
        print("Connected.\n")
        while True:
            try:
                message = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: input("you: ")
                )
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if not message.strip():
                continue

            await ws.send(json.dumps({
                "type":       "message",
                "content":    message,
                "session_id": session_id,
                "context":    {"timezone": tz},
            }))

            started = False          # print "gizmo: " once, when a Gizmo chunk arrives
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    t = msg.get("type")

                    if t == "chunk":
                        if not started:
                            print("gizmo: ", end="", flush=True)
                            started = True
                        print(msg.get("content", ""), end="", flush=True)

                    elif t == "beat":
                        show_beat(msg)

                    elif t == "stage":
                        print(f"  ({msg.get('label')})", flush=True)

                    elif t == "done":
                        world = msg.get("world")
                        usage = msg.get("usage")
                        if world:
                            here = ", ".join(world.get("present", [])) or "nobody else"
                            print(f"\n[{world.get('time')} · {world.get('place')} · here: {here}]")
                        if usage:
                            print(f"[{usage.get('used')}/{usage.get('limit')} messages today]")
                        print()
                        if started:
                            # Gizmo chats keep the last reply until the client confirms it arrived.
                            await ws.send(json.dumps({"type": "received", "session_id": session_id}))
                        break

                    elif t == "error":
                        print(f"\n[error: {msg.get('message')}]\n")
                        break

                    # "thinking" / "pong" / anything else: ignore
                else:
                    print("\n[connection closed by server]")
                    break
            except websockets.ConnectionClosed:
                print("\n[connection lost]")
                break
    finally:
        await conn.__aexit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description="Text Gizmo")
    parser.add_argument("--host", default=WS_HOST, help="WebSocket URL (include /ws)")
    parser.add_argument("--email", default=os.getenv("GIZMO_EMAIL", ""), help="Account email")
    parser.add_argument("--session", default="", help="Explicit session ID")
    parser.add_argument("--conv", default="", help="Open an existing conversation by id")
    parser.add_argument("--list", action="store_true", help="List your conversations and exit")
    parser.add_argument("--new", action="store_true", help="Start a fresh Gizmo session")
    args = parser.parse_args()

    email = args.email or input("Email: ").strip()
    password = os.getenv("GIZMO_PASSWORD") or getpass.getpass("Password: ")
    base = http_base(args.host)
    try:
        token = login(base, email, password)
        if args.list:
            list_conversations(base, token)
            return
    except OSError as e:
        sys.exit(f"Couldn't reach {base}: {e}")

    if args.conv or args.session:
        session_id = args.conv or args.session
    elif args.new:
        session_id = f"local-{uuid.uuid4().hex[:12]}"
    else:
        session_id = "local-" + re.sub(r"[^a-z0-9]+", "-", email.split("@")[0].lower()).strip("-")[:30]

    try:
        asyncio.run(chat(args.host, token, session_id))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print(f"Couldn't connect to {args.host}: {e}")


if __name__ == "__main__":
    main()

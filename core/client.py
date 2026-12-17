"""
client.py
Terminal client for texting Gizmo.

Usage:
    python client.py --name jess
    python client.py --name jess --host wss://your-app.onrender.com/ws
    python client.py --name jess --session local-jess-20261019-210000   # resume a session

Every run starts a NEW session. Commands:
    /new    end this conversation (Gizmo writes her notes), start a fresh one
    /quit   end this conversation and exit (Ctrl+C does the same)
"""

import argparse
import asyncio
import datetime
import json
import sys
import threading

WS_HOST = "ws://localhost:10000/ws"
REFLECT_TIMEOUT = 180   # seconds to wait for Gizmo to finish her notes


def local_tz() -> str:
    try:
        from tzlocal import get_localzone
        return str(get_localzone())
    except Exception:
        return datetime.datetime.now().astimezone().tzname() or "UTC"


def new_session_id(name: str) -> str:
    return f"local-{name or 'anon'}-{datetime.datetime.now():%Y%m%d-%H%M%S}"


def async_input(prompt: str) -> "asyncio.Future[str]":
    """input() on a daemon thread, so Ctrl+C can't leave the process hanging on it."""
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    def _run():
        try:
            line = input(prompt)
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(line))
        except BaseException as e:
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_exception(e))

    threading.Thread(target=_run, daemon=True).start()
    return fut


async def end_session(ws, session_id: str, name: str) -> None:
    import websockets
    await ws.send(json.dumps({
        "type": "end_session",
        "session_id": session_id,
        "context": {"current_host": name},
    }))
    print("(Gizmo is writing her notes...)", flush=True)
    try:
        async with asyncio.timeout(REFLECT_TIMEOUT):
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "session_ended":
                    names = msg.get("reflected") or []
                    if not msg.get("ok", True):
                        print("(notes failed; check the server log)\n")
                    elif names:
                        print(f"(notes updated for: {', '.join(names)})\n")
                    else:
                        print("(nothing new to write down)\n")
                    return
                if t == "error":
                    print(f"[error: {msg.get('message')}]\n")
                    return
    except asyncio.TimeoutError:
        print("(timed out waiting for notes)\n")
    except websockets.ConnectionClosed:
        print("(connection lost before notes finished)\n")


async def chat(host: str, name: str, session_id: str):
    try:
        import websockets
    except ImportError:
        print("pip install websockets")
        sys.exit(1)

    name = name.strip().lower()
    tz = local_tz()

    print(f"\nConnecting to Gizmo at {host}...")
    print(f"Session: {session_id} | Identity: {name or 'unset'}")
    print("Commands: /new  /quit   (Ctrl+C also ends the conversation)\n")

    async with websockets.connect(host, ping_interval=20) as ws:
        print("Connected.\n")

        while True:
            try:
                message = await async_input(f"{name or 'you'}: ")
            except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                print()
                await end_session(ws, session_id, name)
                print("Bye.")
                return

            message = message.strip()
            if not message:
                continue

            if message.lower() in ("/quit", "/exit"):
                await end_session(ws, session_id, name)
                print("Bye.")
                return

            if message.lower() == "/new":
                await end_session(ws, session_id, name)
                session_id = new_session_id(name)
                print(f"New session: {session_id}\n")
                continue

            context = {"timezone": tz}
            if name:
                context["current_host"] = name
                context["fronters"] = [name]

            await ws.send(json.dumps({
                "type":       "message",
                "content":    message,
                "session_id": session_id,
                "context":    context,
            }))

            print("gizmo: ", end="", flush=True)
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    t = msg.get("type")

                    if t == "chunk":
                        print(msg.get("content", ""), end="", flush=True)
                    elif t == "done":
                        print("\n")
                        break
                    elif t == "error":
                        print(f"\n[error: {msg.get('message')}]\n")
                        break
                    # "thinking" / "pong" / anything else: ignore
                else:
                    print("\n[connection closed by server]")
                    return
            except websockets.ConnectionClosed:
                print("\n[connection lost]")
                return


def main():
    parser = argparse.ArgumentParser(description="Text Gizmo")
    parser.add_argument("--host", default=WS_HOST, help="WebSocket URL (include /ws)")
    parser.add_argument("--name", default="", help="Your name / current fronter")
    parser.add_argument("--session", default="", help="Resume an explicit session ID")
    args = parser.parse_args()

    session_id = args.session or new_session_id(args.name.strip().lower())

    try:
        asyncio.run(chat(args.host, args.name, session_id))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print(f"Couldn't connect to {args.host}: {e}")


if __name__ == "__main__":
    main()

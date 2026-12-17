"""
core/reflection.py
After a conversation, Gizmo writes notes for itself and merges them into the
speaker's profile (core/profiles.py).

    done = await reflect_session(saved_session_dict)   # {host: messages_reflected_up_to}

The caller (server) stores `done` in the session as "reflected_upto", so ending
the same session twice only reflects on what's new.
"""

import copy
import json
import re
from datetime import datetime

from core.llm import llm
from core.log import log_event, log_error
from core.profiles import (
    MAX_RECENT, PROTECTED, new_profile, profile_key, profiles, _merge_defaults,
)

MIN_USER_MESSAGES = 2      # skip hosts who barely spoke
MAX_TRANSCRIPT_CHARS = 24000

SYSTEM = (
    "You are Gizmo. After each conversation you write private notes to yourself and keep a "
    "profile of the person you spoke with up to date. You are accurate and conservative: you "
    "record what was actually said or clearly shown, never guesses."
)


# ── JSON helpers ──────────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")
    return obj


def _conform(new, old):
    """
    Coerce the model's output into the shape of `old`.
    Keys come from `old` (invented keys are dropped); a missing or wrong-typed
    value falls back to the old value, so one model glitch can't wipe a field.
    """
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return copy.deepcopy(old)
        return {k: _conform(new.get(k, old[k]), old[k]) for k in old}
    if isinstance(old, list):
        if not isinstance(new, list):
            return copy.deepcopy(old)
        seen, out = set(), []
        for x in new:
            s = x.strip() if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out
    if isinstance(old, str):
        return new.strip() if isinstance(new, str) else old
    return old


def _restore(merged: dict, old: dict, path: tuple) -> None:
    m, o = merged, old
    for k in path[:-1]:
        m, o = m.get(k), o.get(k)
        if not isinstance(m, dict) or not isinstance(o, dict):
            return
    if path[-1] in o:
        m[path[-1]] = copy.deepcopy(o[path[-1]])


# ── Reflection ────────────────────────────────────────────────────────────────

def _transcript(msgs: list[dict]) -> str:
    lines = []
    for m in msgs:
        who = "Gizmo" if m.get("role") == "assistant" else (m.get("speaker") or "user").title()
        lines.append(f"{who}: {m.get('content', '')}")
    text = "\n".join(lines)
    return text[-MAX_TRANSCRIPT_CHARS:]


def _prompt(name: str, current: dict, transcript: str) -> str:
    return (
        f"You just finished a conversation with {name}.\n\n"
        f"CURRENT PROFILE (your notes before this conversation):\n"
        f"{json.dumps(current, indent=1, ensure_ascii=False)}\n\n"
        f"CONVERSATION:\n{transcript}\n\n"
        "Update the profile using what happened in the conversation.\n"
        "Rules:\n"
        "- Keep everything already in the profile unless the conversation clearly contradicts or replaces it.\n"
        "- Merge new information in without duplicating entries. List entries are short: a few words to one sentence.\n"
        "- Strings (like \"What I Know\") are short paragraphs: rewrite them to fold in new facts, staying concise.\n"
        f"- Only record what {name} actually said or did. No guesses, no invented details.\n"
        f"- Other people in the conversation are context; only record things about {name}.\n"
        "- Do not change \"recent conversations\"; leave it exactly as it is.\n"
        "- Keep exactly the same keys and structure. Do not add or remove keys.\n\n"
        "Reply with ONLY a JSON object, no commentary, shaped like:\n"
        "{\"profile\": <the complete updated profile>, "
        "\"session_summary\": \"<one or two sentences on what this conversation covered>\"}"
    )


async def _reflect_one(name: str, msgs: list[dict]) -> bool:
    key = profile_key(name)
    template = new_profile(key)
    current = _merge_defaults(copy.deepcopy(profiles.get().get(key, {})), template)

    raw = await llm.generate(
        [{"role": "user", "content": _prompt(key, current, _transcript(msgs))}],
        system_prompt=SYSTEM,
        max_new_tokens=2048,
        temperature=0.2,
    )
    if not raw.strip():
        log_error("Reflection", f"empty model output for {key}", exc=None)
        return False

    try:
        obj = _extract_json(raw)
        model_profile = obj.get("profile", obj)
        if not isinstance(model_profile, dict):
            raise ValueError("'profile' is not an object")
    except Exception as e:
        log_error("Reflection", f"could not parse model output for {key}", exc=e)
        return False

    summary = obj.get("session_summary")
    summary = summary.strip() if isinstance(summary, str) else ""
    today = datetime.now().strftime("%Y-%m-%d")

    def _apply(s: dict) -> None:
        # Re-read inside the lock so hand edits made during the LLM call aren't lost
        old = _merge_defaults(copy.deepcopy(s.get(key, {})), template)
        merged = _conform(model_profile, old)
        for path in PROTECTED:
            _restore(merged, old, path)
        if summary:
            merged["recent conversations"] = old["recent conversations"] + [f"{today}: {summary}"]
        for k in ("recent conversations", "recent tasks completed", "recent events"):
            merged[k] = merged[k][-MAX_RECENT:]
        s[key] = merged

    await profiles.update(_apply)
    log_event("Reflection", "PROFILE_UPDATED", name=key, messages=len(msgs))
    return True


async def reflect_session(saved: dict) -> dict:
    """Reflect for every host who spoke since their last reflection. Returns {host: upto_index}."""
    messages = saved.get("messages", [])
    done = saved.get("reflected_upto", {})
    results: dict = {}

    for host in [h for h in saved.get("hosts", []) if h]:
        new_msgs = messages[int(done.get(host, 0)):]
        spoke = sum(
            1 for m in new_msgs
            if m.get("role") == "user" and (m.get("speaker") or "").lower() == host.lower()
        )
        if spoke < MIN_USER_MESSAGES:
            continue
        try:
            if await _reflect_one(host, new_msgs):
                results[host] = len(messages)
        except Exception as e:
            log_error("Reflection", f"reflection failed for {host}", exc=e)
    return results

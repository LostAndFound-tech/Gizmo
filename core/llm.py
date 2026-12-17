"""
core/llm.py
Make any LLM call with any system prompt.

    from core.llm import call, call_json, LLMError

    text = await call("Summarize this.", system="You are terse.")
    text = await call(messages=[{"role": "user", "content": "hi"}], system="You are a pirate.",
                      model="anthropic/claude-3.5-sonnet", temperature=0.2, max_tokens=300)
    data = await call_json("List three colors as {\"colors\": [...]}", system="Reply with JSON only.")
    r = await call("hi", full=True)      # -> Result(text, tokens, model)

Environment (all optional per-call overrides exist):
    OPENROUTER_API_KEY or LLM_API_KEY
    LLM_BASE_URL   default https://openrouter.ai/api/v1
    CHAT_MODEL     default deepseek/deepseek-chat
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Optional, Union

import aiohttp


class LLMError(Exception):
    pass


@dataclass
class Result:
    text: str
    tokens: int
    model: str

    def __str__(self) -> str:
        return self.text


async def call(prompt: str = "", *, system: str = "", messages: Optional[list] = None,
               model: Optional[str] = None, max_tokens: int = 800, temperature: float = 0.8,
               base_url: Optional[str] = None, api_key: Optional[str] = None,
               timeout: float = 90, full: bool = False, **extra) -> Union[str, Result]:
    """
    prompt    a single user message (ignored if `messages` is given)
    system    any system prompt
    messages  full chat history [{"role": "user"|"assistant", "content": str}, ...]
    extra     passed straight into the request body (top_p, stop, response_format, ...)
    """
    key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY")
    if not key:
        raise LLMError("No LLM API key configured (set OPENROUTER_API_KEY).")
    base = (base_url or os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
    msgs = list(messages) if messages else [{"role": "user", "content": prompt}]
    if not msgs or not any((m.get("content") or "").strip() for m in msgs):
        raise LLMError("Nothing to send.")
    use_model = model or os.getenv("CHAT_MODEL", "deepseek/deepseek-chat")
    payload = {
        "model": use_model,
        "messages": ([{"role": "system", "content": system}] if system else []) + msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **extra,
    }
    for attempt in (0, 1):
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{base}/chat/completions", json=payload,
                              headers={"Authorization": f"Bearer {key}"},
                              timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                if r.status in (429, 500, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(1.5)
                    continue
                data = await r.json(content_type=None)
                if r.status >= 300:
                    raise LLMError(f"LLM HTTP {r.status}: {str(data)[:300]}")
                text = (data["choices"][0]["message"].get("content") or "").strip()
                tokens = (data.get("usage") or {}).get("total_tokens") or \
                    (len(system) + sum(len(m.get("content", "")) for m in msgs) + len(text)) // 4
                return Result(text, int(tokens), use_model) if full else text
    raise LLMError("LLM request failed")


async def call_json(prompt: str = "", *, retries: int = 1, **kw):
    """Like call(), but parses a JSON reply (tolerates code fences). Retries once on a bad parse."""
    kw.pop("full", None)
    last = ""
    for _ in range(retries + 1):
        last = await call(prompt, **kw)
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", last.strip())
        try:
            return json.loads(s)
        except Exception:
            m = re.search(r"[\[{].*[\]}]", s, re.S)
            if m:
                try:
                    return json.loads(m.group())
                except Exception:
                    pass
    raise LLMError("Model did not return valid JSON: " + last[:200])

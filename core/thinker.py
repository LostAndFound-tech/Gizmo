"""
core/thinker.py
Side-calls that think about a single message.
"""

import time
from typing import Optional

from core.llm import llm
from core.log import log_event

NONE_SENTINEL = "NONE"


class thinker:

    async def ThinkAboutThisKinky(
        self,
        user_message: str,
        ctx: Optional[dict] = None,
        session_id: str = "",
    ) -> str:
        """Returns bullet points of sensitive info revealed in the message, or "" if none."""
        t_start = time.monotonic()
        ctx = ctx or {}
        host = ctx.get("current_host") or "someone"
        log_event("Thinker", "STARTING", session=session_id[:8], preview=user_message[:60])

        # messages must be a list of {"role", "content"} dicts — never bare strings
        result = await llm.generate(
            [{"role": "user", "content": user_message}],
            system_prompt=(
                f"You are reading a message from {host}. "
                "List each kink the user revealed in this message "
                f"as a bullet point. If there is none, reply with exactly: {NONE_SENTINEL}"
            ),
            max_new_tokens=256,
            temperature=0.1,
        )

        result = result.strip()
        print("OOOO, kinky!")
        print(result)
        log_event("Thinker", "COMPLETE", session=session_id[:8],
                  found=result not in ("", NONE_SENTINEL),
                  duration_ms=round((time.monotonic() - t_start) * 1000))

        # "" here means the call failed (see [LLM] lines in the terminal), not "nothing found"
        if result == NONE_SENTINEL:
            return ""
        return result


Thinker = thinker()
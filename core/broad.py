"""Is this question too broad to answer well?

"Tell me about Ember" when Gizmo has thirty notes on Ember asks for nothing in particular. Reciting thirty notes is
the wrong answer; the right one is "I know a lot about Ember. Can you be more specific?" and a few angles to pick from.

This module only decides *whether* a question is that kind. It is pure (no database, no model call) so the owner's
chat and the guest view share one definition. A question counts as broad when BOTH are true:
    1. there is a lot on file about what it names (more than `threshold` notes), and
    2. it asks for no particular part of it: once the filler words ("tell me about"), the names and the group words
       ("the kids", "the system") are taken out, nothing is left.
"Tell me about Ember's clothes" keeps the word "clothes", so it is specific. "Who is in the system?" asks for a list,
not a recital, so it is never broad.
"""
from __future__ import annotations

import os
import re
from typing import Iterable, Optional

THRESHOLD = int(os.getenv("BROAD_NOTES", "10"))

_FILLER = set("""
tell me about what who whats whos know knows everything anything all you can could do does did is are was were be been
the a an of on in to for and or please more info information describe explain give summary summarize overview go over
share say little bit his her their them they he she it its this that those these there here some any tons lot lots
hi hello hey so ok okay can like just how would will should want wanna need curious wondering wonder i im my our your
us we with from as at by if then also too really very much many
""".split())

# words that name a group rather than ask about a part of it
_GROUPISH = set("""
system systems headmate headmates alter alters fictive fictives everyone everybody people person persons family
kid kids child children son sons daughter daughters partner spouse wife husband girlfriend boyfriend
parent parents mom mother dad father sibling siblings brother brothers sister sisters friend friends
pet pets dog dogs cat cats coworker coworkers colleague colleagues boss manager inside outside external
""".split())

_LIST_SHAPED = re.compile(r"^\W*(?:who|which|list|name)\b", re.I)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def is_list_question(question: str) -> bool:
    """'Who is in the system?' wants names, not a recital. Never treated as too broad."""
    return bool(_LIST_SHAPED.match(question or ""))


def asks_for_nothing_in_particular(question: str, names: Iterable[str] = ()) -> bool:
    skip = set(_FILLER) | set(_GROUPISH)
    for n in names:
        skip.update(words(n))
    return not [w for w in words(question) if w not in skip and len(w) > 2]


def group_label(question: str) -> Optional[str]:
    """The group the question is about, in the user's own words ('the kids', 'the system'), if it names one."""
    toks = words(question)
    for w in toks:
        if w in ("system", "systems", "headmate", "headmates", "alter", "alters", "fictive", "fictives"):
            return "the system"
        if w in ("everyone", "everybody", "everything"):
            return "everyone"
    for w in toks:
        if w in _GROUPISH:
            return f"the {w}" if w.endswith("s") else f"your {w}"
    return None


_INFO_REQUEST = re.compile(r"\b(?:tell me|what do you|what can you|what would you|what(?:'s| is| are)|who(?:'s| is| are)|describe|"
                           r"explain|summar\w+|about|everything|anything|know of|go over|overview|fill me in)\b|\?\s*$", re.I)


def is_info_request(text: str) -> bool:
    """'Tell me about Jess' asks for information. 'This is Jess' or 'Jess says hi' does not."""
    return bool(_INFO_REQUEST.search(text or ""))


def is_broad(question: str, names: Iterable[str], note_count: int, threshold: Optional[int] = None,
             require_request: bool = False) -> bool:
    """require_request: the owner chats about everything, so only an actual request for information counts;
    a guest's every message is a question, so guests don't need it."""
    names = list(names)
    if is_list_question(question) or (require_request and not is_info_request(question)):
        return False
    if note_count <= (THRESHOLD if threshold is None else threshold):
        return False
    return asks_for_nothing_in_particular(question, names)


BROAD_INSTRUCTION = """BROAD QUESTION. The guest asked about {topic} without asking for anything in particular, and you have {n} notes on it. Don't recite them. Reply in one or two short sentences, in your own words, along the lines of "I know a lot about {topic}. Can you be more specific?" and then offer three or four angles they could pick from (for example who they are, what they're like, their relationships, what they like, things that have happened), naming only angles you actually have notes on. State no facts yet beyond the angles. Don't add an [UNKNOWN] line for this."""

BROAD_INSTRUCTION_OWNER = """BROAD QUESTION. {user_name} asked about {topic} without asking for anything in particular, and you have {n} notes on it. Don't recite them. Say in your own words something like "I know a lot about {topic}. Can you be more specific?" and offer three or four angles to pick from (naming only angles you actually have notes on). State no facts yet beyond the angles."""

"""Query rewriting and sub-query decomposition (chapter 7.4)."""

from __future__ import annotations

import json
import re

from llm import ROUTER_MODEL, chat

REWRITE = """\
Rewrite the user's latest question so it can be searched on its own.
- Replace pronouns and vague references ("they", "that year", "the other one") with
  the names and years they refer to in the conversation.
- Expand abbreviations ("rev" -> "revenue", "Q4" -> "fourth quarter").
- Do not add anything the user did not ask for.
Return only the rewritten question.

Conversation so far:
{history}

Latest question: {question}"""


def rewrite_query(question, history=None, model=ROUTER_MODEL, usage=None) -> str:
    turns = "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in (history or [])[-3:]) or "(none)"
    return chat(REWRITE.format(history=turns, question=question), model, usage).strip()


DECOMPOSE = """\
Split the question into the smallest set of self-contained sub-questions, one per fact
that has to be looked up. Each sub-question must name its company, year, or document,
so it can be searched on its own. Leave arithmetic out; it is done after the lookups.
If the question asks for a single fact, return it unchanged as a one-item list.
Return a JSON list of strings only.

Question: {question}"""

DECOMPOSE_NO_DOCS = """\
Split the question into the smallest set of self-contained sub-questions, one per fact
that has to be looked up. Each sub-question must name its company and year, so it can be
searched on its own, but must not name a document, filing, or where to search.
Leave arithmetic out; it is done after the lookups.
If the question asks for a single fact, return it unchanged as a one-item list.
Return a JSON list of strings only.

Question: {question}"""


def decompose_query(question, model=ROUTER_MODEL, usage=None, prompt=DECOMPOSE) -> list[str]:
    text = chat(prompt.format(question=question), model, usage)
    try:
        parts = json.loads(re.search(r"\[.*\]", text, re.DOTALL).group())
        return [p for p in parts if isinstance(p, str) and p.strip()] or [question]
    except (AttributeError, json.JSONDecodeError):
        return [question]

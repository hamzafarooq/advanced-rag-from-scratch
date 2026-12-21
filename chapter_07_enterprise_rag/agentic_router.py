"""The one-shot agentic router (chapter 7.2).

One LLM call reads the question and picks a source: the OpenAI agents guide, the
10-K filings, or the web. The chosen source is searched once and the answer is
generated from what comes back, with citations.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import requests
from qdrant_client import models

import ingest
from llm import ANSWER_MODEL, ROUTER_MODEL, chat

ROUTES = {
    "OPENAI_DOCS": "OpenAI's guide to building agents: what an agent is, models, tools, "
                   "instructions, orchestration patterns, guardrails, human intervention.",
    "10K_FILINGS": "Annual 10-K filings of Uber (fiscal 2021) and Lyft (fiscal 2020-2022): "
                    "revenue, costs, losses, riders, employees, acquisitions, debt, risk factors.",
    "WEB_SEARCH": "Anything else, including current events, prices, and figures more recent "
                  "than the filings.",
}
COLLECTION = {"OPENAI_DOCS": ingest.OPENAI_DOCS, "10K_FILINGS": ingest.FILINGS_10K}
FILINGS = {"Uber": [2021], "Lyft": [2020, 2021, 2022]}

ROUTER_PROMPT = """\
You route questions to the one source most likely to answer them.

Sources:
{sources}

Reply with JSON only: {{"route": "<one source name>", "reason": "<one sentence>"}}

Question: {question}"""


def route_query(question, model=ROUTER_MODEL, usage=None) -> dict:
    sources = "\n".join(f"- {n}: {d}" for n, d in ROUTES.items())
    prompt = ROUTER_PROMPT.format(sources=sources, question=question)
    text = chat(prompt, model, usage) or ""
    start = text.find("{")
    try:
        if start < 0:
            raise json.JSONDecodeError("no JSON object", text, 0)
        decision, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        reason = f"unparseable router output: {text[:80]}"
        return {"route": "WEB_SEARCH", "reason": reason}
    route = None
    if isinstance(decision, dict):
        route = decision.get("route")
    if isinstance(route, str) and route.strip().upper() in ROUTES:
        return {"route": route.strip().upper(),
                "reason": decision.get("reason", "")}
    reason = f"invalid route {route!r}"
    return {"route": "WEB_SEARCH", "reason": reason}


class EmbeddingRouter:
    """The cheap baseline: pick the route whose description is closest to the question."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.names = list(ROUTES)
        self.vectors = encoder.encode([f"search_document: {d}" for d in ROUTES.values()],
                                      normalize_embeddings=True)

    def route(self, question):
        q = self.encoder.encode(f"search_query: {question}", normalize_embeddings=True)
        return {"route": self.names[int(np.argmax(self.vectors @ q))], "reason": "nearest description"}


def search(qdrant, encoder, collection, query, k=6, company=None, fiscal_year=None):
    conditions = []
    if company:
        conditions.append(models.FieldCondition(key="company", match=models.MatchValue(value=company)))
    if fiscal_year:
        conditions.append(models.FieldCondition(key="fiscal_year",
                                                match=models.MatchValue(value=fiscal_year)))
    return qdrant.query_points(collection, query=ingest.embed_query(query, encoder),
                               query_filter=models.Filter(must=conditions) if conditions else None,
                               limit=k).points


def search_web(query, k=5) -> list[dict]:
    key = os.getenv("SERPAPI_KEY")
    if not key:
        return [{"source": "web (disabled: set SERPAPI_KEY)", "page": None, "text": ""}]
    try:
        data = requests.get("https://serpapi.com/search.json",
                            params={"q": query, "api_key": key, "engine": "google"}, timeout=30).json()
    except requests.RequestException as err:
        return [{"source": "web (error)", "page": None, "text": f"Web search failed: {type(err).__name__}"}]
    results = []
    if data.get("answer_box", {}).get("snippet"):
        results.append({"source": "web: answer box", "page": None, "text": data["answer_box"]["snippet"]})
    for r in data.get("organic_results", [])[:k]:
        results.append({"source": f"web: {r.get('link', '')}", "page": None,
                        "text": f"{r.get('title', '')}. {r.get('snippet', '')}"})
    return results


def passages_from(hits):
    return [{"source": h.payload["source"], "page": h.payload["page"], "text": h.payload["text"]}
            for h in hits]


GROUNDED = """\
Answer the question using ONLY the passages below. Cite the passages you use by number,
for example [2]. If the passages do not contain the answer, say so instead of guessing.
For a calculation, show the figures you used and the result.

Question: {question}

Passages:
{passages}"""


def format_passages(passages):
    return "\n\n".join(
        f"[{i}] ({p['source']}{', page ' + str(p['page']) if p['page'] else ''}) {' '.join(p['text'].split())}"
        for i, p in enumerate(passages, 1))


def grounded_answer(question, passages, model=ANSWER_MODEL, usage=None):
    return chat(GROUNDED.format(question=question, passages=format_passages(passages)), model, usage)


def filter_10k(question):
    companies = [c for c in FILINGS if c.lower() in question.lower()]
    if len(companies) != 1:
        return None, None
    years = [int(y) for y in re.findall(r"\b(20\d\d)\b", question)]
    year = max(years) if years else None
    return companies[0], year if year in FILINGS[companies[0]] else None


def retrieve(route, question, qdrant, encoder, k=6):
    if route == "WEB_SEARCH":
        return search_web(question)
    company, year = filter_10k(question) if route == "10K_FILINGS" else (None, None)
    return passages_from(search(qdrant, encoder, COLLECTION[route], question, k=k,
                                company=company, fiscal_year=year))


def one_shot_rag(question, qdrant, encoder, usage=None, k=6):
    decision = route_query(question, usage=usage)
    passages = retrieve(decision["route"], question, qdrant, encoder, k)
    return {"route": decision["route"], "reason": decision["reason"], "passages": passages,
            "answer": grounded_answer(question, passages, usage=usage)}

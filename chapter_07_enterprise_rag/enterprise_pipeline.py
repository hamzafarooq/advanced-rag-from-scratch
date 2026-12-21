"""Routing, caching, and rewriting in one async pipeline (chapter 7.5).

Order: cache check -> rewrite -> decompose -> route and retrieve every sub-question in
parallel -> one grounded answer -> cache store. A time-sensitive question skips the cache
in both directions but still goes through routing, which decides where to search.
Decomposition comes before routing, so each sub-question goes to its own source.
"""

from __future__ import annotations

import asyncio

from agentic_router import grounded_answer, retrieve, route_query
from query_rewriter import DECOMPOSE_NO_DOCS, decompose_query, rewrite_query


async def route_and_retrieve(sub_question, qdrant, encoder, usage, k):
    decision = await asyncio.to_thread(route_query, sub_question, usage=usage)
    passages = await asyncio.to_thread(retrieve, decision["route"], sub_question, qdrant, encoder, k)
    return {"sub_question": sub_question, "route": decision["route"], "passages": passages}


async def answer(question, qdrant, encoder, cache=None, history=None, usage=None,
                 k=4, parallel=True, decompose_prompt=DECOMPOSE_NO_DOCS):
    # The same follow-up text can mean different things in different conversations.
    use_cache = cache is not None and not history and not cache.is_time_sensitive(question)
    if use_cache:
        hit = cache.lookup(question)
        if hit:
            return {"answer": hit["answer"], "cache_hit": True, "matched": hit["question"]}

    standalone = await asyncio.to_thread(rewrite_query, question, history, usage=usage) if history else question
    sub_questions = await asyncio.to_thread(decompose_query, standalone, usage=usage, prompt=decompose_prompt)
    jobs = [route_and_retrieve(s, qdrant, encoder, usage, k) for s in sub_questions]
    if parallel:
        lookups = await asyncio.gather(*jobs)
    else:
        lookups = [await job for job in jobs]
    passages = [p for lookup in lookups for p in lookup["passages"]]
    text = await asyncio.to_thread(grounded_answer, standalone, passages, usage=usage)
    if use_cache:
        cache.store(question, text)
    return {"answer": text, "cache_hit": False, "standalone": standalone,
            "lookups": [{k: v for k, v in l.items() if k != "passages"} for l in lookups],
            "passages": passages}

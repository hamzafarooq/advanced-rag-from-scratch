"""The Travelle answer engine: retrieve, rerank, augment, generate (chapter 6.1).

Retrieval is chapter 6.2's Qdrant hybrid search, reranking is chapter 4's
cross-encoder, and generation is chapter 5's grounded prompt sent through
chapter 5's OpenAI-compatible client.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "chapter_05_decoders_in_action"))
from llm_client import get_client, DEFAULT_MODEL  # noqa: E402

from qdrant_helpers import search_hybrid  # noqa: E402

GROUNDED = """\
You are the answer engine for a hotel-search site. Answer the user's
question using ONLY the reviews provided below.

Rules:
- Every claim about a hotel must be supported by a review below;
  cite it by number, for example [2].
- If the reviews do not contain the answer, say so instead of guessing.
- Do not use any knowledge about these hotels beyond the reviews.

User question: {question}

Reviews:
{evidence}
"""


class Travelle:
    def __init__(self, qdrant, bm25, encoder, reranker):
        self.qdrant, self.bm25 = qdrant, bm25
        self.encoder, self.reranker = encoder, reranker

    def retrieve(self, question, k=6, depth=50, query_filter=None, rerank=True):
        vector = self.encoder.encode(["search_query: " + question])[0]
        hits = search_hybrid(self.qdrant, self.bm25, question, vector,
                             k=depth, query_filter=query_filter)
        if rerank and hits:
            scores = self.reranker.predict(
                [[question, h.payload["review_text"]] for h in hits])
            hits = [hits[i] for i in np.argsort(-scores)]
        return hits[:k]

    def answer(self, question, model=DEFAULT_MODEL, client=None, **retrieve_args):
        reviews = self.retrieve(question, **retrieve_args)
        evidence = "\n\n".join(
            f"[{n}] {r.payload['hotel_name']}: {r.payload['review_text']}"
            for n, r in enumerate(reviews, 1))
        client = client or get_client()
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content":
                       GROUNDED.format(question=question, evidence=evidence)}],
            max_completion_tokens=4000)
        text = response.choices[0].message.content
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        return {
            "answer": text,
            "reviews": reviews,
            "evidence": evidence,
            "cited": sorted(cited),
            "bad_citations": sorted(cited - set(range(1, len(reviews) + 1))),
            "seconds": time.time() - start,
            "usage": response.usage,
        }

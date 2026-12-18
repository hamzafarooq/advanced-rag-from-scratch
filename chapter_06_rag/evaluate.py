"""Retrieval and generation metrics for chapter 6.5."""

from __future__ import annotations

import json
import re


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return None
    hits = len(set(retrieved_ids[:k]) & set(relevant_ids))
    return hits / min(k, len(relevant_ids))


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def parse_json(text):
    return json.loads(re.search(r"\{.*\}", text, re.S).group(0))


FAITHFULNESS = """\
You are checking whether an answer is supported by its sources.

Sources:
{context}

Answer:
{answer}

Split the answer into its individual factual claims about hotels. For each
claim, decide whether the sources state or directly imply it. Return JSON only:
{{"claims": [{{"claim": "...", "supported": true}}]}}
"""

RELEVANCE = """\
A traveler asked: {question}

The system answered:
{answer}

Rate how directly the answer addresses what the traveler asked, ignoring
whether it is true. 1 = ignores the question, 3 = partly addresses it,
5 = fully addresses it, including saying plainly when the information is missing.
Return JSON only: {{"score": 5, "reason": "..."}}
"""


def faithfulness(answer, context, judge):
    claims = parse_json(judge(FAITHFULNESS.format(context=context, answer=answer)))["claims"]
    if not claims:
        return 1.0, claims
    return sum(c["supported"] for c in claims) / len(claims), claims


def answer_relevance(question, answer, judge):
    result = parse_json(judge(RELEVANCE.format(question=question, answer=answer)))
    return result["score"], result["reason"]

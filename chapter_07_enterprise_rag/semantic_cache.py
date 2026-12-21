"""A semantic cache over FAISS (chapter 7.3).

A question is answered from the cache when an earlier question is close enough in
meaning. Two checks keep it from answering the wrong question: time-sensitive
questions skip the cache, and a hit must name the same companies and years.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch  # noqa: F401  load torch before faiss: the other order crashes encode on macOS
import faiss

TIME_WORDS = re.compile(
    r"\b(today|tonight|now|current(ly)?|latest|recent(ly)?|this (week|month|quarter|year)|"
    r"yesterday|tomorrow|stock price|share price|market cap|breaking|live)\b", re.IGNORECASE)

COMPANY = re.compile(r"\b(uber|lyft|openai)\b", re.I)
YEAR = re.compile(
    r"(?<![\d$,.])((?:19|20)\d\d)(?![\d,.%])"
    r"|(?:\bfy|\bfiscal(?: year)?\s*|\bq[1-4]\s*|\b[1-4]q|')(\d\d)\b",
    re.I)
QUARTER = re.compile(
    r"\b(?:q([1-4])|([1-4])q\d\d"
    r"|(first|second|third|fourth|1st|2nd|3rd|4th) quarter)\b", re.I)
QUARTERLY = re.compile(
    r"\b(quarter(ly)?|three months|3 months|q[1-4]|[1-4]q\d\d)\b", re.I)
ORDINAL = {"first": "1", "1st": "1", "second": "2", "2nd": "2",
           "third": "3", "3rd": "3", "fourth": "4", "4th": "4"}


def entities(text):
    """Companies, years, and quarters: a cached answer is valid only for the same ones."""
    found = {m.lower() for m in COMPANY.findall(text)}
    for full, short in YEAR.findall(text):
        found.add(full or "20" + short)
    for q in QUARTER.findall(text):
        found.add("q" + (q[0] or q[1] or ORDINAL[q[2].lower()]))
    if QUARTERLY.search(text):
        found.add("quarterly")
    return found


class SemanticCache:
    def __init__(self, encoder, threshold=0.90, entity_guard=True, path=None):
        self.encoder, self.threshold, self.entity_guard = encoder, threshold, entity_guard
        self.path = Path(path) if path else None
        self.index = faiss.IndexFlatIP(encoder.get_sentence_embedding_dimension())
        self.questions, self.answers = [], []
        if self.path and self.path.exists():
            saved = json.loads(self.path.read_text())
            for q, a in zip(saved["questions"], saved["answers"]):
                self.store(q, a, save=False)

    def embed(self, text):
        return self.encoder.encode([f"search_query: {text}"], normalize_embeddings=True).astype("float32")

    def is_time_sensitive(self, question):
        return bool(TIME_WORDS.search(question))

    def nearest(self, question):
        if self.index.ntotal == 0:
            return None, 0.0
        scores, ids = self.index.search(self.embed(question), 1)
        return int(ids[0][0]), float(scores[0][0])

    def lookup(self, question):
        if self.is_time_sensitive(question):
            return None
        i, score = self.nearest(question)
        if i is None or score < self.threshold:
            return None
        asked, stored = entities(question), entities(self.questions[i])
        if self.entity_guard and asked != stored:
            return None
        return {"question": self.questions[i],
                "answer": self.answers[i], "score": score}

    def store(self, question, answer, save=True):
        self.index.add(self.embed(question))
        self.questions.append(question)
        self.answers.append(answer)
        if save and self.path:
            self.path.write_text(json.dumps({"questions": self.questions, "answers": self.answers}))

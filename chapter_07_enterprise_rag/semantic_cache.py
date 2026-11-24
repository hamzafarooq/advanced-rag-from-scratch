"""A semantic cache over FAISS (chapter 7.3).

A question is answered from the cache when an earlier question is close enough in
meaning. Two checks keep it from answering the wrong question: time-sensitive
questions skip the cache, and a hit must name the same companies and years.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import faiss
import numpy as np

TIME_WORDS = re.compile(
    r"\b(today|tonight|now|current(ly)?|latest|recent(ly)?|this (week|month|quarter|year)|"
    r"yesterday|tomorrow|stock price|share price|market cap|breaking|live)\b", re.IGNORECASE)

ENTITY = re.compile(r"\b(uber|lyft|openai|20\d\d|q[1-4])\b", re.IGNORECASE)
QUARTER = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4"}


def entities(text):
    text = re.sub(r"\b(first|second|third|fourth) quarter\b",
                  lambda m: QUARTER[m.group(1).lower()], text, flags=re.IGNORECASE)
    return {m.lower() for m in ENTITY.findall(text)}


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
        if self.entity_guard and entities(question) != entities(self.questions[i]):
            return None
        return {"question": self.questions[i], "answer": self.answers[i], "score": score}

    def store(self, question, answer, save=True):
        self.index.add(self.embed(question))
        self.questions.append(question)
        self.answers.append(answer)
        if save and self.path:
            self.path.write_text(json.dumps({"questions": self.questions, "answers": self.answers}))

"""BM25 as sparse vectors, so Qdrant can serve keyword search next to dense search.

Chapter 3 built TF-IDF by hand and described BM25 in a sidebar. Here the BM25
weight of every (document, term) pair is computed up front and stored as a
sparse vector. A query becomes a sparse vector of 1.0 per known term, so the
dot product Qdrant computes is exactly the document's BM25 score.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25Encoder:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, documents: list[str]) -> "BM25Encoder":
        docs = [tokenize(d) for d in documents]
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
        self.avgdl = sum(len(d) for d in docs) / n
        return self

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        tokens = tokenize(text)
        tf = Counter(tokens)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avgdl)
        terms = [t for t in tf if t in self.vocab]
        weights = [self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms]
        return [self.vocab[t] for t in terms], weights

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        terms = sorted({t for t in tokenize(text) if t in self.vocab})
        return [self.vocab[t] for t in terms], [1.0] * len(terms)

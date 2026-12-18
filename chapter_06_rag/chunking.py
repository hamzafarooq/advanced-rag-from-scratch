"""Chunkers for Chapter 6: recursive, fixed-size, sentence, and semantic."""

from __future__ import annotations

import numpy as np
from nltk.tokenize import sent_tokenize

DEFAULT_SEPARATORS = ["\n\n", "\n", ".", "。", "．", ",", "，", "、", " "]


def simple_recursive_split(
    doc: dict,
    chunk_size: int = 4000,
    chunk_overlap: int = 200,
    separators: list[str] | None = None,
) -> list[dict]:
    text = doc["page_content"]
    metadata = doc["metadata"]
    seps = separators or DEFAULT_SEPARATORS
    if len(text) <= chunk_size:
        return [{"page_content": text, "metadata": dict(metadata)}]
    budget = chunk_size - chunk_overlap

    def split(t: str, sep_idx: int = 0) -> list[str]:
        if len(t) <= budget:
            return [t]
        for j in range(sep_idx, len(seps)):
            sep = seps[j]
            if sep and sep in t:
                parts = t.split(sep)
                parts = [p + sep for p in parts[:-1]] + [parts[-1]]
                chunks, current = [], ""
                for part in parts:
                    if len(current) + len(part) <= budget:
                        current += part
                    else:
                        if current:
                            chunks.append(current)
                        current = part
                if current:
                    chunks.append(current)
                final = []
                for c in chunks:
                    final.extend(split(c, j + 1) if len(c) > budget else [c])
                return final
        return [t[i : i + budget] for i in range(0, len(t), budget)]

    pieces = split(text)
    if chunk_overlap and len(pieces) > 1:
        pieces = [pieces[0]] + [
            pieces[i - 1][-chunk_overlap:] + pieces[i] for i in range(1, len(pieces))
        ]
    return [{"page_content": p, "metadata": dict(metadata)} for p in pieces]


def fixed_size_chunks(text, size_tokens, overlap_tokens, tokenizer) -> list[str]:
    spans = tokenizer(text, add_special_tokens=False,
                      return_offsets_mapping=True)["offset_mapping"]
    step = size_tokens - overlap_tokens
    chunks = []
    for start in range(0, len(spans), step):
        window = spans[start : start + size_tokens]
        chunks.append(text[window[0][0] : window[-1][1]])
        if start + size_tokens >= len(spans):
            break
    return chunks


def split_sentences(text) -> list[str]:
    return [s for para in text.split("\n\n") for s in sent_tokenize(para)]


def sentence_chunks(text, max_tokens, tokenizer) -> list[str]:
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(tokenizer.tokenize(sentence))
        if current and current_len + n > max_tokens:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def semantic_chunks(text, model, threshold_percentile, max_tokens=512) -> list[str]:
    sentences = split_sentences(text)
    vecs = model.encode([f"search_document: {s}" for s in sentences],
                        normalize_embeddings=True, batch_size=16)
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
    threshold = np.percentile(sims, threshold_percentile)
    chunks, current, current_len = [], [], 0
    for i, sentence in enumerate(sentences):
        n = len(model.tokenizer.tokenize(sentence))
        if current and (sims[i - 1] < threshold or current_len + n > max_tokens):
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    chunks.append(" ".join(current))
    return chunks

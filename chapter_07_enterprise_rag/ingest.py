"""Ingestion for the chapter 7 Qdrant collections.

- OpenAI's "A Practical Guide to Building Agents" (PDF) -> collection `openai_docs`
- Lyft 10-Ks FY2020-FY2022 (PDF) and Uber's FY2021 10-K (HTM) -> collection `filings_10k`

Each chunk carries its source, company, fiscal year, and page so a search can be
filtered to one filing and an answer can cite where a figure came from.
"""

from __future__ import annotations

import html
import re
import sys
import threading
from pathlib import Path

import fitz
import numpy as np
from qdrant_client import QdrantClient, models

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "chapter_06_rag"))
from chunking import simple_recursive_split  # noqa: E402

DATA_DIR = _HERE / "data"
QDRANT_PATH = DATA_DIR / "qdrant"
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
ENCODER_LOCK = threading.Lock()
CHUNK_CHARS, OVERLAP_CHARS = 1134, 142   # chapter 6's starting point: about 256 tokens, 1/8 overlap

OPENAI_DOCS = "openai_docs"
FILINGS_10K = "filings_10k"

SOURCES = [
    {"file": "openai_agents_guide.pdf", "collection": OPENAI_DOCS,
     "source": "OpenAI, A Practical Guide to Building Agents", "company": None, "fiscal_year": None},
    {"file": "lyft_10k_2020.pdf", "collection": FILINGS_10K, "source": "Lyft 10-K FY2020",
     "company": "Lyft", "fiscal_year": 2020},
    {"file": "lyft_10k_2021.pdf", "collection": FILINGS_10K, "source": "Lyft 10-K FY2021",
     "company": "Lyft", "fiscal_year": 2021},
    {"file": "lyft_10k_2022.pdf", "collection": FILINGS_10K, "source": "Lyft 10-K FY2022",
     "company": "Lyft", "fiscal_year": 2022},
    {"file": "uber_10k_2021.htm", "collection": FILINGS_10K, "source": "Uber 10-K FY2021",
     "company": "Uber", "fiscal_year": 2021},
]


def pdf_pages(path: Path) -> list[str]:
    with fitz.open(path) as pdf:
        return [page.get_text() for page in pdf]


BLOCK_END = re.compile(r"</(p|div|tr|li|h\d|table)>|<br\s*/?>", re.IGNORECASE)
PAGE_BREAK = re.compile(r"<hr[^>]*>|page-break-(before|after)\s*:\s*always", re.IGNORECASE)


def htm_pages(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", raw)
    pages = []
    for part in PAGE_BREAK.split(raw):
        if not part or part.lower() in ("before", "after"):
            continue
        text = BLOCK_END.sub("\n", part)
        text = re.sub(r"</td>", " | ", text, flags=re.IGNORECASE)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        text = "\n".join(re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.split("\n"))
        text = re.sub(r"(\|\s*){2,}", "| ", text)
        text = re.sub(r"(?m)^\|\s*|\s*\|$", "", text)
        text = re.sub(r"\n{2,}", "\n", text).strip()
        if len(text) > 50:
            pages.append(text)
    return pages


def load_chunks() -> list[dict]:
    chunks = []
    for src in SOURCES:
        path = DATA_DIR / src["file"]
        pages = pdf_pages(path) if path.suffix == ".pdf" else htm_pages(path)
        for page_no, text in enumerate(pages, 1):
            for piece in simple_recursive_split({"page_content": text, "metadata": {}},
                                                chunk_size=CHUNK_CHARS, chunk_overlap=OVERLAP_CHARS):
                body = piece["page_content"].strip()
                if len(body) < 40:
                    continue
                chunks.append({"collection": src["collection"], "source": src["source"],
                               "company": src["company"], "fiscal_year": src["fiscal_year"],
                               "page": page_no, "text": body})
    return chunks


def load_encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, trust_remote_code=True, device=device)


def embed_documents(texts, encoder) -> np.ndarray:
    return encoder.encode([f"search_document: {t}" for t in texts], batch_size=16,
                          normalize_embeddings=True, show_progress_bar=False)


def embed_query(text, encoder) -> list[float]:
    with ENCODER_LOCK:
        return encoder.encode(f"search_query: {text}", normalize_embeddings=True).tolist()


def build_collections(chunks, vectors, path=QDRANT_PATH) -> QdrantClient:
    client = QdrantClient(path=str(path))
    for name in (OPENAI_DOCS, FILINGS_10K):
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(name, vectors_config=models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.COSINE))
    for name in (OPENAI_DOCS, FILINGS_10K):
        idx = [i for i, c in enumerate(chunks) if c["collection"] == name]
        client.upload_points(name, [
            models.PointStruct(id=i, vector=vectors[i].tolist(),
                               payload={k: v for k, v in chunks[i].items() if k != "collection"})
            for i in idx])
    return client


def open_collections(path=QDRANT_PATH) -> QdrantClient:
    return QdrantClient(path=str(path))

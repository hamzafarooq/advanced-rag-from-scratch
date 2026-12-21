"""Research-paper RAG for Chapter 6.4: full-text arXiv papers, chunked and
stored in Qdrant with a year filter."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import arxiv
import fitz
import numpy as np
import requests
from qdrant_client import QdrantClient, models

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "chapter_05_decoders_in_action"))
from llm_client import generate_text  # noqa: E402

DATA_DIR = _HERE / "data"
PAPERS_DIR = DATA_DIR / "papers"
MANIFEST = DATA_DIR / "papers_manifest.json"
QDRANT_PATH = DATA_DIR / "qdrant_papers"
COLLECTION = "papers"
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"

RAG_QUERY = 'ti:"retrieval-augmented generation" OR abs:"retrieval augmented generation"'
YEAR_BUCKETS = {(2020, 2022): 8, (2023, 2023): 10, (2024, 2024): 12,
                (2025, 2025): 12, (2026, 2026): 8}


def fetch_papers(buckets=YEAR_BUCKETS, query=RAG_QUERY) -> list[dict]:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    client = arxiv.Client(page_size=50, delay_seconds=3, num_retries=5)
    papers = []
    for (start, end), n in buckets.items():
        dated = f"({query}) AND submittedDate:[{start}01010000 TO {end}12312359]"
        search = arxiv.Search(query=dated, max_results=n,
                              sort_by=arxiv.SortCriterion.Relevance)
        for r in client.results(search):
            arxiv_id = r.get_short_id().split("v")[0]
            pdf = requests.get(r.pdf_url, timeout=60)
            (PAPERS_DIR / f"{arxiv_id}.pdf").write_bytes(pdf.content)
            papers.append({"arxiv_id": arxiv_id, "title": r.title,
                           "year": r.published.year,
                           "first_author": r.authors[0].name})
    return papers


REFS = re.compile(r"^(\d+\.?\s*)?(references|bibliography)$", re.IGNORECASE)


def clean(block: str) -> str:
    block = re.sub(r"(\w)-\n(\w)", r"\1\2", block)
    return re.sub(r"\s+", " ", block).strip()


def extract_text(pdf_path) -> str:
    paragraphs = []
    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            for block in page.get_text("blocks"):
                lines = block[4].split("\n")
                for i, line in enumerate(lines):
                    if REFS.match(line.strip()):
                        paragraphs.append(clean("\n".join(lines[:i])))
                        return "\n\n".join(p for p in paragraphs if p)
                paragraphs.append(clean(block[4]))
    return "\n\n".join(p for p in paragraphs if p)


def build_corpus(tokenizer) -> list[dict]:
    papers = fetch_papers()
    for p in papers:
        text = extract_text(PAPERS_DIR / f"{p['arxiv_id']}.pdf")
        (PAPERS_DIR / f"{p['arxiv_id']}.txt").write_text(text)
        p["n_tokens"] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    MANIFEST.write_text(json.dumps(papers, indent=1))
    return papers


def load_corpus() -> list[dict]:
    papers = json.loads(MANIFEST.read_text())
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    for p in papers:
        txt = PAPERS_DIR / f"{p['arxiv_id']}.txt"
        if not txt.exists():
            pdf = PAPERS_DIR / f"{p['arxiv_id']}.pdf"
            if not pdf.exists():
                url = f"https://arxiv.org/pdf/{p['arxiv_id']}"
                pdf.write_bytes(requests.get(url, timeout=60).content)
            txt.write_text(extract_text(pdf))
        p["text"] = txt.read_text()
    return papers


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, trust_remote_code=True, device=device)


def embed_documents(texts, model, batch_size=16) -> np.ndarray:
    return model.encode([f"search_document: {t}" for t in texts],
                        batch_size=batch_size, normalize_embeddings=True)


def embed_query(query, model) -> np.ndarray:
    return model.encode(f"search_query: {query}", normalize_embeddings=True)


def build_collection(chunks: list[dict], vectors: np.ndarray,
                     path=QDRANT_PATH) -> QdrantClient:
    client = QdrantClient(path=str(path))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1],
                                           distance=models.Distance.COSINE))
    client.create_payload_index(COLLECTION, "year",
                                field_schema=models.PayloadSchemaType.INTEGER)
    client.upload_points(COLLECTION, points=[
        models.PointStruct(id=i, vector=v.tolist(), payload=c)
        for i, (c, v) in enumerate(zip(chunks, vectors))])
    return client


def search_papers(query, model, client, year_from=None, k=5):
    year_filter = None
    if year_from:
        year_filter = models.Filter(must=[models.FieldCondition(
            key="year", range=models.Range(gte=year_from))])
    return client.query_points(COLLECTION, query=embed_query(query, model).tolist(),
                               query_filter=year_filter, limit=k).points


GROUNDED_PAPERS = """\
You are a research assistant. Answer the user's question using ONLY the
passages from research papers provided below.

Rules:
- Every claim must be supported by a passage below; cite it as [1], [2], ... [5].
- If the passages do not contain the answer, say so instead of guessing.
- Do not use any knowledge beyond these passages.

Question: {question}

Passages:
{passages}
"""


def answer_from_papers(question, model, client, year_from=None, k=5,
                       llm="gpt-5.5"):
    hits = search_papers(question, model, client, year_from=year_from, k=k)
    passages = "\n\n".join(
        f"[{i}] {h.payload['title']} ({h.payload['year']})\n{h.payload['text']}"
        for i, h in enumerate(hits, 1))
    prompt = GROUNDED_PAPERS.format(question=question, passages=passages)
    return generate_text(prompt, model=llm, max_tokens=4000), hits

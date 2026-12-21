# Chapter 6 — The RAG pipeline

Companion code for **Chapter 6** of *Build an Advanced RAG Application (From Scratch)*.

## What this chapter builds

- **The answer engine** — chapter 4's retriever and reranker feeding chapter 5's grounded prompt, with a citation check (6.1)
- **Qdrant** — the reviews move into a vector database with price and rating filters applied inside the search (6.2)
- **Hybrid search** — BM25 from scratch stored as sparse vectors, fused with dense results by reciprocal rank fusion (6.2.3)
- **Chunking** — fixed, sentence, recursive, and semantic chunking measured on 50 full-text arXiv papers (6.3)
- **A research-paper RAG tool** — the papers in Qdrant with a year filter and cited answers (6.4)
- **Evaluation** — recall@k and MRR on a labeled test set, LLM-judged faithfulness and relevance, and RAGAS (6.5)

## Files

| File | Purpose |
|------|---------|
| [06a_rag_pipeline.ipynb](06a_rag_pipeline.ipynb) | Travelle hotel reviews: sections 6.1, 6.2, 6.5 |
| [06b_research_papers.ipynb](06b_research_papers.ipynb) | arXiv papers: sections 6.3, 6.4 |
| [rag_pipeline.py](rag_pipeline.py) | `Travelle`: retrieve, rerank, generate, check citations |
| [qdrant_helpers.py](qdrant_helpers.py) | Hotel collection, filters, dense / BM25 / hybrid search |
| [bm25.py](bm25.py) | `BM25Encoder`: BM25 weights as sparse vectors |
| [chunking.py](chunking.py) | Fixed-size, sentence, recursive, and semantic chunkers |
| [papers.py](papers.py) | arXiv download, PDF extraction, the papers collection, `answer_from_papers` |
| [evaluate.py](evaluate.py) | Recall@k, reciprocal rank, LLM-judge faithfulness and relevance |
| [verify_ch6_papers.py](verify_ch6_papers.py) | Rebuilds `paper_eval.json` (if missing) and the section 6.3 numbers; `SKIP_TIMING=1` skips the 8,192-token timing |
| `data/travelle_eval.json` | 30 Travelle questions with relevance labels |
| `data/paper_eval.json` | 95 questions, each tied to a passage in one paper |

## Run it

```bash
conda activate advanced-rag
cd chapter_06_rag
jupyter lab 06a_rag_pipeline.ipynb     # then 06b
```

The first run of 06b downloads about 60 MB of PDFs from arXiv and embeds every chunk. Downloads, embeddings, and Qdrant stores are cached under `data/` and are not tracked in git.

### API keys

Generation uses chapter 5's `llm_client.py`, so the same `.env` at the repo root works:

```
OPENAI_API_KEY=sk-...
```

Section 6.1.3 compares Claude models through the same client and needs `ANTHROPIC_API_KEY`; skip those cells if you have only one provider. RAGAS (6.5.4) uses GPT-5 mini as its judge.

### Versions

RAGAS is pinned to 0.4.3 (with `langchain-community<0.4`) in the repo's `requirements.txt`. Newer RAGAS releases rename classes often; the metric definitions in section 6.5.4 still apply.

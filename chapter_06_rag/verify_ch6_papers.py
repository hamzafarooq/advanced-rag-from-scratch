"""Rebuilds the section 6.3 and 6.4 numbers: corpus stats, the paper_eval.json
questions (only if the file is missing), tables 6.4 and 6.5, and a sample answer.
Set SKIP_TIMING=1 to skip the 8,192-token timing, which can swap on a 16 GB Mac."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "chapter_06_rag"))
import papers as P  # noqa: E402
from chunking import (fixed_size_chunks, sentence_chunks, semantic_chunks,  # noqa: E402
                      simple_recursive_split, split_sentences)

OUT = Path(__file__).with_name("verify_output_papers.txt")
CACHE = P.DATA_DIR / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
EVAL_PATH = P.DATA_DIR / "paper_eval.json"
_out = open(OUT, "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.write(s + "\n")
    _out.flush()


# ---------------------------------------------------------------- corpus
model = P.load_model()
model.max_seq_length = 8192
tok = model.tokenizer
log("device:", model.device, "| max_seq_length:", model.max_seq_length)

if not P.MANIFEST.exists():
    P.build_corpus(tok)
corpus = P.load_corpus()
by_id = {p["arxiv_id"]: p for p in corpus}
ntok = np.array([p["n_tokens"] for p in corpus])
years = np.array([p["year"] for p in corpus])

log("\n=== 1. CORPUS ===")
log(f"papers: {len(corpus)}  | years: " + ", ".join(
    f"{y}:{(years == y).sum()}" for y in sorted(set(years))))
log(f"pre-2024: {(years < 2024).sum()}  | 2025+: {(years >= 2025).sum()}")
log(f"tokens/paper (refs dropped): median {np.median(ntok):.0f}, mean {ntok.mean():.0f}, "
    f"min {ntok.min()}, max {ntok.max()}, total {ntok.sum()}")
log(f"papers > 8,192 tokens: {(ntok > 8192).sum()} / {len(corpus)}")
log(f"share of corpus tokens inside the first 8,192 of each paper: "
    f"{np.minimum(ntok, 8192).sum() / ntok.sum():.1%}")
chars = sum(len(p["text"]) for p in corpus)
CPT = chars / ntok.sum()
log(f"chars per token: {CPT:.2f}")
longest = corpus[int(ntok.argmax())]
log(f"longest: {longest['title']} ({longest['year']}) {longest['n_tokens']} tokens")


# ---------------------------------------------------------------- eval set
def candidate_passages(paper, rng):
    text, cands, offset = paper["text"], [], 0
    for para in text.split("\n\n"):
        start = offset
        offset += len(para) + 2
        if start < 0.1 * len(text):
            continue
        sents = [s for s in split_sentences(para)]
        if len(sents) < 4:
            continue
        spans, cursor = [], 0
        for s in sents:
            i = para.find(s, cursor)
            spans.append((i, i + len(s)))
            cursor = i + len(s)
        for k in range(len(sents) - 2):
            n = rng.choice([2, 3])
            window = sents[k:k + n]
            a, b = spans[k][0], spans[k + n - 1][1]
            psg = para[a:b]
            ok = (250 <= len(psg) <= 800
                  and all(len(s.split()) >= 8 for s in window)
                  and sum(c.isalpha() or c == " " for c in psg) / len(psg) > 0.85
                  and not re.match(r"(Table|Figure|Fig\.)", psg))
            if ok:
                cands.append((start + a, start + b))
    return cands


QGEN = """\
Here is a passage from a research paper about retrieval-augmented generation.

Passage:
{passage}

Write ONE question that a researcher might type into a search box and that this
passage alone answers. Rules:
- Be specific to the details in this passage (a method, number, finding, or design
  choice). No generic questions about RAG.
- Paraphrase. Avoid copying runs of four or more words from the passage.
- Do not mention "the passage", "this paper", "the authors", or "the study", and
  do not quote or name the paper's title; ask about the content itself.
- One sentence, under 30 words, ending with a question mark.
Return only the question."""

usage = {"calls": 0, "in": 0, "out": 0}


def ask_mini(prompt):
    from llm_client import get_client
    r = get_client().chat.completions.create(
        model="gpt-5.4-mini", messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=4000)
    usage["calls"] += 1
    usage["in"] += r.usage.prompt_tokens
    usage["out"] += r.usage.completion_tokens
    return (r.choices[0].message.content or "").strip()


if not EVAL_PATH.exists():
    rng = random.Random(42)
    golds = []
    for p in corpus:
        cands = candidate_passages(p, rng)
        for a, b in rng.sample(cands, min(2, len(cands))):
            golds.append({"arxiv_id": p["arxiv_id"], "start": a, "end": b,
                          "passage": p["text"][a:b]})
    prompts = [QGEN.format(passage=g["passage"]) for g in golds]
    with ThreadPoolExecutor(8) as ex:
        questions = list(ex.map(ask_mini, prompts))
    bad = re.compile(r"\b(the passage|this paper|the authors|the study|the text)\b", re.I)
    evals, dropped = [], []
    for g, q in zip(golds, questions):
        if (q.endswith("?") and 5 <= len(q.split()) <= 40 and "\n" not in q and not bad.search(q)
                and not any(p["title"].lower()[:30] in q.lower() for p in corpus)):
            evals.append({"question": q, **g})
        else:
            dropped.append(q)
    EVAL_PATH.write_text(json.dumps(evals, indent=1))
    (CACHE / "qgen_usage.json").write_text(json.dumps(
        {**usage, "sampled": len(golds), "dropped": dropped}, indent=1))

evals = json.loads(EVAL_PATH.read_text())
QG = CACHE / "qgen_usage.json"
qg = json.loads(QG.read_text()) if QG.exists() else None
log("\n=== 2. EVAL SET ===")
log(f"questions kept: {len(evals)} | papers covered: {len({e['arxiv_id'] for e in evals})}")
if qg:
    log(f"gold passages sampled: {qg['sampled']} | dropped: {len(qg['dropped'])}")
    log(f"question generation: {qg['calls']} calls, {qg['in']} in / {qg['out']} out tokens")
    for d in qg["dropped"]:
        log(f"  dropped: {d!r}")
for e in evals[:3]:
    log(f"  Q: {e['question']}\n     gold ({e['arxiv_id']}): {e['passage'][:160]}...")

q_vecs = model.encode([f"search_query: {e['question']}" for e in evals],
                      normalize_embeddings=True, batch_size=32)


# ---------------------------------------------------------------- chunk + locate
def nows(s):
    return re.sub(r"\s+", "", s)


def nows_index(text):
    return np.cumsum([not c.isspace() for c in text])


IDX = {p["arxiv_id"]: nows_index(p["text"]) for p in corpus}
NOWS = {p["arxiv_id"]: nows(p["text"]) for p in corpus}


def to_nows(aid, a, b):
    idx = IDX[aid]
    return (int(idx[a - 1]) if a else 0), int(idx[b - 1])


def locate(aid, chunks):
    doc, cursor, spans, misses = NOWS[aid], 0, [], 0
    for c in chunks:
        c = nows(c)
        i = doc.find(c, cursor)
        if i < 0:
            i = doc.find(c)
            misses += i < 0
        spans.append((i, i + len(c)))
        cursor = max(i, 0) + 1
    return spans, misses


def chunk_corpus(name, fn):
    path = CACHE / f"chunks_{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = []
    for p in corpus:
        chunks = fn(p["text"])
        spans, misses = locate(p["arxiv_id"], chunks)
        assert misses == 0, (name, p["arxiv_id"], misses)
        rows += [{"arxiv_id": p["arxiv_id"], "chunk_index": i, "text": c, "span": s}
                 for i, (c, s) in enumerate(zip(chunks, spans))]
    path.write_text(json.dumps(rows))
    return rows


def embed_cached(name, texts, batch_size=2):
    path = CACHE / f"emb_{name}.npy"
    if path.exists():
        return np.load(path)
    vecs = P.embed_documents(texts, model, batch_size=batch_size)
    np.save(path, vecs)
    return vecs


def evaluate(rows, vecs):
    gold = [(e["arxiv_id"], *to_nows(e["arxiv_id"], e["start"], e["end"])) for e in evals]
    sims = q_vecs @ vecs.T
    top = np.argsort(-sims, axis=1)[:, :10]
    r5, rr, p5 = [], [], []
    for qi, (aid, ga, gb) in enumerate(gold):
        p5.append(any(rows[c]["arxiv_id"] == aid for c in top[qi][:5]))
        hits = []
        for c in top[qi]:
            row = rows[c]
            ca, cb = row["span"]
            cover = max(0, min(cb, gb) - max(ca, ga)) / (gb - ga)
            hits.append(row["arxiv_id"] == aid and cover >= 0.5)
        r5.append(any(hits[:5]))
        rr.append(next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0))
    return np.mean(r5), np.mean(rr), np.mean(p5)


def recursive(size_tokens):
    size = round(size_tokens * CPT)
    overlap = round(0.125 * size)
    return lambda t: [d["page_content"] for d in simple_recursive_split(
        {"page_content": t, "metadata": {}}, chunk_size=size, chunk_overlap=overlap)]


SIZES = [128, 256, 512, 1024]
CONFIGS = {}
for s in SIZES:
    CONFIGS[f"fixed-{s}"] = lambda t, s=s: fixed_size_chunks(t, s, s // 8, tok)
for s in SIZES:
    CONFIGS[f"sentence-{s}"] = lambda t, s=s: sentence_chunks(t, s, tok)
for s in SIZES:
    CONFIGS[f"recursive-{s}"] = recursive(s)
class CachedSentenceEncoder:
    tokenizer = tok

    def encode(self, texts, **kw):
        path = CACHE / "sentvecs" / f"{hashlib.md5(''.join(texts).encode()).hexdigest()}.npy"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            np.save(path, model.encode(texts, **kw))
        return np.load(path)


for pct in (10, 25):
    CONFIGS[f"semantic-p{pct}"] = lambda t, pct=pct: semantic_chunks(
        t, CachedSentenceEncoder(), pct, max_tokens=512)

log("\n=== 3. STRATEGY x SIZE GRID ===")
log(f"fixed: token windows, overlap = size/8. sentence: whole sentences packed up to size, "
    f"no overlap. recursive: chars = size x {CPT:.2f} chars/token, 12.5% char overlap "
    f"(overlap included in the size). semantic: split where adjacent-sentence cosine < "
    f"percentile, cap 512 tokens.")
log(f"eval: {len(evals)} questions; hit = chunk from the gold paper covering >= 50% of the "
    f"gold passage's non-whitespace chars; exact cosine over all chunks of all 50 papers.")
results = {}
log(f"{'config':<15}{'chunks':>8}{'mean tok':>10}{'max tok':>9}{'recall@5':>10}{'MRR@10':>8}{'paper@5':>9}{'embed s':>9}")
for name, fn in CONFIGS.items():
    rows = chunk_corpus(name, fn)
    texts = [r["text"] for r in rows]
    t0 = time.time()
    vecs = embed_cached(name, texts)
    secs = time.time() - t0
    lens = [len(tok.tokenize(t)) for t in texts]
    r5, mrr, p5 = evaluate(rows, vecs)
    results[name] = {"rows": rows, "vecs": vecs, "r5": r5, "mrr": mrr}
    log(f"{name:<15}{len(rows):>8}{np.mean(lens):>10.0f}{max(lens):>9}{r5:>10.2f}{mrr:>8.3f}"
        f"{p5:>9.2f}{secs:>9.0f}")

best = max(results, key=lambda k: (results[k]["r5"], results[k]["mrr"]))
log("paper@5 = any of the top-5 chunks comes from the gold paper (passage-agnostic). "
    "embed s = 0 means embeddings were loaded from cache.")
log(f"\nbest by recall@5 (tie-break MRR): {best}")
n = len(evals)
log(f"note: with {n} questions, one question = {1 / n:.3f} of recall; a 95% binomial "
    f"interval at recall 0.7 is about +/-{1.96 * np.sqrt(0.7 * 0.3 / n):.2f}.")


# ---------------------------------------------------------------- dilution
log("\n=== 4. DILUTION: ONE VECTOR PER PAPER vs CHUNKS ===")
doc = corpus[int(np.argmax(ntok))]["text"]
ids = tok(doc, add_special_tokens=False)["input_ids"][:8180]
doc8k = tok.decode(ids)
if not os.getenv("SKIP_TIMING"):
    P.embed_documents([doc8k[:2000]], model)
times = []
for _ in range(0 if os.getenv("SKIP_TIMING") else 3):
    if model.device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    P.embed_documents([doc8k], model, batch_size=1)
    if model.device.type == "mps":
        torch.mps.synchronize()
    times.append(time.time() - t0)
log(f"time to embed one ~8,192-token document on this Mac ({model.device}): "
    f"{', '.join(f'{t:.2f}s' for t in times)} (3 runs, after warm-up)")

t0 = time.time()
paper_vecs = np.stack([embed_cached(f"whole_{p['arxiv_id']}", [p["text"]], batch_size=1)[0]
                       for p in corpus])
log(f"embedded all {len(corpus)} whole papers (truncated at 8,192 tokens) in {time.time() - t0:.0f}s"
    f" (0s means cached)")

pid = [p["arxiv_id"] for p in corpus]
gold_pi = np.array([pid.index(e["arxiv_id"]) for e in evals])
paper_sims = q_vecs @ paper_vecs.T
whole_cos = paper_sims[np.arange(n), gold_pi]

beyond = sum(len(tok(by_id[e["arxiv_id"]]["text"][:e["start"]],
                     add_special_tokens=False)["input_ids"]) > 8190 for e in evals)
log(f"gold passages that sit beyond token 8,192 (invisible to the whole-paper vector): "
    f"{beyond}/{n}")


def paper_rank_hits(sims_matrix, row_paper):
    h1, h5 = [], []
    for qi in range(n):
        order = np.argsort(-sims_matrix[qi])
        seen = []
        for c in order:
            p = row_paper[c]
            if p not in seen:
                seen.append(p)
            if len(seen) == 5:
                break
        h1.append(seen[0] == gold_pi[qi])
        h5.append(gold_pi[qi] in seen)
    return np.mean(h1), np.mean(h5)


h1, h5 = paper_rank_hits(paper_sims, np.arange(len(corpus)))
log(f"\n{'representation':<22}{'cos(q, gold paper)':>20}{'paper hit@1':>13}{'paper hit@5':>13}")
log(f"{'one vector/paper':<22}{whole_cos.mean():>20.3f}{h1:>13.2f}{h5:>13.2f}")
for name in [f"fixed-{s}" for s in SIZES] + [best]:
    rows, vecs = results[name]["rows"], results[name]["vecs"]
    row_paper = np.array([pid.index(r["arxiv_id"]) for r in rows])
    sims = q_vecs @ vecs.T
    best_chunk = np.array([sims[qi][row_paper == gold_pi[qi]].max() for qi in range(n)])
    h1, h5 = paper_rank_hits(sims, row_paper)
    log(f"{'best chunk ' + name:<22}{best_chunk.mean():>20.3f}{h1:>13.2f}{h5:>13.2f}")
    if name == best:
        log(f"  questions where best {best} chunk beats the whole-paper vector on cosine: "
            f"{(best_chunk > whole_cos).sum()}/{n}; mean gap {np.mean(best_chunk - whole_cos):+.3f}")


# ---------------------------------------------------------------- qdrant
TOOL = "recursive-256"  # the chapter's recommended starting point, not the recall winner
log(f"\n=== 5. QDRANT COLLECTION ({TOOL}) WITH YEAR FILTER ===")
rows, vecs = results[TOOL]["rows"], results[TOOL]["vecs"]
payloads = [{"arxiv_id": r["arxiv_id"], "title": by_id[r["arxiv_id"]]["title"],
             "year": by_id[r["arxiv_id"]]["year"], "chunk_index": r["chunk_index"],
             "text": r["text"]} for r in rows]
client = P.build_collection(payloads, vecs)
log(f"collection '{P.COLLECTION}' at {P.QDRANT_PATH.relative_to(REPO)}: "
    f"{client.count(P.COLLECTION).count} points")
DEMO_Q = "How can the faithfulness of RAG answers be evaluated without human annotations?"
for yf in (None, 2025):
    log(f"\nquery: {DEMO_Q!r}  year_from={yf}")
    for h in P.search_papers(DEMO_Q, model, client, year_from=yf, k=5):
        log(f"  {h.score:.3f}  {h.payload['year']}  {h.payload['title'][:70]}")
        log(f"         {h.payload['text'][:120]!r}")


# ---------------------------------------------------------------- full RAG
log("\n=== 6. FULL RAG ANSWER (gpt-5.5) ===")
RAG_Q = "How does chunk size affect retrieval quality in retrieval-augmented generation?"
log("question:", RAG_Q)
answer, hits = P.answer_from_papers(RAG_Q, model, client, k=5)
for i, h in enumerate(hits, 1):
    log(f"  [{i}] {h.score:.3f} {h.payload['year']} {h.payload['title'][:80]} "
        f"(chunk {h.payload['chunk_index']})")
log("\nanswer:\n" + answer)
log("\ncited:", sorted(set(re.findall(r"\[(\d)\]", answer))))
client.close()
_out.close()

"""Build the chapter 7 Qdrant collections once; later runs reuse data/qdrant."""
import json, time
import numpy as np
import ingest

CACHE = ingest.DATA_DIR / "cache"

if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    chunks = ingest.load_chunks()
    vec_path = CACHE / "chunk_vectors.npy"
    if vec_path.exists():
        vectors = np.load(vec_path)
    else:
        start = time.time()
        vectors = ingest.embed_documents([c["text"] for c in chunks], ingest.load_encoder())
        np.save(vec_path, vectors)
        print(f"embedded {len(chunks)} chunks in {time.time() - start:.0f}s")
    (CACHE / "chunks.json").write_text(json.dumps(chunks))
    client = ingest.build_collections(chunks, vectors)
    for name in (ingest.OPENAI_DOCS, ingest.FILINGS_10K):
        print(name, client.count(name).count)

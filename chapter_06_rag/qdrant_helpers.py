"""Qdrant storage and search for the Travelle hotel reviews (chapter 6).

One collection holds every review twice: a dense nomic vector for meaning and a
sparse BM25 vector for exact words, plus the metadata a filter can use.
"""

from __future__ import annotations

from qdrant_client import QdrantClient, models

COLLECTION = "paris_reviews"


def price_tier(price_range: str) -> int:
    return price_range.split()[0].count("$")


def build_hotel_collection(client, df, dense_vectors, bm25, name=COLLECTION):
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(
            size=dense_vectors.shape[1], distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    points = []
    for i, row in df.iterrows():
        idx, val = bm25.encode_document(row.review_text)
        points.append(models.PointStruct(
            id=i,
            vector={"dense": dense_vectors[i].tolist(),
                    "bm25": models.SparseVector(indices=idx, values=val)},
            payload={"hotel_name": row.hotel_name,
                     "review_text": row.review_text,
                     "rating": int(row.rate),
                     "price_tier": price_tier(row.price_range)},
        ))
    client.upload_points(name, points, batch_size=256)
    client.create_payload_index(name, "price_tier", models.PayloadSchemaType.INTEGER)
    client.create_payload_index(name, "rating", models.PayloadSchemaType.INTEGER)


def make_filter(max_price_tier=None, min_rating=None):
    conditions = []
    if max_price_tier is not None:
        conditions.append(models.FieldCondition(
            key="price_tier", range=models.Range(lte=max_price_tier)))
    if min_rating is not None:
        conditions.append(models.FieldCondition(
            key="rating", range=models.Range(gte=min_rating)))
    return models.Filter(must=conditions) if conditions else None


def search_dense(client, query_vector, k=10, query_filter=None, name=COLLECTION):
    return client.query_points(
        name, query=query_vector.tolist(), using="dense",
        query_filter=query_filter, limit=k, with_payload=True).points


def search_bm25(client, bm25, query, k=10, query_filter=None, name=COLLECTION):
    idx, val = bm25.encode_query(query)
    return client.query_points(
        name, query=models.SparseVector(indices=idx, values=val), using="bm25",
        query_filter=query_filter, limit=k, with_payload=True).points


def search_hybrid(client, bm25, query, query_vector, k=10, depth=50,
                  query_filter=None, name=COLLECTION):
    idx, val = bm25.encode_query(query)
    return client.query_points(
        name,
        prefetch=[
            models.Prefetch(query=query_vector.tolist(), using="dense",
                            filter=query_filter, limit=depth),
            models.Prefetch(query=models.SparseVector(indices=idx, values=val),
                            using="bm25", filter=query_filter, limit=depth),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=60)),
        limit=k, with_payload=True).points

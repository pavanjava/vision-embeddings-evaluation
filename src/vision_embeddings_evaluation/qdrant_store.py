import os
import uuid

from . import config


class QdrantStore:
    """Qdrant ingestion and retrieval."""

    def __init__(self, collection: str):
        from qdrant_client import QdrantClient

        self.collection = collection
        self.client = QdrantClient(url=config.QDRANT_URL, api_key=os.environ["QDRANT_API_KEY"])

    def ensure_collection(self, dim: int, multi: bool = False):
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)
                    if multi
                    else None,
                ),
            )

    def upsert(self, vectors, payloads: list[dict]):
        from qdrant_client import models

        points = [
            models.PointStruct(
                # deterministic id: re-running ingestion overwrites instead of duplicating
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, p["blob_name"])),
                vector=v.tolist(),
                payload=p,
            )
            for v, p in zip(vectors, payloads, strict=True)
        ]
        # small batches: multi-vector pages can exceed Qdrant's 32 MB request limit
        for start in range(0, len(points), 4):
            self.client.upsert(self.collection, points=points[start : start + 4], wait=True)

    def search(self, vector, k: int) -> list[dict]:
        hits = self.client.query_points(self.collection, query=vector.tolist(), limit=k, with_payload=True).points
        return [{**h.payload, "score": h.score} for h in hits]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

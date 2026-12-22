"""Self-check with in-memory stores and fake embeddings: no models, Azure or Qdrant needed.
Run: venv/bin/python tests/test_pipeline.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vision_embeddings_evaluation.evaluator import retrieval_metrics
from vision_embeddings_evaluation.ingester import Ingester
from vision_embeddings_evaluation.query import Query


class FakeBlobs(dict):
    def upload(self, name, data):
        self[name] = data
        return f"https://x/{name}"

    def download(self, name):
        return self[name]

    def count(self, folder):
        return sum(k.startswith(folder + "/") for k in self)


class FakeVectors(dict):
    def ensure_collection(self, dim, multi=False):
        self.dim = dim

    def upsert(self, vectors, payloads):
        self.update({p["blob_name"]: p for p in payloads})

    def search(self, vector, k):
        return list(self.values())[:k]

    def count(self):
        return len(self)


class FakeIngester(Ingester):
    name = folder = collection = "fake"

    def embed_images(self, images):
        return np.ones((len(images), 4))


class FakeQuery(Query):
    name = folder = collection = "fake"

    def embed_query(self, text):
        return np.ones(4)


blobs, vectors = FakeBlobs(), FakeVectors()
FakeIngester(blobs, vectors).run()
FakeIngester(blobs, vectors).run()  # rerun must not duplicate
assert len(blobs) == len(vectors) == 22
assert vectors["fake/FlashRAG/page_003.png"]["page_number"] == 3

query = FakeQuery(blobs, vectors)
hits = query.retrieve("q")
assert len(hits) == 5 and query.images(hits)[0].startswith(b"\x89PNG")

assert retrieval_metrics([("A", 1), ("A", 2)], ("A", 2))["mrr"] == 0.5
assert retrieval_metrics([("A", 1)], ("B", 1))["hit@5"] == 0
for abstract in (Ingester, Query):
    try:
        abstract(blobs, vectors)
    except TypeError:
        pass
    else:
        raise AssertionError(f"{abstract.__name__} must be abstract")
print("ok")

from abc import ABC, abstractmethod

from . import config
from .models import GemmaModel, GraniteModel, GraniteMultiModel, QwenModel

PROMPT = """You are answering a question about research papers.
The attached images are pages retrieved for this question, in this order:
{pages}

Rules:
- Use only what is visible in these pages, including text, tables and figures.
- If the pages do not contain the answer, say: "The retrieved pages do not contain the answer."
- Answer directly and completely in one short paragraph, then cite the pages used as [Paper p.N].

Question: {question}"""


class Query(ABC):
    name: str
    folder: str
    collection: str

    def __init__(self, blobs, vectors):
        self.blobs = blobs  # AzureStore
        self.vectors = vectors  # QdrantStore

    @abstractmethod
    def embed_query(self, text): ...

    def retrieve(self, question: str, k: int = config.RETRIEVE_K) -> list[dict]:
        return self.vectors.search(self.embed_query(question), k)

    def images(self, hits: list[dict]) -> list[bytes]:
        return [self.blobs.download(h["blob_name"]) for h in hits]

    def generate(self, question: str, images: list[bytes], hits: list[dict]) -> str:
        import ollama

        pages = "\n".join(f"{i}. {h['paper_name']} p.{h['page_number']}" for i, h in enumerate(hits, 1))
        response = ollama.chat(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": PROMPT.format(pages=pages, question=question), "images": images}],
            think=False,
            options={"temperature": 0, "num_ctx": 16384},
        )
        return response["message"]["content"]

    def ask(self, question: str) -> tuple[str, list[dict]]:
        hits = self.retrieve(question)[: config.CONTEXT_K]
        self.unload()
        return self.generate(question, self.images(hits), hits), hits


class GemmaQuery(GemmaModel, Query):
    pass


class QwenQuery(QwenModel, Query):
    pass


class GraniteQuery(GraniteModel, Query):
    pass


class GraniteMultiQuery(GraniteMultiModel, Query):
    pass


QUERIES = {"gemma": GemmaQuery, "qwen": QwenQuery, "granite": GraniteQuery, "granite-multi": GraniteMultiQuery}

import os

import tiktoken
from chonkie import BaseEmbeddings, Pipeline, QdrantHandshake
from qdrant_client import QdrantClient

from text_rag import settings
from text_rag.base import TextIngester, TextQuery, read_pages
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.qdrant_store import QdrantStore


class ModelEmbeddings(BaseEmbeddings):
    """Gives Chonkie our four models, so vectors match the other experiments."""

    def __init__(self, embedder):
        super().__init__()
        self.embedder = embedder

    def embed(self, text):
        return self.embedder.embed_documents([text])[0]

    @property
    def dimension(self):
        return self.embed("dimension probe").shape[-1]

    def get_tokenizer(self):
        return tiktoken.get_encoding("cl100k_base")


def client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, api_key=os.environ["QDRANT_API_KEY"])


def chunk_pages() -> list:
    """Chonkie's fetcher and text chef take text files, not PDFs, so pages are parsed with
    pypdf and passed to the pipeline as raw text, keeping one document per page."""
    encoding = tiktoken.get_encoding("cl100k_base")
    pages = read_pages()
    config.RESULTS.mkdir(exist_ok=True)
    documents = (
        Pipeline()
        .process_with("text")
        # overlap is added on top of the chunk, so subtract it to match the LlamaIndex size
        .chunk_with("recursive", tokenizer=encoding, chunk_size=settings.CHUNK_SIZE - settings.CHUNK_OVERLAP)
        .refine_with("overlap", tokenizer=encoding, context_size=settings.CHUNK_OVERLAP, method="prefix")
        .export_with("json", file=str(config.RESULTS / "chonkie_chunks.json"))
        .run(texts=[p["text"] for p in pages])
    )
    chunks = []
    for page, document in zip(pages, documents, strict=True):
        for chunk in document.chunks:
            chunk.metadata = {k: page[k] for k in ("paper_name", "file_name", "page_number")}
            chunks.append(chunk)
    return chunks


class ChonkieIngester(TextIngester):
    prefix = "ck"

    def ingest(self) -> int:
        db = client()
        if db.collection_exists(self.collection):  # our own collection: rebuild, don't duplicate
            db.delete_collection(self.collection)
        chunks = chunk_pages()
        if self.key.endswith("granite-multi"):  # the handshake only creates dense collections
            QdrantStore(self.collection).ensure_collection(128, multi=True)
        handshake = QdrantHandshake(client=db, collection_name=self.collection,
                                    embedding_model=ModelEmbeddings(self.embedder))
        for start in range(0, len(chunks), 4):  # keep multi-vector requests under Qdrant's limit
            handshake.write(chunks[start : start + 4])
        return len(chunks)


class ChonkieQuery(TextQuery):
    prefix = "ck"
    handshake = None

    def search(self, question, k):
        if self.handshake is None:
            self.handshake = QdrantHandshake(client=client(), collection_name=self.collection,
                                             embedding_model=ModelEmbeddings(self.embedder))
        # search(query=...) would embed the question as a document and drop the query prompt
        return self.handshake.search(embedding=self.embedder.embed_query(question).tolist(), limit=k)

    def complete(self, prompt):
        import ollama

        response = ollama.chat(model=config.LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                               think=False, options={"temperature": 0, "num_ctx": 16384})
        return response["message"]["content"]

    def unload(self):
        self.handshake = None
        super().unload()

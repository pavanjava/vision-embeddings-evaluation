import os

import torch
from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from text_rag import settings
from text_rag.base import TextIngester, TextQuery, read_pages
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.qdrant_store import QdrantStore


class GraniteEmbedding(BaseEmbedding):
    """HuggingFaceEmbedding loads Granite as a plain SentenceTransformer and produces different
    vectors, so wrap the original model code instead."""

    embedder: object

    def _get_text_embedding(self, text):
        return self.embedder.embed_documents([text])[0].tolist()

    def _get_query_embedding(self, query):
        return self.embedder.embed_query(query).tolist()

    async def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)


def embed_model(key: str, embedder) -> BaseEmbedding:
    """HuggingFaceEmbedding for Gemma and Qwen (verified identical to the vision run's vectors)."""
    common = {"model_name": embedder.name, "cache_folder": HF_HUB_CACHE, "embed_batch_size": 4}
    if key.endswith("gemma"):
        return HuggingFaceEmbedding(
            **common,
            # it replaces the model's own prompts, so pass them explicitly
            query_instruction="task: search result | query: ",
            text_instruction="title: none | text: ",
            config_kwargs={"audio_config": None},
            model_kwargs={"dtype": torch.float32},
        )
    if key.endswith("qwen"):
        return HuggingFaceEmbedding(**common, model_kwargs={"dtype": torch.bfloat16})
    return GraniteEmbedding(model_name=embedder.name, embedder=embedder)


def splitter():
    return SentenceSplitter(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)


def documents() -> list[Document]:
    docs = []
    for page in read_pages():
        text = page.pop("text")
        # keep metadata out of the embedded text so chunks match the Chonkie run
        docs.append(Document(text=text, metadata=page, excluded_embed_metadata_keys=list(page),
                             excluded_llm_metadata_keys=list(page)))
    return docs


def client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, api_key=os.environ["QDRANT_API_KEY"])


class LlamaIndexIngester(TextIngester):
    prefix = "li"

    def ingest(self) -> int:
        db = client()
        if db.collection_exists(self.collection):  # our own collection: rebuild, don't duplicate
            db.delete_collection(self.collection)
        if self.key.endswith("granite-multi"):  # LlamaIndex has no multi-vector store
            nodes = splitter().get_nodes_from_documents(documents())
            vectors = self.embedder.embed_documents([n.text for n in nodes])
            store = QdrantStore(self.collection)
            store.ensure_collection(vectors[0].shape[-1], multi=True)
            store.upsert(vectors, [
                {**n.metadata, "text": n.text, "blob_name": f"{self.collection}/{i}"} for i, n in enumerate(nodes)
            ])
            return len(nodes)
        pipeline = IngestionPipeline(
            transformations=[splitter(), embed_model(self.key, self.embedder)],
            vector_store=QdrantVectorStore(collection_name=self.collection, client=db),
        )
        return len(pipeline.run(documents=documents()))


class LlamaIndexQuery(TextQuery):
    prefix = "li"

    def __init__(self, key, embedder):
        super().__init__(key, embedder)
        self.llm = Ollama(model=config.LLM_MODEL, temperature=0, context_window=16384, thinking=False,
                          request_timeout=900)
        self.index = None

    def search(self, question, k):
        if self.key.endswith("granite-multi"):
            return QdrantStore(self.collection).search(self.embedder.embed_query(question), k)
        if self.index is None:
            store = QdrantVectorStore(collection_name=self.collection, client=client())
            self.index = VectorStoreIndex.from_vector_store(store, embed_model=embed_model(self.key, self.embedder))
        nodes = self.index.as_retriever(similarity_top_k=k).retrieve(question)
        return [{**n.node.metadata, "text": n.node.get_content(), "score": n.score} for n in nodes]

    def complete(self, prompt):
        return self.llm.complete(prompt).text

    def unload(self):
        self.index = None
        super().unload()

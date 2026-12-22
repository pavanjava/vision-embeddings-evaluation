from abc import ABC, abstractmethod

from pypdf import PdfReader

from vision_embeddings_evaluation import config

from . import settings

PROMPT = """You are answering a question about research papers.
These passages were retrieved for the question:

{passages}

Rules:
- Use only what is in these passages.
- If the passages do not contain the answer, say: "The retrieved passages do not contain the answer."
- Answer directly and completely in one short paragraph, then cite the pages used as [Paper p.N].

Question: {question}"""


def read_pages() -> list[dict]:
    """One entry per PDF page. pypdf is what LlamaIndex's PDFReader uses, so both
    frameworks chunk identical text."""
    pages = []
    for pdf in settings.PDFS:
        paper = pdf.stem[0].upper() + pdf.stem[1:]
        for number, page in enumerate(PdfReader(pdf).pages, 1):
            pages.append({"paper_name": paper, "file_name": pdf.name, "page_number": number, "text": page.extract_text()})
    return pages


def format_passages(hits: list[dict]) -> str:
    return "\n\n".join(f"[{h['paper_name']} p.{h['page_number']}]\n{h['text']}" for h in hits)


class TextIngester(ABC):
    prefix: str  # collection prefix, one per framework

    def __init__(self, key: str, embedder):
        self.embedder = embedder
        self.collection = f"{self.prefix}_{embedder.collection.removeprefix('ve_')}"
        self.key = key

    @abstractmethod
    def ingest(self) -> int:
        """Chunk every page, embed and store. Returns the number of chunks."""


class TextQuery(ABC):
    prefix: str

    def __init__(self, key: str, embedder):
        self.embedder = embedder
        self.collection = f"{self.prefix}_{embedder.collection.removeprefix('ve_')}"
        self.key = key

    @abstractmethod
    def search(self, question: str, k: int) -> list[dict]:
        """Top-k chunks as {paper_name, page_number, text, score}."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Run the Ollama LLM through the framework."""

    def unload(self):
        self.embedder.unload()

    def retrieve(self, question: str) -> tuple[list[tuple[str, int]], list[dict]]:
        """(distinct pages in rank order, chunks for the LLM)."""
        hits = self.search(question, settings.SEARCH_CHUNKS)
        pages = list(dict.fromkeys((h["paper_name"], h["page_number"]) for h in hits))
        return pages[: config.RETRIEVE_K], hits[: settings.CONTEXT_CHUNKS]

    def generate(self, question: str, hits: list[dict]) -> str:
        return self.complete(PROMPT.format(passages=format_passages(hits), question=question))

    def ask(self, question: str) -> tuple[str, list[dict]]:
        _, hits = self.retrieve(question)
        self.unload()
        return self.generate(question, hits), hits

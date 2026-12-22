import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from . import config
from .models import GemmaModel, GraniteModel, GraniteMultiModel, QwenModel


def render_pdf(pdf: Path, out_dir: Path) -> list[tuple[int, Path]]:
    """PDF -> [(1-based page number, png path)] using poppler's pdftoppm."""
    prefix = out_dir / pdf.stem
    subprocess.run(["pdftoppm", "-r", str(config.DPI), "-png", str(pdf), str(prefix)], check=True)
    pages = out_dir.glob(f"{pdf.stem}-*.png")
    return sorted((int(p.stem.rsplit("-", 1)[1]), p) for p in pages)


class Ingester(ABC):
    name: str
    folder: str
    collection: str

    def __init__(self, blobs, vectors):
        self.blobs = blobs  # AzureStore
        self.vectors = vectors  # QdrantStore

    @abstractmethod
    def embed_images(self, images): ...

    def ingest_pdf(self, pdf: Path) -> int:
        from PIL import Image

        # golden set uses "FlashRAG" for flashRAG.pdf
        paper = pdf.stem[0].upper() + pdf.stem[1:]
        with tempfile.TemporaryDirectory() as tmp:
            pages = render_pdf(pdf, Path(tmp))
            embeddings = self.embed_images([Image.open(p).convert("RGB") for _, p in pages])
            payloads = []
            for number, path in pages:
                blob_name = f"{self.folder}/{paper}/page_{number:03d}.png"
                payloads.append({
                    "paper_name": paper,
                    "file_name": pdf.name,
                    "page_number": number,
                    "blob_name": blob_name,
                    "blob_url": self.blobs.upload(blob_name, path.read_bytes()),
                    "embedding_model": self.name,
                })
        first = embeddings[0]  # (dim,) dense, or (tokens, dim) multi-vector
        self.vectors.ensure_collection(first.shape[-1], multi=first.ndim == 2)
        self.vectors.upsert(embeddings, payloads)
        return len(payloads)

    def run(self, data_dir: Path = config.DATA_DIR):
        total = sum(self.ingest_pdf(pdf) for pdf in sorted(data_dir.glob("*.pdf")))
        blobs, points = self.blobs.count(self.folder), self.vectors.count()
        print(f"{self.collection}: {total} pages, {blobs} blobs, {points} points")
        if not total == blobs == points:
            raise RuntimeError("page, blob and point counts differ")


class GemmaIngester(GemmaModel, Ingester):
    pass


class QwenIngester(QwenModel, Ingester):
    pass


class GraniteIngester(GraniteModel, Ingester):
    pass


class GraniteMultiIngester(GraniteMultiModel, Ingester):
    pass


INGESTERS = {"gemma": GemmaIngester, "qwen": QwenIngester, "granite": GraniteIngester, "granite-multi": GraniteMultiIngester}

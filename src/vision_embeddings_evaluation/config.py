import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
GOLDEN = ROOT / "dataset" / "golden.jsonl"
RESULTS = ROOT / "results"


def load_env(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key, value.strip().strip("\"'"))


load_env()

AZURE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT", "researchpapers1")
AZURE_CONTAINER = "vision-embeddings"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:12b-mlx")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.4-mini")
DPI = 150
RETRIEVE_K = 5  # used for retrieval metrics
CONTEXT_K = 3  # pages sent to the LLM

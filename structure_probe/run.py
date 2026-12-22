"""Usage: run.py retrieval | answers. Reuses the existing collections and query/evaluator classes."""
import json
import sys
from pathlib import Path
from statistics import mean

from chonkie_rag.rag import ChonkieQuery
from llamaindex_rag.rag import LlamaIndexQuery
from text_rag import settings
from text_rag.embedders import EMBEDDERS
from text_rag.evaluator import TextEvaluator
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.azure_store import AzureStore
from vision_embeddings_evaluation.evaluator import Evaluator, read_jsonl, retrieval_metrics
from vision_embeddings_evaluation.qdrant_store import QdrantStore
from vision_embeddings_evaluation.query import QUERIES

HERE = Path(__file__).parent
config.GOLDEN = settings.GOLDEN = HERE / "questions.jsonl"
config.RESULTS = HERE / "results"
config.RESULTS.mkdir(exist_ok=True)
TEXT = {"llamaindex": LlamaIndexQuery, "chonkie": ChonkieQuery}


def worker(fw, m):
    if fw == "images":
        return QUERIES[m](AzureStore(), QdrantStore(QUERIES[m].collection))
    return TEXT[fw](f"{fw}-{m}", EMBEDDERS[m]())


if sys.argv[1] == "retrieval":
    gold, out = read_jsonl(config.GOLDEN), {}
    for fw in ("images", *TEXT):
        for m in ("gemma", "qwen", "granite", "granite-multi"):
            w, rows = worker(fw, m), []
            for g in gold:
                found = w.retrieve(g["question"])
                pages = [(h["paper_name"], h["page_number"]) for h in found] if fw == "images" else found[0]
                rows.append({"kind": g["kind"], "question": g["question"], "pages": pages,
                             **retrieval_metrics(pages, (g["paper_name"], g["page_number"]))})
            w.unload()
            out[f"{fw}-{m}"] = rows
            (config.RESULTS / "retrieval.json").write_text(json.dumps(out))
            line = "  ".join(f"{k} mrr={mean(r['mrr'] for r in rows if r['kind'] == k):.3f} hit@1={mean(r['hit@1'] for r in rows if r['kind'] == k):.2f}"
                             for k in ("figure", "table", "equation"))
            print(f"{fw}-{m:14} all mrr={mean(r['mrr'] for r in rows):.3f} | {line}", flush=True)
else:
    for fw, m in [("images", "granite-multi"), ("llamaindex", "granite-multi"), ("images", "qwen"), ("llamaindex", "qwen")]:
        cls = Evaluator if fw == "images" else TextEvaluator
        print(fw, m, cls(worker(fw, m), f"{fw}-{m}").run(), flush=True)

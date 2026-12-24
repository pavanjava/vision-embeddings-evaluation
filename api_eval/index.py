"""Index all 20 papers into new *_full collections and retrieve for every question.

Usage: index.py   (safe to rerun: finished collections and setups are skipped)
"""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from text_rag import settings
from text_rag.embedders import EMBEDDERS
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.azure_store import AzureStore
from vision_embeddings_evaluation.evaluator import read_jsonl, retrieval_metrics
from vision_embeddings_evaluation.ingester import INGESTERS
from vision_embeddings_evaluation.qdrant_store import QdrantStore
from vision_embeddings_evaluation.query import QUERIES

HERE = Path(__file__).parent
CORPUS, OUT = HERE / "corpus", HERE / "results"
QUESTIONS = OUT / "questions.jsonl"
# file in data/ -> paper_name used in the golden set
PAPERS = {
    "2408.08545v4-1": "SelectLLM",
    "ARES_for_RAG": "ARES",
    "Can_Knowledge_Graphs_Reduce_Hallucinations_in_LLMs": "Can Knowledge Graphs Reduce Hallucinations in LLMs? A Survey",
    "Evaluation_of_Retrieval-Augmented_Generation": "Evaluation of Retrieval-Augmented Generation: A Survey",
    "Hallucination_Mitigation_for_RAG": "Hallucination Mitigation for Retrieval-Augmented LLMs: A Review",
    "KRAGEN": "KRAGEN",
    "Knowledge graph-extended retrieval augmented generation for   question answering":
        "Knowledge Graph-Extended RAG for Question Answering",
    "MedRAG": "MedRAG",
    "Mitigating_Entity-Level_Hallucination_in_LLMs": "Mitigating Entity-Level Hallucination in LLMs (DRAD)",
    "Mitigating_Hallucination_in_LLMs": "Mitigating Hallucination in Large Language Models",
    "Mitigating_LLM_Hallucinations_via_Autonomous_Knowledge_Graph_Based _Retrofitting": "KGR",
    "RAGTruth": "RAGTruth",
    "REDEEP": "ReDeEP",
    "Retrieval_Efficient_Hyperparameter_Tuning_for_Retrieval_Augment_Generation": "REHT",
    "comprehensive_survey_on_hallucination_mitigation_techniques":
        "A Comprehensive Survey of Hallucination Mitigation Techniques in LLMs",
    "flashRAG": "FlashRAG",
    "generative knowledge prompts for enhancing large language  models": "GenKP",
    "retrieve_on_when_needed": "Rowen (Retrieve Only When It Needs)",
    "survey_on_hallucinations_in_llms": "A Survey on Hallucination in Large Language Models",
    "survey_on_knowledge_oriented_RAG": "A Survey on Knowledge-Oriented Retrieval-Augmented Generation",
}


def prepare() -> list[dict]:
    """Link each PDF under its golden-set name and write the deduplicated questions."""
    CORPUS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for stem, name in PAPERS.items():
        link = CORPUS / f"{name}.pdf"
        if not link.exists():
            link.symlink_to(config.DATA_DIR / f"{stem}.pdf")
    golden = {r["question"]: {**r, "page_number": int(r["page_number"]), "kind": "general"}
              for r in read_jsonl(config.ROOT / "dataset" / "golden.jsonl")}
    rows = list(golden.values())
    assert len(rows) == 330 and {r["paper_name"] for r in rows} == set(PAPERS.values()), "names do not match"
    sheet = OUT / "structure_questions_for_review.csv"  # all 200 approved by the authors
    with sheet.open(newline="") as f:
        rows += [{k: r[k] for k in ("kind", "paper_name", "question", "expected_answer", "writer")}
                 | {"page_number": int(r["page_number"])} for r in csv.DictReader(f)]
    assert len({r["question"] for r in rows}) == len(rows) == 530, "duplicate or missing questions"
    QUESTIONS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def point_to_new_collections():
    """Keep the two-paper collections and blobs from the pilot untouched."""
    for registry in (INGESTERS, QUERIES):
        for cls in registry.values():
            cls.collection = cls.collection.removesuffix("_full") + "_full"
            cls.folder = "full-" + cls.folder.removeprefix("full-")
    for cls in EMBEDDERS.values():
        cls.collection = cls.collection.removesuffix("_full") + "_full"
    settings.PDFS = sorted(CORPUS.glob("*.pdf"))
    config.RESULTS = OUT  # Chonkie writes its chunk dump here


def finished(collection: str, at_least: int) -> bool:
    store = QdrantStore(collection)
    return store.client.collection_exists(collection) and store.count() >= at_least


def ingest():
    from chonkie_rag.rag import ChonkieIngester, chunk_pages
    from llamaindex_rag.rag import LlamaIndexIngester, documents, splitter

    blobs = AzureStore()
    for key, cls in INGESTERS.items():
        if not finished(cls.collection, 392):
            worker = cls(blobs, QdrantStore(cls.collection))
            worker.run(CORPUS)
            worker.unload()
    sizes = {"llamaindex": len(splitter().get_nodes_from_documents(documents())), "chonkie": len(chunk_pages())}
    for framework, cls in (("llamaindex", LlamaIndexIngester), ("chonkie", ChonkieIngester)):
        for name, embedder_cls in EMBEDDERS.items():
            embedder = embedder_cls()
            worker = cls(f"{framework}-{name}", embedder)
            if not finished(worker.collection, sizes[framework]):
                print(f"{worker.collection}: {worker.ingest()} chunks", flush=True)
                embedder.unload()


def bm25_scores(chunks: list[str], queries: list[str], k1=1.5, b=0.75) -> np.ndarray:
    words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    docs = [Counter(words(c)) for c in chunks]
    lengths = np.array([sum(d.values()) for d in docs])
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    frequency = Counter(w for d in docs for w in d)
    out = np.zeros((len(queries), len(docs)))
    for i, query in enumerate(queries):
        for word in set(words(query)):
            if word in frequency:
                tf = np.array([d[word] for d in docs])
                idf = math.log(1 + (len(docs) - frequency[word] + 0.5) / (frequency[word] + 0.5))
                out[i] += idf * tf * (k1 + 1) / (tf + norm)
    return out


def flat_searches(questions: list[str]) -> dict[str, list[list[dict]]]:
    """The two extra text baselines over the LlamaIndex chunks, searched in memory."""
    from openai import OpenAI

    from llamaindex_rag.rag import documents, splitter

    nodes = splitter().get_nodes_from_documents(documents())
    chunks = [{**n.metadata, "text": n.text} for n in nodes]
    client = OpenAI()

    def embed(texts):
        data = []
        for start in range(0, len(texts), 100):
            data += client.embeddings.create(model="text-embedding-3-large", input=texts[start : start + 100]).data
        return np.array([d.embedding for d in data])  # already unit length

    scores = {"openai": embed(questions) @ embed([c["text"] for c in chunks]).T,
              "bm25": bm25_scores([c["text"] for c in chunks], questions)}
    return {name: [[{**chunks[j], "score": float(row[j])} for j in np.argsort(-row)[: settings.SEARCH_CHUNKS]]
                   for row in matrix] for name, matrix in scores.items()}


def save(setup: str, gold: list[dict], found: list[tuple[list, dict]]):
    rows = []
    for g, (pages, extra) in zip(gold, found, strict=True):
        rows.append({**g, **extra, "pages": pages, **retrieval_metrics(pages, (g["paper_name"], g["page_number"]))})
    (OUT / f"retrieval_{setup}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{setup:28} " + "  ".join(f"{m}={mean(r[m] for r in rows):.3f}" for m in ("hit@1", "hit@5", "mrr")), flush=True)


def text_result(hits: list[dict]) -> tuple[list, dict]:
    pages = list(dict.fromkeys((h["paper_name"], h["page_number"]) for h in hits))[: config.RETRIEVE_K]
    return pages, {"context": hits[: settings.CONTEXT_CHUNKS]}


def retrieve(gold: list[dict]):
    from chonkie_rag.rag import ChonkieQuery
    from llamaindex_rag.rag import LlamaIndexQuery

    questions = [g["question"] for g in gold]
    todo = lambda setup: len(read_jsonl(OUT / f"retrieval_{setup}.jsonl")) != len(gold)
    for key, cls in QUERIES.items():
        if todo(f"images-{key}"):
            worker = cls(None, QdrantStore(cls.collection))
            found = []
            for q in questions:
                hits = worker.retrieve(q)
                keep = [{k: h[k] for k in ("paper_name", "page_number", "blob_name", "score")} for h in hits]
                found.append(([(h["paper_name"], h["page_number"]) for h in hits], {"retrieved": keep}))
            worker.unload()
            save(f"images-{key}", gold, found)
    for framework, cls in (("llamaindex", LlamaIndexQuery), ("chonkie", ChonkieQuery)):
        for name, embedder_cls in EMBEDDERS.items():
            setup = f"{framework}-{name}"
            if todo(setup):
                worker = cls(setup, embedder_cls())
                found = [text_result(worker.search(q, settings.SEARCH_CHUNKS)) for q in questions]
                worker.unload()
                save(setup, gold, found)
    for name, results in flat_searches(questions).items():
        save(name, gold, [text_result(hits) for hits in results])


if __name__ == "__main__":
    assert bm25_scores(["cat sat", "dog ran"], ["dog"]).argmax() == 1
    gold = prepare()
    point_to_new_collections()
    ingest()
    retrieve(gold)

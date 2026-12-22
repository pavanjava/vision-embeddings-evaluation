import argparse
import json

from vision_embeddings_evaluation import config

from .embedders import EMBEDDERS
from .evaluator import TextEvaluator


def run(framework: str, ingester_cls, query_cls):
    parser = argparse.ArgumentParser(description=f"{framework} naive RAG")
    parser.add_argument("command", choices=["ingest", "ask", "evaluate"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--model", choices=[*EMBEDDERS, "all"], default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "ask" and not args.question:
        parser.error("ask needs a question")

    for name in list(EMBEDDERS) if args.model == "all" else [args.model]:
        key = f"{framework}-{name}"
        embedder = EMBEDDERS[name]()
        if args.command == "ingest":
            worker = ingester_cls(key, embedder)
            print(f"{worker.collection}: {worker.ingest()} chunks", flush=True)
            embedder.unload()
        elif args.command == "ask":
            answer, hits = query_cls(key, embedder).ask(args.question)
            pages = ", ".join(f"{h['paper_name']} p.{h['page_number']}" for h in hits)
            print(f"\n== {key} ==\nPassages from: {pages}\n{answer}")
        else:
            summary = TextEvaluator(query_cls(key, embedder), key, args.limit).run()
            print(key, summary, flush=True)
            path = config.RESULTS / "summary.json"
            previous = json.loads(path.read_text()) if path.exists() else {}
            path.write_text(json.dumps(previous | {key: summary}, indent=2))

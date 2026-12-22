import argparse
import json


def main() -> None:
    from . import config
    from .azure_store import AzureStore
    from .evaluator import Evaluator
    from .ingester import INGESTERS
    from .qdrant_store import QdrantStore
    from .query import QUERIES

    parser = argparse.ArgumentParser(description="Vision embedding RAG evaluation")
    parser.add_argument("command", choices=["ingest", "ask", "evaluate"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--model", choices=[*INGESTERS, "all"], default="all")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    args = parser.parse_args()
    if args.command == "ask" and not args.question:
        parser.error("ask needs a question")

    blobs = AzureStore()
    registry = INGESTERS if args.command == "ingest" else QUERIES
    summaries = {}
    for key in list(registry) if args.model == "all" else [args.model]:
        cls = registry[key]
        worker = cls(blobs, QdrantStore(cls.collection))
        if args.command == "ingest":
            worker.run()
            worker.unload()
        elif args.command == "ask":
            answer, hits = worker.ask(args.question)
            pages = ", ".join(f"{h['paper_name']} p.{h['page_number']} ({h['score']:.3f})" for h in hits)
            print(f"\n== {key} ==\nPages: {pages}\n{answer}")
        else:
            summaries[key] = Evaluator(worker, key, args.limit).run()
            print(key, summaries[key])
    if summaries:
        path = config.RESULTS / "summary.json"
        # keep earlier models' rows when only one model is evaluated
        previous = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(previous | summaries, indent=2))

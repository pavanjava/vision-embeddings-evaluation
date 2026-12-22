import base64
import json
import math
from statistics import mean

from . import config

JUDGE_PROMPT = """Grade a retrieval-augmented answer. The images are the retrieved pages.
Score each from 0 to 1:
- faithfulness: share of claims in the answer supported by the pages
- answer_relevancy: how directly the answer addresses the question
- context_precision: share of the pages that are useful for the expected answer
- context_recall: share of the expected answer's claims found in the pages
- answer_correctness: agreement of the answer with the expected answer (facts, completeness)
An answer that says the pages lack the information makes no claims: faithfulness 1, correctness 0.

Question: {question}
Expected answer: {expected_answer}
Assistant answer: {assistant_answer}"""

JUDGE_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def retrieval_metrics(retrieved: list[tuple[str, int]], gold: tuple[str, int]) -> dict:
    """Each golden question has exactly one gold page."""
    rank = retrieved.index(gold) + 1 if gold in retrieved else 0
    return {
        "hit@1": float(rank == 1),
        "hit@3": float(0 < rank <= 3),
        "hit@5": float(0 < rank <= 5),
        "mrr": 1 / rank if rank else 0.0,
        "ndcg@5": 1 / math.log2(rank + 1) if 0 < rank <= 5 else 0.0,
    }


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


class Evaluator:
    """Retrieve all, then answer all, then judge. Answers and scores are appended as they
    arrive, so an interrupted run resumes where it stopped."""

    def __init__(self, query, key: str, limit: int | None = None):
        self.query = query
        self.golden = read_jsonl(config.GOLDEN)[:limit]
        config.RESULTS.mkdir(exist_ok=True)
        self.answers = config.RESULTS / f"{key}_answers.jsonl"
        self.scores = config.RESULTS / f"{key}_scores.jsonl"

    def answer_all(self):
        done = {r["question"] for r in read_jsonl(self.answers)}
        todo = [g for g in self.golden if g["question"] not in done]
        # embedding model and 12B LLM do not fit comfortably in 16 GB together
        hits = [self.query.retrieve(g["question"]) for g in todo]
        self.query.unload()
        for i, (g, h) in enumerate(zip(todo, hits), 1):
            context = h[: config.CONTEXT_K]
            answer = self.query.generate(g["question"], self.query.images(context), context)
            retrieved = [(x["paper_name"], x["page_number"]) for x in h]
            row = {
                **g,
                "assistant_answer": answer,
                "retrieved": [{k: x[k] for k in ("paper_name", "page_number", "blob_name", "score")} for x in h],
                **retrieval_metrics(retrieved, (g["paper_name"], int(g["page_number"]))),
            }
            with self.answers.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"answered {i}/{len(todo)}", flush=True)

    def judge(self, client, row: dict) -> dict:
        content = [{"type": "text", "text": JUDGE_PROMPT.format(**row)}]
        for hit in row["retrieved"][: config.CONTEXT_K]:
            data = base64.b64encode(self.query.blobs.download(hit["blob_name"])).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
        schema = {
            "type": "object",
            "properties": {m: {"type": "number"} for m in JUDGE_METRICS},
            "required": JUDGE_METRICS,
            "additionalProperties": False,
        }
        response = client.chat.completions.create(
            model=config.JUDGE_MODEL,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_schema", "json_schema": {"name": "scores", "strict": True, "schema": schema}},
        )
        scores = json.loads(response.choices[0].message.content)
        return {m: min(1.0, max(0.0, scores[m])) for m in JUDGE_METRICS}

    def judge_all(self):
        from openai import OpenAI

        client = OpenAI()
        done = {r["question"] for r in read_jsonl(self.scores)}
        for row in read_jsonl(self.answers):
            if row["question"] not in done:
                with self.scores.open("a") as f:
                    f.write(json.dumps({"question": row["question"], **self.judge(client, row)}) + "\n")

    def summary(self) -> dict:
        wanted = {g["question"] for g in self.golden}
        answers = [r for r in read_jsonl(self.answers) if r["question"] in wanted]
        scores = [r for r in read_jsonl(self.scores) if r["question"] in wanted]
        out = {"questions": len(answers)}
        for rows, names in ((answers, ["hit@1", "hit@3", "hit@5", "mrr", "ndcg@5"]), (scores, JUDGE_METRICS)):
            out |= {m: round(mean(r[m] for r in rows), 3) for m in names if rows}
        return out

    def run(self) -> dict:
        self.answer_all()
        self.judge_all()
        return self.summary()

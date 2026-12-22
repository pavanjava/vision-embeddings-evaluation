import json

from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.evaluator import (
    JUDGE_METRICS,
    JUDGE_PROMPT,
    Evaluator,
    read_jsonl,
    retrieval_metrics,
)

from . import settings
from .base import format_passages


class TextEvaluator(Evaluator):
    """Same metrics, judge and resume behaviour as the vision run; context is text."""

    def __init__(self, query, key: str, limit: int | None = None):
        super().__init__(query, key, limit)
        self.golden = read_jsonl(settings.GOLDEN)[:limit]

    def answer_all(self):
        done = {r["question"] for r in read_jsonl(self.answers)}
        todo = [g for g in self.golden if g["question"] not in done]
        found = [self.query.retrieve(g["question"]) for g in todo]
        self.query.unload()
        for i, (g, (pages, hits)) in enumerate(zip(todo, found), 1):
            row = {
                **g,
                "assistant_answer": self.query.generate(g["question"], hits),
                "retrieved_pages": pages,
                "context": hits,
                **retrieval_metrics(pages, (g["paper_name"], int(g["page_number"]))),
            }
            with self.answers.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"answered {i}/{len(todo)}", flush=True)

    def judge(self, client, row: dict) -> dict:
        prompt = JUDGE_PROMPT.replace("The images are the retrieved pages.", "The retrieved passages follow.").replace(
            "share of the pages", "share of the passages"
        ).replace("by the pages", "by the passages").replace("found in the pages", "found in the passages")
        content = prompt.format(**row) + "\n\nRetrieved passages:\n" + format_passages(row["context"])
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

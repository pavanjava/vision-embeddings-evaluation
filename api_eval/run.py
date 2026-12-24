"""Answer and judge with GPT and Claude, reusing contexts already retrieved by the earlier runs.

Usage: run.py smoke | pilot | report
"""
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from statistics import mean

from anthropic import Anthropic
from openai import OpenAI

from text_rag.base import PROMPT as TEXT_PROMPT
from text_rag.base import format_passages
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.azure_store import AzureStore
from vision_embeddings_evaluation.evaluator import JUDGE_METRICS, JUDGE_PROMPT, read_jsonl
from vision_embeddings_evaluation.query import PROMPT as IMAGE_PROMPT

OUT = Path(__file__).parent / "results"
# standard USD per million tokens (input, output), checked 2026-12-24; batch is half
PRICES = {
    "claude-sonnet-5": (2, 10), "claude-opus-5": (5, 25), "claude-opus-5-5": (4, 20),
    "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.1, 0.5), "claude-fable-5-2": (8, 40),
    "gpt-5.1": (1.25, 10), "gpt-5.2": (1.75, 14), "gpt-5.4-mini": (0.75, 4.5),
    "gpt-5.4": (2.5, 15), "gpt-5.5": (5, 30), "gpt-6-sol": (2, 10),
}
JUDGES = ["claude-sonnet-5-5", "gpt-5.4-mini"]
SETUPS = {"images-qwen": "qwen_answers.jsonl", "llamaindex-qwen": "llamaindex-qwen_answers.jsonl"}
EFFORT = "low"  # same setting for every model, closest to think=False in the Ollama runs
SCHEMA = {"type": "object", "properties": {m: {"type": "number"} for m in JUDGE_METRICS},
          "required": JUDGE_METRICS, "additionalProperties": False}

claude = Anthropic(max_retries=6)
gpt = OpenAI(max_retries=6)


@lru_cache(maxsize=None)
def page(blob_name: str) -> str:
    return base64.b64encode(blobs.download(blob_name)).decode()


def call(model: str, text: str, images: list[str], schema: dict | None = None) -> dict:
    start = time.time()
    if model.startswith("claude"):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": d}} for d in images]
        output = {"effort": EFFORT}
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        r = claude.messages.create(model=model, max_tokens=4096, output_config=output,
                                   messages=[{"role": "user", "content": [*content, {"type": "text", "text": text}]}])
        u = r.usage
        answer = "".join(b.text for b in r.content if b.type == "text")
        tokens, stop = (u.input_tokens, u.output_tokens), r.stop_reason
    else:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{d}"}} for d in images]
        extra = {}
        if schema:
            extra["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "scores", "strict": True, "schema": schema}}
        r = gpt.chat.completions.create(model=model, max_completion_tokens=4096, reasoning_effort=EFFORT,
                                        messages=[{"role": "user", "content": [{"type": "text", "text": text}, *content]}],
                                        **extra)
        answer = r.choices[0].message.content or ""
        tokens, stop = (r.usage.prompt_tokens, r.usage.completion_tokens), r.choices[0].finish_reason
    return {"text": answer, "in": tokens[0], "out": tokens[1], "stop": stop, "seconds": round(time.time() - start, 2),
            "usd": cost(model, *tokens)}


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def context(setup: str, row: dict) -> tuple[str, list[str]]:
    """(answer prompt, page images) exactly as the Ollama runs built them."""
    if setup.startswith("images"):
        hits = row["retrieved"][: config.CONTEXT_K]
        pages = "\n".join(f"{i}. {h['paper_name']} p.{h['page_number']}" for i, h in enumerate(hits, 1))
        return IMAGE_PROMPT.format(pages=pages, question=row["question"]), [page(h["blob_name"]) for h in hits]
    return TEXT_PROMPT.format(passages=format_passages(row["context"]), question=row["question"]), []


def answer(job: tuple) -> dict:
    setup, model, row = job
    prompt, images = context(setup, row)
    r = call(model, prompt, images)
    return {"setup": setup, "model": model, "question": row["question"], **r}


def judge(job: tuple) -> dict:
    a, judge_model, row = job
    prompt = JUDGE_PROMPT.format(**{**row, "assistant_answer": a["text"]})
    images = []
    if a["setup"].startswith("images"):
        images = context(a["setup"], row)[1]
    else:
        prompt = prompt.replace("The images are the retrieved pages.", "The retrieved passages follow.")
        prompt = prompt.replace("pages", "passages") + "\n\nRetrieved passages:\n" + format_passages(row["context"])
    r = call(judge_model, prompt, images, SCHEMA)
    scores = json.loads(r.pop("text"))
    return {"setup": a["setup"], "model": a["model"], "question": a["question"], "judge": judge_model, **r,
            **{m: min(1.0, max(0.0, scores[m])) for m in JUDGE_METRICS}}


def run_jobs(fn, jobs, path: Path, key) -> None:
    """Append each result as it arrives, so a rerun only does what is missing."""
    done = {key(r) for r in read_jsonl(path)}
    todo = [(k, j) for k, j in jobs if k not in done]
    failed = 0
    with ThreadPoolExecutor(6) as pool, path.open("a") as f:
        futures = {pool.submit(fn, j): k for k, j in todo}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                f.write(json.dumps(future.result()) + "\n")
                f.flush()
            except Exception as e:  # keep the rest of the run; the rerun retries these
                failed += 1
                print("FAILED", futures[future][:2], type(e).__name__, str(e)[:200], flush=True)
            if i % 50 == 0 or i == len(todo):
                print(f"{path.stem}: {i}/{len(todo)} ({failed} failed)", flush=True)


def report() -> None:
    answers, scores = read_jsonl(OUT / "answers.jsonl"), read_jsonl(OUT / "scores.jsonl")
    for setup in SETUPS:
        print(setup)
        for model in PRICES:
            a = [r for r in answers if (r["setup"], r["model"]) == (setup, model)]
            if not a:
                continue
            by_judge = [mean([s["answer_correctness"] for s in scores
                              if (s["setup"], s["model"], s["judge"]) == (setup, model, j)] or [float("nan")])
                        for j in JUDGES]
            print(f"  {model:18} n={len(a):3} in={mean(r['in'] for r in a):7.0f} out={mean(r['out'] for r in a):5.0f}"
                  f" sec={mean(r['seconds'] for r in a):5.1f} usd/answer={mean(r['usd'] for r in a):.4f}"
                  f" correct(claude,gpt)={by_judge[0]:.2f},{by_judge[1]:.2f}"
                  f" empty={sum(not r['text'] for r in a)}")
    print(f"answers ${sum(r['usd'] for r in answers):.2f}  judging ${sum(r['usd'] for r in scores):.2f}")


if __name__ == "__main__":
    assert abs(cost("gpt-5.5", 1_000_000, 100_000) - 8.0) < 1e-9
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode != "report":
        blobs = AzureStore()
        rows = {setup: read_jsonl(config.RESULTS / name)[: 1 if mode == "smoke" else 20]
                for setup, name in SETUPS.items()}
        suffix = "_smoke" if mode == "smoke" else ""
        run_jobs(answer, [((s, m, r["question"]), (s, m, r)) for s in SETUPS for m in PRICES for r in rows[s]],
                 OUT / f"answers{suffix}.jsonl", lambda r: (r["setup"], r["model"], r["question"]))
        by_question = {(s, r["question"]): r for s in SETUPS for r in rows[s]}
        answered = read_jsonl(OUT / f"answers{suffix}.jsonl")
        run_jobs(judge, [((a["setup"], a["model"], a["question"], j), (a, j, by_question[a["setup"], a["question"]]))
                         for a in answered for j in JUDGES],
                 OUT / f"scores{suffix}.jsonl", lambda r: (r["setup"], r["model"], r["question"], r["judge"]))
    if mode != "smoke":
        report()

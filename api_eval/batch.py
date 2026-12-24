"""Answer and judge all questions through the Anthropic and OpenAI batch APIs.

Usage: batch.py test   one live request of each shape per provider
       batch.py run    submit, poll and collect until done (safe to stop and rerun)
"""
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from run import JUDGES, PRICES, SCHEMA, claude, gpt
from index import OUT
from text_rag.base import PROMPT as TEXT_PROMPT
from text_rag.base import format_passages
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.azure_store import AzureStore
from vision_embeddings_evaluation.evaluator import JUDGE_PROMPT, read_jsonl
from vision_embeddings_evaluation.query import PROMPT as IMAGE_PROMPT

MAIN = [f"{f}-{m}" for f in ("images", "llamaindex", "chonkie") for m in ("gemma", "qwen", "granite", "granite-multi")]
MAIN += ["openai"]  # bm25 is scored on retrieval only
MAIN_MODELS = ["claude-sonnet-5-5", "gpt-5.4"]
MODEL_SETUPS = ["images-qwen", "llamaindex-qwen", "images-granite-multi", "llamaindex-granite-multi"]
CORRECT_PROMPT = """Grade an answer against the expected answer.
answer_correctness, from 0 to 1: agreement with the expected answer (facts, completeness).
An answer that says the information is missing scores 0.

Question: {question}
Expected answer: {expected_answer}
Assistant answer: {assistant_answer}"""
CORRECT_SCHEMA = {"type": "object", "properties": {"answer_correctness": {"type": "number"}},
                  "required": ["answer_correctness"], "additionalProperties": False}
CHUNK, IN_FLIGHT, TRIES, BUDGET = 2000, 3, 3, 550.0  # USD; the approved estimate was about 435
ANSWERS, SCORES = OUT / "full_answers.jsonl", OUT / "full_scores.jsonl"
STATE, FILES = OUT / "batches.json", OUT / "file_ids.json"


@lru_cache(maxsize=None)
def rows(setup: str) -> dict:
    return {r["question"]: r for r in read_jsonl(OUT / f"retrieval_{setup}.jsonl")}


def provider(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


def page_key(blob_name: str) -> str:
    return blob_name.split("/", 1)[1]  # the same page is stored once per embedding model


def answer_jobs() -> list[dict]:
    cells = dict.fromkeys([(s, m) for s in MAIN for m in MAIN_MODELS] + [(s, m) for s in MODEL_SETUPS for m in PRICES])
    return [{"kind": "answer", "setup": s, "model": m, "question": q} for s, m in cells for q in rows(s)]


def judge_jobs() -> list[dict]:
    jobs = []
    for a in read_jsonl(ANSWERS):
        base = {"setup": a["setup"], "question": a["question"], "answerer": a["model"], "answer": a["text"]}
        jobs += [{**base, "kind": "correct", "model": j} for j in JUDGES]
        if a["setup"] in MAIN and a["model"] in MAIN_MODELS:
            jobs.append({**base, "kind": "pages", "model": "gpt-5.4-mini"})
    return jobs


def ident(job: dict) -> str:
    fields = ("kind", "setup", "model", "question", "answerer")
    return hashlib.sha1("|".join(job.get(f, "") for f in fields).encode()).hexdigest()


def request(job: dict) -> tuple[str, list[str], dict | None]:
    """(prompt, page blob names, JSON schema) for one job."""
    row = rows(job["setup"])[job["question"]]
    images = [h["blob_name"] for h in row["retrieved"][: config.CONTEXT_K]] if "retrieved" in row else []
    if job["kind"] == "correct":
        return CORRECT_PROMPT.format(**row, assistant_answer=job["answer"]), [], CORRECT_SCHEMA
    if job["kind"] == "answer":
        if images:
            pages = "\n".join(f"{i}. {h['paper_name']} p.{h['page_number']}"
                              for i, h in enumerate(row["retrieved"][: config.CONTEXT_K], 1))
            return IMAGE_PROMPT.format(pages=pages, question=job["question"]), images, None
        return TEXT_PROMPT.format(passages=format_passages(row["context"]), question=job["question"]), [], None
    prompt = JUDGE_PROMPT.format(**row, assistant_answer=job["answer"])
    if not images:
        prompt = prompt.replace("The images are the retrieved pages.", "The retrieved passages follow.")
        prompt = prompt.replace("pages", "passages") + "\n\nRetrieved passages:\n" + format_passages(row["context"])
    return prompt, images, SCHEMA


def body(job: dict, file_ids: dict) -> dict:
    """Request body for Anthropic Messages or OpenAI Responses."""
    prompt, images, schema = request(job)
    ids = [file_ids[f"{provider(job['model'])}|{page_key(b)}"] for b in images]
    if provider(job["model"]) == "anthropic":
        content = [{"type": "image", "source": {"type": "file", "file_id": i}} for i in ids]
        output = {"effort": "low"}
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        return {"model": job["model"], "max_tokens": 4096, "output_config": output,
                "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]}
    content = [{"type": "input_image", "file_id": i, "detail": "auto"} for i in ids]
    out = {"model": job["model"], "max_output_tokens": 4096, "reasoning": {"effort": "low"},
           "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}, *content]}]}
    if schema:
        out["text"] = {"format": {"type": "json_schema", "name": "scores", "strict": True, "schema": schema}}
    return out


def upload_pages(jobs: list[dict]) -> dict:
    """Upload each page image once per provider and remember its file id."""
    file_ids = json.loads(FILES.read_text()) if FILES.exists() else {}
    wanted = {}
    for job in jobs:
        for blob in request(job)[1]:
            key = f"{provider(job['model'])}|{page_key(blob)}"
            if key not in file_ids:
                wanted[key] = blob
    if not wanted:
        return file_ids
    store = AzureStore()

    def upload(item):
        key, blob = item
        data = io.BytesIO(store.download(blob))
        if key.startswith("anthropic"):
            return key, claude.files.upload(file=("page.png", data, "image/png")).id
        return key, gpt.files.create(file=("page.png", data, "image/png"), purpose="vision").id

    with ThreadPoolExecutor(6) as pool:
        for n, (key, file_id) in enumerate(pool.map(upload, wanted.items()), 1):
            file_ids[key] = file_id
            if n % 50 == 0 or n == len(wanted):
                FILES.write_text(json.dumps(file_ids))
                print(f"uploaded {n}/{len(wanted)} page images", flush=True)
    return file_ids


def record(job: dict, text: str, tokens_in: int, tokens_out: int, stop: str, factor=0.5):
    """Raises if a judge reply is not the expected JSON, so the job is retried."""
    price_in, price_out = PRICES[job["model"]]
    row = {k: v for k, v in job.items() if k != "answer"}
    row |= {"id": ident(job), "in": tokens_in, "out": tokens_out, "stop": stop,
            "usd": factor * (tokens_in * price_in + tokens_out * price_out) / 1e6}
    if job["kind"] == "answer":
        if not text:
            raise ValueError(f"empty answer ({stop})")
        row["text"] = text
    else:
        row |= {k: min(1.0, max(0.0, v)) for k, v in json.loads(text).items()}
    with (ANSWERS if job["kind"] == "answer" else SCORES).open("a") as f:
        f.write(json.dumps(row) + "\n")


def parse_openai(response: dict) -> tuple[str, int, int, str]:
    text = "".join(c.get("text", "") for o in response["output"] if o["type"] == "message" for c in o["content"])
    return text, response["usage"]["input_tokens"], response["usage"]["output_tokens"], response["status"]


def parse_claude(message) -> tuple[str, int, int, str]:
    text = "".join(b.text for b in message.content if b.type == "text")
    return text, message.usage.input_tokens, message.usage.output_tokens, message.stop_reason


def submit(model: str, jobs: list[dict], file_ids: dict) -> str:
    if provider(model) == "anthropic":
        requests = [{"custom_id": ident(j), "params": body(j, file_ids)} for j in jobs]
        return claude.messages.batches.create(requests=requests).id
    lines = "".join(json.dumps({"custom_id": ident(j), "method": "POST", "url": "/v1/responses",
                                "body": body(j, file_ids)}) + "\n" for j in jobs)
    upload = gpt.files.create(file=("batch.jsonl", io.BytesIO(lines.encode())), purpose="batch")
    return gpt.batches.create(input_file_id=upload.id, endpoint="/v1/responses", completion_window="24h").id


def collect(batch_id: str, info: dict, jobs: dict) -> str | None:
    """Store the results of a finished batch. None while it is still running."""
    results, errors = [], []
    if info["provider"] == "anthropic":
        if claude.messages.batches.retrieve(batch_id).processing_status != "ended":
            return None
        for line in claude.messages.batches.results(batch_id):
            if line.result.type == "succeeded":
                results.append((line.custom_id, parse_claude(line.result.message)))
            else:
                errors.append(line.result.model_dump_json()[:200])
    else:
        batch = gpt.batches.retrieve(batch_id)
        if batch.status not in ("completed", "failed", "expired", "cancelled"):
            return None
        if batch.errors and batch.errors.data:
            errors.append(f"{batch.errors.data[0].code}: {batch.errors.data[0].message}"[:200])
        for file_id in (batch.output_file_id, batch.error_file_id):
            for line in map(json.loads, gpt.files.content(file_id).text.splitlines() if file_id else []):
                response = line.get("response") or {}
                if response.get("status_code") == 200:
                    results.append((line["custom_id"], parse_openai(response["body"])))
                else:
                    errors.append(json.dumps(line)[:200])
    stored = 0
    for custom_id, parsed in results:
        try:
            if custom_id in jobs:
                record(jobs[custom_id], *parsed)
                stored += 1
        except (ValueError, KeyError) as e:
            errors.append(str(e)[:200])
    return f"{stored} stored, {len(info['ids']) - stored} not; {errors[:1]}"


def run_all():
    state = json.loads(STATE.read_text()) if STATE.exists() else {"batches": {}, "tries": {}}
    answers = answer_jobs()
    assert len({ident(j) for j in answers}) == len(answers)
    print(f"{len(answers)} answers to produce", flush=True)
    file_ids = upload_pages(answers)
    while True:
        jobs = {ident(j): j for j in answers + judge_jobs()}
        for batch_id, info in list(state["batches"].items()):
            summary = collect(batch_id, info, jobs)
            if summary:
                print(f"collected {info['model']}: {summary}", flush=True)
                del state["batches"][batch_id]
                STATE.write_text(json.dumps(state))
        done = {r["id"] for path in (ANSWERS, SCORES) for r in read_jsonl(path)}
        jobs = {ident(j): j for j in answers + judge_jobs()}
        flying = {i for info in state["batches"].values() for i in info["ids"]}
        todo = [(i, j) for i, j in jobs.items()
                if i not in done and i not in flying and state["tries"].get(i, 0) < TRIES]
        spent = sum(r["usd"] for path in (ANSWERS, SCORES) for r in read_jsonl(path))
        if spent >= BUDGET:
            print(f"BUDGET STOP: ${spent:.2f} spent, not submitting more", flush=True)
            todo = []
        if not todo and not state["batches"]:
            missing = len(jobs) - len(done & set(jobs))
            print(f"finished: ${spent:.2f} spent, {missing} jobs without a result", flush=True)
            return
        for model in PRICES:
            mine = [(i, j) for i, j in todo if j["model"] == model]
            flying_now = sum(info["model"] == model for info in state["batches"].values())
            # judge jobs trickle in as answers land: wait for a full chunk unless nothing else is running
            # OpenAI allows 1000 requests/minute per account: one OpenAI batch at a time
            limit = IN_FLIGHT
            if provider(model) == "openai":
                limit, flying_now = 1, sum(info["provider"] == "openai" for info in state["batches"].values())
            while mine and flying_now < limit:
                chunk, mine = mine[:CHUNK], mine[CHUNK:]
                try:
                    batch_id = submit(model, [j for _, j in chunk], file_ids)
                except Exception as e:
                    print(f"submit {model} failed: {type(e).__name__} {str(e)[:200]}", flush=True)
                    break
                for i, _ in chunk:
                    state["tries"][i] = state["tries"].get(i, 0) + 1
                state["batches"][batch_id] = {"provider": provider(model), "model": model, "ids": [i for i, _ in chunk]}
                STATE.write_text(json.dumps(state))
                flying_now += 1
                print(f"submitted {model}: {len(chunk)} ({len(mine)} waiting, ${spent:.2f} spent)", flush=True)
        time.sleep(120)


def test():
    """Same bodies as the batches, sent directly, so a wrong shape shows before submitting."""
    question = next(iter(rows("images-qwen")))
    for model in ("claude-haiku-5-5", "gpt-5.4-mini"):
        base = {"setup": "images-qwen", "model": model, "question": question, "answerer": "x", "answer": "unknown"}
        jobs = [{**base, "kind": k} for k in ("answer", "correct", "pages")]
        file_ids = upload_pages(jobs)
        for job in jobs:
            if provider(model) == "anthropic":
                parsed = parse_claude(claude.messages.create(**body(job, file_ids)))
            else:
                parsed = parse_openai(gpt.responses.create(**body(job, file_ids)).model_dump())
            print(model, job["kind"], parsed[1:], parsed[0][:150].replace("\n", " "))


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else run_all()

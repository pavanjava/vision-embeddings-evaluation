"""Tables and figure data for the LRE draft, from whatever results exist so far.

Usage: analyze.py   (rerun after the batch run finishes; incomplete cells print as "pending")
"""
import json
from statistics import mean

import numpy as np

from batch import ANSWERS, MAIN, MODEL_SETUPS, SCORES, page_key, rows
from index import OUT
from run import PRICES
from vision_embeddings_evaluation import config
from vision_embeddings_evaluation.evaluator import read_jsonl

GEN = config.ROOT / "paper_lre" / "generated"
JUDGE = "claude-sonnet-5-5"  # the only judge that has scored every finished answer
KINDS = ["general", "figure", "table", "equation"]
ENCODERS = {"gemma": "EmbeddingGemma 2", "qwen": "Qwen3-VL", "granite": "Granite single", "granite-multi": "Granite multi"}
FRAMES = {"images": "Page image", "llamaindex": "LlamaIndex", "chonkie": "Chonkie"}
PENDING = r"\pending"


def label(setup: str) -> str:
    if setup in ("openai", "bm25"):
        return {"openai": "text-embedding-3-large", "bm25": "BM25"}[setup]
    frame, encoder = setup.split("-", 1)
    return f"{ENCODERS[encoder]}, {FRAMES[frame].lower()}"


def cluster_ci(values: list[float], papers: list[str], n=10_000, seed=0) -> tuple[float, float, float]:
    """Mean and 95% percentile interval, resampling whole papers."""
    names = sorted(set(papers))
    sums = np.array([sum(v for v, p in zip(values, papers) if p == name) for name in names])
    counts = np.array([papers.count(name) for name in names])
    draw = np.random.default_rng(seed).integers(0, len(names), (n, len(names)))
    boot = sums[draw].sum(1) / counts[draw].sum(1)
    return float(np.mean(values)), *np.percentile(boot, [2.5, 97.5]).tolist()


def table(name: str, head: list[str], body: list[list[str]], spec: str):
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(head) + r"\\", r"\midrule"]
    lines += [" & ".join(r) + r"\\" for r in body]
    (GEN / f"{name}.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


def best(values: list, fmt="{:.3f}") -> list[str]:
    """Format a column, shading its best value; None means not finished."""
    done = [v for v in values if v is not None]
    top = fmt.format(max(done)) if done else ""
    return [PENDING if v is None else rf"\win{{{top}}}" if fmt.format(v) == top else fmt.format(v) for v in values]


def columns(body_values: list[list], fmt="{:.3f}") -> list[list[str]]:
    return [list(r) for r in zip(*(best(list(c), fmt) for c in zip(*body_values)))]


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    answers = read_jsonl(ANSWERS)
    judged = {(s["setup"], s["answerer"], s["question"]): s["answer_correctness"]
              for s in read_jsonl(SCORES) if s["kind"] == "correct" and s["model"] == JUDGE}
    cells: dict = {}
    for a in answers:
        cells.setdefault((a["setup"], a["model"]), {})[a["question"]] = a
    questions = list(rows("images-qwen"))
    total = len(questions)
    paper = {q: r["paper_name"] for q, r in rows("images-qwen").items()}
    kind = {q: r["kind"] for q, r in rows("images-qwen").items()}

    def scores(setup, model, only=None):
        """Per-question correctness, or None unless every answer of the cell is judged."""
        wanted = [q for q in questions if only is None or kind[q] == only]
        if not all((setup, model, q) in judged for q in wanted):
            return None
        return [judged[setup, model, q] for q in wanted]

    avg = lambda v: None if v is None else mean(v)
    setups = MAIN + ["bm25"]

    metrics = ["hit@1", "hit@5", "mrr", "ndcg@5"]
    values = [[mean(r[m] for r in rows(s).values()) for m in metrics] for s in setups]
    table("retrieval", ["Setup", "hit@1", "hit@5", "MRR", "nDCG@5"],
          [[label(s), *v] for s, v in zip(setups, columns(values))], "lrrrr")

    values = [[mean(r["mrr"] for r in rows(s).values() if r["kind"] == k) for k in KINDS] for s in setups]
    heads = [f"{k.title()} ({sum(x == k for x in kind.values())})" for k in KINDS]
    table("mrr_kind", ["Setup", *heads], [[label(s), *v] for s, v in zip(setups, columns(values))], "lrrrr")

    values = [[avg(scores(s, "claude-sonnet-5-5", k)) for k in [None, *KINDS]] + [avg(scores(s, "gpt-5.4"))]
              for s in MAIN]
    table("answers", ["Setup", "All", *[k.title() for k in KINDS], "All"],
          [[label(s), *v] for s, v in zip(MAIN, columns(values))], "lrrrrr|r")

    values = [[avg(scores(s, m)) for s in MODEL_SETUPS] for m in PRICES]
    cost = []
    for m in PRICES:
        mine = [a["usd"] for s in MODEL_SETUPS if s.startswith("images") for a in cells.get((s, m), {}).values()]
        tokens = [a["in"] for s in MODEL_SETUPS if s.startswith("images") for a in cells.get((s, m), {}).values()]
        cost.append([f"{1000 * mean(mine):.2f}", f"{mean(tokens):,.0f}"] if mine else [PENDING, PENDING])
    table("models", ["Model", "Qwen img", "Qwen text", "Gr. img", "Gr. text", r"USD/1k", "In tok."],
          [[m, *v, *c] for m, v, c in zip(PRICES, columns(values), cost)], "lrrrr|rr")

    groups = {"general": [q for q in questions if kind[q] == "general"],
              "structural": [q for q in questions if kind[q] != "general"]}
    body = []
    for encoder, name in ENCODERS.items():
        for text in ("llamaindex", "chonkie"):
            row = [name, FRAMES[text]]
            for metric in ("mrr", "correct"):
                for group in groups.values():
                    diff = []
                    for q in group:
                        keys = [(f"{f}-{encoder}", "claude-sonnet-5-5", q) for f in ("images", text)]
                        x, y = [rows(k[0])[q]["mrr"] if metric == "mrr" else judged[k] for k in keys]
                        diff.append(x - y)
                    m, lo, hi = cluster_ci(diff, [paper[q] for q in group])
                    cell = rf"\shortstack{{{m:+.3f}\\{{}}[{lo:+.2f}, {hi:+.2f}]}}"
                    row.append(rf"\win{{{cell}}}" if lo > 0 or hi < 0 else cell)
                    print(f"{encoder:14}{text:11}{metric:8}{group is groups['general']!s:6}{m:+.3f} [{lo:+.3f},{hi:+.3f}]")
            body.append(row)
    table("paired", ["Encoder", "Text toolkit", "General", "Structural", "General", "Structural"], body, "llrrrr")

    # does the answer follow retrieval? split by whether the gold page reached the model
    body = []
    for s in MAIN:
        got = scores(s, "claude-sonnet-5-5")
        if got is None:
            continue
        hit, miss, silent = [], [], 0
        for q, v in zip(questions, got):
            r = rows(s)[q]
            context = r["retrieved"][: config.CONTEXT_K] if "retrieved" in r else r["context"]
            (hit if any((c["paper_name"], c["page_number"]) == (r["paper_name"], r["page_number"]) for c in context)
             else miss).append(v)
            silent += "do not contain" in cells[s, "claude-sonnet-5-5"][q]["text"].lower()
        body.append([label(s), f"{len(hit) / total:.3f}", f"{mean(hit):.3f}", f"{mean(miss):.3f}", f"{silent / total:.3f}"])
    table("context", ["Setup", "Gold in context", "Correct if in", "Correct if out", "Reports missing"], body, "lrrrr")

    for frame in FRAMES:
        for name, get in (("mrr", lambda s, k: mean(r["mrr"] for r in rows(s).values() if r["kind"] == k)),
                          ("corr", lambda s, k: avg(scores(s, "claude-sonnet-5-5", k)))):
            for k in KINDS:
                points = [(i, get(f"{frame}-{e}", k)) for i, e in enumerate(ENCODERS)]
                (GEN / f"{name}_{k}_{frame}.dat").write_text(
                    "x y\n" + "".join(f"{i} {v:.4f}\n" for i, v in points if v is not None))

    done = {(a["setup"], a["model"]) for a in answers if len(cells[a["setup"], a["model"]]) == total}
    print(f"{len(answers)} answers, {len(judged)} judged by {JUDGE}, {len(done)} complete cells", flush=True)
    for name in ("retrieval", "mrr_kind", "answers", "models", "paired", "context"):
        print(f"== {name}\n" + (GEN / f"{name}.tex").read_text().replace(r"\win", "*"))


if __name__ == "__main__":
    mid, low, high = cluster_ci([1, 1, 0, 0], ["a", "a", "b", "b"])
    assert (mid, low, high) == (0.5, 0.0, 1.0)
    assert best([0.1, None, 0.2]) == ["0.100", PENDING, r"\win{0.200}"]
    main()

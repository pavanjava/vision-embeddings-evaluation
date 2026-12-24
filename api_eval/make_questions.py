"""Draft figure, table and equation questions for every paper. The team reviews the CSV.

Claude writes half the papers and GPT the other half. Usage: make_questions.py
"""
import base64
import csv
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run
from index import CORPUS, OUT, prepare
from vision_embeddings_evaluation.ingester import render_pdf

WRITERS = ["claude-opus-5-5", "gpt-5.5"]
MAX_PAGES = 14
KINDS = ["figure", "table", "equation"]
PROMPT = """The images are pages of the research paper "{paper}". Their page numbers, in order, are {pages}.

Write 10 questions for a retrieval test: about 5 answered by a figure, 4 by a table and 1 by an equation.
If the pages hold fewer of one kind, write more of the others. Each question must:
- be answerable only from that figure, table or equation, not from the running text;
- have one short, checkable answer (a value, a name or a short list) that you have read exactly from the page;
- name the paper or its method, so it makes sense among many papers;
- give the page number (from the list above) that holds the answer;
- not mention figure, table or page numbers."""
ITEM = {"type": "object", "additionalProperties": False, "required": ["kind", "page_number", "question", "expected_answer"],
        "properties": {"kind": {"type": "string", "enum": KINDS}, "page_number": {"type": "integer"},
                       "question": {"type": "string"}, "expected_answer": {"type": "string"}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["questions"],
          "properties": {"questions": {"type": "array", "items": ITEM}}}


def visual_pages(pdf: Path) -> list[int]:
    """Pages with a figure or table caption, evenly thinned to MAX_PAGES."""
    text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    found = [n for n, page in enumerate(text.split("\f"), 1)
             if re.search(r"(?m)^\s*(Fig\.|Figure|Table|TABLE)\s*[0-9IVX]+", page)]
    found = found or list(range(1, len(text.split("\f"))))  # captions not detected: take every page
    step = max(1, len(found) / MAX_PAGES)
    return [found[int(i * step)] for i in range(min(len(found), MAX_PAGES))]


def write_for(job: tuple[int, Path]) -> list[dict]:
    i, pdf = job
    cache = OUT / "drafts" / f"{pdf.stem}.json"
    if not cache.exists():
        model, pages = WRITERS[i % 2], visual_pages(pdf)
        with tempfile.TemporaryDirectory() as tmp:
            images = dict(render_pdf(pdf, Path(tmp)))
            data = [base64.b64encode(images[n].read_bytes()).decode() for n in pages]
        reply = run.call(model, PROMPT.format(paper=pdf.stem, pages=pages), data, SCHEMA)
        rows = [{**q, "paper_name": pdf.stem, "writer": model} for q in json.loads(reply["text"])["questions"]
                if q["page_number"] in pages]
        cache.write_text(json.dumps(rows))
        print(f"{model:16} {len(rows):2} questions  ${reply['usd']:.2f}  {pdf.stem}", flush=True)
    return json.loads(cache.read_text())


if __name__ == "__main__":
    prepare()
    (OUT / "drafts").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        rows = [q for paper in pool.map(write_for, enumerate(sorted(CORPUS.glob("*.pdf")))) for q in paper]
    sheet = OUT / "structure_questions_for_review.csv"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; not overwriting your review")
    with sheet.open("w", newline="") as f:
        writer = csv.DictWriter(f, ["keep (y/n)", "reviewer", "kind", "paper_name", "page_number", "question",
                                    "expected_answer", "writer"], restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), {k: sum(r["kind"] == k for r in rows) for k in KINDS}, "->", sheet)

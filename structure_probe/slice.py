"""Split existing results for the 50 questions by the content type that holds the answer."""
import json
from statistics import mean

T = {"table": [5,7,8,12,14,32,33,34,35,36,38,43], "equation": [19,20,23,24,25,26,27,28,39], "figure": [48,49]}
gold = [json.loads(l) for l in open("dataset/golden_2papers.jsonl")]
kind = {g["question"]: next((k for k, v in T.items() if i in v), "prose") for i, g in enumerate(gold)}

for metric, part in (("mrr", "answers"), ("answer_correctness", "scores")):
    print(f"\n{metric:24}" + "".join(f"{k}({sum(v == k for v in kind.values())})".rjust(14) for k in ("prose", *T)))
    for fw in ("", "llamaindex-", "chonkie-"):
        for m in ("gemma", "qwen", "granite", "granite-multi"):
            rows = [json.loads(l) for l in open(f"results/{fw}{m}_{part}.jsonl")]
            print(f"{(fw or 'images-') + m:24}" + "".join(
                f"{mean(r[metric] for r in rows if kind.get(r['question']) == k):14.3f}" for k in ("prose", *T)))

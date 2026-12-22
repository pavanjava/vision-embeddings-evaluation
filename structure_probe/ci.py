"""Paired bootstrap 95% CI of images minus text page-ranking MRR on the probe questions."""
import json
import random
from pathlib import Path

R = json.loads((Path(__file__).parent / "results/retrieval.json").read_text())
for kind in ("figure", "table"):
    for m in ("gemma", "qwen", "granite", "granite-multi"):
        for fw in ("llamaindex", "chonkie"):
            d = [a["mrr"] - b["mrr"] for a, b in zip(R[f"images-{m}"], R[f"{fw}-{m}"]) if a["kind"] == kind]
            random.seed(0)
            s = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(10000))
            print(f"{kind:7} {m:14} images-{fw:11} {sum(d)/len(d):+.3f} [{s[250]:+.3f},{s[9750]:+.3f}]", "*" if s[250] > 0 or s[9750] < 0 else "")

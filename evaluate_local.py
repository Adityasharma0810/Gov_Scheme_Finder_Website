"""Run the Colab questions using text from the same records, not rendered images.
Stop the site first so that two local workers do not compete for VRAM.
"""
import json
import re
import time
from statistics import median

from patram_runtime import Patram, BASE, torch


def evaluate():
    fixture = json.loads((BASE/"models/benchmark/settings.json").read_text())
    model = Patram()
    print(model.info, flush=True)
    report = dict(**model.info, input="catalogue text", answers=[])
    for row in fixture["tests"]:
        prompt = ("Answer briefly using only this document. Do not infer missing facts.\n"
                  + row["title"] + "\n" + row["document"]+"\nQuestion: "+row["question"])
        start = time.perf_counter()
        answer = model.generate(prompt, fixture["max_tokens"])
        elapsed = time.perf_counter() - start
        passed = all(re.search(p, answer, re.I | re.S) for p in row["patterns"])
        report["answers"].append(dict(id=row["id"], passed=passed, expected=row["expected"],
                                      answer=answer, seconds=round(elapsed, 2)))
        print(report["answers"][-1], flush=True)
    report["hits"] = sum(t["passed"] for t in report["answers"])
    report["median_seconds"] = median(t["seconds"] for t in report["answers"])
    if model.device.type == "cuda":
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated()//2**20
        report["peak_reserved_mib"] = torch.cuda.max_memory_reserved()//2**20
    (BASE/"local-evaluation.json").write_text(json.dumps(report,indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate()


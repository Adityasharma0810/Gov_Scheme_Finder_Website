"""Check the scheme PDFs offline or time a new batch-one Patram run."""

import argparse
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pypdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def page_text(page):
    return " ".join(page.extract_text().split())


def check_inputs():
    cases = json.loads((HERE / "scheme-checks.json").read_text("utf-8"))["answers"]
    jobs = json.loads(subprocess.check_output(["node", "evaluation/prompts.mjs"], cwd=ROOT))
    original = pypdf.PdfReader(HERE / "briefs.pdf")
    if len({item["id"] for item in cases}) != 30 or len(original.pages) != 30:
        raise ValueError("Expected 30 different catalogue records and 30 pages")
    inputs = zip(cases, jobs, original.pages, strict=True)
    for number, (case, job, page) in enumerate(inputs, 1):
        if case["page"] != number or case["id"] != job["id"]:
            raise ValueError(f"Record mismatch on page {number}")
        path = HERE / "documents" / f"{number:02d}-{case['id']}.pdf"
        single = pypdf.PdfReader(path)
        text = page_text(page)
        if len(single.pages) != 1 or page_text(single.pages[0]) != text:
            raise ValueError(f"Different text in {path.name}")
        if text != " ".join(job.pop("document").split()):
            raise ValueError(f"Catalogue excerpt changed for {path.name}")
        if not re.search(case["pattern"], text, re.I | re.S):
            raise ValueError(f"Expected fact missing from {path.name}")
        job["path"] = path
    print(f"Checked {len(jobs)} documents against the original PDF and app prompts.")
    return jobs


def measure(jobs, energy):
    sys.path.insert(0, str(ROOT))
    from patram_runtime import Patram, torch

    model = Patram()
    cuda = model.device.type == "cuda"
    run = dict(
        device=model.info, batch_size=1, python=platform.python_version(),
        torch=torch.__version__, pypdf=pypdf.__version__, results=[],
    )
    print(model.info, flush=True)
    model.generate("Answer with one word. What is the capital of India?", 8)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if energy:
        import pynvml as nv

        if not cuda:
            raise ValueError("GPU energy requires CUDA. Omit --energy for CPU timing.")
        nv.nvmlInit()
    try:
        if energy:
            if nv.nvmlDeviceGetCount() != 1:
                raise ValueError("Only use --energy on a host with one NVIDIA GPU")
            handle = nv.nvmlDeviceGetHandleByIndex(0)
            run["driver"] = nv.nvmlSystemGetDriverVersion()
            run["start_mJ"] = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
        start = time.perf_counter()
        for job in jobs:
            tick = time.perf_counter()
            text = page_text(pypdf.PdfReader(job["path"]).pages[0])
            answer = model.generate(job["prefix"] + text + job["suffix"], job["limit"])
            if cuda:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - tick
            run["results"].append(dict(id=job["id"], answer=answer, seconds=seconds))
        run["elapsed_s"] = time.perf_counter() - start
        if energy:
            run["end_mJ"] = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
            if run["end_mJ"] <= run["start_mJ"]:
                raise RuntimeError("No valid energy delta")
    finally:
        if energy:
            nv.nvmlShutdown()
    if cuda:
        run["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() // 2**20
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run Patram and write a NEW JSON file")
    parser.add_argument("--energy", action="store_true", help="Record NVML energy counters")
    args = parser.parse_args()
    if args.energy and not args.run:
        parser.error("--energy requires --run")
    if args.run and args.run.exists():
        parser.error("Choose a new output filename to preserve saved measurements")
    jobs = check_inputs()
    if args.run:
        run = measure(jobs, args.energy)
        with args.run.open("x", encoding="utf-8") as output:
            json.dump(run, output, indent=2, ensure_ascii=False)
            output.write("\n")
        times = sorted(row["seconds"] for row in run["results"])
        p95 = times[math.ceil(0.95 * len(times)) - 1]
        print(f"{len(times) * 60 / run['elapsed_s']:.2f} pages/min, "
              f"median {statistics.median(times):.2f} s, p95 {p95:.2f} s")
        if args.energy:
            wh = (run['end_mJ'] - run['start_mJ']) / 3_600_000
            rate = json.loads((HERE / "measurements.json").read_text("utf-8"))[
                "gpu_electricity"
            ]["tariff_INR_per_kWh"]
            print(f"GPU energy {wh:.4f} Wh, INR {wh * rate / len(times):.4f} "
                  f"per 1,000 pages at INR {rate}/kWh (GPU electricity only)")


if __name__ == "__main__":
    main()

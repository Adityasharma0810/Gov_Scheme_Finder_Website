#@title Export and verify Patram 1.5 3-bit HQQ (run after the successful T4 benchmark)
from pathlib import Path
import json, shutil, zipfile, time, sys
from google.colab import files

def export_patram_3bit():
    if not all(k in globals() for k in ("ROOT","run","SRC","MODEL","REV","versions")):
        raise RuntimeError("Run in the connected runtime of the successful T4 benchmark. The results ZIP alone contains no model weights.")
    root = Path(ROOT)
    folder = root / "Patram15-HQQ-3bit"
    worker_file = root / "worker.py"
    if not (root/"hqq3.json").is_file() or not worker_file.is_file():
        raise RuntimeError("Missing benchmark result or worker. Use the same Colab runtime and run folder.")
    previous = json.loads((root/"hqq3.json").read_text())
    if previous.get("hits") != 8 or previous.get("status") != "ok" or len(previous["answers"]) != 8:
        raise RuntimeError("Expected the successful 8/8 HQQ-3 benchmark.")
    if "register_forward_pre_hook" not in worker_file.read_text():
        raise RuntimeError("The FP16 fix is missing. Use the patched T4 worker from your successful benchmark.")
    if not list(Path(SRC).glob("model-*.safetensors")):
        raise RuntimeError("Original model weights missing. Rerun the download cell first.")
    if shutil.disk_usage(root).free < 22*2**30:
        raise RuntimeError("Allow 22 GiB free space for saving and packaging.")
    stamp = str(time.time_ns())
    if folder.exists():
        folder.rename(root / ("previous-HQQ3-" + stamp))
    def verify(stage):
        obj = run(3, stage)
        if obj.get("status") != "ok":
            raise RuntimeError(stage + " failed. " + str(obj.get("error",""))[:1500])
        if obj.get("layers") != previous["layers"] or obj.get("hits") != 8:
            raise RuntimeError(stage + " did not reproduce the layer count and 8 checks. Inspect hqq3_" + stage + ".json.")
        return obj
    saved = verify("export")
    loaded = verify("reload")
    def outputs(obj):
        return [(a["id"],a["output"]) for a in obj["answers"]]
    if outputs(loaded) != outputs(saved):
        raise RuntimeError("Reloaded answers differ from the export run. Inspect the output files before relying on this checkpoint.")
    same = outputs(loaded) == outputs(previous)
    print("All 8 checks passed after reload. Exact match with earlier benchmark:", same)
    if not (folder/"config.json").is_file() or not list(folder.glob("*.safetensors")):
        raise RuntimeError("Checkpoint missing model files.")
    archive = root / ("Patram15-HQQ-3bit-" + stamp + ".zip")
    metadata = dict(model=MODEL,revision=REV,packages=versions,python=sys.version,format="HQQ 3-bit Transformers, not GGUF",same_as_benchmark=same,
                    note="Use FP16 and the alignment hooks from benchmark/worker.py. To repeat the test, move the extracted Patram15-HQQ-3bit folder next to worker.py inside benchmark, cd into benchmark, and run python worker.py 3 reload on a compatible CUDA host.")
    settings = json.loads((root/"settings.json").read_text())
    settings["src"] = "Patram15-HQQ-3bit"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in folder.rglob("*"):
            if p.is_file() and not p.is_symlink() and not any(part.startswith(".") or part=="__pycache__" for part in p.relative_to(folder).parts):
                z.write(p,p.relative_to(root).as_posix())
        z.writestr("benchmark/metadata.json",json.dumps(metadata,indent=2))
        z.writestr("benchmark/settings.json",json.dumps(settings,indent=2))
        z.write(worker_file,"benchmark/worker.py")
        z.writestr("benchmark/reload.json",json.dumps(loaded,indent=2))
    print("Verified HQQ download:",archive,round(archive.stat().st_size/2**30,2),"GiB")
    print("If browser download stalls, download this ZIP from the Colab Files sidebar before disconnecting.")
    files.download(str(archive))

export_patram_3bit()

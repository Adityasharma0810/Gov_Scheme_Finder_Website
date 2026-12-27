#@title 🔧 Recover Patram 3-bit Model + Verify + Save to Google Drive

import os
import sys
import json
import shutil
import time
import zipfile

from pathlib import Path
from tqdm.auto import tqdm

print("=" * 65)
print(" PATRAM 3-BIT CHECKPOINT RECOVERY")
print("=" * 65)

ROOT = Path(ROOT)
SRC = Path(SRC)

MODEL_FOLDER = ROOT / "Patram15-HQQ-3bit"

print("Checkpoint:", MODEL_FOLDER)

# ============================================================
# STEP 1 — Check whether quantized weights were saved
# ============================================================

weights = list(MODEL_FOLDER.glob("*.safetensors"))

if not weights:
    raise RuntimeError(
        "Quantized weights were not found. "
        "A corrected re-export will be required."
    )

weight_size = sum(
    f.stat().st_size for f in weights
) / 1024**3

print(f"\n✅ Found {len(weights)} quantized weight files")
print(f"✅ Quantized weight size: {weight_size:.2f} GiB")

for file in sorted(weights):
    print(
        f"  {file.name}: "
        f"{file.stat().st_size / 1024**2:.2f} MiB"
    )

# ============================================================
# STEP 2 — Verify quantized configuration
# ============================================================

config_path = MODEL_FOLDER / "config.json"

if not config_path.exists():
    raise RuntimeError("Quantized config.json is missing.")

config = json.loads(config_path.read_text())

quant_config = config.get("quantization_config", {})

print("\nQUANTIZATION CONFIGURATION")
print("-" * 60)

print(json.dumps(quant_config, indent=2)[:2000])

if not quant_config:
    raise RuntimeError(
        "Quantization configuration is missing. "
        "Do not overwrite the model configuration."
    )

if str(quant_config.get("quant_method", "")).lower() != "hqq":
    raise RuntimeError("Expected an HQQ checkpoint.")

print("\n✅ HQQ configuration detected")

# Verify all expected weight shards exist.

index_path = MODEL_FOLDER / "model.safetensors.index.json"

if index_path.exists():

    index = json.loads(index_path.read_text())

    expected_shards = set(index["weight_map"].values())

    missing_shards = [
        name for name in expected_shards
        if not (MODEL_FOLDER / name).exists()
    ]

    if missing_shards:
        raise RuntimeError(
            f"Missing model shards: {missing_shards}"
        )

    print("✅ All expected weight shards found")

# ============================================================
# STEP 3 — Recover processor and tokenizer from original model
# ============================================================

print("\nRecovering original processor files...")

processor_files = {
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "generation_config.json",
    "LICENSE",
    "NOTICE",
    "README.md"
}

copied = []

for source_file in SRC.iterdir():

    if not source_file.is_file():
        continue

    # Preserve quantized config and weights.
    if source_file.name == "config.json":
        continue

    if (
        source_file.name in processor_files
        or source_file.suffix == ".py"
    ):

        destination = MODEL_FOLDER / source_file.name

        shutil.copy2(source_file, destination)

        copied.append(source_file.name)

        print(f"✅ {source_file.name}")

print(f"\n✅ Recovered {len(copied)} supporting files")

# ============================================================
# STEP 4 — Confirm essential processor files
# ============================================================

essential = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "preprocessor_config.json",
    "processing_patram15.py",
    "modeling_patram15.py",
    "configuration_patram15.py"
]

missing_files = [
    name for name in essential
    if not (MODEL_FOLDER / name).exists()
]

if missing_files:
    raise RuntimeError(
        f"Missing supporting files: {missing_files}"
    )

print("\n✅ Processor recovery complete")
print("✅ Original quantized weights preserved")
print("✅ Original quantization configuration preserved")

# ============================================================
# STEP 5 — Patch worker for future exports
# ============================================================

worker_path = ROOT / "worker.py"

worker_code = worker_path.read_text(encoding="utf-8")

old_line = "processor.save_pretrained(checkpoint)"

replacement = """# Recover original processor assets directly.
        for asset in src.iterdir():
            if asset.is_file() and (
                asset.suffix == '.py'
                or asset.name in (
                    'processor_config.json',
                    'preprocessor_config.json',
                    'video_preprocessor_config.json',
                    'tokenizer.json',
                    'tokenizer_config.json',
                    'special_tokens_map.json',
                    'added_tokens.json',
                    'chat_template.jinja',
                    'vocab.json',
                    'merges.txt'
                )
            ):
                shutil.copy2(asset, checkpoint / asset.name)"""

if old_line in worker_code:

    fixed_code = worker_code.replace(
        old_line,
        replacement
    )

    compile(fixed_code, "worker.py", "exec")

    backup = ROOT / "worker_before_processor_fix.py"

    if not backup.exists():
        shutil.copy2(worker_path, backup)

    worker_path.write_text(
        fixed_code,
        encoding="utf-8"
    )

    print("✅ Future processor export error patched")

# ============================================================
# STEP 6 — Reload existing quantized model
# No requantization or redownload
# ============================================================

print("\n" + "=" * 65)
print(" RELOADING RECOVERED 3-BIT MODEL")
print("=" * 65)

print("Loading saved quantized weights...")
print("Running eight government scheme questions...")

start = time.time()

loaded = run(3, "reload")

elapsed = round((time.time() - start) / 60, 2)

if loaded.get("status") != "ok":

    print("\n❌ RELOAD ERROR")
    print(loaded.get("error", "Unknown error"))

    print("\nDETAILED TRACEBACK")
    print(loaded.get("trace", ""))

    diagnostic_path = ROOT / "hqq3_reload.json"

    if diagnostic_path.exists():

        print("Diagnostic file in Colab:", diagnostic_path)

    raise RuntimeError(
        "Weights are preserved, but reload verification failed. "
        "Share the diagnostic report."
    )

print("\n✅ Model loaded successfully")
print(f"✅ Verification time: {elapsed} minutes")

# ============================================================
# STEP 7 — Verify output quality
# ============================================================

previous = json.loads(
    (ROOT / "hqq3.json").read_text()
)

print("\n" + "=" * 65)
print(" MODEL VERIFICATION RESULTS")
print("=" * 65)

print(f"Original score: {previous['hits']}/8")
print(f"Reloaded score: {loaded['hits']}/8")
print(f"Quantized layers: {loaded['layers']}")
print(f"Precision: {loaded['dtype']}")

print(
    f"Peak VRAM: "
    f"{loaded.get('screen_mib')} MiB"
)

print(
    f"Median response: "
    f"{loaded.get('median_seconds')} seconds"
)

original_answers = [
    x["output"] for x in previous["answers"]
]

reloaded_answers = [
    x["output"] for x in loaded["answers"]
]

identical = original_answers == reloaded_answers

print(f"Identical answers: {identical}")

print("\nSAMPLE MODEL ANSWERS")
print("-" * 60)

for answer in loaded["answers"]:

    symbol = "✅" if answer["passed"] else "❌"

    print(
        f"{symbol} {answer['id']}: "
        f"{answer['output']}"
    )

if (
    loaded.get("hits") != 8
    or loaded.get("layers") != previous.get("layers")
):

    raise RuntimeError(
        "Reloaded model did not reproduce the expected "
        "benchmark performance."
    )

print("\n✅ All eight benchmark checks passed")

# ============================================================
# STEP 8 — Package the recovered model
# ============================================================

print("\n" + "=" * 65)
print(" CREATING MODEL ZIP")
print("=" * 65)

ZIP_PATH = ROOT / (
    f"Patram15-HQQ-3bit-{time.time_ns()}.zip"
)

model_files = [
    f for f in sorted(MODEL_FOLDER.rglob("*"))
    if f.is_file() and not f.is_symlink()
    and not any(x.startswith(".") or x=="__pycache__" for x in f.relative_to(MODEL_FOLDER).parts)
]
model_bytes = sum(f.stat().st_size for f in model_files)

if shutil.disk_usage(ROOT).free < model_bytes + 1024**3:
    raise RuntimeError("Insufficient storage for ZIP archive.")

metadata = {
    "model": MODEL,
    "revision": REV,
    "quantization": "HQQ",
    "bits": 3,
    "precision": "FP16",
    "format": "Transformers Safetensors",
    "benchmark_score": loaded["hits"],
    "questions": 8,
    "identical_answers": identical,
    "quantized_layers": loaded["layers"],
    "peak_vram_mib": loaded.get("screen_mib"),
    "dependencies": versions,
    "python_version": sys.version,
    "processor_recovery": True,
    "requires_precision_hooks": True
}

with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_STORED,
    allowZip64=True
) as archive:

    with tqdm(total=model_bytes, desc="Packing model", unit="B", unit_scale=True, unit_divisor=1024) as bar:
        for file in model_files:
            info = zipfile.ZipInfo.from_file(file, file.relative_to(ROOT).as_posix())
            with file.open("rb") as source, archive.open(info,"w",force_zip64=True) as dest:
                for chunk in iter(lambda: source.read(8*1024**2), b""):
                    dest.write(chunk)
                    bar.update(len(chunk))

    archive.writestr(
        "benchmark/metadata.json",
        json.dumps(metadata, indent=2)
    )

    archive.writestr(
        "benchmark/reload_results.json",
        json.dumps(loaded, indent=2)
    )

    archive.write(
        worker_path,
        "benchmark/worker.py"
    )

    settings = json.loads(
        (ROOT / "settings.json").read_text()
    )

    settings["src"] = "Patram15-HQQ-3bit"

    archive.writestr(
        "benchmark/settings.json",
        json.dumps(settings, indent=2)
    )

# ============================================================
# STEP 9 — Verify ZIP integrity
# ============================================================

print("\nVerifying archive integrity...")

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    with tqdm(total=sum(i.file_size for i in archive.infolist()), desc="Verifying ZIP", unit="B", unit_scale=True, unit_divisor=1024) as bar:
        for member in archive.infolist():
            with archive.open(member) as stream:
                for chunk in iter(lambda: stream.read(8*1024**2), b""):
                    bar.update(len(chunk))  # ZipFile checks the CRC at EOF.

print("✅ ZIP integrity verified")

# ============================================================
# STEP 10 — Save to Google Drive
# ============================================================

final_size = ZIP_PATH.stat().st_size / 1024**3

original_size = sum(
    f.stat().st_size
    for f in SRC.glob("*.safetensors")
) / 1024**3

reduction = (1 - final_size / original_size) * 100

print("\n" + "=" * 65)
print(" 🎉 PATRAM 3-BIT MODEL RECOVERED")
print("=" * 65)

print(f"Original size:     {original_size:.2f} GiB")
print(f"Final ZIP size:    {final_size:.2f} GiB")
print(f"Size reduction:    {reduction:.2f}%")
print("Quantization:      3-bit HQQ")
print("Benchmark:         8/8")
print("Archive integrity: Passed")

print(f"\nDownload location:\n{ZIP_PATH}")

from pathlib import Path
from tqdm.auto import tqdm
from google.colab import auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import hashlib
import zipfile

def upload_patram(path):
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise FileNotFoundError("Finish creating the model ZIP first. Check ZIP_PATH.")
    size = path.stat().st_size
    auth.authenticate_user()
    drive_api = build("drive", "v3", cache_discovery=False)
    api = drive_api.files()
    folder_query = ("'root' in parents and trashed=false and name='SchemeSetu' "
                    "and mimeType='application/vnd.google-apps.folder'")
    folders = api.list(q=folder_query, fields="files(id)").execute(num_retries=4)["files"]
    folder_id = (folders[0] if folders else api.create(
        body={"name":"SchemeSetu", "mimeType":"application/vnd.google-apps.folder",
              "parents":["root"]}, fields="id").execute())["id"]

    def progress(title):
        return tqdm(total=size, desc=title, unit="B", unit_scale=True, unit_divisor=1024,
                    mininterval=.3, bar_format="{desc} {percentage:5.1f}% |{bar}| {n_fmt}/{total_fmt} [{elapsed} • ETA {remaining} • {rate_fmt}]")

    checksum = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f, progress("Checking ZIP") as bar:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            checksum.update(chunk)
            bar.update(len(chunk))
    digest = checksum.hexdigest()
    fields = "id,name,size,md5Checksum,webViewLink"
    safe_name = path.name.replace("\\", "\\\\").replace("'", "\\'")
    matches = api.list(q=f"'{folder_id}' in parents and trashed=false and name='{safe_name}'",
                       fields=f"files({fields})").execute(num_retries=4)["files"]
    def verified(item):
        return int(item.get("size",-1)) == size and item.get("md5Checksum") == digest
    result = next((item for item in matches if verified(item)), None)
    if result is None:
        quota = drive_api.about().get(fields="storageQuota").execute(num_retries=4)["storageQuota"]
        if "limit" in quota and int(quota["limit"]) - int(quota.get("usage",0)) < size:
            raise RuntimeError(f"Drive needs at least {size/1024**3:.2f} GiB of free space.")
        media = MediaFileUpload(str(path), mimetype="application/zip", chunksize=32*1024**2, resumable=True)
        request = api.create(body={"name":path.name,"parents":[folder_id]}, media_body=media, fields=fields)
        try:
            with progress("Uploading to Drive") as bar:
                while result is None:
                    status, result = request.next_chunk(num_retries=5)
                    if status is not None:
                        bar.update(max(0, status.resumable_progress-bar.n))
                bar.update(size-bar.n)
        finally:
            media.stream().close()
        result = api.get(fileId=result["id"], fields=fields).execute(num_retries=4)
        if not verified(result):
            raise IOError("Drive size or checksum mismatch. Keep the local ZIP and retry.")
    else:
        print("An identical file is already in Drive. Skipping upload.")
    print(f"Verified 100% • {size/1024**3:.2f} GiB • My Drive / SchemeSetu / {path.name}")
    print(result.get("webViewLink") or "https://drive.google.com/open?id="+result["id"])

if "ZIP_PATH" not in globals():
    raise RuntimeError("Run this in the Colab session where the recovery cell created ZIP_PATH.")
upload_patram(ZIP_PATH)

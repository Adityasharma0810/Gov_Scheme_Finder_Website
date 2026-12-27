"""Validate an endpoint bundle locally. Only --upload contacts Hugging Face."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "Patram15-HQQ-3bit"
ENDPOINT = ROOT / "hf_endpoint"


def manifest():
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    weights = config["quantization_config"]["quant_config"]["weight_quant_params"]
    if (config["model_type"], weights["nbits"], weights["axis"], weights["group_size"]) != (
        "patram15", 3, 1, 64
    ):
        raise ValueError("Expected the Patram 1.5 HQQ 3-bit checkpoint")
    index = "model.safetensors.index.json"
    mapping = json.loads((MODEL / index).read_text(encoding="utf-8"))["weight_map"]
    shards = {f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8)}
    if set(mapping.values()) != shards:
        raise ValueError("Expected the seven exported weight shards")
    # Use explicit paths so archives, .env and application data stay on this PC.
    files = {name: MODEL / name for name in [
        "LICENSE", "NOTICE", "config.json", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
        index, *sorted(shards)
    ]}
    files.update({name: ROOT / name for name in ("patram_runtime.py", "patram_hqq.cu")})
    files.update({name: ENDPOINT / name for name in (
        "handler.py", "requirements.txt", "README.md"
    )})
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid file: {name}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", metavar="USER/MODEL", help="Create or update a private model repo")
    args = parser.parse_args()
    files = manifest()
    for name in files:
        print(name)
    size = sum(path.stat().st_size for path in files.values())
    print(f"{len(files)} files, {size / 2**30:.2f} GiB")
    if not args.upload:
        print("Local check only. No upload or endpoint creation.")
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(args.upload)
    if args.upload.count("/") != 1:
        parser.error("Specify your Hugging Face username and model name as USER/MODEL")
    api = HfApi(token=True)
    api.create_repo(args.upload, repo_type="model", private=True, exist_ok=True)
    repo = api.model_info(args.upload)
    if not repo.private:
        raise SystemExit("Upload cancelled. Choose a private repository.")
    existing = {s.rfilename for s in repo.siblings or []}
    if existing - {".gitattributes", "README.md"} and not {
        "patram_runtime.py", "patram_hqq.cu", "handler.py"
    }.issubset(existing):
        raise SystemExit("Choose an empty repository or an existing SchemeSetu deployment.")
    result = api.create_commit(
        repo_id=args.upload,
        parent_commit=repo.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                    for name, path in files.items()],
        commit_message="Upload SchemeSetu Patram HQQ 3-bit checkpoint and inference handler",
        num_threads=2,
    )
    print("Private model commit:", result.commit_url)
    print("No inference endpoint was created.")


if __name__ == "__main__":
    main()

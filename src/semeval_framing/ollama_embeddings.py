"""Create a resumable, text-verified frozen embedding cache using local Ollama."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .development import read_participants
from .november_experiment import read_gold, save_json, sha256

INSTRUCTION = "Classify the issue frames expressed in the following English news paragraph."


def api(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request("http://127.0.0.1:11434/api/" + path, data=body,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def run(config_path, output_path, model="qwen3-embedding:4b", batch_size=16):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    sources = [config["main"], *config.get("auxiliary", [])]
    by_key = {}
    for source in sources:
        for row in read_gold(source)[0]:
            if row.key in by_key and by_key[row.key] != row:
                raise ValueError(f"Conflicting gold row: {row.key}")
            by_key[row.key] = row
    gold = sorted(by_key.values(), key=lambda row: row.key)
    dev = read_participants(config["development"]["participants"],
                            config["development"]["articles"])
    rows = [*gold, *dev]
    keys = np.asarray([[r.document_id, str(r.begin), str(r.end)] for r in rows])
    if len(set(map(tuple, keys.tolist()))) != len(keys):
        raise ValueError("Duplicate paragraph keys in gold/development")
    hashes = np.asarray([hashlib.sha256(r.text.encode("utf-8")).hexdigest() for r in rows])
    installed = {item["name"]: item for item in api("tags")["models"]}
    if model not in installed:
        raise ValueError(f"Model must be installed locally first: {model}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_suffix(".json")
    identity = {"model": model, "model_digest": installed[model]["digest"],
                "instruction": INSTRUCTION, "config_sha256": sha256(config_path),
                "keys_sha256": hashlib.sha256(json.dumps(keys.tolist()).encode()).hexdigest(),
                "texts_sha256": hashlib.sha256(json.dumps(hashes.tolist()).encode()).hexdigest()}
    vectors = []
    if output.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError("Existing cache has a different model/data/instruction identity")
        with np.load(output, allow_pickle=False) as cache:
            n = len(cache["embeddings"])
            if not np.array_equal(cache["keys"], keys[:n]) or not np.array_equal(cache["text_sha256"], hashes[:n]):
                raise ValueError("Existing cache content differs from input data")
            vectors = list(cache["embeddings"])
    for start in range(len(vectors), len(rows), batch_size):
        batch = rows[start:start + batch_size]
        response = api("embed", {"model": model,
            "input": [f"Instruct: {INSTRUCTION}\nQuery: {r.text}" for r in batch],
            "truncate": False, "keep_alive": "15m", "options": {"num_ctx": 4096}})
        x = np.asarray(response["embeddings"], dtype=np.float32)
        if x.ndim != 2 or len(x) != len(batch) or not np.isfinite(x).all():
            raise ValueError("Invalid embeddings returned by local model")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("Zero embedding returned by local model")
        vectors.extend(x / norms)
        n = len(vectors)
        temporary = output.with_suffix(".partial.npz")
        np.savez_compressed(temporary, embeddings=np.asarray(vectors), keys=keys[:n],
                            text_sha256=hashes[:n], model_name=np.asarray(model))
        temporary.replace(output)
        save_json(manifest_path, {**identity, "rows": n, "expected_rows": len(rows),
            "gold_rows": len(gold), "development_rows": len(dev), "dimensions": int(x.shape[1]),
            "complete": n == len(rows), "elapsed_seconds_this_run": time.monotonic() - started,
            "ollama_version": api("version")["version"], "batch_size": batch_size,
            "num_ctx": 4096, "normalization": "L2", "truncate": False})
        print(f"Encoded {n}/{len(rows)} paragraphs; {time.monotonic() - started:.1f}s", flush=True)
    print(f"Embedding cache ready: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="qwen3-embedding:4b")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run(args.config, args.output, args.model, args.batch_size)


if __name__ == "__main__":
    main()

"""Create a keyed, text-verified cache from a locally cached SentenceTransformer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from .development import read_participants
from .embedding_experiment import key_array, load_data
from .november_experiment import save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    _, gold = load_data(config)
    dev = read_participants(config["development"]["participants"],
                            config["development"]["articles"])
    rows = [*gold, *dev]
    keys = key_array(rows)
    if len(set(map(tuple, keys.tolist()))) != len(rows):
        raise ValueError("Duplicate paragraph keys")
    model = SentenceTransformer(args.model, cache_folder=args.cache,
                                local_files_only=True, device="cpu")
    vectors = model.encode([r.text for r in rows], batch_size=32,
                            normalize_embeddings=True, show_progress_bar=True)
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) < 1e-8):
        raise ValueError("Invalid embeddings")
    hashes = np.asarray([hashlib.sha256(r.text.encode("utf-8")).hexdigest() for r in rows])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, embeddings=vectors, keys=keys, text_sha256=hashes,
                        model_name=np.asarray(args.model))
    save_json(output.with_suffix(".json"), {
        "model": args.model, "complete": True, "rows": len(rows),
        "gold_rows": len(gold), "development_rows": len(dev),
        "dimensions": int(vectors.shape[1]), "normalization": "L2",
        "config_sha256": sha256(args.config), "cache_sha256": sha256(output),
        "max_seq_length": model.max_seq_length,
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Embedding cache ready: {output}")


if __name__ == "__main__":
    main()

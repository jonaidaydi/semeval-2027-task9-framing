"""Frozen, label-independent NLI features for the fourteen issue frames.

Each paragraph is a premise and each configured frame description a hypothesis.
The output contains canonical [entailment, neutral, contradiction] logits, the
unnormalized entailment-minus-contradiction margin, and its sigmoid. These are
features/scores, not calibrated frame probabilities. No fitting or scoring takes
place here, and gold label columns are never parsed.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.special import expit

from .data import DataFormatError
from .development import PredictionInput, read_participants
from .labels import FRAME_LABELS
from .november_experiment import normalise


NLI_LABELS = ("entailment", "neutral", "contradiction")
MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
FEATURE_DEFINITION = "entailment_minus_contradiction"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def source_text_hash(rows):
    """The identity deliberately excludes labels, even if a caller has them."""
    return json_hash([[*row.key, row.text] for row in rows])


def keys_and_hashes(rows):
    return (np.asarray([[r.document_id, str(r.begin), str(r.end)] for r in rows]),
            np.asarray([hashlib.sha256(r.text.encode("utf-8")).hexdigest() for r in rows]))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def load_hypotheses(path):
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    entries = document.get("hypotheses") if isinstance(document, dict) else None
    if not isinstance(entries, list) or len(entries) != len(FRAME_LABELS):
        raise ValueError("Hypotheses JSON must contain exactly fourteen hypothesis objects")
    if any(not isinstance(item, dict) for item in entries):
        raise ValueError("Each hypothesis must be an object with label and hypothesis")
    if [item.get("label") for item in entries] != list(FRAME_LABELS):
        raise ValueError("Hypothesis labels must match FRAME_LABELS exactly, in that order")
    hypotheses = [item.get("hypothesis") for item in entries]
    if any(not isinstance(text, str) or not text.strip() or text != text.strip()
           for text in hypotheses):
        raise ValueError("Each hypothesis must be nonempty text without surrounding whitespace")
    return hypotheses, document


def verify_nli_mapping(config):
    """Fail closed for generic LABEL_0 names or contradictory config mappings."""
    if int(config.num_labels) != 3:
        raise ValueError("Expected an NLI model with exactly three classes")
    try:
        by_id = {int(index): str(label).strip().lower() for index, label in config.id2label.items()}
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("NLI config lacks an explicit id2label mapping") from error
    if set(by_id) != {0, 1, 2} or set(by_id.values()) != set(NLI_LABELS):
        raise ValueError("id2label must explicitly identify entailment, neutral, and contradiction")
    mapping = {label: index for index, label in by_id.items()}
    if config.label2id:
        reverse = {str(label).strip().lower(): int(index) for label, index in config.label2id.items()}
        if reverse != mapping:
            raise ValueError("NLI label2id contradicts id2label")
    return mapping


def canonical_logits(logits, mapping):
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim < 2 or logits.shape[-1] != 3 or not np.isfinite(logits).all():
        raise ValueError("NLI logits must be finite with three entries on the last axis")
    return logits[..., [mapping[label] for label in NLI_LABELS]]


def derive_features(logits):
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 3 or logits.shape[1:] != (len(FRAME_LABELS), 3) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits with shape [rows,14,3]")
    margins = logits[:, :, 0] - logits[:, :, 2]
    return margins, expit(margins).astype(np.float32)


def read_source_text(source):
    """Mirror configured paragraph extraction while ignoring every label field."""
    path, article_root = Path(source["annotations"]), Path(source["articles"]).resolve()
    with_paragraphs = source.get("with_paragraphs", False)
    documents, seen, rows = {}, set(), []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < (4 if with_paragraphs else 3):
            raise DataFormatError(f"Invalid text source row at {path}:{number}")
        name = fields[0]
        # Match the existing official-data cleanup in november_experiment.
        if name.removesuffix(".txt") == "EN_M_TRAIN_4":
            continue
        if not name or Path(name).name != name or "/" in name or "\\" in name:
            raise DataFormatError(f"Invalid document ID at {path}:{number}")
        begin, end = int(fields[1]), int(fields[2])
        if name not in documents:
            article = (article_root / name).resolve()
            if article.parent != article_root:
                raise DataFormatError(f"Article escapes source directory: {name}")
            documents[name] = article.read_bytes().decode("utf-8")
        if not 0 <= begin <= end <= len(documents[name]):
            raise DataFormatError(f"Invalid text span at {path}:{number}")
        text = documents[name][begin:end]
        if with_paragraphs:
            if normalise(fields[-1]) != normalise(text) and not source.get("use_provided_paragraph_text", False):
                raise DataFormatError(f"Paragraph text and raw offsets disagree at {path}:{number}")
            text = fields[-1]
        row = PredictionInput(name, begin, end, text)
        if row.key in seen:
            raise DataFormatError(f"Duplicate text key: {row.key}")
        seen.add(row.key)
        rows.append(row)
    if not rows:
        raise DataFormatError(f"Empty text source: {path}")
    return rows


def load_text_rows(config):
    by_key, source_manifests = {}, []
    for source in [config["main"], *config.get("auxiliary", [])]:
        rows = read_source_text(source)
        source_manifests.append({"annotations": source["annotations"], "rows": len(rows),
                                 "source_text_sha256": source_text_hash(rows)})
        for row in rows:
            if row.key in by_key and by_key[row.key].text != row.text:
                raise DataFormatError(f"Conflicting text for key: {row.key}")
            by_key[row.key] = row
    training = sorted(by_key.values(), key=lambda row: row.key)
    development = read_participants(config["development"]["participants"], config["development"]["articles"])
    if set(by_key).intersection(row.key for row in development):
        raise DataFormatError("A key occurs in both training-source and development texts")
    return [*training, *development], {"training_source_rows": len(training),
        "development_rows": len(development), "sources": source_manifests,
        "development_text_sha256": source_text_hash(development)}


def tokenize_pairs(tokenizer, premises, hypotheses, maximum_length):
    """The second sequence is preserved; only the paragraph may be truncated."""
    return tokenizer(premises, hypotheses, padding=True, truncation="only_first",
                     max_length=maximum_length, return_tensors="pt")


def validate_hypothesis_lengths(tokenizer, hypotheses, maximum_length):
    lengths = [len(tokens) for tokens in tokenizer(hypotheses, add_special_tokens=False)["input_ids"]]
    overhead = tokenizer.num_special_tokens_to_add(pair=True)
    if max(lengths) + overhead >= maximum_length:
        raise ValueError("A hypothesis leaves no room for premise tokens at the maximum length")
    return lengths


def runtime_versions():
    result = {"python": platform.python_version()}
    for package in ("torch", "transformers", "numpy", "scipy", "sentencepiece"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def validate_cache(path, rows, expected_sha256):
    if sha256(path) != expected_sha256:
        raise ValueError("NLI feature file checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        logits, features, scores = cache["logits"], cache["features"], cache["scores"]
        keys, hashes = keys_and_hashes(rows)
        if not np.array_equal(cache["keys"], keys) or not np.array_equal(cache["text_sha256"], hashes):
            raise ValueError("NLI cache keys/text hashes do not match the input")
        if len(logits) != len(rows):
            raise ValueError("NLI cache row count mismatch")
        expected_features, expected_scores = derive_features(logits)
        if not np.array_equal(features, expected_features) or not np.array_equal(scores, expected_scores):
            raise ValueError("NLI cache margins or sigmoid scores do not match its logits")


def run(config_path, model_cache, hypotheses_path, output_path, batch_size=16, maximum_length=384):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    if batch_size < 1 or maximum_length < 2:
        raise ValueError("Batch size and maximum length must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This fixed NLI inference recipe requires CUDA")
    model_path = Path(model_cache).resolve()
    if not (model_path / "config.json").is_file():
        raise ValueError("--model-cache must be a complete local model directory")
    model_files = sorted(path for path in model_path.iterdir() if path.is_file()
                         and path.suffix in (".json", ".model", ".bin", ".safetensors", ".txt"))
    if not any(path.suffix in (".bin", ".safetensors") for path in model_files):
        raise ValueError("Local NLI model weights are missing")
    model_identity = {path.name: sha256(path) for path in model_files}
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    rows, sources = load_text_rows(config)
    hypotheses, hypothesis_document = load_hypotheses(hypotheses_path)
    model_config = AutoConfig.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    mapping = verify_nli_mapping(model_config)
    identity = {"schema_version": 1, "model_name": MODEL_NAME, "model_revision": MODEL_REVISION,
        "model_files_sha256": model_identity, "config_sha256": sha256(config_path),
        "hypotheses_file_sha256": sha256(hypotheses_path), "hypotheses_sha256": json_hash(hypotheses),
        "source_data_sha256": source_text_hash(rows), "rows": len(rows),
        "label_order": list(FRAME_LABELS), "feature_definition": FEATURE_DEFINITION,
        "nli_logit_order": list(NLI_LABELS),
        "source_nli_label_to_id": mapping, "runtime_versions": runtime_versions(),
        "implementation_sha256": sha256(__file__), "device": "cuda",
        "device_name": torch.cuda.get_device_name(), "cuda_version": torch.version.cuda,
        "recipe": {"frozen": True, "dtype": "float16", "batch_size": batch_size,
                   "maximum_length": maximum_length, "padding": "longest", "truncation": "only_first",
                   "feature": "entailment_logit - contradiction_logit", "normalization": None}}
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path, final_path, partial_path = output / "features.json", output / "features.npz", output / "features.partial.npz"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if previous and previous["identity"] != identity:
        raise ValueError("Existing NLI output has a different data/model/hypothesis/runtime identity")
    if previous and previous.get("complete"):
        validate_cache(final_path, rows, previous["features_sha256"])
        print(f"Reused complete frozen NLI features: {final_path}", flush=True)
        return previous
    if not previous and (final_path.exists() or partial_path.exists()):
        raise ValueError("Refusing to overwrite NLI features without their provenance manifest")
    flat = np.full((len(rows) * len(FRAME_LABELS), 3), np.nan, dtype=np.float32)
    done = 0
    if previous and previous.get("completed_pairs", 0):
        if sha256(partial_path) != previous.get("partial_sha256"):
            raise ValueError("Partial NLI feature checksum mismatch")
        with np.load(partial_path, allow_pickle=False) as cache:
            done = int(cache["completed_pairs"])
            values = cache["logits"]
        if done != previous["completed_pairs"] or not 0 < done <= len(flat) or values.shape != (done, 3) or not np.isfinite(values).all():
            raise ValueError("Invalid partial NLI feature state")
        flat[:done] = values
    manifest = {"identity": identity, "complete": False, "completed_pairs": done,
                "label_order": list(FRAME_LABELS), "feature_definition": FEATURE_DEFINITION,
                "nli_logit_order": list(NLI_LABELS),
                "total_pairs": len(flat), "hypotheses": hypothesis_document, "sources": sources,
                "metrics": None, "gold_labels_used": False,
                "score_interpretation": "sigmoid(E-C); entailment versus contradiction score, not calibrated frame probability"}
    if previous and done:
        manifest["partial_sha256"] = previous["partial_sha256"]
    atomic_json(manifest_path, manifest)
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False, local_files_only=True, trust_remote_code=False)
    manifest["hypothesis_token_lengths"] = validate_hypothesis_lengths(tokenizer, hypotheses, maximum_length)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path), dtype=torch.float16,
                local_files_only=True, trust_remote_code=False)
    if verify_nli_mapping(model.config) != mapping:
        raise ValueError("Loaded model NLI labels disagree with its preflight configuration")
    model.requires_grad_(False)
    model.eval().to("cuda")
    with torch.inference_mode():
        for batch, start in enumerate(range(done, len(flat), batch_size), 1):
            end = min(start + batch_size, len(flat))
            indices = range(start, end)
            premises = [rows[index // len(FRAME_LABELS)].text for index in indices]
            second = [hypotheses[index % len(FRAME_LABELS)] for index in indices]
            inputs = tokenize_pairs(tokenizer, premises, second, maximum_length)
            inputs = {key: value.to("cuda") for key, value in inputs.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                raw = model(**inputs).logits.float().cpu().numpy()
            flat[start:end] = canonical_logits(raw, mapping)
            done = end
            if batch % 64 == 0 or done == len(flat):
                atomic_npz(partial_path, logits=flat[:done], completed_pairs=np.asarray(done))
                manifest.update({"completed_pairs": done, "partial_sha256": sha256(partial_path)})
                atomic_json(manifest_path, manifest)
                print(f"Frozen NLI pairs: {done}/{len(flat)}", flush=True)
    logits = flat.reshape(len(rows), len(FRAME_LABELS), 3)
    features, scores = derive_features(logits)
    keys, hashes = keys_and_hashes(rows)
    atomic_npz(final_path, logits=logits, features=features, scores=scores, keys=keys, text_sha256=hashes)
    digest = sha256(final_path)
    validate_cache(final_path, rows, digest)
    manifest.update({"complete": True, "features_sha256": digest,
                     "current_invocation_seconds": time.monotonic() - started,
                     "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3})
    atomic_json(manifest_path, manifest)
    print(f"Saved frozen NLI features for {len(rows)} paragraphs: {final_path}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--hypotheses", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()
    run(args.config, args.model_cache, args.hypotheses, args.output, args.batch_size, args.max_length)


if __name__ == "__main__":
    main()

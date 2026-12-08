"""Fixed-recipe DeBERTa fine-tuning with grouped nested threshold selection.

No package installation or network requests: all transformer/tokenizer loads
require a complete local model cache. Start with --outer-fold 0 for timing;
the other outer folds reuse individually fingerprinted prediction caches.
The historical 222-row holdout is excluded from all training and evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, write_predictions
from .development import package_predictions, read_participants
from .embedding_experiment import (
    SELECTION_RULE, choose_candidate, dataset_hash, decode_matrix, fold_manifest,
    folds_for, key_array, load_data, score_matrix, threshold_candidates,
)
from .labels import FRAME_LABELS
from .november_experiment import (
    assert_disjoint, document_groups, load_scorer, normalise, official_check,
    save_json, sha256,
)


@dataclass(frozen=True)
class Recipe:
    model_name: str = "microsoft/deberta-v3-base"
    seed: int = 42
    max_length: int = 256
    batch_size: int = 8
    gradient_accumulation: int = 2
    padding: str = "longest"
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.10
    maximum_gradient_norm: float = 1.0
    maximum_positive_weight: float = 10.0
    fp16: bool = True
    master_parameter_dtype: str = "float32"
    gradient_checkpointing: bool = True


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def text_hash(rows):
    return json_hash([[*row.key, row.text] for row in rows])


def stream_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_model(cache_path, recipe):
    from transformers.utils import cached_file

    cache = Path(cache_path)
    if (cache / "config.json").exists():
        model = cache.resolve()
    else:
        config = cached_file(recipe.model_name, "config.json", cache_dir=str(cache),
                             local_files_only=True)
        model = Path(config).parent.resolve()
    files = sorted(path for path in model.iterdir()
                   if path.is_file() and path.suffix in (".json", ".model", ".bin", ".safetensors", ".txt"))
    if not any(path.suffix in (".bin", ".safetensors") for path in files):
        raise ValueError(f"No base model weights in local cache: {model}")
    identity = {path.name: stream_sha256(path) for path in files}
    return model, identity


def positive_weights(y, maximum=10.0):
    """Only fitting gold determines imbalance weights; zero positives are safe."""
    positives = np.asarray(y).sum(axis=0)
    negatives = len(y) - positives
    return np.minimum(negatives / np.maximum(positives, 1), maximum).astype(np.float32)


class EncodedDataset:
    def __init__(self, encoding, labels=None):
        self.encoding = encoding
        self.labels = labels

    def __len__(self):
        return len(self.encoding["input_ids"])

    def __getitem__(self, index):
        result = {name: values[index] for name, values in self.encoding.items()}
        if self.labels is not None:
            result["labels"] = self.labels[index]
        return result


class MultiLabelCollator:
    """Dynamically pad token inputs while preserving float multilabel targets."""

    def __init__(self, tokenizer, maximum_length, padding="longest"):
        self.tokenizer = tokenizer
        self.maximum_length = maximum_length
        self.padding = padding

    def __call__(self, features):
        import torch

        token_features = [{key: value for key, value in item.items() if key != "labels"}
                          for item in features]
        batch = self.tokenizer.pad(token_features, padding=self.padding, return_tensors="pt")
        if batch["input_ids"].shape[1] > self.maximum_length:
            raise ValueError("Tokenized input exceeds the recipe's maximum length")
        if any("labels" in item for item in features):
            if not all("labels" in item for item in features):
                raise ValueError("A batch mixes labeled and unlabeled examples")
            labels = torch.stack([torch.as_tensor(item["labels"], dtype=torch.float32)
                                  for item in features])
            if labels.ndim != 2 or labels.shape[1] != len(FRAME_LABELS):
                raise ValueError("Expected one float target for each of the 14 frames")
            batch["labels"] = labels
        return batch


def group_examples(batch_index, dataset_size, recipe):
    """Actual accumulation group size, including a partial final group."""
    effective_batch = recipe.batch_size * recipe.gradient_accumulation
    first_example = (batch_index // recipe.gradient_accumulation) * effective_batch
    return min(effective_batch, dataset_size - first_example)


def runtime_versions():
    result = {"python": platform.python_version()}
    for package in ("torch", "transformers", "numpy", "scikit-learn", "sentencepiece"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def cache_identity(training, evaluation, recipe, model_identity, device, runtime=None):
    return {"training_sha256": dataset_hash(training), "evaluation_text_sha256": text_hash(evaluation),
            "recipe": asdict(recipe), "base_model_files_sha256": model_identity,
            "device": device, "label_order": list(FRAME_LABELS),
            "runtime_versions": runtime_versions() if runtime is None else runtime}


def truncation_statistics(tokenizer, rows, maximum):
    untruncated = tokenizer([row.text for row in rows], truncation=False,
                            padding=False, add_special_tokens=True)
    lengths = [len(tokens) for tokens in untruncated["input_ids"]]
    truncated = sum(length > maximum for length in lengths)
    return {"rows": len(rows), "max_length": maximum, "truncated_rows": truncated,
            "fraction": truncated / len(rows), "maximum_tokens_before_truncation": max(lengths),
            "mean_tokens_before_truncation": float(np.mean(lengths)),
            "lengths_include_special_tokens": True}


def fit_predict(training, evaluation, recipe, model_path, model_identity, output, device="cuda",
                save_model=False):
    """One fixed training run; evaluation gold never reaches the trainer."""
    identity = cache_identity(training, evaluation, recipe, model_identity, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report_path, predictions_path = output / "fit_report.json", output / "predictions.npz"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            raise ValueError(f"Cached fit has different recipe/data/model: {output}")
        if previous.get("complete"):
            if sha256(predictions_path) != previous["predictions_sha256"]:
                raise ValueError(f"Cached predictions changed: {output}")
            with np.load(predictions_path, allow_pickle=False) as cache:
                if not np.array_equal(cache["keys"], key_array(evaluation)):
                    raise ValueError(f"Cached prediction keys differ: {output}")
                scores = np.asarray(cache["probabilities"])
            if scores.shape != (len(evaluation), len(FRAME_LABELS)) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid cached prediction shape/values: {output}")
            if save_model and not (output / "model" / "config.json").exists():
                raise ValueError("Completed prediction cache lacks requested saved model")
            print(f"Reused {output.name}", flush=True)
            return scores, previous

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but this Python environment has no available CUDA device")
    if recipe.master_parameter_dtype != "float32":
        raise ValueError("AMP training requires this recipe's float32 master parameters")
    started = time.monotonic()
    torch.set_num_threads(2)
    random.seed(recipe.seed)
    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(recipe.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False, local_files_only=True)
    truncation = {"training": truncation_statistics(tokenizer, training, recipe.max_length),
                  "evaluation": truncation_statistics(tokenizer, evaluation, recipe.max_length)}
    train_encoding = tokenizer([row.text for row in training], truncation=True, padding=False,
                                max_length=recipe.max_length)
    evaluation_encoding = tokenizer([row.text for row in evaluation], truncation=True, padding=False,
                                     max_length=recipe.max_length)
    y = build_label_encoder().transform([row.labels for row in training])
    train_dataset = EncodedDataset(train_encoding, torch.tensor(y, dtype=torch.float32))
    collator = MultiLabelCollator(tokenizer, recipe.max_length, recipe.padding)
    generator = torch.Generator().manual_seed(recipe.seed)
    loader = DataLoader(train_dataset, batch_size=recipe.batch_size, shuffle=True,
                        generator=generator, num_workers=0, pin_memory=device == "cuda", collate_fn=collator)
    evaluation_loader = DataLoader(EncodedDataset(evaluation_encoding), batch_size=recipe.batch_size,
                                   shuffle=False, num_workers=0, pin_memory=device == "cuda", collate_fn=collator)
    # Reset immediately before head initialization; tokenizer/data setup must not
    # change the model/head seed between fitting subsets.
    torch.manual_seed(recipe.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(recipe.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=len(FRAME_LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(FRAME_LABELS)), label2id={name: i for i, name in enumerate(FRAME_LABELS)},
        dtype=torch.float32, local_files_only=True)
    parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    if parameter_dtypes != ["torch.float32"]:
        raise ValueError(f"Master parameters must be FP32 before AMP; got {parameter_dtypes}")
    if recipe.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    pos_weight = torch.tensor(positive_weights(y, recipe.maximum_positive_weight), device=device)
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    steps = math.ceil(len(loader) / recipe.gradient_accumulation) * recipe.epochs
    warmup_steps = math.ceil(recipe.warmup_fraction * steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, steps)
    amp = recipe.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    report = {"identity": identity, "complete": False, "training_rows": len(training),
              "evaluation_rows": len(evaluation), "optimizer_steps_planned": steps,
              "positive_weights": pos_weight.detach().cpu().tolist(), "epoch_reports": [],
              "master_parameter_dtypes": parameter_dtypes,
              "truncation": truncation,
              "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
              "transformers_version": transformers.__version__, "numpy_version": np.__version__,
              "python_version": platform.python_version(),
              "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
              "evaluation_labels_used_for_training_or_early_stopping": False}
    save_json(report_path, report)
    optimizer.zero_grad(set_to_none=True)
    overflow_steps = 0
    for epoch in range(recipe.epochs):
        epoch_started = time.monotonic()
        model.train()
        loss_sum = 0.0
        for batch_index, batch in enumerate(loader):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(**inputs).logits
                loss = loss_function(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss: {output}, epoch {epoch + 1}")
            loss_sum += float(loss.detach()) * len(labels)
            # Scale by actual sample count; the last accumulation group may be
            # smaller than 16 and must not silently receive weaker gradients.
            scaled_loss = loss * (len(labels) / group_examples(batch_index, len(training), recipe))
            scaler.scale(scaled_loss).backward()
            if (batch_index + 1) % recipe.gradient_accumulation == 0 or batch_index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.maximum_gradient_norm)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                else:
                    overflow_steps += 1
                optimizer.zero_grad(set_to_none=True)
        epoch_report = {"epoch": epoch + 1, "mean_training_bce": loss_sum / len(training),
                        "seconds": time.monotonic() - epoch_started}
        report["epoch_reports"].append(epoch_report)
        save_json(report_path, report)
        print(f"{output.name} epoch {epoch + 1}/{recipe.epochs}: "
              f"BCE {epoch_report['mean_training_bce']:.5f}; {epoch_report['seconds']:.1f}s", flush=True)
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for batch in evaluation_loader:
            inputs = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(**inputs).logits
            probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
    scores = np.concatenate(probabilities)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite evaluation scores")
    if save_model:
        model.save_pretrained(output / "model")
        tokenizer.save_pretrained(output / "model")
    temporary = output / "predictions.partial.npz"
    np.savez_compressed(temporary, probabilities=scores, keys=key_array(evaluation),
                        text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in evaluation]))
    temporary.replace(predictions_path)
    report.update({"complete": True, "seconds": time.monotonic() - started,
                   "amp_overflow_steps": overflow_steps,
                   "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3 if device == "cuda" else 0,
                   "predictions_sha256": sha256(predictions_path)})
    save_json(report_path, report)
    del model, optimizer, scheduler, scaler, loader, evaluation_loader
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return scores, report


def load_training(config_path, split_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    main, all_rows = load_data(config)
    groups = document_groups(all_rows)
    documents = set(split["validation_documents"])
    excluded_groups = {groups[doc] for doc in documents}
    training = [r for r in all_rows if groups[r.document_id] not in excluded_groups]
    holdout = [r for r in main if r.document_id in documents]
    assert_disjoint(training, holdout, groups)
    return config, all_rows, training, groups, len(holdout)


def oof_thresholds(rows, groups, recipe, model, model_identity, output, prefix, device):
    y = build_label_encoder().transform([r.labels for r in rows])
    probabilities = np.empty(y.shape, dtype=np.float32)
    folds = folds_for(rows, groups)
    reports = []
    for fold, (train, evaluation) in enumerate(folds):
        # With one fixed recipe, the full-pool OOF fits are exactly the already
        # completed outer fits. Reuse their individually verified identities.
        fit_directory = output / (f"outer{fold}-fit" if prefix == "pool" else f"{prefix}-inner{fold}")
        if prefix == "pool" and not (fit_directory / "fit_report.json").exists():
            raise ValueError("Full-pool OOF requires the existing outer-fit caches")
        probabilities[evaluation], report = fit_predict(
            [rows[i] for i in train], [rows[i] for i in evaluation], recipe, model, model_identity,
            fit_directory, device)
        reports.append(report)
    candidates = threshold_candidates(y, probabilities)
    selected = choose_candidate(candidates)
    np.savez_compressed(output / f"{prefix}-oof.npz", probabilities=probabilities,
                        labels=y, keys=key_array(rows))
    save_json(output / f"{prefix}-selection.json", {"selected": selected, "grid": candidates,
              "selection_rule": SELECTION_RULE, "folds": fold_manifest(rows, groups, folds),
              "prediction_sources": [f"outer{i}-fit" if prefix == "pool" else f"{prefix}-inner{i}"
                                     for i in range(len(folds))],
              "reuses_outer_fit_predictions": prefix == "pool"})
    return selected, reports


def run(config_path, split_path, model_cache, output_path, recipe, outer_fold=None, pool_oof=False, device="cuda"):
    started = time.monotonic()
    config, all_rows, training, groups, excluded_rows = load_training(config_path, split_path)
    model, model_identity = resolve_model(model_cache, recipe)
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    identity = {"config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
                "all_labeled_sha256": dataset_hash(all_rows), "training_pool_sha256": dataset_hash(training),
                "recipe": asdict(recipe), "base_model_files_sha256": model_identity, "device": device,
                "runtime_versions": runtime_versions()}
    manifest_path = output / "experiment_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing experiment uses different inputs/recipe; use a new output directory")
    save_json(manifest_path, identity)
    y = build_label_encoder().transform([row.labels for row in training])
    outer_folds = folds_for(training, groups)
    requested = range(len(outer_folds)) if outer_fold is None else [outer_fold]
    for number in requested:
        tr, evaluation = outer_folds[number]
        inner_rows = [training[i] for i in tr]
        selected, inner_reports = oof_thresholds(inner_rows, groups, recipe, model, model_identity,
                                                output, f"outer{number}", device)
        probabilities, fit_report = fit_predict(
            inner_rows, [training[i] for i in evaluation], recipe, model, model_identity,
            output / f"outer{number}-fit", device)
        predictions = probabilities >= np.asarray(selected["thresholds"])
        fold_report = {"fold": number, "selected": selected,
                       "training_rows": len(tr), "evaluation_rows": len(evaluation),
                       "metrics": score_matrix(y[evaluation], predictions, detailed=True),
                       "training_seconds": sum(r["seconds"] for r in inner_reports) + fit_report["seconds"],
                       "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in [*inner_reports, fit_report])}
        save_json(output / f"outer{number}-report.json", fold_report)
        print(f"Outer fold {number}: micro {fold_report['metrics']['micro_f1']:.6f}, "
              f"macro {fold_report['metrics']['macro_f1']:.6f}", flush=True)
    reports = []
    pooled_scores = np.full(y.shape, np.nan, dtype=np.float32)
    pooled_predictions = np.zeros(y.shape, dtype=bool)
    mask = np.zeros(len(training), dtype=bool)
    for number, (_, evaluation) in enumerate(outer_folds):
        fold_path = output / f"outer{number}-report.json"
        if fold_path.exists():
            report = json.loads(fold_path.read_text(encoding="utf-8"))
            with np.load(output / f"outer{number}-fit" / "predictions.npz", allow_pickle=False) as cached:
                if not np.array_equal(cached["keys"], key_array([training[i] for i in evaluation])):
                    raise ValueError("Outer prediction cache key alignment changed")
                pooled_scores[evaluation] = cached["probabilities"]
            pooled_predictions[evaluation] = pooled_scores[evaluation] >= np.asarray(report["selected"]["thresholds"])
            mask[evaluation] = True
            reports.append(report)
    complete = len(reports) == len(outer_folds)
    report = {**identity, "nested_cv_complete": complete, "nested_rows_evaluated": int(mask.sum()),
              "nested_cv": score_matrix(y[mask], pooled_predictions[mask], detailed=True),
              "nested_folds": reports, "outer_folds": fold_manifest(training, groups, outer_folds),
              "training_pool_rows": len(training), "excluded_historical_holdout_rows": excluded_rows,
              "historical_holdout_evaluated": False, "selection_rule": SELECTION_RULE,
              "current_invocation_seconds": time.monotonic() - started,
              "training_seconds_cached_and_new": sum(r["training_seconds"] for r in reports),
              "source_model_directory": str(model), "device": device}
    if complete:
        report["nested_fold_variation"] = {metric: {
            "mean": float(np.mean([r["metrics"][metric] for r in reports])),
            "sample_std": float(np.std([r["metrics"][metric] for r in reports], ddof=1))}
            for metric in ("micro_f1", "macro_f1")}
    save_json(output / "report.json", report)
    np.savez_compressed(output / "nested_predictions.npz", probabilities=pooled_scores,
                        predictions=pooled_predictions, evaluated=mask, labels=y, keys=key_array(training))
    if pool_oof:
        if not complete:
            raise ValueError("Full training-pool selection requires all three completed outer folds")
        selected, fit_reports = oof_thresholds(training, groups, recipe, model, model_identity,
                                               output, "pool", device)
        selection = {**identity, "nested_cv_complete": True, "selected": selected,
                     "selection_rule": SELECTION_RULE, "nested_report_sha256": sha256(output / "report.json"),
                     "pool_reused_training_seconds": sum(r["seconds"] for r in fit_reports),
                     "pool_additional_training_runs": 0}
        save_json(output / "selection.json", selection)
        print("Locked training-pool selection", selected, flush=True)
    return report


def finalize(config_path, model_cache, selection_path, output_path, device="cuda"):
    source = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if not source["nested_cv_complete"] or sha256(config_path) != source["config_sha256"]:
        raise ValueError("Selection incomplete or configuration changed")
    recipe = Recipe(**source["recipe"])
    model, model_identity = resolve_model(model_cache, recipe)
    if model_identity != source["base_model_files_sha256"] or device != source["device"]:
        raise ValueError("Base model or device differs from selected experiment")
    if runtime_versions() != source["runtime_versions"]:
        raise ValueError("Training runtime changed after model selection")
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    _, rows = load_data(config)
    if dataset_hash(rows) != source["all_labeled_sha256"]:
        raise ValueError("Gold data changed after model selection")
    dev = read_participants(config["development"]["participants"], config["development"]["articles"])
    if {r.document_id for r in rows} & {r.document_id for r in dev}:
        raise ValueError("Training/development document IDs overlap")
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    probabilities, fit_report = fit_predict(rows, dev, recipe, model, model_identity,
                                            output / "full-fit", device, save_model=True)
    selection = source["selected"]
    predictions = probabilities >= np.asarray(selection["thresholds"])
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, decode_matrix(predictions))
    official = official_check(load_scorer(config["scorer"]), path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    normalized_training = {normalise(r.text) for r in rows if normalise(r.text)}
    report = {"selected": selection, "recipe": asdict(recipe), "selection_sha256": sha256(selection_path),
              "parameters_retuned": False, "training_rows": len(rows), "development_rows": len(dev),
              "released_development_text_duplicates_in_train": sum(normalise(r.text) in normalized_training for r in dev),
              "official_format": official, "package": package, "predictions_sha256": sha256(path),
              "zip_sha256": sha256(output / "submission_EN_dev.zip"), "fit_seconds": fit_report["seconds"]}
    save_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split")
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--outer-fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--pool-oof", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--selection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.gradient_accumulation < 1:
        parser.error("Batch size and gradient accumulation must be positive")
    with threadpool_limits(limits=2):
        if args.finalize:
            if not args.selection:
                parser.error("--finalize requires --selection")
            finalize(args.config, args.model_cache, args.selection, args.output, args.device)
        else:
            if not args.split:
                parser.error("Nested CV requires --split")
            recipe = Recipe(batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation)
            run(args.config, args.split, args.model_cache, args.output, recipe,
                args.outer_fold, args.pool_oof, args.device)


if __name__ == "__main__":
    main()

"""One fixed, grouped pilot of a gold-trained paragraph/frame pair classifier.

Each positive training frame contributes an entailment pair. Three negative
frames per paragraph are chosen from frozen NLI rankings and one seeded draw.
The NLI backbone is fine-tuned with binary entailment-vs-rest loss. Epoch and
one global threshold are selected only on a document-disjoint calibration set.
The outer document fold is scored exactly once after selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder
from .embedding_experiment import folds_for, key_array, load_data, score_matrix
from .labels import FRAME_LABELS
from .nli_features import load_hypotheses, verify_nli_mapping
from .november_experiment import assert_disjoint, document_groups, save_json, sha256


def load_frozen_ranks(path, rows):
    with np.load(path, allow_pickle=False) as cache:
        keys = cache["keys"]
        hashes = cache["text_sha256"]
        logits = cache["logits"]
    if logits.shape != (len(keys), len(FRAME_LABELS), 3):
        raise ValueError("Invalid frozen NLI cache shape")
    by_key = {(str(key[0]), int(key[1]), int(key[2])): i for i, key in enumerate(keys)}
    if len(by_key) != len(keys):
        raise ValueError("Duplicate frozen NLI keys")
    ranks = np.empty((len(rows), len(FRAME_LABELS)), dtype=np.float32)
    for i, row in enumerate(rows):
        j = by_key[row.key]
        if str(hashes[j]) != hashlib.sha256(row.text.encode("utf-8")).hexdigest():
            raise ValueError(f"Frozen NLI text changed: {row.key}")
        ranks[i] = logits[j, :, 0] - np.logaddexp(logits[j, :, 1], logits[j, :, 2])
    if not np.isfinite(ranks).all():
        raise ValueError("Non-finite frozen NLI ranks")
    return ranks


def select_pairs(rows, ranks, seed=42):
    rng = np.random.default_rng(seed)
    paragraphs, labels, targets = [], [], []
    for row, rank in zip(rows, ranks):
        positive = {FRAME_LABELS.index(label) for label in row.labels}
        negative = [j for j in range(len(FRAME_LABELS)) if j not in positive]
        hard_count = 3 if not positive else 2
        hard = sorted(negative, key=lambda j: (-float(rank[j]), j))[:hard_count]
        remaining = [j for j in negative if j not in hard]
        sampled = [int(rng.choice(remaining))] if remaining else []
        for label in sorted(positive | set(hard) | set(sampled)):
            paragraphs.append(row.text)
            labels.append(label)
            targets.append(float(label in positive))
    return paragraphs, np.asarray(labels), np.asarray(targets, dtype=np.float32)


class PairDataset:
    def __init__(self, encoding, targets=None):
        self.encoding = encoding
        self.targets = targets

    def __len__(self):
        return len(self.encoding["input_ids"])

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encoding.items()}
        if self.targets is not None:
            item["target"] = float(self.targets[index])
        return item


class PairCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        import torch

        inputs = [{k: v for k, v in item.items() if k != "target"} for item in items]
        batch = self.tokenizer.pad(inputs, padding=True, return_tensors="pt")
        if "target" in items[0]:
            batch["target"] = torch.tensor([item["target"] for item in items], dtype=torch.float32)
        return batch


def pair_encoding(tokenizer, rows, hypotheses, maximum_length):
    premises = [row.text for row in rows for _ in hypotheses]
    second = hypotheses * len(rows)
    return tokenizer(premises, second, padding=False, truncation="only_first",
                     max_length=maximum_length)


def probabilities(model, loader, mapping, device):
    import torch

    model.eval()
    values = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits.float()
            binary = logits[:, mapping["entailment"]] - torch.logsumexp(
                logits[:, [mapping["neutral"], mapping["contradiction"]]], dim=-1)
            values.append(torch.sigmoid(binary).cpu().numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all() or len(result) % len(FRAME_LABELS):
        raise FloatingPointError("Invalid pair probabilities")
    return result.reshape(-1, len(FRAME_LABELS))


def select_threshold(y, scores):
    candidates = []
    for threshold in np.arange(0.10, 0.901, 0.025):
        result = score_matrix(y, scores >= threshold)
        candidates.append({"threshold": round(float(threshold), 3), **result})
    selected = max(candidates, key=lambda item: (item["micro_f1"], item["macro_f1"],
                                                  -abs(item["threshold"] - 0.5)))
    return selected, candidates


def run(config_path, split_path, hypotheses_path, frozen_path, model_cache, baseline_path,
        output_path, smoke=False):
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    # Import the model only after checking paths/data. The selected checkpoint
    # is local and no network request is permitted.
    start = time.monotonic()
    torch.set_num_threads(2)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot")
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    hypotheses, _ = load_hypotheses(hypotheses_path)
    _, all_rows = load_data(config)
    groups = document_groups(all_rows)
    excluded = {groups[d] for d in split["validation_documents"]}
    pool = [row for row in all_rows if groups[row.document_id] not in excluded]
    outer_training, outer_evaluation = folds_for(pool, groups)[0]
    group_ids = [groups[pool[i].document_id] for i in outer_training]
    fit_local, calibration_local = next(GroupShuffleSplit(n_splits=1, test_size=0.18,
        random_state=2718).split(outer_training, groups=group_ids))
    fitting = [pool[outer_training[i]] for i in fit_local]
    calibration = [pool[outer_training[i]] for i in calibration_local]
    evaluation = [pool[i] for i in outer_evaluation]
    assert_disjoint(fitting, calibration, groups)
    assert_disjoint(fitting, evaluation, groups)
    assert_disjoint(calibration, evaluation, groups)
    encoder = build_label_encoder()
    y_calibration = encoder.transform([row.labels for row in calibration])
    y_evaluation = encoder.transform([row.labels for row in evaluation])
    ranks = load_frozen_ranks(frozen_path, fitting)
    premises, label_ids, targets = select_pairs(fitting, ranks)
    if smoke:
        premises, label_ids, targets = premises[:16], label_ids[:16], targets[:16]
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    model_path = Path(model_cache).resolve()
    if not (model_path / "model.safetensors").exists():
        raise ValueError("Local NLI checkpoint missing")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False,
                                               local_files_only=True, trust_remote_code=False)
    train_encoding = tokenizer(premises, [hypotheses[i] for i in label_ids],
        padding=False, truncation="only_first", max_length=256)
    collator = PairCollator(tokenizer)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(PairDataset(train_encoding, targets), batch_size=8, shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    cal_loader = DataLoader(PairDataset(pair_encoding(tokenizer, calibration, hypotheses, 256)),
                            batch_size=16, shuffle=False, collate_fn=collator, num_workers=0)
    eval_loader = DataLoader(PairDataset(pair_encoding(tokenizer, evaluation, hypotheses, 256)),
                             batch_size=16, shuffle=False, collate_fn=collator, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path), dtype=torch.float32,
        local_files_only=True, trust_remote_code=False)
    mapping = verify_nli_mapping(model.config)
    model.gradient_checkpointing_enable()
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    epochs = 1 if smoke else 2
    accumulation = 2
    steps = math.ceil(len(train_loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    loss_function = torch.nn.BCEWithLogitsLoss()
    report = {"recipe": {"seed": 42, "outer_fold": 0, "calibration_fraction": .18,
        "calibration_seed": 2718, "negative_sampling": "top-2 frozen NLI + 1 seeded random; None top-3 + 1",
        "epochs": epochs, "batch_size": 8, "gradient_accumulation": 2, "learning_rate": 1e-5,
        "max_length": 256, "threshold_grid": [round(float(t), 3) for t in np.arange(.1, .901, .025)]},
        "data": {"fit_rows": len(fitting), "calibration_rows": len(calibration),
                 "evaluation_rows": len(evaluation), "training_pairs": len(targets),
                 "positive_pairs": int(targets.sum()), "negative_pairs": int(len(targets)-targets.sum()),
                 "fit_keys_sha256": hashlib.sha256(key_array(fitting).tobytes()).hexdigest(),
                 "calibration_keys_sha256": hashlib.sha256(key_array(calibration).tobytes()).hexdigest(),
                 "evaluation_keys_sha256": hashlib.sha256(key_array(evaluation).tobytes()).hexdigest()},
        "sources": {"config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
                    "hypotheses_sha256": sha256(hypotheses_path), "frozen_nli_sha256": sha256(frozen_path),
                    "model_weights_sha256": sha256(model_path / "model.safetensors")},
        "epoch_results": [], "outer_evaluation_used_for_selection": False}
    save_json(output / "report.json", report)
    best = None
    best_path = output / "best_model.pt"
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        epoch_started = time.monotonic()
        for batch_no, batch in enumerate(train_loader):
            target = batch.pop("target").to("cuda")
            inputs = {k: v.to("cuda") for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits.float()
                binary = logits[:, mapping["entailment"]] - torch.logsumexp(
                    logits[:, [mapping["neutral"], mapping["contradiction"]]], dim=-1)
                loss = loss_function(binary, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            total_loss += float(loss.detach()) * len(target)
            scaler.scale(loss / accumulation).backward()
            if (batch_no + 1) % accumulation == 0 or batch_no + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        calibration_scores = probabilities(model, cal_loader, mapping, "cuda")
        selection, grid = select_threshold(y_calibration, calibration_scores)
        epoch_result = {"epoch": epoch + 1, "mean_loss": total_loss / len(targets),
                        "seconds": time.monotonic() - epoch_started, "calibration": selection}
        report["epoch_results"].append(epoch_result)
        save_json(output / "report.json", report)
        print("epoch", epoch + 1, "loss", epoch_result["mean_loss"],
              "calibration", selection, "seconds", epoch_result["seconds"], flush=True)
        if best is None or (selection["micro_f1"], selection["macro_f1"]) > (
                best["micro_f1"], best["macro_f1"]):
            best = {"epoch": epoch + 1, **selection}
            torch.save(model.state_dict(), best_path)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    eval_scores = probabilities(model, eval_loader, mapping, "cuda")
    predictions = eval_scores >= best["threshold"]
    result = score_matrix(y_evaluation, predictions, detailed=True)
    with np.load(baseline_path, allow_pickle=False) as cache:
        keys, baseline_predictions = cache["keys"], cache["predictions"]
    baseline_by_key = {(str(key[0]), int(key[1]), int(key[2])): i for i, key in enumerate(keys)}
    baseline = score_matrix(y_evaluation,
        np.asarray([baseline_predictions[baseline_by_key[row.key]] for row in evaluation]), detailed=True)
    report.update({"selected": best, "outer_evaluation": result, "baseline_qwen_nested_fold": baseline,
                   "micro_gain": result["micro_f1"] - baseline["micro_f1"],
                   "continue_gate": result["micro_f1"] - baseline["micro_f1"] >= .03 and
                                    result["macro_f1"] >= baseline["macro_f1"] - .01,
                   "gate_definition": ">=0.03 absolute outer micro gain and macro drop <=0.01",
                   "seconds": time.monotonic() - start})
    np.savez_compressed(output / "outer_predictions.npz", probabilities=eval_scores,
                        predictions=predictions, labels=y_evaluation, keys=key_array(evaluation))
    save_json(output / "report.json", report)
    print("outer", {k: result[k] for k in ("micro_f1", "macro_f1")},
          "baseline", {k: baseline[k] for k in ("micro_f1", "macro_f1")},
          "gate", report["continue_gate"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/november-2026-en.json")
    parser.add_argument("--split", default="outputs/november-2026-en-v1/split.json")
    parser.add_argument("--hypotheses", default="configs/frame-hypotheses-en.json")
    parser.add_argument("--frozen-nli", default="outputs/nli-frame-features-20261208/features.npz")
    parser.add_argument("--model-cache", default="outputs/deberta-nli-base-cache")
    parser.add_argument("--baseline", default="outputs/qwen4b-nested-20261208/nested_predictions.npz")
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.config, args.split, args.hypotheses, args.frozen_nli, args.model_cache,
            args.baseline, args.output, args.smoke)


if __name__ == "__main__":
    main()

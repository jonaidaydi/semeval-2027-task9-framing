"""Paired document-group bootstrap for already-frozen OOF predictions.

Intervals are conditional on the fitted OOF models and observed document
groups. They do not account for model-search or refitting uncertainty and do
not estimate leaderboard performance on a new dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .baseline_tfidf import build_label_encoder
from .embedding_experiment import load_data, matrix_with_none, score_matrix
from .labels import FRAME_LABELS
from .november_experiment import document_groups, save_json, sha256


def aligned_predictions(path, rows):
    """Reject key/gold drift and return predictions in current gold row order."""
    with np.load(path, allow_pickle=False) as cache:
        keys = cache["keys"]
        predictions = cache["predictions"]
        labels = cache["labels"]
        if "evaluated" in cache.files:
            evaluated = cache["evaluated"]
            if evaluated.shape != (len(rows),) or evaluated.dtype != np.bool_ or not evaluated.all():
                raise ValueError("Prediction cache contains incomplete or invalid evaluated mask")
    shape = (len(rows), len(FRAME_LABELS))
    if keys.shape != (len(rows), 3) or predictions.shape != shape or labels.shape != shape:
        raise ValueError("Prediction cache shapes do not match the evaluation data")
    if not np.isin(predictions, (0, 1)).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Predictions and labels must be binary")
    parsed = [(str(k[0]), int(k[1]), int(k[2])) for k in keys]
    if len(set(parsed)) != len(parsed):
        raise ValueError("Duplicate prediction keys")
    if set(parsed) != {row.key for row in rows}:
        raise ValueError("Prediction keys differ from the evaluation data")
    index = {key: i for i, key in enumerate(parsed)}
    order = [index[row.key] for row in rows]
    expected = build_label_encoder().transform([row.labels for row in rows])
    if not np.array_equal(labels[order], expected):
        raise ValueError("Cached gold labels differ from current evaluation gold")
    return np.asarray(predictions[order], dtype=bool)


def grouped_counts(y, predictions, group_ids):
    """TP/FP/FN for each duplicate-connected document group, including None."""
    gold, predicted = matrix_with_none(y), matrix_with_none(predictions)
    group_names, inverse = np.unique(group_ids, return_inverse=True)
    values = np.stack((gold & predicted, ~gold & predicted, gold & ~predicted), axis=1)
    counts = np.zeros((len(group_names), 3, gold.shape[1]), dtype=np.int64)
    np.add.at(counts, inverse, values)
    return counts


def scores_from_counts(counts):
    """Accept (3, labels) or (resamples, 3, labels), using official zero rules."""
    tp, fp, fn = counts[..., 0, :], counts[..., 1, :], counts[..., 2, :]
    denominator = 2 * tp + fp + fn
    per_label = np.divide(2 * tp, denominator,
                          out=np.ones_like(denominator, dtype=float), where=denominator != 0)
    return {"micro_f1": 2 * tp.sum(axis=-1) / denominator.sum(axis=-1),
            "macro_f1": per_label.mean(axis=-1)}


def compare(y, baseline, candidate, group_ids, *, resamples=2000, seed=42):
    if resamples < 1:
        raise ValueError("At least one bootstrap resample is required")
    baseline_counts = grouped_counts(y, baseline, group_ids)
    candidate_counts = grouped_counts(y, candidate, group_ids)
    number_groups = len(baseline_counts)
    if number_groups < 2:
        raise ValueError("At least two independent document groups are required")
    rng = np.random.default_rng(seed)
    draws = rng.integers(number_groups, size=(resamples, number_groups))
    # Draw the same whole groups for both systems, retaining repeated groups.
    baseline_scores = scores_from_counts(baseline_counts[draws].sum(axis=1))
    candidate_scores = scores_from_counts(candidate_counts[draws].sum(axis=1))
    baseline_full = score_matrix(y, baseline, detailed=True)
    candidate_full = score_matrix(y, candidate, detailed=True)
    comparison = {}
    for metric in ("micro_f1", "macro_f1"):
        delta = candidate_scores[metric] - baseline_scores[metric]
        comparison[metric] = {
            "baseline": baseline_full[metric], "candidate": candidate_full[metric],
            "delta_candidate_minus_baseline": candidate_full[metric] - baseline_full[metric],
            "delta_percentile_95_interval": np.quantile(delta, (0.025, 0.975)).tolist(),
            "bootstrap_fraction_delta_positive": float(np.mean(delta > 0)),
            "bootstrap_fraction_delta_zero": float(np.mean(delta == 0)),
        }
    per_label = {}
    for label in (*FRAME_LABELS, "None"):
        left, right = baseline_full["per_label"][label], candidate_full["per_label"][label]
        per_label[label] = {
            "gold_support": left["support"], "baseline_f1": left["f1"],
            "candidate_f1": right["f1"], "delta_f1": right["f1"] - left["f1"],
            "baseline_counts": {key: left[key] for key in ("tp", "fp", "fn")},
            "candidate_counts": {key: right[key] for key in ("tp", "fp", "fn")},
        }
    totals = {}
    for name, counts in (("baseline", baseline_counts), ("candidate", candidate_counts)):
        values = counts.sum(axis=(0, 2))
        totals[name] = dict(zip(("tp", "fp", "fn"), map(int, values)))
    return {
        "rows": len(y), "groups": number_groups, "resamples": resamples, "seed": seed,
        "unit": "document groups connected by identical normalized paragraphs",
        "sampling": "Sample the original number of groups with replacement; use identical draws for both systems; retain every paragraph in each sampled group.",
        "metrics_include_none": True, "interval_method": "paired cluster percentile bootstrap, 2.5th and 97.5th percentiles",
        "interpretation": "Conditional uncertainty of the difference between these fixed OOF predictions on the observed groups. Overlapping training folds, refitting uncertainty, and model-search uncertainty are not modeled. This is not an independent test or a confidence interval for Codabench performance. The positive fraction is descriptive and is not a p-value.",
        "comparison": comparison, "total_counts_including_none": totals, "per_label": per_label,
    }


def run(config_path, split_path, baseline_path, candidate_path, output_path, *, resamples=2000, seed=42):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    _, all_rows = load_data(config)
    groups = document_groups(all_rows)
    holdout_groups = {groups[doc] for doc in split["validation_documents"]}
    rows = [row for row in all_rows if groups[row.document_id] not in holdout_groups]
    y = build_label_encoder().transform([row.labels for row in rows])
    baseline = aligned_predictions(baseline_path, rows)
    candidate = aligned_predictions(candidate_path, rows)
    report = compare(y, baseline, candidate, [groups[row.document_id] for row in rows],
                     resamples=resamples, seed=seed)
    report["provenance"] = {
        "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
        "baseline": str(Path(baseline_path).resolve()), "baseline_sha256": sha256(baseline_path),
        "candidate": str(Path(candidate_path).resolve()), "candidate_sha256": sha256(candidate_path),
        "alignment": "Both complete key sets and both gold matrices matched current training-pool data exactly; candidate predictions were reordered by key.",
    }
    save_json(output_path, report)
    print(json.dumps({"rows": report["rows"], "groups": report["groups"],
                      "comparison": report["comparison"],
                      "total_counts": report["total_counts_including_none"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.config, args.split, args.baseline, args.candidate, args.output,
        resamples=args.resamples, seed=args.seed)


if __name__ == "__main__":
    main()

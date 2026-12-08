"""Frozen dense embeddings with grouped nested model/threshold selection.

NPZ input: embeddings (N,D), keys (N,3 Unicode: document/begin/end), and
text_sha256 (N Unicode hashes of the exact UTF-8 input text). No ordering is
assumed. The same cache can include labeled training and unlabeled development.
Only training-pool OOF predictions select parameters; the old holdout is scored
once for comparison and never changes the finalization configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, write_predictions
from .development import package_predictions, read_participants
from .frozen_rbf import FrozenRBFClassifier, prepare_kernel
from .labels import FRAME_LABELS
from .november_experiment import (
    assert_disjoint, document_groups, load_scorer, official_check,
    normalise, read_gold, save_json, sha256,
)


PARAMETERS = tuple({"C": c, "balanced": balanced}
                   for c in (0.1, 1.0, 10.0) for balanced in (False, True))
RBF_PARAMETERS = tuple({"family": "rbf", "C": c, "balanced": balanced, "gamma": "scale"}
                       for c in (1.0, 10.0, 100.0) for balanced in (False, True))
SCALED_PARAMETERS = tuple({"family": "logistic_scaled", **parameters} for parameters in PARAMETERS)
THRESHOLDS = np.round(np.arange(0.05, 0.751, 0.025), 3)
MICRO_TOLERANCE = 0.005
SELECTION_RULE = (
    "Highest macro-F1 among candidates within 0.005 absolute micro-F1 of the "
    "best micro-F1; ties use higher micro-F1, then less threshold shrinkage. "
    "All metrics include None as the 15th class."
)


def key_array(rows):
    return np.asarray([[r.document_id, str(r.begin), str(r.end)] for r in rows])


def dataset_hash(rows):
    values = [[*r.key, r.text, list(r.labels)] for r in rows]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def load_embeddings(path, rows):
    """Align by key and validate content, so cached row reordering is harmless."""
    manifest_path = Path(path).with_suffix(".json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if manifest.get("complete") is False:
            raise ValueError("Embedding cache is still incomplete")
    with np.load(path, allow_pickle=False) as cache:
        vectors = np.asarray(cache["embeddings"], dtype=np.float64)
        keys = cache["keys"]
        hashes = cache["text_sha256"]
    if vectors.ndim != 2 or keys.shape != (len(vectors), 3) or hashes.shape != (len(vectors),):
        raise ValueError("Invalid embeddings/keys/text_sha256 shapes")
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Embeddings must be finite and nonzero")
    index = {}
    for i, key in enumerate(keys):
        parsed = str(key[0]), int(key[1]), int(key[2])
        if parsed in index:
            raise ValueError(f"Duplicate embedding key: {parsed}")
        index[parsed] = i
    indices = []
    for row in rows:
        if row.key not in index:
            raise ValueError(f"Missing embedding key: {row.key}")
        i = index[row.key]
        if str(hashes[i]) != hashlib.sha256(row.text.encode("utf-8")).hexdigest():
            raise ValueError(f"Embedding text hash mismatch: {row.key}")
        indices.append(i)
    return normalize(vectors[indices], norm="l2")


def load_data(config):
    main = read_gold(config["main"])[0]
    auxiliary = [r for source in config.get("auxiliary", []) for r in read_gold(source)[0]]
    by_key = {}
    for row in [*main, *auxiliary]:
        if row.key in by_key and by_key[row.key] != row:
            raise ValueError(f"Conflicting gold for key: {row.key}")
        by_key[row.key] = row
    return main, sorted(by_key.values(), key=lambda row: row.key)


def matrix_with_none(matrix):
    matrix = np.asarray(matrix, dtype=bool)
    return np.column_stack((matrix, ~matrix.any(axis=1)))


def score_matrix(y, predictions, *, detailed=False):
    gold, pred = matrix_with_none(y), matrix_with_none(predictions)
    tp = np.sum(gold & pred, axis=0)
    fp = np.sum(~gold & pred, axis=0)
    fn = np.sum(gold & ~pred, axis=0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.ones_like(denom, dtype=float), where=denom != 0)
    result = {"micro_f1": float(2 * tp.sum() / denom.sum()), "macro_f1": float(f1.mean())}
    if detailed:
        result["per_label"] = {
            name: {"support": int(gold[:, i].sum()), "predicted": int(pred[:, i].sum()),
                   "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]),
                   "precision": float(tp[i] / (tp[i] + fp[i])) if tp[i] + fp[i] else 1.0,
                   "recall": float(tp[i] / (tp[i] + fn[i])) if tp[i] + fn[i] else 1.0,
                   "f1": float(f1[i])}
            for i, name in enumerate((*FRAME_LABELS, "None"))
        }
    return result


def decode_matrix(matrix):
    return [tuple(label for label, positive in zip(FRAME_LABELS, row) if positive)
            for row in matrix]


def classifier(parameters, n_samples=None):
    if parameters.get("family", "logistic") == "rbf":
        return FrozenRBFClassifier(parameters["C"], parameters["balanced"])
    c = parameters["C"]
    if parameters.get("family") == "logistic_scaled":
        if not n_samples:
            raise ValueError("Training sample count is required for scaled regularization")
        c = c * 1000.0 / n_samples
    return OneVsRestClassifier(LogisticRegression(
        C=c, class_weight="balanced" if parameters["balanced"] else None,
        solver="lbfgs", max_iter=1500, random_state=42), n_jobs=1)


def fit_predict(x_train, y_train, x_eval, parameters, prepared_kernel=None):
    model = classifier(parameters, len(x_train))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
        if isinstance(model, FrozenRBFClassifier):
            train_kernel, eval_kernel = prepared_kernel or (None, None)
            model.fit(x_train, y_train, train_kernel)
            return model, model.predict_scores(x_eval, eval_kernel)
        model.fit(x_train, y_train)
    return model, model.predict_proba(x_eval)


def folds_for(rows, groups):
    group_ids = [groups[row.document_id] for row in rows]
    if len(set(group_ids)) < 3:
        raise ValueError("At least 3 independent document groups are required")
    folds = list(GroupKFold(n_splits=3).split(rows, groups=group_ids))
    for train, validation in folds:
        assert_disjoint([rows[i] for i in train], [rows[i] for i in validation], groups)
    return folds


def threshold_candidates(y, probabilities):
    # Label thresholds are estimated on OOF predictions, then pulled toward the
    # global threshold; labels with <8 positives keep the global threshold.
    scores = np.zeros((len(THRESHOLDS), len(FRAME_LABELS)))
    for i, threshold in enumerate(THRESHOLDS):
        positive = probabilities >= threshold
        tp = np.sum(positive & y.astype(bool), axis=0)
        denom = positive.sum(axis=0) + y.sum(axis=0)
        scores[i] = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0)
    eligible = y.sum(axis=0) >= 8
    results = []
    for threshold in THRESHOLDS:
        local = np.full(len(FRAME_LABELS), threshold)
        for label in np.flatnonzero(eligible):
            ties = np.flatnonzero(np.isclose(scores[:, label], scores[:, label].max()))
            local[label] = THRESHOLDS[ties[np.argmin(abs(THRESHOLDS[ties] - threshold))]]
        for shrinkage in (0.0, 0.25, 0.5):
            values = np.round((1 - shrinkage) * threshold + shrinkage * local, 6)
            results.append({"global_threshold": float(threshold), "label_shrinkage": shrinkage,
                            "thresholds": values.tolist(),
                            **score_matrix(y, probabilities >= values)})
    return results


def choose_candidate(candidates):
    maximum = max(candidate["micro_f1"] for candidate in candidates)
    eligible = [candidate for candidate in candidates
                if candidate["micro_f1"] >= maximum - MICRO_TOLERANCE - 1e-12]
    return max(eligible, key=lambda value: (value["macro_f1"], value["micro_f1"],
                                           -value["label_shrinkage"]))


def tune(rows, x, y, groups, prefix, parameter_grid=PARAMETERS):
    folds = folds_for(rows, groups)
    kernels = ([prepare_kernel(x[train], x[validation]) for train, validation in folds]
               if parameter_grid[0].get("family") == "rbf" else [None] * len(folds))
    all_oof = []
    candidates = []
    for parameters in parameter_grid:
        probabilities = np.empty(y.shape, dtype=float)
        for (train, validation), kernel in zip(folds, kernels):
            _, probabilities[validation] = fit_predict(
                x[train], y[train], x[validation], parameters, prepared_kernel=kernel)
        all_oof.append(probabilities)
        candidates.extend({**parameters, **candidate}
                          for candidate in threshold_candidates(y, probabilities))
    selected = choose_candidate(candidates)
    print(prefix, "selected", {k: v for k, v in selected.items() if k != "thresholds"}, flush=True)
    return selected, candidates, np.asarray(all_oof), folds


def fold_manifest(rows, groups, folds):
    return [{"fold": number,
             "training_documents": sorted({rows[i].document_id for i in train}),
             "validation_documents": sorted({rows[i].document_id for i in validation}),
             "validation_groups": sorted({groups[rows[i].document_id] for i in validation})}
            for number, (train, validation) in enumerate(folds)]


def score_holdout(config, output, training, validation, x_train, x_holdout, selection):
    y = build_label_encoder().transform([r.labels for r in training])
    model, holdout_probabilities = fit_predict(x_train, y, x_holdout, selection)
    holdout_predictions = holdout_probabilities >= np.asarray(selection["thresholds"])
    y_holdout = build_label_encoder().transform([r.labels for r in validation])
    write_predictions(output / "validation.tsv", validation, decode_matrix(holdout_predictions))
    write_predictions(output / "gold_validation.tsv", validation, [r.labels for r in validation])
    official = official_check(load_scorer(config["scorer"]), output / "validation.tsv",
                              output / "gold_validation.tsv")
    local = score_matrix(y_holdout, holdout_predictions, detailed=True)
    if any(abs(local[k] - official[k]) > 1e-10 for k in official):
        raise ValueError("Internal and official metrics disagree")
    np.savez_compressed(output / "holdout_predictions.npz", probabilities=holdout_probabilities,
                        predictions=holdout_predictions, labels=y_holdout, keys=key_array(validation))
    joblib.dump({"model": model, "selection": selection}, output / "holdout_model.joblib")
    return local, official


def run(config_path, split_path, embeddings_path, output_path, family="logistic", skip_holdout=False):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    main, all_rows = load_data(config)
    groups = document_groups(all_rows)
    validation_documents = set(split["validation_documents"])
    validation_groups = {groups[doc] for doc in validation_documents}
    training = [r for r in all_rows if groups[r.document_id] not in validation_groups]
    validation = [r for r in main if r.document_id in validation_documents]
    assert_disjoint(training, validation, groups)
    if not validation:
        raise ValueError("The fixed holdout is empty")
    x = load_embeddings(embeddings_path, [*training, *validation])
    x_train, x_holdout = x[:len(training)], x[len(training):]
    parameter_grid = {"rbf": RBF_PARAMETERS, "logistic_scaled": SCALED_PARAMETERS,
                      "logistic": PARAMETERS}[family]
    y = build_label_encoder().transform([r.labels for r in training])
    nested_probabilities = np.empty(y.shape, dtype=float)
    nested_predictions = np.empty(y.shape, dtype=bool)
    outer_folds = folds_for(training, groups)
    nested_results = []
    for number, (train, evaluation) in enumerate(outer_folds):
        inner_rows = [training[i] for i in train]
        selection, grid, oof, inner_folds = tune(
            inner_rows, x_train[train], y[train], groups, f"nested fold {number + 1}", parameter_grid)
        _, probabilities = fit_predict(x_train[train], y[train], x_train[evaluation], selection)
        predictions = probabilities >= np.asarray(selection["thresholds"])
        nested_probabilities[evaluation] = probabilities
        nested_predictions[evaluation] = predictions
        nested_results.append({"fold": number, "selected": selection,
                               "metrics": score_matrix(y[evaluation], predictions, detailed=True),
                               "inner_folds": fold_manifest(inner_rows, groups, inner_folds),
                               "training_rows": len(train), "evaluation_rows": len(evaluation)})
        save_json(output / f"nested_fold_{number}_selection.json", {"selected": selection, "grid": grid})
        np.savez_compressed(output / f"nested_fold_{number}_oof.npz", probabilities=oof,
                            keys=key_array(inner_rows), labels=y[train])
    selection, grid, oof, full_folds = tune(training, x_train, y, groups, "full training pool", parameter_grid)
    save_json(output / "selection.json", {"selected": selection, "grid": grid,
                                         "selection_rule": SELECTION_RULE})
    np.savez_compressed(output / "training_oof.npz", probabilities=oof,
                        keys=key_array(training), labels=y,
                        parameters_json=np.asarray(json.dumps(parameter_grid)))
    np.savez_compressed(output / "nested_predictions.npz", probabilities=nested_probabilities,
                        predictions=nested_predictions, labels=y, keys=key_array(training))
    # The following is the first use of holdout gold for scoring. Selection is
    # already locked and remains unchanged regardless of this score.
    local, official = ((None, None) if skip_holdout else score_holdout(
        config, output, training, validation, x_train, x_holdout, selection))
    report = {
        "selected": selection, "selection_rule": SELECTION_RULE,
        "protocol": "3 grouped outer folds, each with 3 grouped inner folds; then training-pool OOF selection",
        "holdout_evaluated": not skip_holdout,
        "family": family,
        "regularization": "C_effective = C * 1000 / n_fit" if family == "logistic_scaled" else "fixed C",
        "score_kind": "uncalibrated sigmoid(SVC decision_function); NOT probability" if family == "rbf" else "logistic predict_proba",
        "historical_holdout_caveat": "This holdout has been inspected in earlier project experiments; nested training-pool CV is the new robustness check, not a new independent test set.",
        "nested_cv": score_matrix(y, nested_predictions, detailed=True),
        "nested_fold_variation": {
            metric: {"mean": float(np.mean([r["metrics"][metric] for r in nested_results])),
                     "sample_std": float(np.std([r["metrics"][metric] for r in nested_results], ddof=1)),
                     "minimum": min(r["metrics"][metric] for r in nested_results),
                     "maximum": max(r["metrics"][metric] for r in nested_results)}
            for metric in ("micro_f1", "macro_f1")},
        "nested_folds": nested_results, "outer_folds": fold_manifest(training, groups, outer_folds),
        "selection_folds": fold_manifest(training, groups, full_folds),
        "holdout": local, "official_holdout": official,
        "training_rows": len(training), "holdout_rows": len(validation),
        "all_labeled_rows": len(all_rows), "embedding_dimensions": int(x.shape[1]),
        "all_labeled_sha256": dataset_hash(all_rows), "training_pool_sha256": dataset_hash(training),
        "embeddings_sha256": sha256(embeddings_path), "split_sha256": sha256(split_path),
        "config_sha256": sha256(config_path), "embeddings": str(Path(embeddings_path).resolve()),
        "parameters": list(parameter_grid), "threshold_grid": THRESHOLDS.tolist(),
        "thread_limit": 2, "seconds": time.monotonic() - started,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    save_json(output / "report.json", report)
    print("nested", report["nested_cv"]["micro_f1"], report["nested_cv"]["macro_f1"],
          "holdout", official, flush=True)
    return report


def finalize(config_path, embeddings_path, selection_path, output_path):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    source = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if sha256(config_path) != source["config_sha256"]:
        raise ValueError("Data/scorer configuration changed since locked model selection")
    _, rows = load_data(config)
    if dataset_hash(rows) != source["all_labeled_sha256"]:
        raise ValueError("Gold data changed since locked model selection")
    if sha256(embeddings_path) != source["embeddings_sha256"]:
        raise ValueError("Embedding cache changed since locked model selection")
    selection = source["selected"]
    dev = read_participants(config["development"]["participants"], config["development"]["articles"])
    if {r.document_id for r in rows} & {r.document_id for r in dev}:
        raise ValueError("Training and development document IDs overlap")
    # Official releases repeat publisher boilerplate across separate documents.
    # Keep the released data unchanged and disclose overlap. CV above remains
    # strictly grouped by duplicate text, and no labels are copied to dev.
    training_by_text = {}
    for row in rows:
        text = normalise(row.text)
        if text:
            training_by_text.setdefault(text, []).append(row)
    duplicate_audit = []
    for row in dev:
        matches = training_by_text.get(normalise(row.text), [])
        if matches:
            duplicate_audit.append({"development_key": list(row.key),
                "normalized_text_sha256": hashlib.sha256(normalise(row.text).encode()).hexdigest(),
                "training_matches": [{"key": list(match.key), "labels": list(match.labels)}
                                     for match in matches]})
    x = load_embeddings(embeddings_path, [*rows, *dev])
    y = build_label_encoder().transform([r.labels for r in rows])
    model, probabilities = fit_predict(x[:len(rows)], y, x[len(rows):], selection)
    predictions = probabilities >= np.asarray(selection["thresholds"])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, decode_matrix(predictions))
    official = official_check(load_scorer(config["scorer"]), path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    joblib.dump({"model": model, "selection": selection, "normalization": "l2",
                 "embeddings_sha256": source["embeddings_sha256"]}, output / "models.joblib")
    np.savez_compressed(output / "development_probabilities.npz", probabilities=probabilities,
                        keys=key_array(dev))
    report = {"selected": selection, "selection_rule": SELECTION_RULE,
              "score_kind": source.get("score_kind", "logistic predict_proba"),
              "selection_source": str(Path(selection_path).resolve()),
              "selection_sha256": sha256(selection_path), "retuned_on_all_gold": False,
              "training_rows": len(rows), "development_rows": len(dev),
              "document_ids_disjoint": True,
              "development_rows_with_training_text_duplicate": len(duplicate_audit),
              "released_data_text_overlap_audit": duplicate_audit,
              "duplicate_policy": "Released train/dev kept unchanged; no labels copied; local CV still groups duplicates strictly.",
              "all_labeled_sha256": dataset_hash(rows), "embeddings_sha256": source["embeddings_sha256"],
              "official_format": official, "package": package,
              "predictions_sha256": sha256(path), "zip_sha256": sha256(output / "submission_EN_dev.zip"),
              "seconds": time.monotonic() - started}
    save_json(output / "report.json", report)
    print("finalized", package, flush=True)
    return report


def evaluate_locked_holdout(config_path, split_path, embeddings_path, selection_path, output_path):
    """Score a preselected family once, without rerunning/tuning model selection."""
    source = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    for path, key in ((config_path, "config_sha256"), (split_path, "split_sha256"),
                      (embeddings_path, "embeddings_sha256")):
        if sha256(path) != source[key]:
            raise ValueError(f"Input changed since model selection: {key}")
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    main, all_rows = load_data(config)
    if dataset_hash(all_rows) != source["all_labeled_sha256"]:
        raise ValueError("Gold data changed since model selection")
    groups = document_groups(all_rows)
    validation_documents = set(split["validation_documents"])
    validation_groups = {groups[doc] for doc in validation_documents}
    training = [r for r in all_rows if groups[r.document_id] not in validation_groups]
    validation = [r for r in main if r.document_id in validation_documents]
    assert_disjoint(training, validation, groups)
    x = load_embeddings(embeddings_path, [*training, *validation])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    local, official = score_holdout(config, output, training, validation,
                                    x[:len(training)], x[len(training):], source["selected"])
    report = {"selected": source["selected"], "holdout": local, "official_holdout": official,
              "score_kind": source.get("score_kind", "logistic predict_proba"),
              "selection_source": str(Path(selection_path).resolve()),
              "selection_sha256": sha256(selection_path), "selection_changed": False,
              "training_rows": len(training), "holdout_rows": len(validation)}
    save_json(output / "report.json", report)
    print("locked holdout", official, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--family", choices=("logistic", "rbf", "logistic_scaled"), default="logistic")
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--selection", help="Previous experiment report.json; required for --finalize")
    args = parser.parse_args()
    if args.finalize and args.holdout_only:
        parser.error("--finalize and --holdout-only are mutually exclusive")
    with threadpool_limits(limits=2):
        if args.finalize:
            if not args.selection:
                parser.error("--finalize requires --selection report.json")
            finalize(args.config, args.embeddings, args.selection, args.output)
        elif args.holdout_only:
            if not args.selection or not args.split:
                parser.error("--holdout-only requires --selection and --split")
            evaluate_locked_holdout(args.config, args.split, args.embeddings, args.selection, args.output)
        else:
            if not args.split:
                parser.error("Model comparison requires --split")
            run(args.config, args.split, args.embeddings, args.output, args.family, args.skip_holdout)


if __name__ == "__main__":
    main()

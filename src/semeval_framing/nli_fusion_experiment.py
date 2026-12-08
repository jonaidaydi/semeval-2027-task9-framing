"""Nested grouped selection of fixed Qwen, word-TF-IDF and frozen NLI blocks.

No holdout is scored by the default command. Each inner fit learns its own
vocabulary, IDF and NLI scaler. Feature family, C and thresholds are selected
jointly on inner OOF; the outer predictions evaluate that complete procedure.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, write_predictions
from .development import package_predictions, read_participants
from .embedding_experiment import (SELECTION_RULE, THRESHOLDS, choose_candidate,
    dataset_hash, decode_matrix, fold_manifest, folds_for, key_array, load_data,
    load_embeddings, score_matrix, threshold_candidates)
from .labels import FRAME_LABELS
from .november_experiment import (assert_disjoint, document_groups, load_scorer,
                                 normalise, official_check, save_json, sha256)


FAMILIES = ("qwen", "qwen_word", "qwen_nli", "qwen_word_nli", "nli")
PARAMETERS = tuple({"family": family, "C": c, "balanced": True}
                   for family in FAMILIES for c in (0.1, 1.0, 10.0))
RECIPE = {
    "version": 1,
    "qwen_normalization": "l2",
    "block_weights": {"qwen": 1.0, "word": 1.0, "nli": 1.0},
    "word": {"analyzer": "word", "ngram_range": [1, 1], "min_df": 1,
             "max_df": 1.0, "max_features": 30000, "lowercase": True,
             "strip_accents": None, "stop_words": None,
             "token_pattern": r"(?u)\b\w\w+\b", "norm": "l2",
             "use_idf": True, "smooth_idf": True, "sublinear_tf": False},
    "nli_scaler": {"with_mean": True, "with_std": True},
    "nli_divisor": float(np.sqrt(len(FRAME_LABELS))),
    "classifier": {"solver": "lbfgs", "max_iter": 1500, "random_state": 42},
}


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "joblib": joblib.__version__}


def load_nli(path, rows):
    """Require a complete, explicitly ordered frozen NLI cache, then join keys."""
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("complete") is not True:
        raise ValueError("NLI feature cache is not complete")
    if manifest.get("label_order") != list(FRAME_LABELS):
        raise ValueError("NLI label_order differs from FRAME_LABELS")
    if manifest.get("feature_definition") != "entailment_minus_contradiction":
        raise ValueError("NLI features must be entailment_minus_contradiction")
    if not manifest.get("features_sha256"):
        raise ValueError("NLI manifest is missing features_sha256")
    if manifest["features_sha256"] != sha256(path):
        raise ValueError("NLI feature file hash differs from manifest")
    with np.load(path, allow_pickle=False) as cache:
        features = np.asarray(cache["features"], dtype=np.float64)
        keys, hashes = cache["keys"], cache["text_sha256"]
    if features.ndim != 2 or features.shape[1] != len(FRAME_LABELS):
        raise ValueError("NLI features must have exactly 14 columns")
    if keys.shape != (len(features), 3) or hashes.shape != (len(features),):
        raise ValueError("Invalid NLI keys/text_sha256 shapes")
    if not np.isfinite(features).all():
        raise ValueError("NLI features must be finite")
    index = {}
    for i, key in enumerate(keys):
        parsed = str(key[0]), int(key[1]), int(key[2])
        if parsed in index:
            raise ValueError(f"Duplicate NLI key: {parsed}")
        index[parsed] = i
    indices = []
    for row in rows:
        if row.key not in index:
            raise ValueError(f"Missing NLI key: {row.key}")
        i = index[row.key]
        if str(hashes[i]) != hashlib.sha256(row.text.encode()).hexdigest():
            raise ValueError(f"NLI text hash mismatch: {row.key}")
        indices.append(i)
    return features[indices]


class FeatureBlocks:
    """Training-only learned transforms, persisted with the classifier."""

    def __init__(self, family, recipe):
        if family not in FAMILIES:
            raise ValueError(f"Unknown feature family: {family}")
        self.family = family
        self.recipe = copy.deepcopy(recipe)

    def fit(self, rows, qwen, nli):
        if "word" in self.family:
            parameters = copy.deepcopy(self.recipe["word"])
            parameters["ngram_range"] = tuple(parameters["ngram_range"])
            self.word = TfidfVectorizer(**parameters).fit([row.text for row in rows])
        if "nli" in self.family:
            self.nli = StandardScaler(**self.recipe["nli_scaler"]).fit(nli)
        return self

    def transform(self, rows, qwen, nli):
        blocks = []
        weights = self.recipe["block_weights"]
        if "qwen" in self.family:
            blocks.append(qwen * weights["qwen"])
        if "word" in self.family:
            blocks.append(self.word.transform([row.text for row in rows]) * weights["word"])
        if "nli" in self.family:
            blocks.append(self.nli.transform(nli) * weights["nli"] / self.recipe["nli_divisor"])
        # Do not renormalize concatenated blocks: their fixed relative weights
        # are part of the predeclared recipe, not an additional search axis.
        if any(sparse.issparse(block) for block in blocks):
            return sparse.hstack(blocks, format="csr", dtype=np.float64)
        return np.hstack(blocks)


def fit_classifier(x, y, parameters, recipe):
    model = OneVsRestClassifier(LogisticRegression(
        C=parameters["C"], class_weight="balanced" if parameters["balanced"] else None,
        **recipe["classifier"]), n_jobs=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
        model.fit(x, y)
    return model


def fit_predict(rows, qwen, nli, y, evaluation, eval_qwen, eval_nli, selected, recipe):
    blocks = FeatureBlocks(selected["family"], recipe).fit(rows, qwen, nli)
    model = fit_classifier(blocks.transform(rows, qwen, nli), y, selected, recipe)
    probabilities = model.predict_proba(blocks.transform(evaluation, eval_qwen, eval_nli))
    return {"blocks": blocks, "classifier": model, "selected": copy.deepcopy(selected)}, probabilities


def tune(rows, qwen, nli, y, groups, prefix, parameters, recipe):
    folds = folds_for(rows, groups)
    oof = np.empty((len(parameters), *y.shape), dtype=float)
    for number, (tr, va) in enumerate(folds):
        training, evaluation = [rows[i] for i in tr], [rows[i] for i in va]
        for family in dict.fromkeys(p["family"] for p in parameters):
            blocks = FeatureBlocks(family, recipe).fit(training, qwen[tr], nli[tr])
            train_x = blocks.transform(training, qwen[tr], nli[tr])
            eval_x = blocks.transform(evaluation, qwen[va], nli[va])
            for index, parameter in enumerate(parameters):
                if parameter["family"] == family:
                    model = fit_classifier(train_x, y[tr], parameter, recipe)
                    oof[index, va] = model.predict_proba(eval_x)
        print(f"{prefix}: inner fold {number + 1}/3 complete", flush=True)
    candidates = [{**parameter, "parameter_index": index, **candidate}
                  for index, parameter in enumerate(parameters)
                  for candidate in threshold_candidates(y, oof[index])]
    selected = choose_candidate(candidates)
    evidence = [choose_candidate([c for c in candidates if c["parameter_index"] == i])
                for i in range(len(parameters))]
    return selected, candidates, oof, folds, evidence


def split_rows(config, split):
    main, all_rows = load_data(config)
    groups = document_groups(all_rows)
    docs = set(split["validation_documents"])
    excluded = {groups[doc] for doc in docs}
    training = [r for r in all_rows if groups[r.document_id] not in excluded]
    holdout = [r for r in main if r.document_id in docs]
    if not holdout:
        raise ValueError("Historical holdout is empty")
    assert_disjoint(training, holdout, groups)
    return all_rows, training, holdout, groups


def cache_identity(qwen_path, nli_path):
    return {"embeddings_sha256": sha256(qwen_path),
            "nli_features_sha256": sha256(nli_path),
            "nli_manifest_sha256": sha256(Path(nli_path).with_suffix(".json"))}


def official_metrics(config, output, rows, predictions):
    write_predictions(output / "predictions.tsv", rows, decode_matrix(predictions))
    write_predictions(output / "gold.tsv", rows, [row.labels for row in rows])
    official = official_check(load_scorer(config["scorer"]), output / "predictions.tsv", output / "gold.tsv")
    gold = build_label_encoder().transform([row.labels for row in rows])
    local = score_matrix(gold, predictions, detailed=True)
    if any(abs(local[k] - official[k]) > 1e-10 for k in official):
        raise ValueError("Internal and official scorers disagree")
    return local, official


def run(config_path, split_path, qwen_path, nli_path, output_path, *, threads=2):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    all_rows, training, holdout, groups = split_rows(config, split)
    qwen, nli = load_embeddings(qwen_path, training), load_nli(nli_path, training)
    identity = cache_identity(qwen_path, nli_path)
    parameters, recipe = copy.deepcopy(PARAMETERS), copy.deepcopy(RECIPE)
    y = build_label_encoder().transform([row.labels for row in training])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    probabilities, predictions = np.empty(y.shape), np.empty(y.shape, dtype=bool)
    outer = folds_for(training, groups)
    results = []
    for number, (tr, va) in enumerate(outer):
        inner_rows, evaluation = [training[i] for i in tr], [training[i] for i in va]
        selected, grid, oof, folds, evidence = tune(
            inner_rows, qwen[tr], nli[tr], y[tr], groups, f"outer {number + 1}", parameters, recipe)
        _, probabilities[va] = fit_predict(inner_rows, qwen[tr], nli[tr], y[tr],
            evaluation, qwen[va], nli[va], selected, recipe)
        predictions[va] = probabilities[va] >= np.asarray(selected["thresholds"])
        metrics = score_matrix(y[va], predictions[va], detailed=True)
        results.append({"fold": number, "selected": selected, "metrics": metrics,
                        "training_rows": len(tr), "evaluation_rows": len(va),
                        "inner_folds": fold_manifest(inner_rows, groups, folds),
                        "candidate_selection_evidence": evidence})
        save_json(output / f"nested_fold_{number}_selection.json", {
            "selected": selected, "grid": grid, "candidate_selection_evidence": evidence,
            "selection_metrics_are_unbiased": False})
        np.savez_compressed(output / f"nested_fold_{number}_oof.npz", probabilities=oof,
            labels=y[tr].astype(bool), keys=key_array(inner_rows), parameters_json=json.dumps(parameters))
        print("outer", number + 1, selected["family"], selected["C"], metrics["micro_f1"], metrics["macro_f1"], flush=True)
    selected, grid, oof, folds, evidence = tune(training, qwen, nli, y, groups,
        "full training pool", parameters, recipe)
    save_json(output / "selection.json", {"selected": selected, "grid": grid,
        "candidate_selection_evidence": evidence, "selection_metrics_are_unbiased": False})
    np.savez_compressed(output / "training_oof.npz", probabilities=oof, labels=y.astype(bool),
        keys=key_array(training), parameters_json=json.dumps(parameters))
    np.savez_compressed(output / "nested_predictions.npz", probabilities=probabilities,
        predictions=predictions, labels=y.astype(bool), keys=key_array(training))
    local, official = official_metrics(config, output, training, predictions)
    if cache_identity(qwen_path, nli_path) != identity:
        raise ValueError("Feature cache changed while running")
    report = {"protocol_version": 1, "selected": selected, "selection_rule": SELECTION_RULE,
        "protocol": "joint feature-family/C/threshold selection inside 3x3 duplicate-grouped nested CV",
        "recipe": recipe, "parameters": list(parameters), "label_order": list(FRAME_LABELS),
        "threshold_grid": THRESHOLDS.tolist(), "nested_cv_complete": True,
        "nested_cv": local, "official_nested": official, "nested_folds": results,
        "outer_folds": fold_manifest(training, groups, outer),
        "selection_folds": fold_manifest(training, groups, folds),
        "candidate_selection_evidence": evidence,
        "candidate_evidence_caveat": "Per-candidate values are threshold-tuned training OOF selection scores, not independent outer family estimates.",
        "nested_fold_variation": {metric: {
            "mean": float(np.mean([f["metrics"][metric] for f in results])),
            "sample_std": float(np.std([f["metrics"][metric] for f in results], ddof=1))}
            for metric in ("micro_f1", "macro_f1")},
        "training_rows": len(training), "holdout_rows": len(holdout),
        "all_labeled_rows": len(all_rows), "holdout_evaluated": False,
        "all_labeled_sha256": dataset_hash(all_rows), "training_pool_sha256": dataset_hash(training),
        "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
        "split_path": str(Path(split_path).resolve()), **identity,
        "embeddings_path": str(Path(qwen_path).resolve()), "nli_features_path": str(Path(nli_path).resolve()),
        "environment": environment(), "thread_limit": threads, "seed": 42,
        "seconds": time.monotonic() - started}
    save_json(output / "report.json", report)
    print("nested", local["micro_f1"], local["macro_f1"], "selected", selected, flush=True)
    return report


def locked_fit(config_path, qwen_path, nli_path, selection_path, output_path, *, holdout=False, split_path=None):
    """Explicitly requested, report-locked refit; no tuning or implicit holdout."""
    source = json.loads(Path(selection_path).read_text(encoding="utf-8-sig"))
    if source.get("nested_cv_complete") is not True:
        raise ValueError("Only complete nested selection reports can be finalized")
    if source["environment"] != environment():
        raise ValueError("Runtime versions changed since locked selection")
    for key, value in cache_identity(qwen_path, nli_path).items():
        if value != source[key]:
            raise ValueError(f"Feature cache changed since locked selection: {key}")
    if sha256(config_path) != source["config_sha256"]:
        raise ValueError("Configuration changed since locked selection")
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    actual_split = Path(split_path or source["split_path"])
    if sha256(actual_split) != source["split_sha256"]:
        raise ValueError("Split changed since locked selection")
    split = json.loads(actual_split.read_text(encoding="utf-8-sig"))
    all_rows, pool, historical, _ = split_rows(config, split)
    if dataset_hash(all_rows) != source["all_labeled_sha256"] or dataset_hash(pool) != source["training_pool_sha256"]:
        raise ValueError("Gold data changed since locked selection")
    training = pool if holdout else all_rows
    evaluation = historical if holdout else read_participants(config["development"]["participants"], config["development"]["articles"])
    if {r.document_id for r in training} & {r.document_id for r in evaluation}:
        raise ValueError("Training and evaluation document IDs overlap")
    qwen = load_embeddings(qwen_path, [*training, *evaluation])
    nli = load_nli(nli_path, [*training, *evaluation])
    selected, recipe = copy.deepcopy(source["selected"]), copy.deepcopy(source["recipe"])
    y = build_label_encoder().transform([row.labels for row in training])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    model, probabilities = fit_predict(training, qwen[:len(training)], nli[:len(training)], y,
        evaluation, qwen[len(training):], nli[len(training):], selected, recipe)
    predictions = probabilities >= np.asarray(selected["thresholds"])
    joblib.dump(model, output / "models.joblib")
    np.savez_compressed(output / "predictions.npz", probabilities=probabilities,
        predictions=predictions, keys=key_array(evaluation))
    report = {"selected": selected, "recipe": recipe, "selection_changed": False,
        "selection_source": str(Path(selection_path).resolve()), "selection_sha256": sha256(selection_path),
        "training_rows": len(training), "evaluation_rows": len(evaluation),
        "environment": environment(), **cache_identity(qwen_path, nli_path)}
    if holdout:
        report["holdout"], report["official_holdout"] = official_metrics(config, output, evaluation, predictions)
    else:
        by_text = {}
        for row in training:
            text = normalise(row.text)
            if text:
                by_text.setdefault(text, []).append(list(row.key))
        report["released_data_text_overlap_audit"] = [
            {"development_key": list(row.key), "training_keys": by_text[normalise(row.text)]}
            for row in evaluation if normalise(row.text) in by_text]
        report["duplicate_policy"] = "Released data retained; no labels copied; CV groups text duplicates."
        path = output / "subtask_1_best_prediction.txt"
        write_predictions(path, evaluation, decode_matrix(predictions))
        report["official_format"] = official_check(load_scorer(config["scorer"]), path)
        report["package"] = package_predictions(path, evaluation, output / "submission_EN_dev.zip")
        report["zip_sha256"] = sha256(output / "submission_EN_dev.zip")
        report["predictions_sha256"] = sha256(path)
    save_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--nli-features", required=True)
    parser.add_argument("--split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--selection", help="Complete prior report.json for a locked refit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--finalize", action="store_true")
    mode.add_argument("--evaluate-holdout", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        if args.finalize or args.evaluate_holdout:
            if not args.selection:
                parser.error("Locked refits require --selection report.json")
            locked_fit(args.config, args.embeddings, args.nli_features, args.selection, args.output,
                       holdout=args.evaluate_holdout, split_path=args.split)
        else:
            if not args.split:
                parser.error("Nested model comparison requires --split")
            run(args.config, args.split, args.embeddings, args.nli_features, args.output, threads=args.threads)


if __name__ == "__main__":
    # Keep persisted FeatureBlocks importable in a fresh process. Executing
    # this module with -m must not pickle classes as __main__.FeatureBlocks.
    from semeval_framing.nli_fusion_experiment import main as canonical_main
    canonical_main()

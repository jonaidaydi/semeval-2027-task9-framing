"""Select a stacked frame classifier with strictly nested document-grouped OOF.

Each selection fold constructs fresh base OOF predictions using only its own
training groups. Consequently a meta validation label cannot enter the base
models that generated the meta training features. The established holdout is
evaluated once, after selecting a configuration on the training data.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, build_pipeline, official_style_metrics, write_predictions
from .feature_experiment import make_model
from .labels import FRAME_LABELS
from .none_gate_experiment import label_errors, load_rows
from .november_experiment import assert_disjoint, decode, load_scorer, official_check, read_gold, save_json, sha256


N_LABELS = len(FRAME_LABELS)
BLOCK_SIZE = N_LABELS + 1
THRESHOLDS = tuple(round(float(t), 3) for t in np.arange(0.15, 0.651, 0.025))
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Historical cache written by sbert_experiment on 2026-11-30 using its documented
# training-then-holdout order. Bare NPY caches carry no row keys, so only this
# exact known artifact and exact ordered source data are accepted. New caches
# must be keyed NPZ files; never infer their association from row count.
LEGACY_CACHE_SHA256 = "cb144da2aae6eb6418c036ce498b7ddd54d820c271beba062557716c1d2ed8e7"
LEGACY_TRAIN_SHA256 = "79005554347e8a13677a7966ccb4356e6ab49674e8f17017918709ac98d9da4b"
LEGACY_HOLDOUT_SHA256 = "f22b720a7526b521f4be4cacfb5073835d0956f6c97894d9670975adb04a951e"


def targets(rows):
    frames = build_label_encoder().transform([row.labels for row in rows])
    return np.column_stack((frames, frames.sum(axis=1) == 0))


def grouped_folds(rows, groups, n_splits=3):
    group_ids = [groups[row.document_id] for row in rows]
    folds = list(GroupKFold(n_splits=n_splits).split(rows, groups=group_ids))
    for tr, va in folds:
        assert_disjoint([rows[i] for i in tr], [rows[i] for i in va], groups)
    return folds


def fit_base(rows, embeddings):
    """All three base models learn 14 frames plus explicit binary None."""
    y = targets(rows)
    texts = [row.text for row in rows]
    word = build_pipeline(random_state=42)
    word.set_params(classifier__estimator__class_weight="balanced")
    word.fit(texts, y)
    char = make_model("char35").fit(texts, y)
    sbert = OneVsRestClassifier(LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=1000, random_state=42,
    )).fit(embeddings, y)
    return {"word": word, "char": char, "sbert": sbert}


def base_predict(models, rows, embeddings):
    texts = [row.text for row in rows]
    return np.column_stack((models["word"].predict_proba(texts),
                            models["char"].predict_proba(texts),
                            models["sbert"].predict_proba(embeddings)))


def base_oof(rows, embeddings, groups, *, prefix, n_splits=3):
    result = np.zeros((len(rows), 3 * BLOCK_SIZE))
    manifest = []
    for fold, (tr, va) in enumerate(grouped_folds(rows, groups, n_splits)):
        training, validation = [rows[i] for i in tr], [rows[i] for i in va]
        print(f"{prefix}: base OOF {fold + 1}/{n_splits}", flush=True)
        models = fit_base(training, embeddings[tr])
        result[va] = base_predict(models, validation, embeddings[va])
        manifest.append(fold_manifest(training, validation, groups))
    return result, manifest


def feature_indices(scope, label):
    if scope == "all":
        return list(range(3 * BLOCK_SIZE))
    if scope == "local":
        return [label + k * BLOCK_SIZE for k in range(3)] + [
            N_LABELS + k * BLOCK_SIZE for k in range(3)]
    raise ValueError(f"Unknown meta feature scope: {scope}")


def fit_meta(features, y, config):
    models = []
    for label in range(N_LABELS):
        if np.unique(y[:, label]).size == 1:
            models.append(float(y[0, label]))
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=config["C"], class_weight="balanced" if config["balanced"] else None,
            max_iter=1000, random_state=42,
        ))
        model.fit(features[:, feature_indices(config["scope"], label)], y[:, label])
        models.append(model)
    return models


def meta_predict(models, features, config):
    probabilities = np.empty((len(features), N_LABELS))
    for label, model in enumerate(models):
        probabilities[:, label] = model if isinstance(model, float) else model.predict_proba(
            features[:, feature_indices(config["scope"], label)])[:, 1]
    return probabilities


def fold_manifest(training, validation, groups):
    return {"training_groups": sorted({groups[r.document_id] for r in training}),
            "validation_groups": sorted({groups[r.document_id] for r in validation}),
            "training_rows": len(training), "validation_rows": len(validation)}


def row_digest(rows):
    content = json.dumps([[*r.key, r.text, list(r.labels)] for r in rows],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def load_embeddings(path, training, validation):
    """Verify historical byte identity or join a new keyed/text-hashed cache."""
    path = Path(path)
    rows = [*training, *validation]
    if path.suffix.casefold() == ".npy":
        if (sha256(path) != LEGACY_CACHE_SHA256 or row_digest(training) != LEGACY_TRAIN_SHA256
                or row_digest(validation) != LEGACY_HOLDOUT_SHA256):
            raise ValueError("Unknown or mismatched bare NPY cache: supply a keyed NPZ with embeddings, keys, text_sha256 and model_name")
        x = np.load(path, allow_pickle=False)
    elif path.suffix.casefold() == ".npz":
        with np.load(path, allow_pickle=False) as cache:
            required = {"embeddings", "keys", "text_sha256", "model_name"}
            if not required.issubset(cache.files):
                raise ValueError(f"Keyed cache lacks fields: {sorted(required.difference(cache.files))}")
            if str(cache["model_name"].item()) != EMBEDDING_MODEL:
                raise ValueError(f"This experiment requires frozen {EMBEDDING_MODEL}")
            keys, hashes, vectors = cache["keys"], cache["text_sha256"], cache["embeddings"]
            if keys.ndim != 2 or keys.shape[1] != 3 or len(keys) != len(vectors) or len(hashes) != len(keys):
                raise ValueError("Invalid keyed embedding cache shapes")
            positions = {tuple(map(str, key)): i for i, key in enumerate(keys)}
            if len(positions) != len(keys):
                raise ValueError("Duplicate paragraph key in embedding cache")
            indices = []
            for row in rows:
                key = tuple(map(str, row.key))
                if key not in positions:
                    raise ValueError(f"Missing embedding for {key}")
                index = positions[key]
                if str(hashes[index]) != hashlib.sha256(row.text.encode("utf-8")).hexdigest():
                    raise ValueError(f"Embedding text hash mismatch for {key}")
                indices.append(index)
            x = vectors[indices].copy()
    else:
        raise ValueError("Embedding cache must be historical NPY or keyed NPZ")
    if x.ndim != 2 or x.shape != (len(rows), 384) or not np.isfinite(x).all():
        raise ValueError("Expected finite, 384-dimensional MiniLM embeddings for every row")
    if not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-4):
        raise ValueError("Expected L2-normalized MiniLM embeddings")
    return x


def select_meta(rows, embeddings, groups, output, *, n_splits=3):
    configs = [{"scope": scope, "C": c, "balanced": balanced}
               for scope, c, balanced in itertools.product(("local", "all"),
                                                           (0.1, 1.0, 10.0), (False, True))]
    y = targets(rows)[:, :N_LABELS]
    predictions = np.zeros((len(configs), len(rows), N_LABELS))
    base_features = np.zeros((len(rows), 3 * BLOCK_SIZE))
    selection_folds = grouped_folds(rows, groups, n_splits)
    manifest = []
    for fold, (tr, va) in enumerate(selection_folds):
        training, validation = [rows[i] for i in tr], [rows[i] for i in va]
        train_features, inner_manifest = base_oof(training, embeddings[tr], groups,
            prefix=f"selection {fold + 1}/{n_splits}", n_splits=n_splits)
        print(f"selection {fold + 1}/{n_splits}: fit base and meta models", flush=True)
        base_models = fit_base(training, embeddings[tr])
        val_features = base_predict(base_models, validation, embeddings[va])
        base_features[va] = val_features
        for index, config in enumerate(configs):
            models = fit_meta(train_features, y[tr], config)
            predictions[index, va] = meta_predict(models, val_features, config)
        manifest.append({**fold_manifest(training, validation, groups),
                         "base_oof_folds": inner_manifest})
        save_json(output / "folds.json", manifest)
    grid = []
    for index, config in enumerate(configs):
        for threshold in THRESHOLDS:
            pred = decode(predictions[index], threshold)
            metric = official_style_metrics([r.labels for r in rows], pred)
            fold_scores = [official_style_metrics([rows[i].labels for i in va], [pred[i] for i in va])
                           for _, va in selection_folds]
            grid.append({**config, "config_index": index, "threshold": threshold, **metric,
                         "fold_scores": fold_scores,
                         "fold_micro_std": float(np.std([s["micro_f1"] for s in fold_scores])),
                         "fold_macro_std": float(np.std([s["macro_f1"] for s in fold_scores]))})
    selected = max(grid, key=lambda row: (row["micro_f1"], row["macro_f1"], -row["C"]))
    selection = {"criterion": "pooled grouped selection Micro-F1, then Macro-F1, then smaller C",
                 "selected": selected, "candidate_grid": grid,
                 "best_inner_macro": max(grid, key=lambda row: (row["macro_f1"], row["micro_f1"]))}
    # Freeze and save the choice before the established outer holdout is scored.
    save_json(output / "selection.json", selection)
    np.save(output / "base_oof.npy", base_features)
    np.save(output / "selected_meta_oof.npy", predictions[selected["config_index"]])
    print("Frozen selection", json.dumps(selected), flush=True)
    return selected, base_features, selection


def run(config_path, split_path, embeddings_path, output_path, *, threads=2):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    training, validation, groups = load_rows(config, split)
    embeddings = load_embeddings(embeddings_path, training, validation)
    train_x, val_x = embeddings[:len(training)], embeddings[len(training):]
    metadata = {"release": config["release"], "language": "EN", "seed": 42,
                "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
                "embeddings_sha256": sha256(embeddings_path),
                "embedding_verification": "known historical NPY hash plus exact ordered-data hashes, or keyed NPZ joined by paragraph key and checked against text hashes",
                "training_ordered_data_sha256": row_digest(training),
                "holdout_ordered_data_sha256": row_digest(validation),
                "sources": [read_gold(s)[1] for s in [config["main"], *config.get("auxiliary", [])]],
                "embedding_order_contract": "sbert_experiment: sorted train+aux excluding holdout groups, then main holdout in source order",
                "training_rows": len(training), "validation_rows": len(validation),
                "training_groups": len({groups[r.document_id] for r in training}),
                "validation_groups": len({groups[r.document_id] for r in validation}),
                "base_models": "balanced logistic: word unigram C=1, char_wb 3-5 C=1, frozen all-MiniLM-L6-v2 C=.1; 14 frames plus None each",
                "meta_models": "one standardized logistic classifier per frame; local=3 own-frame+3 None probabilities; all=45 base probabilities",
                "none_decoding": "None is emitted if all final frame probabilities are below the selected shared threshold",
                "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                "threads": threads,
                "evaluation_caveat": "Established holdout has been examined by previous experiments; it is not a fresh independent final test."}
    save_json(output / "provenance.json", metadata)
    with threadpool_limits(limits=threads):
        selected, oof, selection = select_meta(training, train_x, groups, output)
        y = targets(training)[:, :N_LABELS]
        meta_models = fit_meta(oof, y, selected)
        base_models = fit_base(training, train_x)
        probabilities = meta_predict(meta_models, base_predict(base_models, validation, val_x), selected)
    predictions = decode(probabilities, selected["threshold"])
    pred_path, gold_path = output / "selected_validation.tsv", output / "gold_validation.tsv"
    write_predictions(pred_path, validation, predictions)
    write_predictions(gold_path, validation, [r.labels for r in validation])
    score = official_check(load_scorer(config["scorer"]), pred_path, gold_path)
    local = official_style_metrics([r.labels for r in validation], predictions)
    if any(abs(score[key] - local[key]) > 1e-12 for key in score):
        raise RuntimeError("Official and local scorers disagree")
    report = {**metadata, "selected": selected, "outer_validation": score,
              "outer_per_label": label_errors(validation, predictions),
              "outer_none_predictions": sum(not p for p in predictions),
              "inner_best_macro": selection["best_inner_macro"],
              "predictions_sha256": sha256(pred_path),
              "elapsed_seconds": time.monotonic() - started}
    np.save(output / "selected_validation_probabilities.npy", probabilities)
    joblib.dump({"base": base_models, "meta": meta_models, "selected": selected,
                 "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                 "embedding_normalization": True}, output / "models.joblib")
    save_json(output / "report.json", report)
    print(json.dumps({"selected": selected, "outer_validation": score,
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)
    return report


def baseline_nested(config_path, split_path, embeddings_path, output_path, *, threads=2):
    """Evaluate the original blend with all choices nested inside each fold.

This consumes only the established training partition. Each of the three
evaluation folds has its own three grouped tuning folds, weight and threshold.
No shared threshold is selected from the pooled evaluation predictions.
"""
    from .november_experiment import fit as fit_word
    from .sbert_blend import choose, sbert_classifier

    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    rows, unused_holdout, groups = load_rows(config, split)
    x = load_embeddings(embeddings_path, rows, unused_holdout)
    x = x[:len(rows)]
    y = targets(rows)[:, :N_LABELS]
    predictions = [None] * len(rows)
    probabilities = np.zeros((len(rows), N_LABELS))
    fold_reports = []
    with threadpool_limits(limits=threads):
        for fold, (tr, va) in enumerate(grouped_folds(rows, groups)):
            training, validation = [rows[i] for i in tr], [rows[i] for i in va]
            inner_word = np.zeros((len(tr), N_LABELS))
            inner_sbert = np.zeros_like(inner_word)
            inner_manifest = []
            for inner, (itr, iva) in enumerate(grouped_folds(training, groups)):
                print(f"baseline evaluation {fold + 1}/3, tuning {inner + 1}/3", flush=True)
                inner_train = [training[i] for i in itr]
                inner_val = [training[i] for i in iva]
                inner_word[iva] = fit_word(inner_train, balanced=True).predict_proba(
                    [r.text for r in inner_val])
                inner_sbert[iva] = sbert_classifier().fit(x[tr[itr]], y[tr[itr]]).predict_proba(x[tr[iva]])
                inner_manifest.append(fold_manifest(inner_train, inner_val, groups))
            selected, grid = choose(training, inner_word, inner_sbert)
            word = fit_word(training, balanced=True).predict_proba([r.text for r in validation])
            sbert = sbert_classifier().fit(x[tr], y[tr]).predict_proba(x[va])
            probability = (1 - selected["sbert_weight"]) * word + selected["sbert_weight"] * sbert
            prediction = decode(probability, selected["threshold"])
            probabilities[va] = probability
            for index, value in zip(va, prediction, strict=True):
                predictions[index] = value
            score = official_style_metrics([r.labels for r in validation], prediction)
            fold_report = {"fold": fold, **fold_manifest(training, validation, groups),
                           "tuning_folds": inner_manifest, "selected": selected,
                           "inner_selection_grid": grid, "evaluation": score}
            fold_reports.append(fold_report)
            save_json(output / "folds.json", fold_reports)
            print("baseline evaluation fold", fold + 1, "selected", selected, "score", score, flush=True)
    if any(p is None for p in predictions):
        raise RuntimeError("Not all training rows received evaluation predictions")
    pred_path, gold_path = output / "nested_predictions.tsv", output / "training_gold.tsv"
    write_predictions(pred_path, rows, predictions)
    write_predictions(gold_path, rows, [r.labels for r in rows])
    score = official_check(load_scorer(config["scorer"]), pred_path, gold_path)
    local = official_style_metrics([r.labels for r in rows], predictions)
    if any(abs(score[key] - local[key]) > 1e-12 for key in score):
        raise RuntimeError("Official and local scorers disagree")
    report = {"release": config["release"], "language": "EN", "seed": 42,
              "evaluation": "3 grouped evaluation folds, each with 3 grouped tuning folds; pooled original-training predictions",
              "training_rows": len(rows), "training_groups": len({groups[r.document_id] for r in rows}),
              "established_holdout_scored": False,
              "pooled_nested_cv": score,
              "fold_scores": [f["evaluation"] for f in fold_reports],
              "fold_choices": [f["selected"] for f in fold_reports],
              "fold_means": {key: float(np.mean([f["evaluation"][key] for f in fold_reports])) for key in score},
              "fold_stds": {key: float(np.std([f["evaluation"][key] for f in fold_reports])) for key in score},
              "fold_std_ddof": 0,
              "nested_fold_variation": {key: {
                  "mean": float(np.mean([f["evaluation"][key] for f in fold_reports])),
                  "sample_std": float(np.std([f["evaluation"][key] for f in fold_reports], ddof=1)),
                  "minimum": min(f["evaluation"][key] for f in fold_reports),
                  "maximum": max(f["evaluation"][key] for f in fold_reports),
              } for key in score},
              "per_label": label_errors(rows, predictions),
              "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
              "embeddings_sha256": sha256(embeddings_path), "training_ordered_data_sha256": row_digest(rows),
              "embedding_verification": "known historical NPY hash plus exact ordered-data hashes, or keyed NPZ joined by paragraph key and checked against text hashes",
              "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
              "threads": threads, "elapsed_seconds": time.monotonic() - started,
              "comparison_note": "Meta select_meta pooled OOF scores are selection scores after threshold choice, not this nested evaluation protocol."}
    np.save(output / "nested_probabilities.npy", probabilities)
    np.savez_compressed(output / "nested_predictions.npz", probabilities=probabilities,
                        predictions=build_label_encoder().transform(predictions).astype(bool),
                        labels=y.astype(bool),
                        keys=np.asarray([[r.document_id, str(r.begin), str(r.end)] for r in rows]))
    save_json(output / "report.json", report)
    print(json.dumps({key: report[key] for key in ("pooled_nested_cv", "fold_scores", "fold_means", "fold_stds", "elapsed_seconds")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--baseline-nested", action="store_true",
                        help="Evaluate the original blend using 3x3 grouped CV only inside original training")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    runner = baseline_nested if args.baseline_nested else run
    runner(args.config, args.split, args.embeddings, args.output, threads=args.threads)


if __name__ == "__main__":
    main()

"""Evaluate frozen Sentence-BERT embeddings with grouped multilabel logistic regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier

from .baseline_tfidf import build_label_encoder, official_style_metrics, write_predictions
from .development import package_predictions, read_participants
from .labels import FRAME_LABELS
from .november_experiment import (
    assert_disjoint, decode, document_groups, load_scorer,
    official_check, read_gold, save_json, sha256,
)


def run(config_path, split_path, output_path):
    from sentence_transformers import SentenceTransformer

    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    main = read_gold(config["main"])[0]
    aux = [r for source in config.get("auxiliary", []) for r in read_gold(source)[0]]
    all_rows = sorted({r.key: r for r in [*main, *aux]}.values(), key=lambda r: r.key)
    groups = document_groups(all_rows)
    val_docs = set(split["validation_documents"])
    val_groups = {groups[d] for d in val_docs}
    training = [r for r in all_rows if groups[r.document_id] not in val_groups]
    validation = [r for r in main if r.document_id in val_docs]
    assert_disjoint(training, validation, groups)
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print("Loading", model_name, flush=True)
    encoder = SentenceTransformer(model_name, cache_folder=str(output / "model_cache"))
    print("Encoding", len(training)+len(validation), "paragraphs", flush=True)
    x = encoder.encode([r.text for r in [*training, *validation]],
                       batch_size=32, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    np.save(output / "embeddings.npy", x)
    x_train, x_val = x[:len(training)], x[len(training):]
    y_train = build_label_encoder().transform([r.labels for r in training])
    fold_ids = [groups[r.document_id] for r in training]
    folds = list(GroupKFold(n_splits=3).split(training, groups=fold_ids))
    scorer = load_scorer(config["scorer"])
    gold_path = output / "gold.tsv"
    write_predictions(gold_path, validation, [r.labels for r in validation])
    results = {}
    for c in (0.1, 1, 10):
        oof = np.zeros((len(training), len(FRAME_LABELS)))
        for tr, va in folds:
            assert_disjoint([training[i] for i in tr], [training[i] for i in va], groups)
            classifier = OneVsRestClassifier(LogisticRegression(
                C=c, class_weight="balanced", max_iter=1000, random_state=42))
            classifier.fit(x_train[tr], y_train[tr])
            oof[va] = classifier.predict_proba(x_train[va])
        grid = []
        for threshold in np.arange(0.20, 0.701, 0.025):
            threshold = round(float(threshold), 3)
            metric = official_style_metrics([r.labels for r in training], decode(oof, threshold))
            grid.append({"threshold": threshold, **metric})
        selected = max(grid, key=lambda row: (row["micro_f1"], row["macro_f1"]))
        classifier = OneVsRestClassifier(LogisticRegression(
            C=c, class_weight="balanced", max_iter=1000, random_state=42))
        classifier.fit(x_train, y_train)
        pred = decode(classifier.predict_proba(x_val), selected["threshold"])
        path = output / f"sbert_c{c}_validation.tsv"
        write_predictions(path, validation, pred)
        official = official_check(scorer, path, gold_path)
        results[str(c)] = {"selected": selected, "outer_validation": official,
                           "model_name": model_name,
                           "embedding_dimensions": int(x.shape[1])}
        save_json(output / "results.json", results)
        print(c, selected, official, flush=True)
    return results


def finalize(config_path, output_path, model_cache):
    from sentence_transformers import SentenceTransformer

    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    main = read_gold(config["main"])[0]
    aux = [r for source in config.get("auxiliary", []) for r in read_gold(source)[0]]
    rows = sorted({r.key: r for r in [*main, *aux]}.values(), key=lambda r: r.key)
    dev = read_participants(config["development"]["participants"],
                            config["development"]["articles"])
    if {r.document_id for r in rows} & {r.document_id for r in dev}:
        raise ValueError("Training and development documents overlap")
    groups = document_groups(rows)
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    encoder = SentenceTransformer(model_name, cache_folder=str(model_cache),
                                  local_files_only=True)
    x = encoder.encode([r.text for r in [*rows, *dev]], batch_size=32,
                       normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True)
    x_train, x_dev = x[:len(rows)], x[len(rows):]
    y = build_label_encoder().transform([r.labels for r in rows])
    fold_ids = [groups[r.document_id] for r in rows]
    oof = np.zeros((len(rows), len(FRAME_LABELS)))
    c = 0.1
    for tr, va in GroupKFold(n_splits=3).split(rows, groups=fold_ids):
        assert_disjoint([rows[i] for i in tr], [rows[i] for i in va], groups)
        classifier = OneVsRestClassifier(LogisticRegression(
            C=c, class_weight="balanced", max_iter=1000, random_state=42))
        classifier.fit(x_train[tr], y[tr])
        oof[va] = classifier.predict_proba(x_train[va])
    grid = []
    for threshold in np.arange(0.20, 0.701, 0.025):
        threshold = round(float(threshold), 3)
        metric = official_style_metrics([r.labels for r in rows], decode(oof, threshold))
        grid.append({"threshold": threshold, **metric})
    selected = max(grid, key=lambda row: (row["micro_f1"], row["macro_f1"]))
    classifier = OneVsRestClassifier(LogisticRegression(
        C=c, class_weight="balanced", max_iter=1000, random_state=42))
    classifier.fit(x_train, y)
    pred = decode(classifier.predict_proba(x_dev), selected["threshold"])
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, pred)
    scorer = load_scorer(config["scorer"])
    official = official_check(scorer, path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    joblib.dump(classifier, output / "classifier.joblib")
    report = {"model_name": model_name, "classifier_C": c,
              "embedding_normalization": True, "selection": selected,
              "grid": grid, "train_rows": len(rows), "development_rows": len(dev),
              "no_frame_predictions": sum(not x for x in pred),
              "official_format": official, "package": package,
              "predictions_sha256": sha256(path),
              "zip_sha256": sha256(output / "submission_EN_dev.zip")}
    save_json(output / "report.json", report)
    print("Finalized", selected, official, package, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--model-cache")
    args = parser.parse_args()
    if args.finalize_only:
        if not args.model_cache:
            parser.error("--model-cache is required with --finalize-only")
        finalize(args.config, args.output, args.model_cache)
    else:
        if not args.split:
            parser.error("--split is required for model comparison")
        run(args.config, args.split, args.output)


if __name__ == "__main__":
    main()

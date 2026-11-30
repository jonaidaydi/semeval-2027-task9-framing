"""Compare sparse text features with document-grouped threshold selection."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from .baseline_tfidf import build_label_encoder, official_style_metrics, write_predictions
from .development import package_predictions, read_participants
from .labels import FRAME_LABELS
from .november_experiment import (
    assert_disjoint, decode, document_groups, load_scorer, official_check,
    read_gold, save_json, sha256,
)


def make_model(name: str) -> Pipeline:
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                           min_df=1, sublinear_tf=True, max_features=60000)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                           min_df=2, sublinear_tf=True, max_features=80000)
    features = {
        "word12": word,
        "char35": char,
        "word_char": FeatureUnion([("word", word), ("char", char)]),
    }[name]
    return Pipeline([
        ("features", features),
        ("classifier", OneVsRestClassifier(LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=42))),
    ])


def fit(name, rows):
    model = make_model(name)
    y = build_label_encoder().transform([r.labels for r in rows])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Label .* is present in all training examples\.")
        model.fit([r.text for r in rows], y)
    return model


def oof(name, rows, groups):
    group_ids = [groups[r.document_id] for r in rows]
    probabilities = np.zeros((len(rows), len(FRAME_LABELS)))
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=3).split(rows, groups=group_ids)):
        training = [rows[i] for i in tr]
        validation = [rows[i] for i in va]
        assert_disjoint(training, validation, groups)
        print(f"{name}: fold {fold + 1}/3", flush=True)
        probabilities[va] = fit(name, training).predict_proba([r.text for r in validation])
    return probabilities


def best_threshold(rows, probabilities):
    grid = []
    for threshold in np.arange(0.20, 0.651, 0.025):
        threshold = round(float(threshold), 3)
        metrics = official_style_metrics([r.labels for r in rows], decode(probabilities, threshold))
        grid.append({"threshold": threshold, **metrics})
    selected = max(grid, key=lambda x: (x["micro_f1"], x["macro_f1"], x["threshold"]))
    return selected, grid


def run(config_path, baseline_split, output):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(baseline_split).read_text(encoding="utf-8"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    main, _ = read_gold(config["main"])
    aux = []
    for source in config.get("auxiliary", []):
        aux.extend(read_gold(source)[0])
    by_key = {r.key: r for r in [*main, *aux]}
    all_rows = sorted(by_key.values(), key=lambda r: r.key)
    groups = document_groups(all_rows)
    val_docs = set(split["validation_documents"])
    val_groups = {groups[doc] for doc in val_docs}
    training = [r for r in all_rows if groups[r.document_id] not in val_groups]
    validation = [r for r in main if r.document_id in val_docs]
    assert_disjoint(training, validation, groups)
    scorer = load_scorer(config["scorer"])
    gold_path = output / "validation_gold.tsv"
    write_predictions(gold_path, validation, [r.labels for r in validation])
    results = {}
    for name in ("word12", "char35", "word_char"):
        probabilities = oof(name, training, groups)
        selected, grid = best_threshold(training, probabilities)
        model = fit(name, training)
        predicted = decode(model.predict_proba([r.text for r in validation]), selected["threshold"])
        path = output / f"{name}_validation.tsv"
        write_predictions(path, validation, predicted)
        official = official_check(scorer, path, gold_path)
        results[name] = {"inner_selected": selected, "outer_validation": official,
                         "inner_grid": grid}
        print(name, "inner", selected, "outer", official, flush=True)
        save_json(output / "results.json", results)
    save_json(output / "experiment.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path), "baseline_split": str(baseline_split),
        "training_rows": len(training), "validation_rows": len(validation),
        "selection_rule": "3-fold document-grouped OOF; maximize micro-F1 then macro-F1",
        "models": ["word12", "char35", "word_char"],
        "classifier": "OneVsRest LogisticRegression C=1 class_weight=balanced",
    })
    return results


def finalize(config_path, results_path, output):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    name = max(results, key=lambda x: (
        results[x]["inner_selected"]["micro_f1"],
        results[x]["inner_selected"]["macro_f1"]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    main, _ = read_gold(config["main"])
    aux = []
    for source in config.get("auxiliary", []):
        aux.extend(read_gold(source)[0])
    all_rows = sorted({r.key: r for r in [*main, *aux]}.values(), key=lambda r: r.key)
    groups = document_groups(all_rows)
    probabilities = oof(name, all_rows, groups)
    selected, grid = best_threshold(all_rows, probabilities)
    model = fit(name, all_rows)
    dev = read_participants(config["development"]["participants"],
                            config["development"]["articles"])
    if {r.document_id for r in all_rows} & {r.document_id for r in dev}:
        raise ValueError("Training and development documents overlap")
    predictions = decode(model.predict_proba([r.text for r in dev]), selected["threshold"])
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, predictions)
    scorer = load_scorer(config["scorer"])
    official = official_check(scorer, path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    joblib.dump({"model": model, "threshold": selected["threshold"],
                 "labels": FRAME_LABELS}, output / "model.joblib")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": name, "selection": "maximum training-only 3-fold OOF micro-F1",
        "full_training_choice": selected, "full_training_grid": grid,
        "gold_rows": len(all_rows), "development_rows": len(dev),
        "predicted_no_frame": sum(not p for p in predictions),
        "input_sha256": sha256(config["development"]["participants"]),
        "predictions_sha256": sha256(path),
        "zip_sha256": sha256(output / "submission_EN_dev.zip"),
        "model_sha256": sha256(output / "model.joblib"),
        "official_format": official, "package": package,
    }
    save_json(output / "report.json", report)
    print("Finalized", name, selected, official, package, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--results")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if args.finalize_only:
        if not args.results:
            parser.error("--results is required with --finalize-only")
        finalize(args.config, args.results, args.output)
    else:
        if not args.baseline_split:
            parser.error("--baseline-split is required for model comparison")
        run(args.config, args.baseline_split, args.output)


if __name__ == "__main__":
    main()

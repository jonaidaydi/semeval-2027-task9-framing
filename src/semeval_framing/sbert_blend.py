"""Blend sparse word and frozen SBERT predictions using grouped OOF data."""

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
    assert_disjoint, decode, document_groups, fit as fit_word,
    load_scorer, official_check, read_gold, save_json, sha256,
)


def sbert_classifier():
    return OneVsRestClassifier(LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=1000, random_state=42))


def choose(rows, word, sbert):
    grid = []
    for sbert_weight in (0, 0.25, 0.5, 0.75, 1):
        combined = (1-sbert_weight)*word + sbert_weight*sbert
        for threshold in np.arange(0.30, 0.651, 0.025):
            threshold = round(float(threshold), 3)
            metric = official_style_metrics([r.labels for r in rows], decode(combined, threshold))
            grid.append({"sbert_weight": sbert_weight, "threshold": threshold, **metric})
    selected = max(grid, key=lambda x: (x["micro_f1"], x["macro_f1"]))
    return selected, grid


def run(config_path, split_path, embeddings_path, output_path):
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
    x = np.load(embeddings_path)
    assert len(x) == len(training) + len(validation)
    x_train, x_val = x[:len(training)], x[len(training):]
    y = build_label_encoder().transform([r.labels for r in training])
    fold_ids = [groups[r.document_id] for r in training]
    word = np.zeros((len(training), len(FRAME_LABELS)))
    sbert = np.zeros_like(word)
    for tr, va in GroupKFold(n_splits=3).split(training, groups=fold_ids):
        train, val = [training[i] for i in tr], [training[i] for i in va]
        assert_disjoint(train, val, groups)
        word[va] = fit_word(train, balanced=True).predict_proba([r.text for r in val])
        cls = sbert_classifier().fit(x_train[tr], y[tr])
        sbert[va] = cls.predict_proba(x_train[va])
    selected, grid = choose(training, word, sbert)
    val_word = fit_word(training, balanced=True).predict_proba([r.text for r in validation])
    val_sbert = sbert_classifier().fit(x_train, y).predict_proba(x_val)
    combined = (1-selected["sbert_weight"])*val_word + selected["sbert_weight"]*val_sbert
    pred = decode(combined, selected["threshold"])
    path = output / "blend_validation.tsv"
    gold = output / "gold_validation.tsv"
    write_predictions(path, validation, pred)
    write_predictions(gold, validation, [r.labels for r in validation])
    official = official_check(load_scorer(config["scorer"]), path, gold)
    report = {"selected": selected, "outer_validation": official, "grid": grid,
              "no_frame_predictions_outer": sum(not p for p in pred),
              "training_rows": len(training), "validation_rows": len(validation)}
    save_json(output / "report.json", report)
    print("selected", selected, "outer", official, flush=True)
    return report


def finalize(config_path, model_cache, output_path):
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
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                  cache_folder=str(model_cache), local_files_only=True)
    x = encoder.encode([r.text for r in [*rows, *dev]], batch_size=32,
                       normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True)
    x_train, x_dev = x[:len(rows)], x[len(rows):]
    y = build_label_encoder().transform([r.labels for r in rows])
    fold_ids = [groups[r.document_id] for r in rows]
    word = np.zeros((len(rows), len(FRAME_LABELS)))
    sbert = np.zeros_like(word)
    for tr, va in GroupKFold(n_splits=3).split(rows, groups=fold_ids):
        train, val = [rows[i] for i in tr], [rows[i] for i in va]
        assert_disjoint(train, val, groups)
        word[va] = fit_word(train, balanced=True).predict_proba([r.text for r in val])
        sbert[va] = sbert_classifier().fit(x_train[tr], y[tr]).predict_proba(x_train[va])
    selected, grid = choose(rows, word, sbert)
    word_model = fit_word(rows, balanced=True)
    sbert_model = sbert_classifier().fit(x_train, y)
    dev_word = word_model.predict_proba([r.text for r in dev])
    dev_sbert = sbert_model.predict_proba(x_dev)
    combined = (1-selected["sbert_weight"])*dev_word + selected["sbert_weight"]*dev_sbert
    pred = decode(combined, selected["threshold"])
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, pred)
    official = official_check(load_scorer(config["scorer"]), path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    joblib.dump({"word": word_model, "sbert_classifier": sbert_model,
                 "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                 "selection": selected}, output / "models.joblib")
    report = {"selected": selected, "grid": grid, "training_rows": len(rows),
              "development_rows": len(dev), "no_frame_predictions": sum(not p for p in pred),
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
    parser.add_argument("--embeddings")
    parser.add_argument("--output", required=True)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--model-cache")
    args = parser.parse_args()
    if args.finalize_only:
        if not args.model_cache:
            parser.error("--model-cache is required for finalization")
        finalize(args.config, args.model_cache, args.output)
    else:
        if not args.split or not args.embeddings:
            parser.error("--split and --embeddings are required for model comparison")
        run(args.config, args.split, args.embeddings, args.output)


if __name__ == "__main__":
    main()

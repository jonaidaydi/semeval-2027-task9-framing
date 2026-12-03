"""Evaluate an explicit any-frame gate on the established word/SBERT blend."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from .baseline_tfidf import official_style_metrics, write_predictions
from .labels import FRAME_LABELS
from .november_experiment import (
    assert_disjoint, decode, document_groups, fit as fit_word, load_scorer,
    official_check, read_gold, save_json, sha256,
)
from .sbert_blend import sbert_classifier
from .baseline_tfidf import build_label_encoder


GATE_THRESHOLDS = tuple(round(float(x), 2) for x in np.arange(0.20, 0.81, 0.05))


def load_rows(config, split):
    main = read_gold(config["main"])[0]
    aux = [r for source in config.get("auxiliary", []) for r in read_gold(source)[0]]
    all_rows = sorted({r.key: r for r in [*main, *aux]}.values(), key=lambda r: r.key)
    groups = document_groups(all_rows)
    val_docs = set(split["validation_documents"])
    val_groups = {groups[d] for d in val_docs}
    training = [r for r in all_rows if groups[r.document_id] not in val_groups]
    validation = [r for r in main if r.document_id in val_docs]
    assert_disjoint(training, validation, groups)
    return training, validation, groups


def gate_model(x, rows):
    y = np.array([bool(r.labels) for r in rows], dtype=int)
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    return model.fit(x, y)


def word_gate_model(rows):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000),
        LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    )
    return model.fit([r.text for r in rows], [bool(r.labels) for r in rows])


def gated_decode(frame_prob, gate_prob, frame_threshold, gate_threshold):
    decoded = decode(frame_prob, frame_threshold)
    return [labels if any_prob >= gate_threshold else ()
            for labels, any_prob in zip(decoded, gate_prob, strict=True)]


def label_errors(rows, predictions):
    names = (*FRAME_LABELS, "None")
    result = {}
    for label in names:
        true = np.array([label in (r.labels or ("None",)) for r in rows])
        pred = np.array([label in (p or ("None",)) for p in predictions])
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, pred, average="binary", zero_division=0)
        result[label] = {"gold": int(true.sum()), "predicted": int(pred.sum()),
                         "tp": int((true & pred).sum()), "fp": int((~true & pred).sum()),
                         "fn": int((true & ~pred).sum()), "precision": float(precision),
                         "recall": float(recall), "f1": float(f1)}
    return result


def run(config_path, split_path, embeddings_path, output_path):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    training, validation, groups = load_rows(config, split)
    x = np.load(embeddings_path)
    if len(x) != len(training) + len(validation):
        raise ValueError("Embeddings do not match established training/holdout order")
    x_train, x_val = x[:len(training)], x[len(training):]
    y_train = build_label_encoder().transform([r.labels for r in training])
    fold_ids = [groups[r.document_id] for r in training]
    word_oof = np.zeros((len(training), len(FRAME_LABELS)))
    sbert_oof = np.zeros_like(word_oof)
    gate_oof = {"sbert": np.zeros(len(training)), "word": np.zeros(len(training))}
    for tr, va in GroupKFold(n_splits=3).split(training, groups=fold_ids):
        fold_train = [training[i] for i in tr]
        fold_val = [training[i] for i in va]
        assert_disjoint(fold_train, fold_val, groups)
        word_oof[va] = fit_word(fold_train, balanced=True).predict_proba([r.text for r in fold_val])
        sbert_oof[va] = sbert_classifier().fit(x_train[tr], y_train[tr]).predict_proba(x_train[va])
        gate_oof["sbert"][va] = gate_model(x_train[tr], fold_train).predict_proba(x_train[va])[:, 1]
        gate_oof["word"][va] = word_gate_model(fold_train).predict_proba([r.text for r in fold_val])[:, 1]

    gold_train = [r.labels for r in training]
    # Keep the existing blend search identical to the published experiment.
    from .sbert_blend import choose
    baseline_choice, _ = choose(training, word_oof, sbert_oof)
    weight = baseline_choice["sbert_weight"]
    threshold = baseline_choice["threshold"]
    frame_oof = (1 - weight) * word_oof + weight * sbert_oof
    gate_grid = []
    for gate_name, probabilities in gate_oof.items():
        for gate_threshold in GATE_THRESHOLDS:
            prediction = gated_decode(frame_oof, probabilities, threshold, gate_threshold)
            gate_grid.append({"gate": gate_name, "gate_threshold": gate_threshold,
                              **official_style_metrics(gold_train, prediction)})
    # Include the ungated choice so a gate is selected only when OOF supports it.
    ungated = {"gate": "none", "gate_threshold": None,
               **official_style_metrics(gold_train, decode(frame_oof, threshold))}
    selected = max([ungated, *gate_grid],
                   key=lambda row: (row["micro_f1"], row["macro_f1"]))

    val_word = fit_word(training, balanced=True).predict_proba([r.text for r in validation])
    val_sbert = sbert_classifier().fit(x_train, y_train).predict_proba(x_val)
    val_gate = {
        "sbert": gate_model(x_train, training).predict_proba(x_val)[:, 1],
        "word": word_gate_model(training).predict_proba([r.text for r in validation])[:, 1],
    }
    frame_val = (1 - weight) * val_word + weight * val_sbert
    baseline_pred = decode(frame_val, threshold)
    candidate_pred = (baseline_pred if selected["gate_threshold"] is None else
                      gated_decode(frame_val, val_gate[selected["gate"]], threshold,
                                   selected["gate_threshold"]))
    scorer = load_scorer(config["scorer"])
    gold_path = output / "gold_validation.tsv"
    write_predictions(gold_path, validation, [r.labels for r in validation])
    scores = {}
    for name, predictions in (("baseline", baseline_pred), ("candidate", candidate_pred)):
        path = output / f"{name}_validation.tsv"
        write_predictions(path, validation, predictions)
        official = official_check(scorer, path, gold_path)
        local = official_style_metrics([r.labels for r in validation], predictions)
        if any(abs(official[k] - local[k]) > 1e-12 for k in official):
            raise RuntimeError("Official and local scorers disagree")
        scores[name] = {**official, "none_predictions": sum(not p for p in predictions),
                        "per_label": label_errors(validation, predictions)}
    report = {"release": config["release"], "split_sha256": sha256(split_path),
              "embeddings_sha256": sha256(embeddings_path), "seed": 42,
              "training_rows": len(training), "validation_rows": len(validation),
              "baseline_choice": baseline_choice, "gate_selection": selected,
              "gate_grid": gate_grid, "scores": scores,
              "elapsed_seconds": time.monotonic() - started,
              "model": {"frame_models": "balanced word TF-IDF C=1 + balanced SBERT C=0.1",
                        "gate": "unbalanced logistic regression C=1 on frozen SBERT embeddings or word unigram/bigram TF-IDF"}}
    save_json(output / "report.json", report)
    print(json.dumps({"baseline_choice": baseline_choice, "gate_selection": selected,
                      "scores": {k: {m: v[m] for m in ("micro_f1", "macro_f1", "none_predictions")}
                                 for k, v in scores.items()},
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.split, args.embeddings, args.output)


if __name__ == "__main__":
    main()

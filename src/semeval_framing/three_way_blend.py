"""Controlled character-TF-IDF addition to the word/SBERT blend."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .baseline_tfidf import build_label_encoder, official_style_metrics, write_predictions
from .feature_experiment import fit as fit_char
from .labels import FRAME_LABELS
from .none_gate_experiment import label_errors, load_rows
from .november_experiment import (
    assert_disjoint, decode, fit as fit_word, load_scorer, official_check,
    save_json, sha256,
)
from .sbert_blend import sbert_classifier


def choose(rows, word, char, sbert):
    grid = []
    for word_weight in (0, 0.1, 0.2, 0.25, 0.3, 0.4):
        for char_weight in (0, 0.1, 0.2, 0.3):
            if word_weight + char_weight > 0.5:
                continue
            sbert_weight = round(1 - word_weight - char_weight, 3)
            combined = word_weight * word + char_weight * char + sbert_weight * sbert
            for threshold in np.arange(0.35, 0.651, 0.025):
                threshold = round(float(threshold), 3)
                score = official_style_metrics([r.labels for r in rows], decode(combined, threshold))
                grid.append({"word_weight": word_weight, "char_weight": char_weight,
                             "sbert_weight": sbert_weight, "threshold": threshold, **score})
    return max(grid, key=lambda x: (x["micro_f1"], x["macro_f1"])), grid


def mix(probabilities, choice):
    return sum(choice[f"{name}_weight"] * probabilities[name]
               for name in ("word", "char", "sbert"))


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
    y = build_label_encoder().transform([r.labels for r in training])
    oof = {name: np.zeros((len(training), len(FRAME_LABELS)))
           for name in ("word", "char", "sbert")}
    fold_ids = [groups[r.document_id] for r in training]
    for tr, va in GroupKFold(n_splits=3).split(training, groups=fold_ids):
        train = [training[i] for i in tr]
        val = [training[i] for i in va]
        assert_disjoint(train, val, groups)
        texts = [r.text for r in val]
        oof["word"][va] = fit_word(train, balanced=True).predict_proba(texts)
        oof["char"][va] = fit_char("char35", train).predict_proba(texts)
        oof["sbert"][va] = sbert_classifier().fit(x_train[tr], y[tr]).predict_proba(x_train[va])
    selected, grid = choose(training, **oof)
    texts = [r.text for r in validation]
    val_prob = {
        "word": fit_word(training, balanced=True).predict_proba(texts),
        "char": fit_char("char35", training).predict_proba(texts),
        "sbert": sbert_classifier().fit(x_train, y).predict_proba(x_val),
    }
    predictions = decode(mix(val_prob, selected), selected["threshold"])
    gold_path = output / "gold_validation.tsv"
    pred_path = output / "candidate_validation.tsv"
    write_predictions(gold_path, validation, [r.labels for r in validation])
    write_predictions(pred_path, validation, predictions)
    official = official_check(load_scorer(config["scorer"]), pred_path, gold_path)
    report = {"release": config["release"], "split_sha256": sha256(split_path),
              "embeddings_sha256": sha256(embeddings_path), "seed": 42,
              "training_rows": len(training), "validation_rows": len(validation),
              "selected": selected, "grid": grid, "outer_validation": official,
              "per_label": label_errors(validation, predictions),
              "none_predictions": sum(not p for p in predictions),
              "elapsed_seconds": time.monotonic() - started,
              "models": "word unigram TF-IDF C=1, char_wb 3-5 TF-IDF C=1, frozen all-MiniLM-L6-v2 C=0.1; all balanced OVR logistic"}
    save_json(output / "report.json", report)
    print(json.dumps({"selected": selected, "outer_validation": official,
                      "none_predictions": report["none_predictions"],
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

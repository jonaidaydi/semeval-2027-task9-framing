"""Test label-specific threshold shrinkage using grouped training predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from .baseline_tfidf import build_label_encoder, official_style_metrics, write_predictions
from .feature_experiment import fit as fit_char
from .november_experiment import (
    assert_disjoint, document_groups, fit as fit_word, load_scorer,
    official_check, read_gold, save_json,
)
from .labels import FRAME_LABELS


def decode(prob, thresholds):
    return [tuple(label for label, p, threshold in zip(FRAME_LABELS, row, thresholds)
                  if p >= threshold) for row in prob]


def fit(name, rows):
    return fit_word(rows, balanced=True) if name == "word" else fit_char("char35", rows)


def best_thresholds(rows, prob):
    y = build_label_encoder().transform([r.labels for r in rows])
    grid = np.arange(0.20, 0.651, 0.025)
    label_thresholds = []
    for j in range(len(FRAME_LABELS)):
        scored = [(f1_score(y[:, j], prob[:, j] >= t, zero_division=0), -abs(t-0.45), t)
                  for t in grid]
        label_thresholds.append(round(float(max(scored)[2]), 3))
    choices = []
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        for global_t in (0.40, 0.425, 0.45, 0.475, 0.50):
            thresholds = [(1-alpha)*global_t + alpha*t for t in label_thresholds]
            metric = official_style_metrics([r.labels for r in rows], decode(prob, thresholds))
            choices.append({"alpha": alpha, "global_threshold": global_t,
                            "thresholds": thresholds, **metric})
    selected = max(choices, key=lambda x: (x["micro_f1"], x["macro_f1"]))
    return selected, label_thresholds


def run(config_path, split_path, output_path):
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
    fold_ids = [groups[r.document_id] for r in training]
    folds = list(GroupKFold(n_splits=3).split(training, groups=fold_ids))
    scorer = load_scorer(config["scorer"])
    gold_path = output / "gold.tsv"
    write_predictions(gold_path, validation, [r.labels for r in validation])
    results = {}
    for name in ("word", "char"):
        oof = np.zeros((len(training), len(FRAME_LABELS)))
        for tr, va in folds:
            train, val = [training[i] for i in tr], [training[i] for i in va]
            assert_disjoint(train, val, groups)
            oof[va] = fit(name, train).predict_proba([r.text for r in val])
        selected, label_thresholds = best_thresholds(training, oof)
        model = fit(name, training)
        pred = decode(model.predict_proba([r.text for r in validation]), selected["thresholds"])
        path = output / f"{name}_validation.tsv"
        write_predictions(path, validation, pred)
        official = official_check(scorer, path, gold_path)
        results[name] = {"selected": selected, "per_label_thresholds": dict(zip(FRAME_LABELS, label_thresholds)),
                         "outer_validation": official}
        save_json(output / "results.json", results)
        print(name, selected["alpha"], selected["global_threshold"],
              selected["micro_f1"], official, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.split, args.output)


if __name__ == "__main__":
    main()

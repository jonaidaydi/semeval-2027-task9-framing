"""Blend the original word baseline with character TF-IDF using grouped OOF scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .baseline_tfidf import official_style_metrics, write_predictions
from .feature_experiment import fit as fit_char
from .november_experiment import (
    assert_disjoint, decode, document_groups, fit as fit_word,
    load_scorer, official_check, read_gold, save_json,
)


def fit(name, rows):
    return fit_word(rows, balanced=True) if name == "word" else fit_char("char35", rows)


def predict(name, model, rows):
    return model.predict_proba([r.text for r in rows])


def oof(rows, groups):
    group_ids = [groups[r.document_id] for r in rows]
    probabilities = {name: np.zeros((len(rows), 14)) for name in ("word", "char")}
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=3).split(rows, groups=group_ids)):
        train, validation = [rows[i] for i in tr], [rows[i] for i in va]
        assert_disjoint(train, validation, groups)
        print("fold", fold+1, flush=True)
        for name in probabilities:
            probabilities[name][va] = predict(name, fit(name, train), validation)
    return probabilities


def choose(rows, probabilities):
    grid = []
    for char_weight in (0, 0.25, 0.5, 0.75, 1):
        combined = (1-char_weight)*probabilities["word"] + char_weight*probabilities["char"]
        for threshold in np.arange(0.30, 0.551, 0.025):
            threshold = round(float(threshold), 3)
            metric = official_style_metrics([r.labels for r in rows], decode(combined, threshold))
            grid.append({"char_weight": char_weight, "threshold": threshold, **metric})
    selected = max(grid, key=lambda x: (x["micro_f1"], x["macro_f1"], x["threshold"]))
    return selected, grid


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
    selected, grid = choose(training, oof(training, groups))
    val_prob = {name: predict(name, fit(name, training), validation) for name in ("word", "char")}
    combined = (1-selected["char_weight"])*val_prob["word"] + selected["char_weight"]*val_prob["char"]
    prediction = decode(combined, selected["threshold"])
    path = output / "blend_validation.tsv"
    gold = output / "gold_validation.tsv"
    write_predictions(path, validation, prediction)
    write_predictions(gold, validation, [r.labels for r in validation])
    scorer = load_scorer(config["scorer"])
    official = official_check(scorer, path, gold)
    report = {"selected": selected, "outer_validation": official, "grid": grid,
              "training_rows": len(training), "validation_rows": len(validation)}
    save_json(output / "report.json", report)
    print("selected", selected, "outer", official, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.split, args.output)


if __name__ == "__main__":
    main()

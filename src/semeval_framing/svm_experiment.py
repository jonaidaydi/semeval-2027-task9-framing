"""Evaluate linear SVM alternatives with document-grouped threshold selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from .baseline_tfidf import build_label_encoder, official_style_metrics, write_predictions
from .feature_experiment import make_model
from .november_experiment import (
    assert_disjoint, decode, document_groups, load_scorer,
    official_check, read_gold, save_json,
)


def fit(name, rows):
    model = make_model(name)
    model.set_params(classifier=OneVsRestClassifier(LinearSVC(
        C=1, class_weight="balanced", random_state=42)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Label .* is present in all training examples\.")
        model.fit([r.text for r in rows], build_label_encoder().transform([r.labels for r in rows]))
    return model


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
    for name in ("word12", "char35", "word_char"):
        oof = np.zeros((len(training), 14))
        for tr, va in folds:
            train, val = [training[i] for i in tr], [training[i] for i in va]
            assert_disjoint(train, val, groups)
            oof[va] = fit(name, train).decision_function([r.text for r in val])
        grid = []
        for threshold in np.arange(-1, 0.501, 0.05):
            threshold = round(float(threshold), 3)
            metric = official_style_metrics([r.labels for r in training], decode(oof, threshold))
            grid.append({"threshold": threshold, **metric})
        selected = max(grid, key=lambda x: (x["micro_f1"], x["macro_f1"]))
        model = fit(name, training)
        prediction = decode(model.decision_function([r.text for r in validation]), selected["threshold"])
        path = output / f"svm_{name}_validation.tsv"
        write_predictions(path, validation, prediction)
        official = official_check(scorer, path, gold_path)
        results[name] = {"selected": selected, "outer_validation": official}
        save_json(output / "results.json", results)
        print(name, selected, official, flush=True)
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

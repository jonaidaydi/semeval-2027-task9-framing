"""Nested grouped evaluation of fixed Qwen/MiniLM classifiers and score fusion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import sklearn
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, write_predictions
from .development import package_predictions, read_participants
from .embedding_experiment import (SELECTION_RULE, choose_candidate, dataset_hash,
    decode_matrix, fit_predict, fold_manifest, folds_for, key_array, load_data,
    load_embeddings, score_matrix, threshold_candidates)
from .meta_experiment import load_embeddings as load_legacy_minilm
from .november_experiment import (assert_disjoint, document_groups, load_scorer,
                                 normalise, official_check, save_json, sha256)


QWEN_PARAMETERS = {"C": 1.0, "balanced": True}
MINILM_PARAMETERS = {"C": 0.1, "balanced": True}
QWEN_WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def vector_hash(vectors):
    return hashlib.sha256(np.ascontiguousarray(vectors, dtype=np.float64).tobytes()).hexdigest()


def choose(y, qwen, minilm):
    grid = [{"qwen_weight": weight, **candidate}
            for weight in QWEN_WEIGHTS
            for candidate in threshold_candidates(y, weight * qwen + (1 - weight) * minilm)]
    return choose_candidate(grid), grid


def blend(qwen, minilm, selected):
    return selected["qwen_weight"] * qwen + (1 - selected["qwen_weight"]) * minilm


def load_minilm(path, training, holdout):
    if Path(path).suffix.casefold() == ".npy":
        return normalize(np.asarray(load_legacy_minilm(path, training, holdout), dtype=np.float64))
    return load_embeddings(path, [*training, *holdout])


def run(config_path, split_path, qwen_path, minilm_path, output_path):
    started = time.monotonic()
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    main, all_rows = load_data(config)
    groups = document_groups(all_rows)
    val_docs = set(split["validation_documents"])
    val_groups = {groups[d] for d in val_docs}
    training = [r for r in all_rows if groups[r.document_id] not in val_groups]
    holdout = [r for r in main if r.document_id in val_docs]
    assert_disjoint(training, holdout, groups)
    qwen = load_embeddings(qwen_path, training)
    minilm = load_minilm(minilm_path, training, holdout)[:len(training)]
    y = build_label_encoder().transform([r.labels for r in training])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    nested_prob = np.zeros_like(y, dtype=float)
    nested_pred = np.zeros_like(y, dtype=bool)
    qwen_oof, minilm_oof = np.zeros_like(nested_prob), np.zeros_like(nested_prob)
    outer = folds_for(training, groups)
    fold_results = []
    for number, (tr, va) in enumerate(outer):
        inner_rows = [training[i] for i in tr]
        inner_folds = folds_for(inner_rows, groups)
        inner_q, inner_m = np.zeros_like(y[tr], dtype=float), np.zeros_like(y[tr], dtype=float)
        for inner, (itr, iva) in enumerate(inner_folds):
            print(f"fusion outer {number + 1}/3, inner {inner + 1}/3", flush=True)
            _, inner_q[iva] = fit_predict(qwen[tr[itr]], y[tr[itr]], qwen[tr[iva]], QWEN_PARAMETERS)
            _, inner_m[iva] = fit_predict(minilm[tr[itr]], y[tr[itr]], minilm[tr[iva]], MINILM_PARAMETERS)
        selected, grid = choose(y[tr], inner_q, inner_m)
        _, qwen_oof[va] = fit_predict(qwen[tr], y[tr], qwen[va], QWEN_PARAMETERS)
        _, minilm_oof[va] = fit_predict(minilm[tr], y[tr], minilm[va], MINILM_PARAMETERS)
        nested_prob[va] = blend(qwen_oof[va], minilm_oof[va], selected)
        nested_pred[va] = nested_prob[va] >= np.asarray(selected["thresholds"])
        metrics = score_matrix(y[va], nested_pred[va], detailed=True)
        fold_results.append({"fold": number, "selected": selected, "metrics": metrics,
                             "inner_folds": fold_manifest(inner_rows, groups, inner_folds),
                             "training_rows": len(tr), "evaluation_rows": len(va)})
        save_json(output / f"nested_fold_{number}_selection.json", {"selected": selected, "grid": grid})
        print("fold", number + 1, "weight", selected["qwen_weight"], "micro", metrics["micro_f1"], "macro", metrics["macro_f1"], flush=True)
    selected, grid = choose(y, qwen_oof, minilm_oof)
    save_json(output / "selection.json", {"selected": selected, "grid": grid, "selection_rule": SELECTION_RULE})
    np.savez_compressed(output / "training_oof.npz", qwen=qwen_oof, minilm=minilm_oof,
                        labels=y.astype(bool), keys=key_array(training))
    np.savez_compressed(output / "nested_predictions.npz", probabilities=nested_prob,
                        predictions=nested_pred, labels=y.astype(bool), keys=key_array(training))
    write_predictions(output / "nested_predictions.tsv", training, decode_matrix(nested_pred))
    write_predictions(output / "training_gold.tsv", training, [r.labels for r in training])
    official = official_check(load_scorer(config["scorer"]), output / "nested_predictions.tsv", output / "training_gold.tsv")
    local = score_matrix(y, nested_pred, detailed=True)
    if any(abs(official[k] - local[k]) > 1e-10 for k in official):
        raise ValueError("Internal and official scorers disagree")
    report = {"selected": selected, "selection_rule": SELECTION_RULE,
              "qwen_parameters": QWEN_PARAMETERS, "minilm_parameters": MINILM_PARAMETERS,
              "qwen_weights": list(QWEN_WEIGHTS), "seed": 42,
              "protocol": "3 grouped evaluation folds; each has 3 grouped selection folds; final choice uses full training-pool grouped OOF only",
              "nested_cv": local, "nested_folds": fold_results,
              "outer_folds": fold_manifest(training, groups, outer),
              "nested_fold_variation": {key: {
                  "mean": float(np.mean([f["metrics"][key] for f in fold_results])),
                  "sample_std": float(np.std([f["metrics"][key] for f in fold_results], ddof=1)),
                  "minimum": min(f["metrics"][key] for f in fold_results),
                  "maximum": max(f["metrics"][key] for f in fold_results)} for key in ("micro_f1", "macro_f1")},
              "training_rows": len(training), "holdout_scored": False,
              "training_pool_sha256": dataset_hash(training), "all_labeled_sha256": dataset_hash(all_rows),
              "qwen_embeddings_sha256": sha256(qwen_path), "minilm_embeddings_sha256": sha256(minilm_path),
              "qwen_embeddings_path": str(Path(qwen_path).resolve()),
              "minilm_embeddings_path": str(Path(minilm_path).resolve()),
              "qwen_training_vectors_sha256": vector_hash(qwen), "minilm_training_vectors_sha256": vector_hash(minilm),
              "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
              "split_path": str(Path(split_path).resolve()),
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
              "seconds": time.monotonic() - started}
    save_json(output / "report.json", report)
    print(json.dumps({"nested_micro": local["micro_f1"], "nested_macro": local["macro_f1"],
                      "selected": selected, "variation": report["nested_fold_variation"],
                      "seconds": report["seconds"]}, indent=2), flush=True)
    return report


def verify_final_embeddings(source, qwen, minilm, rows, indices, holdout,
                            reference_minilm_path=None):
    """Keep exact selected gold vectors when migrating legacy to keyed caches.

Re-encoding MiniLM with a different batch shape may differ by float32 rounding.
Only a hash-verified original cache may supply replacements; current keyed gold
vectors must agree within an absolute 1e-6. New Development vectors stay keyed.
"""
    if vector_hash(qwen[indices]) != source["qwen_training_vectors_sha256"]:
        raise ValueError("Qwen training embedding vectors changed since locked selection")
    if vector_hash(minilm[indices]) == source["minilm_training_vectors_sha256"]:
        return minilm, {"method": "exact training-vector hashes", "minilm_gold_replaced": False}
    reference_path = reference_minilm_path or source.get("minilm_embeddings_path")
    if not reference_path or not Path(reference_path).is_file():
        raise ValueError("MiniLM vector hashes differ: supply --reference-minilm-embeddings pointing to the original selection cache")
    if sha256(reference_path) != source["minilm_embeddings_sha256"]:
        raise ValueError("Reference MiniLM cache hash differs from the frozen selection report")
    training = [rows[i] for i in indices]
    reference = load_minilm(reference_path, training, holdout)
    if vector_hash(reference[:len(training)]) != source["minilm_training_vectors_sha256"]:
        raise ValueError("Reference MiniLM cache does not reproduce the selected training vectors")
    by_key = {row.key: vector for row, vector in zip([*training, *holdout], reference, strict=True)}
    if len(by_key) != len(rows) or any(row.key not in by_key for row in rows):
        raise ValueError("Reference MiniLM cache does not cover every final training row exactly")
    gold = np.asarray([by_key[row.key] for row in rows])
    maximum_difference = float(np.max(np.abs(gold - minilm[:len(rows)])))
    if not np.allclose(gold, minilm[:len(rows)], rtol=0, atol=1e-6):
        raise ValueError("Keyed MiniLM cache differs materially from the frozen reference")
    result = minilm.copy()
    result[:len(rows)] = gold
    return result, {"method": "reuse hash-verified original MiniLM gold vectors; keyed Development vectors",
                    "minilm_gold_replaced": True, "maximum_gold_absolute_difference": maximum_difference,
                    "migration_absolute_tolerance": 1e-6, "reference_path": str(Path(reference_path).resolve()),
                    "reference_sha256": sha256(reference_path)}


def finalize(config_path, qwen_path, minilm_path, selection_path, output_path,
             reference_minilm_path=None):
    """Fit all gold with a frozen training-pool choice and write Development ZIP."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    source = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if sha256(config_path) != source["config_sha256"]:
        raise ValueError("Config changed since selection")
    main, rows = load_data(config)
    if dataset_hash(rows) != source["all_labeled_sha256"]:
        raise ValueError("Labeled data changed since selection")
    dev = read_participants(config["development"]["participants"], config["development"]["articles"])
    if {r.document_id for r in rows} & {r.document_id for r in dev}:
        raise ValueError("Training and development document IDs overlap")
    # Keep organizer-released text duplicates and disclose them, matching the
    # embedding finalizer. Local evaluation remains strictly duplicate-grouped.
    groups = document_groups(rows)
    training_by_text = {}
    for row in rows:
        text = normalise(row.text)
        if text:
            training_by_text.setdefault(text, []).append(row.key)
    duplicate_audit = [
        {"development_key": list(row.key),
         "training_keys": [list(key) for key in training_by_text[normalise(row.text)]],
         "normalized_text_sha256": hashlib.sha256(normalise(row.text).encode()).hexdigest()}
        for row in dev if normalise(row.text) in training_by_text]
    # Both finalization caches must identify every gold and Development text.
    qwen = load_embeddings(qwen_path, [*rows, *dev])
    minilm = load_embeddings(minilm_path, [*rows, *dev])
    split_path = source["split_path"]
    if sha256(split_path) != source["split_sha256"]:
        raise ValueError("Original split changed since selection")
    split = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    val_groups = {groups[d] for d in split["validation_documents"]}
    indices = [i for i, row in enumerate(rows) if groups[row.document_id] not in val_groups]
    holdout = [r for r in main if r.document_id in set(split["validation_documents"])]
    minilm, migration = verify_final_embeddings(source, qwen, minilm, rows, indices,
                                               holdout, reference_minilm_path)
    qwen_parameters = source["qwen_parameters"]
    minilm_parameters = source["minilm_parameters"]
    y = build_label_encoder().transform([r.labels for r in rows])
    q_model, q_prob = fit_predict(qwen[:len(rows)], y, qwen[len(rows):], qwen_parameters)
    m_model, m_prob = fit_predict(minilm[:len(rows)], y, minilm[len(rows):], minilm_parameters)
    selected = source["selected"]
    probabilities = blend(q_prob, m_prob, selected)
    predictions = probabilities >= np.asarray(selected["thresholds"])
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, decode_matrix(predictions))
    official = official_check(load_scorer(config["scorer"]), path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    np.savez_compressed(output / "development_probabilities.npz", probabilities=probabilities,
                        keys=key_array(dev), predictions=predictions)
    joblib.dump({"qwen": q_model, "minilm": m_model, "selected": selected,
                 "qwen_parameters": qwen_parameters, "minilm_parameters": minilm_parameters}, output / "models.joblib")
    report = {"selected": selected, "selection_source": str(Path(selection_path).resolve()),
              "selection_sha256": sha256(selection_path), "retuned_on_all_gold": False,
              "qwen_parameters": qwen_parameters, "minilm_parameters": minilm_parameters,
              "embedding_migration": migration,
              "document_ids_disjoint": True,
              "released_data_text_overlap_audit": duplicate_audit,
              "duplicate_policy": "Released train/dev kept unchanged; no labels copied; local CV still groups duplicates strictly.",
              "training_rows": len(rows), "development_rows": len(dev),
              "qwen_embeddings_sha256": sha256(qwen_path), "minilm_embeddings_sha256": sha256(minilm_path),
              "official_format": official, "package": package,
              "predictions_sha256": sha256(path), "zip_sha256": sha256(output / "submission_EN_dev.zip")}
    save_json(output / "report.json", report)
    print("Finalized fusion", official, package, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split")
    parser.add_argument("--qwen-embeddings", required=True)
    parser.add_argument("--minilm-embeddings", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--selection")
    parser.add_argument("--reference-minilm-embeddings",
                        help="Original hash-verified selection cache for legacy-to-keyed migration")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.finalize:
            if not args.selection:
                parser.error("--selection report.json is required for finalization")
            finalize(args.config, args.qwen_embeddings, args.minilm_embeddings, args.selection,
                     args.output, args.reference_minilm_embeddings)
        else:
            if not args.split:
                parser.error("--split is required for nested evaluation")
            run(args.config, args.split, args.qwen_embeddings, args.minilm_embeddings, args.output)


if __name__ == "__main__":
    main()

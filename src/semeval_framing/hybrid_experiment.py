"""Grouped nested DeBERTa uncertainty gate with a fixed Qwen RBF fallback.

Consumes completed DeBERTa caches and never trains a transformer. The gate uses
distance to DeBERTa's own label threshold; Qwen SVC scores are not calibrated
probabilities and are never compared numerically with DeBERTa probabilities.
The historical holdout is excluded. No final model is refitted by this command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline_tfidf import build_label_encoder, write_predictions
from .deberta_experiment import load_training, text_hash
from .embedding_experiment import (
    MICRO_TOLERANCE, SELECTION_RULE, choose_candidate, dataset_hash, decode_matrix,
    fit_predict, fold_manifest, folds_for, key_array, load_embeddings, score_matrix,
    threshold_candidates,
)
from .labels import FRAME_LABELS
from .november_experiment import load_scorer, official_check, save_json, sha256


QWEN_PARAMETERS = {"family": "rbf", "C": 1.0, "balanced": True, "gamma": "scale"}
MARGINS = (0.0, 0.025, 0.05, 0.1, 0.15)
POLICY_RULE = (
    "Select DeBERTa and Qwen thresholds independently using inner OOF scores. "
    "Gate each label to Qwen iff abs(DeBERTa_probability - DeBERTa_threshold) "
    "< margin. Compare margins 0, 0.025, 0.05, 0.1, 0.15 and pure Qwen. "
    "Select highest macro-F1 within 0.005 absolute micro-F1 of the best; ties "
    "use higher micro-F1, then fewer routed decisions, then smaller margin. "
    "None is the complement of the resulting 14 frame decisions."
)


def qwen_runtime():
    return {"python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")}}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def gold_matrix(rows):
    return build_label_encoder().transform([row.labels for row in rows])


def score_cache(path, rows, *, require_labels=False, require_text=False):
    """Strict set alignment, also rejecting duplicate, stale and nonfinite rows."""
    with np.load(path, allow_pickle=False) as cache:
        probabilities = np.asarray(cache["probabilities"], dtype=np.float64)
        keys = cache["keys"]
        if probabilities.shape != (len(rows), len(FRAME_LABELS)) or keys.shape != (len(rows), 3):
            raise ValueError(f"Invalid score/key shape: {path}")
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError(f"Scores outside finite [0,1]: {path}")
        parsed = [(str(key[0]), int(key[1]), int(key[2])) for key in keys]
        if len(set(parsed)) != len(parsed) or set(parsed) != {row.key for row in rows}:
            raise ValueError(f"Duplicate or mismatched score keys: {path}")
        index = {key: i for i, key in enumerate(parsed)}
        indices = [index[row.key] for row in rows]
        if require_labels:
            labels = cache["labels"]
            if labels.shape != probabilities.shape or not np.array_equal(labels[indices], gold_matrix(rows)):
                raise ValueError(f"Cached labels changed: {path}")
        if require_text:
            hashes = cache["text_sha256"]
            expected = [hashlib.sha256(row.text.encode("utf-8")).hexdigest() for row in rows]
            if hashes.shape != (len(rows),) or list(hashes[indices]) != expected:
                raise ValueError(f"Cached text changed: {path}")
        return probabilities[indices]


def fit_scores(directory, training, evaluation, source):
    """Verify the actual fitted source, never trust an aggregate OOF file alone."""
    directory = Path(directory).resolve()
    report_path, prediction_path = directory / "fit_report.json", directory / "predictions.npz"
    report = read_json(report_path)
    expected = {"training_sha256": dataset_hash(training), "evaluation_text_sha256": text_hash(evaluation),
                "recipe": source["recipe"], "base_model_files_sha256": source["base_model_files_sha256"],
                "device": source["device"], "label_order": list(FRAME_LABELS),
                "runtime_versions": source["runtime_versions"]}
    if report.get("complete") is not True or report.get("identity") != expected:
        raise ValueError(f"Incomplete or mismatched DeBERTa fit identity: {directory}")
    digest = sha256(prediction_path)
    if report.get("predictions_sha256") != digest:
        raise ValueError(f"DeBERTa prediction file changed: {directory}")
    scores = score_cache(prediction_path, evaluation, require_text=True)
    return scores, {"directory": str(directory), "fit_report_sha256": sha256(report_path),
                    "predictions_sha256": digest}


def oof_scores(directory, prefix, rows, groups, source):
    directory = Path(directory)
    path = directory / f"{prefix}-oof.npz"
    aggregate = score_cache(path, rows, require_labels=True)
    reconstructed = np.empty_like(aggregate)
    provenance = []
    for number, (train, evaluation) in enumerate(folds_for(rows, groups)):
        # Fixed recipe: the full-pool OOF source is each existing outer fit.
        name = f"outer{number}-fit" if prefix == "pool" else f"{prefix}-inner{number}"
        reconstructed[evaluation], proof = fit_scores(
            directory / name, [rows[i] for i in train], [rows[i] for i in evaluation], source)
        provenance.append(proof)
    if not np.array_equal(aggregate, reconstructed):
        raise ValueError(f"OOF aggregate differs from verified fitted sources: {path}")
    return aggregate, {"aggregate_sha256": sha256(path), "sources": provenance}


def validate_source(source_directory, config_path, split_path, all_rows, training):
    source = read_json(Path(source_directory) / "experiment_manifest.json")
    expected = {"config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
                "all_labeled_sha256": dataset_hash(all_rows), "training_pool_sha256": dataset_hash(training)}
    if any(source.get(name) != value for name, value in expected.items()):
        raise ValueError("DeBERTa source manifest uses different configuration/split/data")
    if not all(source.get(key) for key in ("recipe", "base_model_files_sha256", "device", "runtime_versions")):
        raise ValueError("DeBERTa source manifest lacks recipe/model/device/runtime identity")
    return source


def validate_qwen_cache(path, rows, config_path):
    """Lock both encoded content and the actual encoder recipe, including prompt."""
    path = Path(path)
    manifest = read_json(path.with_suffix(".json"))
    if (manifest.get("complete") is not True or manifest.get("model") != "qwen3-embedding:4b"
            or manifest.get("config_sha256") != sha256(config_path) or not manifest.get("model_digest")
            or not manifest.get("instruction")):
        raise ValueError("Incomplete or mismatched Qwen embedding recipe")
    with np.load(path, allow_pickle=False) as cache:
        keys_hash = hashlib.sha256(json.dumps(cache["keys"].tolist()).encode()).hexdigest()
        texts_hash = hashlib.sha256(json.dumps(cache["text_sha256"].tolist()).encode()).hexdigest()
        if manifest.get("keys_sha256") != keys_hash or manifest.get("texts_sha256") != texts_hash:
            raise ValueError("Qwen cache contents differ from encoder manifest")
        if (manifest.get("rows") != len(cache["keys"]) or manifest.get("expected_rows") != len(cache["keys"])
                or manifest.get("dimensions") != cache["embeddings"].shape[1]):
            raise ValueError("Qwen cache dimensions differ from encoder manifest")
    vectors = load_embeddings(path, rows)
    return vectors, {"embeddings_sha256": sha256(path), "manifest_sha256": sha256(path.with_suffix(".json")),
                     "recipe": manifest}


def apply_policy(deberta_scores, qwen_scores, deberta_thresholds, qwen_thresholds, policy):
    d = np.asarray(deberta_scores)
    q = np.asarray(qwen_scores)
    dt, qt = np.asarray(deberta_thresholds), np.asarray(qwen_thresholds)
    if d.shape != q.shape or d.ndim != 2 or d.shape[1] != len(FRAME_LABELS):
        raise ValueError("Hybrid scores must have matching N x 14 shapes")
    if dt.shape != (len(FRAME_LABELS),) or qt.shape != dt.shape:
        raise ValueError("Hybrid thresholds must contain 14 values")
    if not all(np.isfinite(value).all() for value in (d, q, dt, qt)):
        raise ValueError("Hybrid scores/thresholds must be finite")
    d_pred, q_pred = d >= dt, q >= qt
    if policy["kind"] == "pure_qwen":
        routed = np.ones(d.shape, dtype=bool)
    elif policy["kind"] == "gate" and policy["margin"] in MARGINS:
        routed = np.abs(d - dt) < policy["margin"]
    else:
        raise ValueError("Unknown hybrid policy")
    return np.where(routed, q_pred, d_pred), routed


def fallback_statistics(routed, predictions, deberta_predictions):
    changed = np.asarray(predictions, dtype=bool) != np.asarray(deberta_predictions, dtype=bool)
    return {"label_decisions": int(routed.size), "routed_to_qwen": int(routed.sum()),
            "routed_fraction": float(routed.mean()),
            "paragraphs_with_fallback": int(routed.any(axis=1).sum()),
            "paragraph_fraction": float(routed.any(axis=1).mean()),
            "changed_decisions_vs_deberta": int(changed.sum()),
            "changed_fraction_vs_deberta": float(changed.mean()),
            "per_label_routed_fraction": dict(zip(FRAME_LABELS, routed.mean(axis=0).tolist()))}


def choose_policy(candidates):
    maximum = max(value["micro_f1"] for value in candidates)
    eligible = [value for value in candidates if value["micro_f1"] >= maximum - MICRO_TOLERANCE - 1e-12]
    return max(eligible, key=lambda value: (value["macro_f1"], value["micro_f1"],
                                           -value["fallback"]["routed_to_qwen"],
                                           -value["policy"].get("margin", 1.0)))


def select_policy(y, d_scores, q_scores):
    d_grid, q_grid = threshold_candidates(y, d_scores), threshold_candidates(y, q_scores)
    d_selected, q_selected = choose_candidate(d_grid), choose_candidate(q_grid)
    dt, qt = d_selected["thresholds"], q_selected["thresholds"]
    d_pred = d_scores >= np.asarray(dt)
    candidates = []
    for policy in [*({"kind": "gate", "margin": margin} for margin in MARGINS), {"kind": "pure_qwen"}]:
        predictions, routed = apply_policy(d_scores, q_scores, dt, qt, policy)
        candidates.append({"policy": policy, **score_matrix(y, predictions),
                           "fallback": fallback_statistics(routed, predictions, d_pred)})
    return {"deberta": d_selected, "qwen": q_selected, "gate": choose_policy(candidates),
            "policy_candidates": candidates, "deberta_threshold_candidates": d_grid,
            "qwen_threshold_candidates": q_grid,
            "selection_metrics_are_unbiased": False,
            "note": "These are inner OOF selection scores; independent evaluation is in nested_cv."}


def qwen_oof(rows, groups, x, y):
    scores = np.empty(y.shape, dtype=float)
    for train, evaluation in folds_for(rows, groups):
        _, scores[evaluation] = fit_predict(x[train], y[train], x[evaluation], QWEN_PARAMETERS)
    return scores


def evaluate_policy(y, d_scores, q_scores, selected):
    dt, qt = selected["deberta"]["thresholds"], selected["qwen"]["thresholds"]
    d_pred, q_pred = d_scores >= np.asarray(dt), q_scores >= np.asarray(qt)
    predictions, routed = apply_policy(d_scores, q_scores, dt, qt, selected["gate"]["policy"])
    matrices = {"pure_deberta": d_pred, "pure_qwen_rbf": q_pred, "selected_policy": predictions}
    metrics = {name: score_matrix(y, value, detailed=True) for name, value in matrices.items()}
    return matrices, routed, {"metrics": metrics, "fallback": fallback_statistics(routed, predictions, d_pred)}


def run(config_path, split_path, embeddings_path, deberta_path, output_path, outer_fold=None):
    started = time.monotonic()
    config, all_rows, training, groups, excluded = load_training(config_path, split_path)
    source = validate_source(deberta_path, config_path, split_path, all_rows, training)
    x, qwen_identity = validate_qwen_cache(embeddings_path, training, config_path)
    y = gold_matrix(training)
    folds = folds_for(training, groups)
    requested = list(range(len(folds))) if outer_fold is None else [outer_fold]
    # Validate all required D sources before spending time on the cheap Q fits.
    verified = {}
    for number in requested:
        tr, evaluation = folds[number]
        inner_rows, eval_rows = [training[i] for i in tr], [training[i] for i in evaluation]
        inner_scores, inner_proof = oof_scores(deberta_path, f"outer{number}", inner_rows, groups, source)
        eval_scores, eval_proof = fit_scores(Path(deberta_path) / f"outer{number}-fit", inner_rows, eval_rows, source)
        verified[number] = inner_scores, eval_scores, {"inner_oof": inner_proof, "outer_fit": eval_proof}
    pool_d = pool_proof = None
    if outer_fold is None:
        pool_d, pool_proof = oof_scores(deberta_path, "pool", training, groups, source)
    identity = {"protocol_version": 1, "deberta_source": source,
                "deberta_directory": str(Path(deberta_path).resolve()),
                "deberta_manifest_sha256": sha256(Path(deberta_path) / "experiment_manifest.json"),
                "qwen": qwen_identity, "qwen_parameters": QWEN_PARAMETERS, "qwen_runtime": qwen_runtime(),
                "margins": list(MARGINS), "micro_tolerance": MICRO_TOLERANCE,
                "threshold_selection_rule": SELECTION_RULE, "policy_selection_rule": POLICY_RULE,
                "label_order": list(FRAME_LABELS)}
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "experiment_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != identity:
        raise ValueError("Hybrid experiment identity changed; use a new output directory")
    save_json(manifest_path, identity)
    d_pool, q_pool = np.empty(y.shape), np.empty(y.shape)
    pooled = {name: np.zeros(y.shape, dtype=bool) for name in ("pure_deberta", "pure_qwen_rbf", "selected_policy")}
    routed_pool = np.zeros(y.shape, dtype=bool)
    evaluated = np.zeros(len(training), dtype=bool)
    reports = []
    for number in requested:
        tr, evaluation = folds[number]
        inner_rows = [training[i] for i in tr]
        d_inner, d_eval, proof = verified[number]
        q_inner = qwen_oof(inner_rows, groups, x[tr], y[tr])
        selected = select_policy(y[tr], d_inner, q_inner)
        # Save the selection before consulting any outer-fold labels.
        save_json(output / f"outer{number}-selection.json", {"selected": selected, "source_proof": proof})
        _, q_eval = fit_predict(x[tr], y[tr], x[evaluation], QWEN_PARAMETERS)
        matrices, routed, evaluation_report = evaluate_policy(y[evaluation], d_eval, q_eval, selected)
        d_pool[evaluation], q_pool[evaluation], routed_pool[evaluation] = d_eval, q_eval, routed
        evaluated[evaluation] = True
        for name, matrix in matrices.items():
            pooled[name][evaluation] = matrix
        np.savez_compressed(output / f"outer{number}-scores.npz", deberta_scores=d_eval, qwen_scores=q_eval,
                            keys=key_array([training[i] for i in evaluation]), labels=y[evaluation],
                            predictions=matrices["selected_policy"], routed=routed,
                            pure_deberta=matrices["pure_deberta"], pure_qwen_rbf=matrices["pure_qwen_rbf"])
        np.savez_compressed(output / f"outer{number}-inner-qwen.npz", probabilities=q_inner,
                            keys=key_array(inner_rows), labels=y[tr])
        fold_report = {"fold": number, "training_rows": len(tr), "evaluation_rows": len(evaluation),
                       "selected": selected, "source_proof": proof, **evaluation_report,
                       "predictions_sha256": sha256(output / f"outer{number}-scores.npz")}
        save_json(output / f"outer{number}-report.json", fold_report)
        reports.append(fold_report)
        print(f"Hybrid outer {number}: {evaluation_report['metrics']['selected_policy']['micro_f1']:.6f} micro, "
              f"{evaluation_report['metrics']['selected_policy']['macro_f1']:.6f} macro; {selected['gate']['policy']}", flush=True)
    complete = bool(evaluated.all())
    eval_rows = [row for row, keep in zip(training, evaluated) if keep]
    # Partial runs contain only evaluated rows, never zero predictions for unseen folds.
    artifact_prefix = "nested" if complete else f"outer{outer_fold}-partial"
    np.savez_compressed(output / f"{artifact_prefix}_predictions.npz", keys=key_array(eval_rows), labels=y[evaluated],
                        predictions=pooled["selected_policy"][evaluated],
                        pure_deberta=pooled["pure_deberta"][evaluated], pure_qwen_rbf=pooled["pure_qwen_rbf"][evaluated],
                        deberta_scores=d_pool[evaluated], qwen_scores=q_pool[evaluated], routed=routed_pool[evaluated])
    metrics = {name: score_matrix(y[evaluated], value[evaluated], detailed=True) for name, value in pooled.items()}
    official = {}
    write_predictions(output / f"{artifact_prefix}_gold.tsv", eval_rows, [r.labels for r in eval_rows])
    for name, values in pooled.items():
        path = output / f"{artifact_prefix}_{name}.tsv"
        write_predictions(path, eval_rows, decode_matrix(values[evaluated]))
        official[name] = official_check(load_scorer(config["scorer"]), path, output / f"{artifact_prefix}_gold.tsv")
        if any(abs(metrics[name][metric] - value) > 1e-10 for metric, value in official[name].items()):
            raise ValueError("Internal and official hybrid metrics disagree")
    report = {**identity, "nested_cv_complete": complete, "nested_rows_evaluated": len(eval_rows),
              "training_pool_rows": len(training), "excluded_historical_holdout_rows": excluded,
              "historical_holdout_evaluated": False, "nested_cv": metrics, "official_nested": official,
              "fallback": fallback_statistics(routed_pool[evaluated], pooled["selected_policy"][evaluated],
                                                pooled["pure_deberta"][evaluated]),
              "nested_folds": reports, "outer_folds": fold_manifest(training, groups, folds),
              "current_invocation_seconds": time.monotonic() - started,
              "evaluation_limitation": "Nested scores evaluate this fixed protocol on the reused training pool; "
                  "they are not an independent leaderboard test and exclude uncertainty from previous model exploration."}
    report_path = output / ("report.json" if complete else f"outer{outer_fold}-partial-report.json")
    save_json(report_path, report)
    if complete:
        if not np.array_equal(pool_d, d_pool):
            raise ValueError("DeBERTa pool OOF differs from its verified outer scores")
        # Qwen has one fixed recipe, so these outer scores are its pool OOF too.
        selected = select_policy(y, pool_d, q_pool)
        np.savez_compressed(output / "pool-qwen-oof.npz", probabilities=q_pool, labels=y, keys=key_array(training))
        save_json(output / "selection.json", {**identity, "nested_cv_complete": True, "selected": selected,
                  "pool_deberta_source_proof": pool_proof, "pool_qwen_oof_sha256": sha256(output / "pool-qwen-oof.npz"),
                  "nested_report_sha256": sha256(report_path), "pool_additional_training_runs": 0,
                  "parameters_locked": True})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--deberta", required=True, help="Completed DeBERTa experiment directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--outer-fold", type=int, choices=(0, 1, 2), help="Evaluate only one completed fold; no final selection")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.config, args.split, args.embeddings, args.deberta, args.output, args.outer_fold)


if __name__ == "__main__":
    main()

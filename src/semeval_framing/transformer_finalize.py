"""Refit a locked DeBERTa or uncertainty-gate selection, with no tuning.

Default: train on all released labeled rows and package development predictions.
--holdout-only: train on the original training pool, score the historical
holdout once, and create no submission ZIP. A completed matching output is
verified and reused. This command never chooses a model, threshold, or margin.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import deberta_experiment as deberta
from .baseline_tfidf import write_predictions
from .development import package_predictions, read_participants
from .embedding_experiment import dataset_hash, decode_matrix, fit_predict, key_array, score_matrix
from .hybrid_experiment import (
    apply_policy, fallback_statistics, fit_scores, gold_matrix, oof_scores, qwen_runtime,
    read_json, score_cache, validate_qwen_cache, validate_source,
)
from .november_experiment import (
    assert_disjoint, load_scorer, normalise, official_check, read_gold, save_json, sha256,
)


def thresholds(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (14,) or not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError(f"Invalid frozen {name} thresholds")
    return result


def locked_source(kind, config_path, split_path, selection_path, embeddings_path, all_rows, training):
    """Verify input identity and all referenced selection/OOF source hashes."""
    selection_path = Path(selection_path)
    source = read_json(selection_path)
    if source.get("nested_cv_complete") is not True:
        raise ValueError("Finalization requires a complete nested selection")
    report_path = selection_path.parent / "report.json"
    if sha256(report_path) != source.get("nested_report_sha256"):
        raise ValueError("Nested report changed after selection")
    if read_json(report_path).get("nested_cv_complete") is not True:
        raise ValueError("Nested report is incomplete")
    if kind == "hybrid":
        if source.get("parameters_locked") is not True or source.get("protocol_version") != 1:
            raise ValueError("Hybrid selection is not locked or has an unsupported protocol")
        if source.get("qwen_runtime") != qwen_runtime():
            raise ValueError("Qwen fitting runtime changed after selection")
        d_source = source["deberta_source"]
        d_directory = Path(source["deberta_directory"])
        if sha256(d_directory / "experiment_manifest.json") != source["deberta_manifest_sha256"]:
            raise ValueError("DeBERTa source manifest changed after hybrid selection")
        d_selected, q_selected = source["selected"]["deberta"], source["selected"]["qwen"]
        policy = source["selected"]["gate"]["policy"]
        dt, qt = thresholds(d_selected["thresholds"], "DeBERTa"), thresholds(q_selected["thresholds"], "Qwen")
        # Validate policy before fitting, including pure Qwen and margin-zero DeBERTa.
        apply_policy(np.zeros((1, 14)), np.zeros((1, 14)), dt, qt, policy)
        parameters = source["qwen_parameters"]
        if (parameters.get("family") != "rbf" or parameters.get("gamma") != "scale"
                or not isinstance(parameters.get("balanced"), bool)
                or not np.isfinite(parameters.get("C", np.nan)) or parameters["C"] <= 0):
            raise ValueError("Unsupported frozen Qwen parameters")
        if embeddings_path is None:
            raise ValueError("Hybrid finalization requires --embeddings")
        _, identity = validate_qwen_cache(embeddings_path, all_rows, config_path)
        if identity != source["qwen"]:
            raise ValueError("Qwen embeddings or encoder recipe changed after selection")
        q_pool_path = selection_path.parent / "pool-qwen-oof.npz"
        if sha256(q_pool_path) != source["pool_qwen_oof_sha256"]:
            raise ValueError("Qwen pool OOF changed after selection")
        score_cache(q_pool_path, training, require_labels=True)
    elif kind == "deberta":
        d_source, d_directory = source, selection_path.parent
        dt = thresholds(source["selected"]["thresholds"], "DeBERTa")
        qt, policy, parameters = None, None, None
    else:
        raise ValueError("Finalization kind must be deberta or hybrid")
    manifest = validate_source(d_directory, config_path, split_path, all_rows, training)
    if any(d_source.get(key) != value for key, value in manifest.items()):
        raise ValueError("Selected DeBERTa recipe/runtime differs from source manifest")
    # OOF files must still reconstruct from their exact disjoint training sources.
    _, proof = oof_scores(d_directory, "pool", training,
                           deberta.document_groups(all_rows), manifest)
    if kind == "hybrid" and proof != source["pool_deberta_source_proof"]:
        raise ValueError("DeBERTa pool OOF changed after hybrid selection")
    if kind == "deberta":
        if read_json(d_directory / "pool-selection.json")["selected"] != source["selected"]:
            raise ValueError("DeBERTa thresholds differ from the frozen pool selection")
    return source, manifest, dt, qt, policy, parameters, proof


def overlap_audit(training, evaluation):
    index = {}
    for row in training:
        text = normalise(row.text)
        if text:
            index.setdefault(text, []).append(list(row.key))
    return [{"evaluation_key": list(row.key), "training_keys": index[normalise(row.text)]}
            for row in evaluation if normalise(row.text) in index]


def artifact_hashes(output):
    # Large transformer weights are streamed rather than loaded into RAM.
    return {str(path.relative_to(output)).replace("\\", "/"): deberta.stream_sha256(path)
            for path in sorted(output.rglob("*")) if path.is_file()
            and path.name not in ("report.json", "finalization_manifest.json")}


def verify_artifacts(output, report):
    for relative, expected in report["artifacts_sha256"].items():
        path = (output / relative).resolve()
        if not path.is_relative_to(output.resolve()) or deberta.stream_sha256(path) != expected:
            raise ValueError(f"Completed finalization artifact changed: {relative}")


def run(kind, config_path, split_path, selection_path, model_cache, output_path, *,
        embeddings_path=None, holdout_only=False, device="cuda"):
    started = time.monotonic()
    config, all_rows, training_pool, groups, excluded = deberta.load_training(config_path, split_path)
    source, d_source, dt, qt, policy, parameters, proof = locked_source(
        kind, config_path, split_path, selection_path, embeddings_path, all_rows, training_pool)
    if device != d_source["device"] or deberta.runtime_versions() != d_source["runtime_versions"]:
        raise ValueError("DeBERTa device/runtime changed after selection")
    recipe = deberta.Recipe(**d_source["recipe"])
    model_path, model_identity = deberta.resolve_model(model_cache, recipe)
    if model_identity != d_source["base_model_files_sha256"]:
        raise ValueError("Base model weights/tokenizer changed after selection")
    if holdout_only:
        documents = set(read_json(split_path)["validation_documents"])
        evaluation = [r for r in read_gold(config["main"])[0] if r.document_id in documents]
        training = training_pool
        assert_disjoint(training, evaluation, groups)
        if len(evaluation) != excluded:
            raise ValueError("Historical holdout coverage changed")
    else:
        training = all_rows
        evaluation = read_participants(config["development"]["participants"], config["development"]["articles"])
        if {r.document_id for r in training} & {r.document_id for r in evaluation}:
            raise ValueError("Training/development document IDs overlap")
    if not evaluation:
        raise ValueError("No evaluation rows")
    duplicate_audit = overlap_audit(training, evaluation)
    identity = {"kind": kind, "mode": "historical_holdout" if holdout_only else "development",
                "selection_sha256": sha256(selection_path), "config_sha256": sha256(config_path),
                "split_sha256": sha256(split_path), "training_sha256": dataset_hash(training),
                "evaluation_text_sha256": deberta.text_hash(evaluation),
                "evaluation_gold_sha256": dataset_hash(evaluation) if holdout_only else None,
                "deberta_source": d_source, "deberta_pool_proof": proof,
                "qwen_source": source.get("qwen"), "qwen_parameters": parameters,
                "deberta_thresholds": dt.tolist(), "qwen_thresholds": qt.tolist() if qt is not None else None,
                "policy": policy, "device": device}
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "finalization_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != identity:
        raise ValueError("Finalization output has different source/mode/data; use a new directory")
    if not manifest_path.exists() and any(output.iterdir()):
        raise ValueError("Nonempty finalization output lacks its manifest; use a new directory")
    save_json(manifest_path, identity)
    report_path = output / "report.json"
    if report_path.exists():
        previous = read_json(report_path)
        if previous.get("complete") is not True or previous.get("identity") != identity:
            raise ValueError("Existing finalization report is incomplete or inconsistent")
        verify_artifacts(output, previous)
        print("Verified existing finalization; no models refitted", flush=True)
        return previous
    d_scores, fit_report = deberta.fit_predict(training, evaluation, recipe, model_path, model_identity,
                                               output / "deberta-fit", device, save_model=not holdout_only)
    # Check the trainer's actual saved output, including its row-text identity.
    checked, _ = fit_scores(output / "deberta-fit", training, evaluation, d_source)
    if not np.array_equal(d_scores, checked):
        raise ValueError("Returned DeBERTa scores differ from their saved cache")
    d_pred = d_scores >= dt
    arrays = {"keys": key_array(evaluation), "deberta_scores": d_scores,
              "text_sha256": np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in evaluation])}
    serialization = None
    if kind == "hybrid":
        vectors, current_qwen = validate_qwen_cache(embeddings_path, [*training, *evaluation], config_path)
        if current_qwen != source["qwen"]:
            raise ValueError("Qwen cache changed during finalization")
        x_train, x_eval = vectors[:len(training)], vectors[len(training):]
        q_model, q_scores = fit_predict(x_train, gold_matrix(training), x_eval, parameters)
        predictions, routed = apply_policy(d_scores, q_scores, dt, qt, policy)
        arrays.update(qwen_scores=q_scores, routed=routed)
        joblib.dump({"model": q_model, "parameters": parameters, "thresholds": qt.tolist(),
                     "policy": policy, "deberta_thresholds": dt.tolist(),
                     "selection_sha256": sha256(selection_path)}, output / "qwen_model.joblib")
        restored = joblib.load(output / "qwen_model.joblib")
        if restored["model"].__class__.__module__ != "semeval_framing.frozen_rbf":
            raise ValueError("Qwen model lacks canonical serialization module")
        restored_scores = restored["model"].predict_scores(x_eval[:2])
        if not np.allclose(restored_scores, q_scores[:2], atol=1e-10, rtol=0):
            raise ValueError("Serialized Qwen model changed predictions")
        serialization = {"class_module": restored["model"].__class__.__module__,
                         "checked_rows": min(2, len(evaluation)),
                         "maximum_absolute_difference": float(np.max(np.abs(restored_scores - q_scores[:2])))}
    else:
        predictions, routed = d_pred, np.zeros(d_pred.shape, dtype=bool)
    arrays["predictions"] = predictions
    if holdout_only:
        arrays["labels"] = gold_matrix(evaluation)
    np.savez_compressed(output / "predictions.npz", **arrays)
    prediction_path = output / ("holdout_predictions.tsv" if holdout_only else "subtask_1_best_prediction.txt")
    write_predictions(prediction_path, evaluation, decode_matrix(predictions))
    scorer = load_scorer(config["scorer"])
    if holdout_only:
        gold_path = output / "holdout_gold.tsv"
        write_predictions(gold_path, evaluation, [r.labels for r in evaluation])
        official = official_check(scorer, prediction_path, gold_path)
        metrics = score_matrix(gold_matrix(evaluation), predictions, detailed=True)
        if any(abs(metrics[name] - value) > 1e-10 for name, value in official.items()):
            raise ValueError("Internal and official holdout scores disagree")
        package = None
    else:
        official = official_check(scorer, prediction_path)
        package = package_predictions(prediction_path, evaluation, output / "submission_EN_dev.zip")
        metrics = None
        model_directory = output / "deberta-fit" / "model"
        if not (model_directory / "config.json").exists() or not any(
                path.suffix in (".bin", ".safetensors") for path in model_directory.iterdir()):
            raise ValueError("Final DeBERTa model was not saved completely")
    report = {"complete": True, "identity": identity, "selected": source["selected"],
              "parameters_retuned": False, "training_rows": len(training), "evaluation_rows": len(evaluation),
              "evaluation_role": identity["mode"], "holdout": metrics, "official": official, "package": package,
              "fallback": fallback_statistics(routed, predictions, d_pred),
              "qwen_serialization": serialization, "deberta_fit_seconds": fit_report["seconds"],
              "document_ids_disjoint": True, "released_data_text_overlap_audit": duplicate_audit,
              "duplicate_policy": "Released train/dev kept unchanged; no labels copied; local CV groups duplicates strictly.",
              "historical_holdout_limitation": "This holdout was examined in earlier experiments; a locked comparison is not a new independent test." if holdout_only else None,
              "artifacts_sha256": artifact_hashes(output), "seconds": time.monotonic() - started}
    save_json(report_path, report)
    print("Finalized locked", kind, identity["mode"], official, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("deberta", "hybrid"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, help="Original split; verified for both holdout and development")
    parser.add_argument("--selection", required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--embeddings", help="Required for hybrid only")
    parser.add_argument("--output", required=True)
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.kind == "hybrid" and not args.embeddings:
        parser.error("--kind hybrid requires --embeddings")
    with threadpool_limits(limits=2):
        run(args.kind, args.config, args.split, args.selection, args.model_cache, args.output,
            embeddings_path=args.embeddings, holdout_only=args.holdout_only, device=args.device)


if __name__ == "__main__":
    main()

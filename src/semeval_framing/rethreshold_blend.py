"""Export a prespecified threshold for the trained word/SBERT blend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer

from .baseline_tfidf import write_predictions
from .development import package_predictions, read_participants
from .november_experiment import decode, load_scorer, official_check, save_json, sha256


def run(config_path, models_path, model_cache, threshold, output_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    dev = read_participants(config["development"]["participants"],
                            config["development"]["articles"])
    models = joblib.load(models_path)
    encoder = SentenceTransformer(models["model_name"], cache_folder=str(model_cache),
                                  local_files_only=True)
    x = encoder.encode([r.text for r in dev], batch_size=32,
                       normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True)
    w = models["selection"]["sbert_weight"]
    word = models["word"].predict_proba([r.text for r in dev])
    sbert = models["sbert_classifier"].predict_proba(x)
    combined = (1-w)*word + w*sbert
    counts = {str(t): sum(not p for p in decode(combined, t))
              for t in (0.5, 0.525, 0.55, 0.575)}
    pred = decode(combined, threshold)
    path = output / "subtask_1_best_prediction.txt"
    write_predictions(path, dev, pred)
    official = official_check(load_scorer(config["scorer"]), path)
    package = package_predictions(path, dev, output / "submission_EN_dev.zip")
    report = {"threshold": threshold, "sbert_weight": w, "no_frame_by_threshold": counts,
              "no_frame_predictions": sum(not p for p in pred),
              "official_format": official, "package": package,
              "predictions_sha256": sha256(path), "zip_sha256": sha256(output / "submission_EN_dev.zip")}
    save_json(output / "report.json", report)
    print(report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.models, args.model_cache, args.threshold, args.output)


if __name__ == "__main__":
    main()

# Independent Claude audit brief — SemEval 2027 Task 9, English framing

## Objective

Find the most credible next experiment for improving **official Codabench
Micro-F1**. The aspiration is 0.50; do not claim a score without measurement.
Macro-F1 matters as a secondary metric. This first pass is an independent,
read-only audit. Do not edit files, train models, upload submissions, or push.

## Current evidence

- Official best submission: **ID 1312**, Micro-F1 **0.4155**, Macro-F1
  **0.3806**, on the English development split. The official development
  labels are hidden; never infer or use them from the leaderboard.
- Main local benchmark: document/group-disjoint nested validation over 1038
  English training-pool paragraphs. The old 222-paragraph holdout has already
  been inspected and is not fresh validation. `None` is scored as class 15.
- Current submitted model: frozen `qwen3-embedding:4b` paragraph embeddings,
  one-vs-rest logistic regression, per-frame thresholds. See the December
  experiment reports, implementation, and exact prediction files.
- Several variants failed to make a material improvement: supervised
  DeBERTa-v3-base multi-label fine-tuning, frozen NLI features, NLI+Qwen
  fusion, RBF/scaled logistic alternatives, multilingual positive-only
  augmentation, and a trained paragraph/frame-description pair classifier.
  A local generative Qwen3.5:9b pilot on only 64 selected paragraphs was
  roughly tied with the existing pipeline and is insufficient for selection.
- The trained label-text pilot and split details are in
  `docs/2026-12-08-label-text-pilot.md`.

## Audit questions

1. Reconstruct the **exact** submitted training and inference path from code,
   artifacts, config, and documentation. Identify any verified bug or
   evaluation mismatch. Cite file paths and lines; distinguish findings from
   hypotheses.
2. Examine false positives/negatives and class prevalence on grouped
   out-of-fold predictions. Explain the largest error sources in terms of
   labels, texts, split, and score computation. Avoid relying on the old
   holdout for model selection.
3. Propose **one** highest-value experiment with a falsifiable prediction,
   minimal first-stage runtime, exact train/calibration/evaluation split,
   metric, and stop criterion. Prefer an experiment that could plausibly
   move Micro-F1 by at least 0.03 absolute. If the evidence does not support
   that expectation, say so plainly.
4. State what implementation files would change and how a positive result
   would become one final Codabench submission. Do not perform that step yet.

## Guardrails

- Inspect the repo and local reports yourself; do not accept this brief as
  proof of implementation details.
- No development labels, leaderboard adaptation, test-data peeking, or
  data leakage across document/duplicate groups.
- Do not alter the user's untracked `src/semeval_framing/Overleaf/` directory.
- Keep all work local and read-only in this first audit. Return a concise
  report with evidence, an experiment specification, and honest uncertainty.

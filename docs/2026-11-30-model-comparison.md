# SemEval EN: Modellvergleich vom 30. November 2026

## Stand für die Sitzung am 1. Dezember

Die beste Codabench-Abgabe ist **685** (`semeval_blend_055_20261130.zip`):
**Micro-F1 0,3959**, **Macro-F1 0,3449**, **Platz 23** auf dem englischen
Development-Leaderboard. Die erste Abgabe 677 hatte 0,3727 / 0,2890 und
Platz 26. Die Verbesserung im primären Micro-F1 beträgt 0,0232.

Die Dev-Goldlabels sind verborgen. Die Codabench-Werte sind daher die einzigen
offiziellen Dev-Metriken. Alle lokalen Vergleiche nutzen dieselben
zurückgehaltenen Artikel wie `outputs/run-20261124T155722Z-742a9fb8/split.json`.
Absätze eines Artikels und identische Texte bleiben jeweils in einer Gruppe.

| Modell | Lokaler Micro-F1 | Lokaler Macro-F1 | Codabench Micro-F1 | Codabench Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Wort-TF-IDF (unigram), balancierte logistische Regression, Schwelle 0,45 | 0,3410 | 0,2632 | 0,3727 (ID 677) | 0,2890 |
| Zeichen-TF-IDF (`char_wb`, 3–5), Schwelle 0,45 | 0,3639 | 0,2886 | 0,3704 (ID 680) | 0,2984 |
| `all-MiniLM-L6-v2`-Embeddings, C=0,1, Schwelle 0,55 | 0,3888 | 0,3509 | 0,3685 (ID 684) | 0,3261 |
| 25 % Wortmodell + 75 % SBERT, Schwelle 0,55 | 0,4064* | 0,3505* | **0,3959 (ID 685)** | **0,3449** |

\* Beim lokalen Holdout wählte die innere Kreuzvalidierung die Schwelle 0,525.
Für die endgültige Abgabe wurde 0,55 gewählt, weil die vollständige
Trainingsvariante bei 0,525 nur 75 von 558 Dev-Absätzen als „kein Frame“
klassifizierte. Bei 0,55 waren es 136; das liegt näher an der lokalen
Goldhäufigkeit (59/222) und an der ersten Dev-Baseline (141/558).
Die lokale Holdout-Metrik in dieser Zeile gilt deshalb für 0,525 und ist kein
direkter Leistungsnachweis für 0,55. Der offizielle Dev-Score bestätigt 0,55.

## Methode

- Daten: englische zweite Trainingscharge plus zulässige Goldlabels aus der
  zusätzlichen 2b-Quelle der November-Veröffentlichung; 1.260 einzigartige
  gelabelte Absätze aus 116 Dokumenten. Dev: 558 Absätze ohne Goldlabels.
- Seed 42; äußere Validierung: 20 % der Haupt-Trainingsartikel, 222 Absätze.
  Auswahl der Gewichte und Schwellen nur mit `GroupKFold(n_splits=3)` auf den
  übrigen Trainingsartikeln. Für die endgültige Abgabe: erneute Auswahl über
  drei gruppierte Folds auf allen 1.260 Goldabsätzen.
- Wortmodell: TF-IDF-Wortunigramme, One-vs-Rest-LogisticRegression,
  `class_weight="balanced"`, `C=1`.
- Semantikmodell: eingefrorenes
  `sentence-transformers/all-MiniLM-L6-v2`, 384-dimensionale, normalisierte
  Satzvektoren; One-vs-Rest-LogisticRegression,
  `class_weight="balanced"`, `C=0.1`. Der Encoder wurde **nicht** feintrainiert.
- Finale Vorhersagewahrscheinlichkeit: `0.25 * p_word + 0.75 * p_sbert`.
  Ein Frame wird ab Wahrscheinlichkeit 0,55 ausgegeben; sonst „kein Frame“.
- Die ZIP enthält nur `subtask_1_best_prediction.txt` mit exakt 558 Zeilen.
  Der offizielle Scorer bestätigt das Format. Das Ausgabeartefakt liegt unter
  `outputs/sbert-blend-055-submission-20261130/` und bleibt lokal.

## Reproduktion

Vom Projektverzeichnis aus:

```powershell
.\.venv\Scripts\python.exe -m semeval_framing.feature_experiment --config configs/november-2026-en.json --baseline-split outputs/run-20261124T155722Z-742a9fb8/split.json --output outputs/feature-experiment-rerun

outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_experiment --config configs/november-2026-en.json --split outputs/run-20261124T155722Z-742a9fb8/split.json --output outputs/sbert-experiment-rerun

outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_blend --config configs/november-2026-en.json --split outputs/run-20261124T155722Z-742a9fb8/split.json --embeddings outputs/sbert-experiment-rerun/embeddings.npy --output outputs/sbert-blend-rerun

outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_blend --config configs/november-2026-en.json --finalize-only --model-cache outputs/sbert-experiment-rerun/model_cache --output outputs/sbert-blend-submission-rerun

outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.rethreshold_blend --config configs/november-2026-en.json --models outputs/sbert-blend-submission-rerun/models.joblib --model-cache outputs/sbert-experiment-rerun/model_cache --threshold 0.55 --output outputs/sbert-blend-055-submission-rerun
```

Die getrennte SBERT-Umgebung nutzt Python 3.13 mit
`sentence-transformers==6.3.0`, `transformers==5.24.1` und PyTorch 2.11.0 CPU.
Das Modell liegt lokal im Cache des Experiments. Die Datensätze, Embeddings,
Klassifikatoren und Dev-Vorhersagen sind nach Projektregel nicht versioniert.

## Nächste fachliche Arbeit

1. Fehleranalyse je Frame auf den 222 zurückgehaltenen Goldabsätzen, besonders
   für seltene Labels und falsche „kein Frame“-Entscheidungen.
2. Schwellen und Wahrscheinlichkeitskalibrierung anhand gruppierter Folds
   stabilisieren. Die Abweichung zwischen lokalem Holdout und Codabench zeigt,
   dass ein einzelner Split für Modellauswahl zu wenig ist.
3. Für YouTube-Hate-Speech eine **separate** gelabelte Kommentar-Stichprobe
   aufbauen. Der SBERT-Encoder kann als gemeinsamer Textrepräsentationsbaustein
   dienen; die Hate-Speech-Klasse braucht eigene Labels und einen eigenen
   Klassifikationskopf. Aus den 14 Frames folgt kein Hate-Speech-Label.

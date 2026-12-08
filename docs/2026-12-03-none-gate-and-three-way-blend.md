# SemEval EN: kontrollierte Versuche vom 3. Dezember 2026

## Ergebnis

Keiner der getesteten Kandidaten verbessert das bisherige Modell auf dem festen
lokalen Holdout. Deshalb bleibt die Codabench-Abgabe **685** mit Micro-F1
**0,3959** und Macro-F1 **0,3449** die beste offizielle Abgabe. Aus diesen
Versuchen wurde **keine neue Development-Abgabe** eingereicht.

| Modell | Auswahl auf Trainings-OOF: Micro / Macro | Holdout Micro-F1 | Holdout Macro-F1 | vorhergesagtes `None` |
| --- | ---: | ---: | ---: | ---: |
| Bisheriges Blend, 25 % Wort + 75 % SBERT, Schwelle 0,525 | 0,3509 / 0,2986 | **0,4064** | **0,3505** | 56 |
| Bisheriges Blend + SBERT-`None`-Gate, Schwelle 0,60 | 0,3537 / 0,2958 | 0,4058 | 0,3505 | 64 |
| Bisheriges Blend + Wort-`None`-Gate, Schwelle 0,70 | 0,3568 / 0,2986 | 0,3994 | 0,3419 | 65 |
| 10 % Wort + 20 % Zeichen + 70 % SBERT, Schwelle 0,50 | 0,3614 / 0,3189 | 0,3884 | 0,3330 | 41 |

Die beiden Gates wurden als separate binäre logistische Regressionen trainiert:
`mindestens ein Frame` gegen `kein Frame`. Der SBERT-Gate verwendet die
eingefrorenen 384-dimensionalen `all-MiniLM-L6-v2`-Vektoren, der Wort-Gate
Wort-Uni-/Bigramm-TF-IDF. Beide haben `C=1`, `max_iter=1000`, Seed 42 und
keine Klassengewichtung. Die Frame-Modelle sind unverändert: balancierte
One-vs-Rest-Logistik für 14 Frames, Wort-TF-IDF mit `C=1`, SBERT mit `C=0,1`.
Der Dreiwege-Versuch ergänzt balancierte `char_wb`-TF-IDF-N-Gramme der Länge
3 bis 5 mit `C=1`.

## Aufteilung und Auswahl

- Datenversion: `data-fourth-batch-russian-2026_11_1.zip`, lokale Vorbereitung
  `release-2026-11-16`; 1.260 gelabelte englische Absätze aus 116 Dokumenten.
- Äußerer Split: `outputs/run-20261124T155722Z-742a9fb8/split.json`, Seed 42;
  1.038 Trainingsabsätze und 222 Holdout-Absätze aus 20 Dokumenten.
- Dokumente mit identischen normalisierten Absätzen werden in einer Gruppe
  gehalten. Auf dem äußeren Training werden drei `GroupKFold`-Folds verwendet.
  Alle Gate- und Basisvorhersagen für die Schwellenauswahl sind out-of-fold.
- Die beiden Gate-Schwellen werden nur auf Trainings-OOF aus 0,20 bis 0,80 in
  Schritten von 0,05 ausgewählt. Die Basisgewichte und die Frame-Schwelle
  folgen der bisherigen Suche. Die unmodifizierte Basis ist Kandidat der
  Auswahl. Der Dreiwege-Blend sucht Wortgewichte 0/0,1/0,2/0,25/0,3/0,4,
  Zeichengewichte 0/0,1/0,2/0,3 und Frame-Schwellen 0,35 bis 0,65 in
  Schritten von 0,025. Das SBERT-Gewicht ist der Rest; Wort + Zeichen ist
  höchstens 0,5.
- Die Holdout-Metriken werden mit dem offiziellen Scorer geprüft; `None`
  zählt als fünfzehnte Klasse. Development-Goldlabels wurden nicht genutzt.

Die OOF-Werte des Dreiwege-Modells sind höher, der Holdout-Wert niedriger.
Das zeigt hier eine instabile Auswahl und ist kein Nachweis einer Verbesserung
auf unbekannten Daten. Weil mehrere Versuche denselben Holdout betrachtet
haben, sollte er nicht für weitere Modellanpassungen verwendet werden.

## Fehler nach Label auf dem Holdout

| Label | Gold | Basis F1 | Wort-Gate F1 | Dreiwege F1 |
| --- | ---: | ---: | ---: | ---: |
| Economic | 16 | 0,565 | 0,591 | 0,553 |
| Capacity_and_resources | 13 | 0,077 | 0,077 | 0,067 |
| Morality | 6 | 0,000 | 0,000 | 0,000 |
| Fairness_and_equality | 4 | 0,429 | 0,308 | 0,348 |
| Legality_Constitutionality_and_jurisprudence | 23 | 0,605 | 0,571 | 0,542 |
| Policy_prescription_and_evaluation | 24 | 0,385 | 0,385 | 0,407 |
| Crime_and_punishment | 7 | 0,133 | 0,133 | 0,125 |
| Security_and_defense | 45 | 0,447 | 0,418 | 0,455 |
| Health_and_safety | 27 | 0,408 | 0,426 | 0,364 |
| Quality_of_life | 25 | 0,423 | 0,440 | 0,452 |
| Cultural_identity | 8 | 0,222 | 0,222 | 0,222 |
| Public_opinion | 15 | 0,333 | 0,333 | 0,261 |
| Political | 36 | 0,472 | 0,472 | 0,476 |
| External_regulation_and_reputation | 18 | 0,341 | 0,350 | 0,385 |
| None | 59 | 0,417 | 0,403 | 0,340 |

Der Wort-Gate senkt einige Frame-Falschpositive, erzeugt aber 40 statt 32
falsche `None`-Vorhersagen. `Fairness_and_equality` verliert einen wahren
Treffer. Der Dreiwege-Blend verbessert einige einzelne Frames, verliert
jedoch deutlich bei `None` und `Public_opinion`. Die kleinen Goldhäufigkeiten
machen die seltenen Frame-F1-Werte besonders schwankend.

## Reproduktion unter PowerShell

Im Repository auf Branch `exp/none-gate-december`, nach der Einrichtung aus
dem Haupt-README und dem dort beschriebenen Sentence-BERT-Lauf:

```powershell
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.none_gate_experiment --config configs/november-2026-en.json --split outputs/run-20261124T155722Z-742a9fb8/split.json --embeddings outputs/sbert-experiment-20261130/embeddings.npy --output outputs/none-gate-new
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.three_way_blend --config configs/november-2026-en.json --split outputs/run-20261124T155722Z-742a9fb8/split.json --embeddings outputs/sbert-experiment-20261130/embeddings.npy --output outputs/three-way-new
```

Jeder Ausgabeordner muss vor dem Lauf noch nicht existieren. Die Berichte
stehen in `report.json`; vollständige Vorhersagen und Gold-TSVs bleiben
lokal und werden nicht committet. Gemessene Modelllaufzeiten hier: 3,6 s
für beide Gate-Kandidaten, 9,0 s für den Dreiwege-Blend (ohne Installation
und Erstellung der bereits vorhandenen SBERT-Embeddings).

Die bestehende, bereits offiziell bewertete Development-ZIP liegt unter
`outputs/sbert-blend-055-submission-20261130/submission_EN_dev.zip`.
Die lokale Bewertung der Basis verwendet Schwelle 0,525; die frühere
Codabench-ZIP verwendet 0,55. Diese beiden Werte dürfen deshalb nicht
als Messung desselben parametrisierten Modells ausgegeben werden.

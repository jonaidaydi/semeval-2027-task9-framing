# Label-Text-Klassifikator: kontrollierter Ein-Fold-Test

**8. Dezember 2026.** Dieser Pilot testet die gewünschte Frage für jeden
Absatz und jeden der 14 Frames einzeln: Drückt der Absatz die jeweilige
Frame-Beschreibung aus? Die Beschreibungen stehen in
[`configs/frame-hypotheses-en.json`](../configs/frame-hypotheses-en.json). Sie
wurden vor diesem Test formuliert, anhand der
[offiziellen Frame-Liste](https://propaganda.math.unipd.it/semeval2027task9/data/framing-labels.txt)
und der [Definitionsquelle, Tabelle 5](https://aclanthology.org/2024.acl-srw.21.pdf#page=12).

## Vorgehen

- Ausgangspunkt ist das lokal gespeicherte
  `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. Das Modell erhält pro Paar
  den Absatz als Prämisse und eine Frame-Beschreibung als Hypothese. Die
  trainierte Ja/Nein-Entscheidung nutzt Entailment gegen Neutral/Contradiction.
- Ein vorab festgelegter äußerer Dokument-Fold aus dem bisherigen
  Trainingspool liefert **348 Prüfabsätze**. Von den übrigen 690 Absätzen
  liegen **555 im Training** und **135 in einer gruppengetrennten
  Kalibrierung**. Identische Absätze und Dokumentgruppen überqueren keine
  dieser Grenzen. Der historische Holdout bleibt unberührt.
- Die 555 Trainingsabsätze erzeugen **2.435 Paare**: alle **627 positiven**
  Frame-Paare und **1.808 negative**. Bei positiven Absätzen kommen zwei
  schwierige Negativlabels aus dem eingefrorenen NLI-Ranking und ein
  zufällig gewähltes Negativlabel hinzu; bei Absätzen ohne Frame sind es
  drei schwierige und ein zufälliges. Der Zufall hat Seed 42. Das Ranking
  enthält keine Goldlabels.
- Zwei Epochen, Batchgröße 8, Gradient Accumulation 2, Lernrate `1e-5`,
  maximale Länge 256 Tokens. Epoche und **eine globale Schwelle** aus
  `0,10 … 0,90` in 0,025-Schritten werden nur anhand der 135
  Kalibrierungsabsätze gewählt. F1 schließt `None` als 15. Klasse ein.
- Die vorab gesetzte Fortsetzungsgrenze war mindestens **+0,03 absolut**
  bei Micro-F1 gegenüber Qwen auf dem äußeren Fold, ohne mehr als
  **0,01 Macro-F1** zu verlieren. Bei Erreichen der Grenze wäre eine
  vollständige gruppierte CV nötig gewesen, bevor eine Development-Abgabe
  in Betracht kommt.

## Ergebnis

| Auswertung | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| Label-Text, Kalibrierung nach Epoche 1 | 0,2931 | 0,2793 |
| Label-Text, Kalibrierung nach Epoche 2, Schwelle 0,425 | 0,3550 | 0,3406 |
| **Label-Text, äußerer Fold** | **0,3260** | **0,3032** |
| Qwen-Referenz, derselbe äußere Fold, bestehende verschachtelte Auswahl | 0,3732 | 0,3374 |
| Qwen-Kontrolle: dieselben 555 Trainings-, 135 Kalibrierungs- und 348 Prüfabsätze | 0,3492 | 0,3441 |
| Explorative Frame-Auswahl zwischen Label-Text und Qwen, nur auf Kalibrierung gewählt | 0,3439 | 0,3402 |

Die Frame-Auswahl übernahm Label-Text nur, wenn auf der Kalibrierung
mindestens acht positive Beispiele vorlagen und dessen Label-F1 Qwen um
mindestens 0,05 übertraf. Sie wählte zwei der 14 Frames und blieb auf dem
äußeren Fold ebenfalls unter der Qwen-Kontrolle. Dieser Nachtest ist
explorativ und ersetzt keine verschachtelte CV.

**Entscheidung:** Die vorab gesetzte Fortsetzungsgrenze wurde verfehlt.
Es gibt keinen finalen Modelllauf und keine neue Codabench-Abgabe. Die
offizielle beste Abgabe bleibt ID 1312 mit Micro-F1 0,4155. Das Ergebnis
verwirft dieses konkrete Rezept, nicht alle denkbaren Label-Text-Modelle.
Ein einzelner bereits in früheren Projektvergleichen verwendeter Fold ist
keine unabhängige Schätzung des verborgenen Development-Scores.

## Anschließender direkter LLM-Pilot

Ein lokales `qwen3.5:9b-q4_K_M` bekam für jeden Absatz dieselben 14
Frame-Beschreibungen und sollte ohne Beispiele oder Training null bis mehrere
Frames als JSON ausgeben. Temperatur 0, Seed 42. Eine mit Seed 20261208 vorab
festgelegte Zufallsauswahl von 64 Absätzen aus dem äußeren Dokument-Fold wurde
ohne Änderung des Prompts ausgewertet. Auf denselben 64 Absätzen erreichte das
LLM **0,3774 Micro-F1 / 0,2819 Macro-F1** und die bestehende Qwen-Pipeline
**0,3661 / 0,2884**. Der Micro-Unterschied von 0,0113 bei etwas niedrigerem
Macro-F1 ist zu klein, um einen vollständigen Lauf oder eine Codabench-Abgabe
zu rechtfertigen. Die 64 Absätze und der zuvor verwendete Fold sind keine
neue unabhängige Testmenge. Prompt und Einzelvorhersagen liegen nur lokal in
`outputs/llm_prompt_pilot.py` und `outputs/llm-prompt-pilot-20261208.json`.

Eine zweite Prompt-Variante erhielt je Absatz drei per Qwen-Embedding
ausgewählte Goldbeispiele aus anderen Trainingsdokumentgruppen. Auf denselben
64 Absätzen ergab sie **0,3774 Micro-F1 / 0,2830 Macro-F1**. Das ist kein
Gewinn gegenüber dem Prompt ohne Beispiele und bleibt unter der bestehenden
Pipeline bei Macro-F1. Auch diese Variante wurde gestoppt; ihre
Einzelvorhersagen liegen nur lokal in
`outputs/llm-nearest3-pilot-20261208.json`.

## Reproduktion

Der Code liegt in
[`src/semeval_framing/label_text_experiment.py`](../src/semeval_framing/label_text_experiment.py).
Er benötigt die bereits vorbereiteten lokalen Daten-, NLI- und Qwen-Caches
sowie die CUDA-Umgebung. Im Projektordner:

```powershell
& 'outputs/.deberta-venv/Scripts/python.exe' -m semeval_framing.label_text_experiment --output outputs/label-text-one-fold-20261208
```

Die lokalen Dateien `report.json`, `outer_predictions.npz` und
`best_model.pt` im Ausgabeordner enthalten Split-Hashes, Rezept, Scores und
Vorhersagen. Daten, Modellgewichte und Vorhersagen werden nicht auf GitHub
veröffentlicht.

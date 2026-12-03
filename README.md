# SemEval 2027 Task 9

Englische Absatzklassifikation für Subtask 1 mit 14 Frames. Die reproduzierbare
TF-IDF-Baseline und der aktuelle Vergleich mit eingefrorenen Sentence-BERT-
Embeddings liegen auf **`eval/december-development`**. Ein Absatz kann mehrere
Frames oder keinen Frame erhalten. Das bisher beste Development-Modell kombiniert
25 % Wort-TF-IDF mit 75 % Sentence-BERT; seine [Ergebnisse](docs/2026-11-30-model-comparison.md)
sind dokumentiert.

## Installieren und einrichten

Voraussetzungen: **Git und Python 3.13** (Referenz: **3.13.13**).
Eine CPU reicht aus. Die Installation benötigt Internetzugang für die Python-Pakete.

### 1. Repository holen

In PowerShell (Windows) oder Terminal (macOS) jeden Befehl einzeln ausführen:

```bash
git clone --branch eval/december-development https://github.com/jonaidaydi/semeval-2027-task9-framing.git
cd semeval-2027-task9-framing
```

Bereits geklont? Im vorhandenen Projektordner aktualisieren:

```bash
git fetch origin
git switch eval/december-development
git pull --ff-only origin eval/december-development
```

**Alle folgenden Befehle im Ordner `semeval-2027-task9-framing` ausführen.**
Darin liegen `projekt.py`, `pyproject.toml` und `data`.
Der übergeordnete Ordner (etwa `SemEval2027`) und `src/semeval_framing`
sind nicht der richtige Startordner.

### 2. Zwei Downloads in data ablegen

Aus dem [Files-Bereich der englischen Competition](https://artist.math.unipd.it/competitions/4/)
**full-data_2026_11_16** und **starting-kit-v2** herunterladen.
Beide ZIP-Dateien vollständig in den vorhandenen Ordner `data` kopieren:

```text
semeval-2027-task9-framing/
  projekt.py
  pyproject.toml
  data/
    data-fourth-batch-russian-2026_11_1.zip
    starter-kit-v2.zip
```

Die tatsächlichen Dateinamen dürfen abweichen, etwa durch einen Zusatz `(1)`.
Der Inhalt wird automatisch erkannt. Der Name mit `russian` enthält auch die
englischen Daten. **Kein manuelles Entpacken, Verschieben einzelner Dateien oder
Ändern von Pfaden nötig.** Falls der Browser die ZIPs schon entpackt hat, stattdessen
die vollständigen entpackten Ordner in `data` ablegen. Zusätzliche Unterordner sind erlaubt.

### 3. Baseline unter Windows (PowerShell)

```powershell
py.exe -3.13 projekt.py einrichten
```

Nach erfolgreicher Einrichtung Training und lokale Auswertung starten:

```powershell
py.exe -3.13 projekt.py trainieren
```

Nach erfolgreichem Training die Visualisierung öffnen:

```powershell
py.exe -3.13 projekt.py anzeigen
```

Alternativ auf **[Visualisierung-starten.cmd](Visualisierung-starten.cmd)** doppelklicken.

### 4. Baseline unter macOS (Terminal)

```bash
python3.13 projekt.py einrichten
```

Nach erfolgreicher Einrichtung Training und lokale Auswertung starten:

```bash
python3.13 projekt.py trainieren
```

Nach erfolgreichem Training die Visualisierung öffnen:

```bash
python3.13 projekt.py anzeigen
```

Alternativ auf **[Visualisierung-starten.command](Visualisierung-starten.command)**
doppelklicken. Die Datei verwendet automatisch die eingerichtete Projektumgebung.
Bei einem Git-Clone ist sie bereits ausführbar. Falls beim Download als ZIP die
Ausführungsrechte fehlen, einmal im Projektordner ausführen:

```bash
chmod +x Visualisierung-starten.command
```

Bei einer bereits aktivierten Conda-Umgebung mit Python 3.13 kann in diesen
Befehlen `python` statt `python3.13` verwendet werden. Mit `python --version`
prüfen. Das Projekt richtet trotzdem seine eigene `.venv` ein und verwendet sie automatisch.
Die `.cmd`-Datei ist nur für Windows. Die erzeugte `visualisierung/index.html`
lässt sich auf beiden Systemen auch per Doppelklick im Browser öffnen.

### 5. Aktuelles Modell: Wort-TF-IDF + Sentence-BERT

Zuerst **Schritte 1 bis 3 (Windows) bzw. 1, 2 und 4 (macOS)** ausführen.
`trainieren` erzeugt den dokumentweise getrennten Split in `outputs/latest-run.txt`.
Die folgenden Befehle installieren Sentence-BERT in einer eigenen Umgebung,
vergleichen es lokal mit der Baseline und erzeugen anschließend die Development-ZIP.
Der erste Sentence-BERT-Lauf lädt `all-MiniLM-L6-v2` aus dem Internet. Eine CPU
reicht, die Modellläufe können aber einige Minuten dauern. Jede Befehlsfolge
verwendet neue Ausgabeordner, damit frühere Ergebnisse erhalten bleiben.

**Windows (PowerShell):**

```powershell
py.exe -3.13 -m venv outputs/.sbert-venv
.\outputs\.sbert-venv\Scripts\python.exe -m pip install -e . sentence-transformers==6.3.0 transformers==5.24.1
$baselineRun = (Get-Content outputs/latest-run.txt -Raw).Trim()
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
$sbertOut = "outputs/sbert-local-$runId"
$blendOut = "outputs/blend-local-$runId"
$devOut = "outputs/blend-dev-$runId"
$submissionOut = "outputs/blend-dev-055-$runId"
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_experiment --config configs/november-2026-en.json --split "$baselineRun/split.json" --output $sbertOut
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_blend --config configs/november-2026-en.json --split "$baselineRun/split.json" --embeddings "$sbertOut/embeddings.npy" --output $blendOut
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.sbert_blend --config configs/november-2026-en.json --finalize-only --model-cache "$sbertOut/model_cache" --output $devOut
.\outputs\.sbert-venv\Scripts\python.exe -m semeval_framing.rethreshold_blend --config configs/november-2026-en.json --models "$devOut/models.joblib" --model-cache "$sbertOut/model_cache" --threshold 0.55 --output $submissionOut
Write-Output "$submissionOut/submission_EN_dev.zip"
```

**macOS (Terminal):**

```bash
python3.13 -m venv outputs/.sbert-venv
./outputs/.sbert-venv/bin/python -m pip install -e . 'sentence-transformers==6.3.0' 'transformers==5.24.1'
baseline_run="$(cat outputs/latest-run.txt)"
run_id="$(date +%Y%m%d-%H%M%S)"
sbert_out="outputs/sbert-local-$run_id"
blend_out="outputs/blend-local-$run_id"
dev_out="outputs/blend-dev-$run_id"
submission_out="outputs/blend-dev-055-$run_id"
./outputs/.sbert-venv/bin/python -m semeval_framing.sbert_experiment --config configs/november-2026-en.json --split "$baseline_run/split.json" --output "$sbert_out"
./outputs/.sbert-venv/bin/python -m semeval_framing.sbert_blend --config configs/november-2026-en.json --split "$baseline_run/split.json" --embeddings "$sbert_out/embeddings.npy" --output "$blend_out"
./outputs/.sbert-venv/bin/python -m semeval_framing.sbert_blend --config configs/november-2026-en.json --finalize-only --model-cache "$sbert_out/model_cache" --output "$dev_out"
./outputs/.sbert-venv/bin/python -m semeval_framing.rethreshold_blend --config configs/november-2026-en.json --models "$dev_out/models.joblib" --model-cache "$sbert_out/model_cache" --threshold 0.55 --output "$submission_out"
printf '%s\n' "$submission_out/submission_EN_dev.zip"
```

Die lokale Bewertung steht in `$blendOut/report.json` bzw.
`$blend_out/report.json`. Die angezeigte ZIP-Datei enthält 558 Development-
Vorhersagen. **Codabench bewertet sie erst nach einem manuellen Upload.** Die
Goldlabels des Development-Splits liegen lokal nicht vor. Die lokalen Werte
sind deshalb nicht mit dem offiziellen Codabench-Score gleichzusetzen.

## Was automatisch passiert

`einrichten` erkennt die beiden Downloads, prüft die Vollständigkeit der englischen
Texte und Annotationen sowie die Version des offiziellen Scorers. Die benötigten
Dateien werden in die erwartete Struktur kopiert. Die Originaldownloads bleiben
unverändert. Danach werden `.venv` und die festgelegten Pakete eingerichtet und
alle Tests ausgeführt. Vorhandene identische Daten werden wiederverwendet;
abweichende Versionen werden gemeldet und nicht überschrieben.

`trainieren` prüft die Daten erneut, trainiert die Baseline, wertet lokal aus und
erstellt die Visualisierung. Erwartet werden **12/12 übereinstimmende Referenzdateien**
und für die abgestimmte Variante **Micro-F1 0,3410 / Macro-F1 0,2632**.
Beim JSON-Vergleich werden Windows- und macOS-Zeilenenden vereinheitlicht.
Alle übrigen Inhalte sowie TSV-/TXT-Vorhersagen werden weiterhin bytegenau geprüft.

`anzeigen` erzeugt die HTML-Seite aus dem letzten erfolgreichen Lauf neu und
öffnet sie im Browser. Damit werden auch Änderungen am Layout übernommen.
Die Seite funktioniert anschließend offline, mit Hell-/Dunkelmodus,
vier Beispielen, Wortbeiträgen und einer Micro-/Macro-F1-Tabelle.
Die Transformer-Ansicht ist ein Schema. Für den aktuellen Modellvergleich wurde
ein vortrainierter Sentence-BERT-Encoder verwendet, aber nicht feintrainiert.

Tests später ohne erneute Installation ausführen:

| Windows | macOS |
|---|---|
| `py.exe -3.13 projekt.py testen` | `python3.13 projekt.py testen` |

Die Tests selbst benötigen keine Wettbewerbsdaten. Änderungen am Modell oder
an den Daten werden erst beim Trainingslauf gegen die Referenz geprüft.

## Ergebnisse und Development-Datei

Jeder Trainingslauf erhält einen eigenen Ordner unter `outputs/run-…/`.
Darin liegen `Ergebnisse.md`, `report.json`, `per_label.json`, `split.json`,
das Modell und **`submission_EN_dev.zip`** für eine manuelle Development-Einreichung.
`outputs/latest-run.txt` nennt den letzten erfolgreichen Lauf.
**Kein Befehl lädt Daten oder Ergebnisse zu Codabench hoch.**

Die automatisch vorbereiteten Eingaben liegen unter
`data/raw/release-2026-11-16/data`; der Scorer unter
`third_party/official-starter-kit/v2/scorer-subtask-1.py`.
Downloads, vorbereitete Daten, Modelle und Ergebnisse werden von Git ignoriert.

## Häufige Probleme

| Meldung | Lösung |
|---|---|
| `can't open file ... projekt.py` oder `pyproject.toml` fehlt | In den Projektordner mit `projekt.py` wechseln, danach den Befehl erneut ausführen. |
| Python 3.13 fehlt / Befehl nicht gefunden | Python 3.13 installieren oder eine vorhandene Python-3.13-Umgebung aktivieren. |
| Codabench-Dateien fehlen | Beide vollständigen Downloads in `data` ablegen und `einrichten` wiederholen. |
| Unterschiedliche Versionen | Die genannten Dateien prüfen; nur die zusammengehörigen November-Daten und das Starter-Kit v2 verwenden. |
| Noch kein erfolgreich geprüfter Trainingslauf vorhanden | Erst `trainieren`, dann `anzeigen` ausführen. Bei einem Referenzfehler die Fehlermeldung prüfen. |
| Referenzfehler nur bei JSON-Dateien mit einem älteren Repository-Stand | Mit den Befehlen aus Schritt 1 den Dezember-Branch aktualisieren und das Training erneut starten. Die Prüfung berücksichtigt jetzt unterschiedliche Zeilenenden. |
| `No module named semeval_framing` bei manuellen Befehlen | `projekt.py einrichten` ausführen; danach die oben beschriebenen Startbefehle verwenden. |

Bei einem Fehler den vollständigen Befehl und die vollständige Fehlermeldung teilen.

## Eigene Experimente

Für absichtlich geänderte Daten eine separate Kopie von
[configs/november-2026-en.json](configs/november-2026-en.json) anlegen und die
Pfade dort eintragen. Relative Eingabepfade beziehen sich auf den Projektordner.

Windows:

```powershell
.\.venv\Scripts\python.exe scripts\reproduce_november.py --config pfad/zur/config.json --new-experiment
```

macOS:

```bash
.venv/bin/python scripts/reproduce_november.py --config pfad/zur/config.json --new-experiment
```

Dabei entfallen der Referenzvergleich, die automatische November-Dateneinrichtung
und die auf die vier November-Beispiele zugeschnittene Visualisierung.

## Ergebnisse

Die November-Baseline nutzt einen lokalen Holdout mit **222 Absätzen aus
20 Artikeln**:

| Modell | Micro-F1 | Macro-F1 |
|---|---:|---:|
| Immer kein Frame | 0,2153 | 0,0280 |
| TF-IDF, Hauptdaten, Schwelle 0,50 | 0,2153 | 0,0280 |
| TF-IDF, mit Zusatzdaten, Schwelle 0,50 | 0,2153 | 0,0280 |
| TF-IDF, Hauptdaten, gewichtet und abgestimmt | 0,3303 | 0,2409 |
| TF-IDF, mit Zusatzdaten, gewichtet und abgestimmt | **0,3410** | **0,2632** |

Der neueste Modellvergleich auf demselben lokalen Split und die offiziellen
Development-Werte stehen in [docs/2026-11-30-model-comparison.md](docs/2026-11-30-model-comparison.md).
Die [Dezember-Versuche mit einem `None`-Gate und Zeichen-TF-IDF](docs/2026-12-03-none-gate-and-three-way-blend.md)
blieben auf diesem Holdout unter dem bisherigen Blend.
Die bisher beste Codabench-Abgabe kombiniert Wort-TF-IDF und Sentence-BERT:
**Micro-F1 0,3959, Macro-F1 0,3449, Platz 23** (Abgabe 685 vom 30.11.2026).
Die offiziellen Development-Werte stammen aus anderen Absätzen als der lokale
Holdout; bei der eingereichten Kombination wurde zudem die Schwelle 0,55 statt
der lokal ausgewählten 0,525 verwendet.

- [Daten, Auswertung und Grenzen](docs/experiment.md)
- [Referenzwerte und Prüfsummen](results/reference.json)
- [Team-Workflow](docs/WORKFLOW.md)

## Code

- `projekt.py`: gemeinsame Startbefehle für Windows und macOS.
- `src/semeval_framing/november_experiment.py`: Goldlabels, Dokumentgruppen, Training, Auswertung.
- `src/semeval_framing/baseline_tfidf.py`: TF-IDF, Klassifikatoren, F1, TSV-Ausgabe.
- `src/semeval_framing/development.py`: ungelabelte Eingaben und Ausgabeprüfung.
- `src/semeval_framing/sbert_experiment.py`: eingefrorene Sentence-BERT-Vektoren und lokaler Vergleich.
- `src/semeval_framing/sbert_blend.py`: Kombination von Wort-TF-IDF und Sentence-BERT.
- `src/semeval_framing/rethreshold_blend.py`: Development-ZIP mit festgelegter Schwelle.
- `src/semeval_framing/feature_experiment.py`, `char_sweep.py`, `blend_experiment.py`,
  `svm_experiment.py`, `threshold_experiment.py`: weitere dokumentierte Versuche.
- `scripts/`: automatische Dateneinrichtung, Trainingsstart und HTML-Export.
- `visualisierung/framing-netz.template.html`: Oberfläche und Graph.
- `tests/`: Daten-, Modell- und Browserprüfungen.

Der zusätzliche Browsertest benötigt Node.js und Playwright mit Chromium.
Nach lokalem `npm install --no-save --package-lock=false playwright@1.62.1` und
`npx playwright install chromium`: `node tests/visualization-smoke.cjs`.
Daten, Starter-Kit, Modelle, Ausgaben und die HTML-Seite mit Artikeltexten bleiben lokal.

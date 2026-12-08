# SemEval EN: Experimentjournal vom 8. Dezember 2026

## Stand und offizielle Zwischenabgabe

Arbeitsbranch: **`exp/robust-meta-december`**. Die lokalen Vergleiche der ersten
Runde einschließlich DeBERTa und Hybrid sind abgeschlossen. Nach der festgehaltenen Auswahlregel
gewinnt das Qwen-/MiniLM-Fusionsverfahren; seine abschließend gewählte Mischung
besteht aus **100 % Qwen mit logistischer Regression**. Die Identität dieses
Endpunkts zum bereits gesperrten Qwen-LR-Rezept wurde geprüft. Die zuvor
vorbereitete RBF-ZIP war eine vorläufige Option und wurde nicht gewählt.

**Die unveränderte Runde-1-Qwen-LR-ZIP wurde als Zwischenabgabe eingereicht.**
Nach dem Auftrag, Publikationen von Pierre Delice zu untersuchen, hat der Nutzer
ausdrücklich eine Zwischenabgabe angeordnet. Diese neue Anweisung ersetzte die
frühere Beschränkung auf eine einzige abschließende Abgabe. Parallel wurde die
zweite lokale Runde mit eingefrorenen NLI-Merkmalen abgeschlossen; sie brachte
keinen zusätzlichen Gewinn und wählte abschließend denselben Qwen-LR-Endpunkt.
Ein F1-Wert von mindestens 0,5 bleibt ein Ziel und ist bisher nicht erreicht.

Die neue Qwen-Darstellung verbessert in der dokumentweise getrennten
Kreuzvalidierung beide F1-Metriken gegenüber dem bisherigen Wort-/SBERT-Verfahren.
Der Meta-Klassifikator und DeBERTa im getesteten Rezept verbessern den bisherigen
Stand dagegen nicht. Der Hybrid wählt in allen Folds ausschließlich Qwen-RBF.
Die offizielle Zwischenabgabe verbessert beide Werte gegenüber dem vorherigen
Stand. Ein Top-5-Platz wurde damit nicht erreicht.

Die Codabench-Abgabe **1312** wurde am **8. Dezember 2026 um 17:02 Uhr
(Europe/Berlin)** eingereicht und mit Status **Finished** bewertet.
Die Rangliste zeigte um **17:04 Uhr** für **CLOUD9 / jonaid**:

| Offizielle Abgabe | Micro-F1 | Macro-F1 | Rang zum geprüften Zeitpunkt |
| --- | ---: | ---: | --- |
| 837, bisheriger Stand | 0,4083 | 0,3528 | 35 |
| **1312, Qwen-4B + LR** | **0,4155** | **0,3806** | **31 von 60** |

Das entspricht **+0,0072 Micro** und **+0,0278 Macro**. Der zuvor geprüfte
Platz 5 erreichte 0,4700 Micro und 0,4257 Macro; diese Vergleichswerte stammen
aus der früheren Ranglistenprüfung. Plätze können sich durch spätere Abgaben
ändern. Die älteren
Abgaben und ihr damaliger Stand sind im
[November-Vergleich](2026-11-30-model-comparison.md) dokumentiert.

## Daten, Aufteilung und Bedeutung der Messwerte

| Merkmal | Wert |
| --- | --- |
| Aufgabe | SemEval 2027 Task 9, Subtask 1, Englisch |
| Datenrelease | `data-fourth-batch-russian-2026_11_1.zip`, lokal vorbereitet als `release-2026-11-16` |
| Gelabelte Daten | 1.260 Absätze aus 116 Dokumenten; 1.036 Hauptdaten + 224 zugelassene zusätzliche Goldabsätze |
| Bisheriger Trainingspool | 1.038 Absätze, 92 durch Textduplikate verbundene Dokumentgruppen |
| Bisheriger Holdout | 222 Absätze aus 20 Dokumenten |
| Unbeschriftetes Development | 558 Absätze; dafür liegen lokal keine Goldlabels vor |
| Fester Split | `outputs/run-20261124T155722Z-742a9fb8/split.json` |
| Zielklassen | 14 Frames; `None` als zusätzliche 15. Klasse in der offiziellen Bewertung |
| Seed | 42 |

Ein Absatz kann mehrere Frames enthalten. Wenn kein Frame ausgegeben wird,
wertet der offizielle Scorer diesen Absatz als `None`. Deshalb muss `None`
in Micro- und Macro-F1 sowie in der Fehleranalyse berücksichtigt werden.
Micro-F1 fasst TP/FP/FN über alle Klassen zusammen; Macro-F1 mittelt die
15 einzelnen Klassen-F1-Werte gleichgewichtet.

Dokumente sowie normalisiert identische Absätze bleiben in allen lokalen
Trainings-/Validierungsschritten in derselben Gruppe. Bei der neuen
**verschachtelten 3×3-CV** wird jeder der 1.038 Trainingsabsätze genau einmal
als äußerer Prüfabsatz vorhergesagt. Modellparameter und Schwellen dafür
werden ausschließlich in drei inneren Folds auf den jeweils übrigen Gruppen
gewählt. Die Tabelle unten enthält F1 über alle zusammengeführten äußeren
Vorhersagen. Dieser Wert unterscheidet sich vom Mittel dreier Fold-F1-Werte.

Davon zu unterscheiden sind **Auswahlwerte auf Trainings-OOF**: Dort wurden
Konfiguration oder Schwellen anhand genau dieser OOF-Vorhersagen ausgewählt.
Solche Werte sind für die Auswahl nützlich, aber optimistischer und keine
unabhängige Bewertung der gesamten Auswahlprozedur.

Der alte Holdout wurde bereits in früheren Projektversuchen betrachtet und ist
kein neuer unabhängiger Test. Hier dokumentierte Holdout-Ergebnisse dürfen
nicht anschließend zur Anpassung derselben Kandidaten verwendet werden.
Codabench bewertet einen anderen Datensatz und ist eine dritte Messung.

## Vergleich der vollständigen Verfahren in verschachtelter CV

Alle folgenden Zeilen verwenden dieselben äußeren Dokument-Folds auf dem
1.038-Zeilen-Trainingspool. Keine dieser Zahlen stammt von Codabench.

| Verfahren | Gepoolter Micro-F1 | Gepoolter Macro-F1 | Micro: Fold-Mittel ± Stichproben-Std. | Macro: Fold-Mittel ± Stichproben-Std. |
| --- | ---: | ---: | ---: | ---: |
| Bisheriges Wort-/MiniLM-Blend, innere Gewicht-/Schwellensuche | 0,340500 | 0,304471 | 0,340254 ± 0,014320 | 0,302541 ± 0,006320 |
| Qwen-4B + logistische Regression | 0,378870 | 0,334614 | 0,379417 ± 0,015512 | 0,323228 ± 0,013461 |
| Qwen-4B + RBF-SVM | 0,378736 | 0,352953 | 0,378258 ± 0,023021 | 0,339258 ± 0,035028 |
| Qwen-4B + logistische Regression mit größenabhängigem C | 0,377295 | 0,333336 | 0,378984 ± 0,020781 | 0,318895 ± 0,021880 |
| Fusion aus festen Qwen-/MiniLM-Klassifikatoren | 0,378075 | 0,360540 | 0,378752 ± 0,020897 | 0,344954 ± 0,022572 |
| DeBERTa-v3-base, festes Rezept v3 | 0,209174 | 0,077255 | 0,208657 ± 0,030707 | 0,066373 ± 0,034971 |
| DeBERTa-/Qwen-RBF-Hybrid, innere Wahl der Weiterleitungsregel | 0,378736 | 0,352953 | 0,378258 ± 0,023021 | 0,339258 ± 0,035028 |
| Runde 2: gemeinsame Qwen-/Wort-/NLI-Merkmalsauswahl | 0,361910 | 0,345946 | 0,362744 ± 0,012520 | 0,338231 ± 0,004931 |

Die Vergleichszeilen bewerten jeweils ein ganzes Verfahren inklusive seiner
Auswahlregel. Die alte Baseline wählt zuerst nach Micro und dann nach Macro;
die neuen Embedding-Verfahren verwenden die unten erklärte Micro-Toleranz.
Eine Differenz lässt sich daher nicht ausschließlich dem Encoder zuschreiben.

Die Qwen-/MiniLM-Fusion sucht Qwen-Gewichte 0,25/0,5/0,75/1. Die äußeren Folds
wählen 0,75/1/1. Bei der abschließenden Auswahl auf dem gesamten Trainingspool
gewinnt **1,0**, also der bereits vorhandene Qwen-LR-Kandidat. Das ist ein
zulässiges Ergebnis der Fusionssuche. Die CV-Zahlen bewerten weiterhin die
Fusionsprozedur; sie dürfen nicht als CV-Zahlen der eigenständigen LR-Suche
umbenannt werden. Ihre C-Werte bleiben fest: Qwen C=1, MiniLM C=0,1,
beide balanciert.

RBF und LR liegen bei Micro in dieser CV fast gleichauf. RBF erreicht höheren
Macro, schwankt zwischen den drei Folds aber stärker. Bei LR mit
größenabhängigem C gilt `C_effective = C * 1000 / n_fit`; es handelt sich um
eine Änderung der Regularisierungsstärke, nicht um standardisierte
Embedding-Dimensionen. Diese Variante zeigt hier keinen zusätzlichen Gewinn.

### Auswahl der Runde 1 über sechs Verfahren

Das Protokoll `outputs/final-selection-protocol-20261208.json` wurde am
8. Dezember um **15:43 UTC**, vor Abschluss des DeBERTa-/Hybrid-Vergleichs,
festgehalten. Es umfasst Qwen-LR, Qwen-RBF, LR mit größenabhängigem C,
Qwen-/MiniLM-Fusion, DeBERTa und den DeBERTa-/Qwen-Hybrid. Die alte Baseline
dient als Referenz; der Meta-Versuch besitzt keine vergleichbare vollständige
verschachtelte Bewertung und gehört nicht zu diesen sechs Kandidaten.

1. Zunächst den höchsten gepoolten Micro-F1 der sechs vollständigen
   3×3-CV-Verfahren bestimmen: **0,378869639**.
2. Alle Verfahren mit höchstens **0,005** absolutem Micro-Abstand behalten;
   die Untergrenze ist damit **0,373869639**.
3. Darunter den höchsten gepoolten Macro-F1 wählen; bei Gleichstand entscheidet
   der höhere Micro-F1. Für den anschließenden Fit gilt die bereits gesperrte
   Auswahl dieses Verfahrens auf den gesamten Trainings-OOF-Daten.

Damit gewinnt die **Fusion** mit Micro **0,378074866** und Macro
**0,360539915**. Der Audit in `outputs/final-family-comparison-20261208.json`
bestätigt für alle sechs Verfahren dieselben 1.038 Prüfabsätze und drei
äußeren Folds; die Metriken wurden aus den gespeicherten Vorhersagen neu
berechnet. Holdout und Codabench gehen nicht in diese Familienauswahl ein.

Die Fusionsauswahl hat Qwen-Gewicht **1,0**. Der Audit bestätigt gegenüber
`outputs/qwen4b-nested-20261208/report.json` denselben Embedding-Dateihash,
dieselben LR-Parameter **C=1, balanciert**, dieselben 14 Schwellen sowie
identische Trainings-OOF-Goldlabels, Scores und binäre Vorhersagen;
die maximale Score-Abweichung ist **0,0**. Deshalb kann der ausgewählte
Endpunkt mit dem Qwen-LR-Finalizer aus genau diesem Bericht trainiert werden.
MiniLM wird für die Vorhersage des finalen Modells nicht benötigt.
Die Entscheidung für diese erste Runde wurde am **8. Dezember 2026 um
15:49:19 UTC** gesperrt. Der anschließende Nutzerwunsch nach weiteren
Vergleichen kam vor jeder Abgabe. Auf die danach ausdrücklich angeordnete
Zwischenabgabe hin wurde genau dieses unveränderte Paket um 17:02 Uhr
Europe/Berlin als Submission **1312** eingereicht. Das spätere offizielle
Ergebnis wurde nicht zur Auswahl oder Anpassung der Runde 2 verwendet.

Chronologisch war RBF bereits vor dem später angefragten DeBERTa-/Hybrid-
Vergleich vorläufig vorbereitet worden. Diese Vorbereitung war keine Abgabe
und ersetzt die gemeinsame abschließende Regel nicht. Die Auswahl zugunsten
der Fusion erfolgt wegen ihrer CV-Werte und ist keine Reaktion auf die
historischen Holdout-Werte. Weil mehrere Verfahren auf einem bereits
erforschten Trainingspool verglichen wurden, ist der CV-Wert des Gewinners
keine unabhängige Bewertung der gesamten Familienauswahl.

## Auswahlwerte, Meta-Klassifikation und frühere None-Versuche

| Verfahren | OOF-Auswahl Micro / Macro | Historischer Holdout Micro / Macro | Einordnung |
| --- | ---: | ---: | --- |
| Bisheriges 25-%-Wort-/75-%-MiniLM-Blend, Schwelle 0,525 | 0,3509 / 0,2986 | 0,4064 / 0,3505 | Bisherige lokale Referenz |
| Blend mit SBERT-None-Gate | 0,3537 / 0,2958 | 0,4058 / 0,3505 | Kein gemessener Gewinn |
| Blend mit Wort-None-Gate | 0,3568 / 0,2986 | 0,3994 / 0,3419 | Kein gemessener Gewinn |
| 10 % Wort + 20 % Zeichen + 70 % MiniLM | 0,3614 / 0,3189 | 0,3884 / 0,3330 | Höhere Auswahlwerte, schlechterer Holdout |
| Neuer Meta-Klassifikator aus Wort/Zeichen/MiniLM und None | 0,354248 / 0,277754 | 0,367347 / 0,265853 | Kein gemessener Gewinn |
| Qwen-4B + LR | 0,398927 / 0,372362 | 0,420348 / 0,381604 | Auf dem alten Holdout besser als die Referenz |
| Qwen-4B + RBF | 0,377532 / 0,349012 | 0,376238 / 0,357337 | Gemischt: höherer Macro, niedrigerer Micro als Referenz |
| Qwen-4B + größenabhängiges LR-C | 0,391794 / 0,370362 | Nicht ausgewertet | Nur CV und Auswahlwerte |
| Qwen-/MiniLM-Fusion | 0,398927 / 0,372362 | Nicht zusätzlich ausgewertet | Auswahl identisch zum reinen Qwen-LR |
| DeBERTa-v3-base, Rezept v3 | 0,235441 / 0,147804 | Nicht ausgewertet | Vollständige CV deutlich schwächer; Auswahlwerte nicht als CV lesen |
| DeBERTa-/Qwen-RBF-Hybrid | 0,377532 / 0,349012 | Nicht zusätzlich ausgewertet | Abschließende Regel wählt ausschließlich Qwen-RBF |

Die drei älteren Zusatzversuche stehen ausführlich im
[Journal vom 3. Dezember](2026-12-03-none-gate-and-three-way-blend.md).
Die bisherige offizielle Blend-ZIP verwendet Schwelle **0,55**, die lokale
Referenz **0,525**. Ihre Werte sind deshalb nicht einmal eine Messung exakt
derselben parametrisierten Variante.

Der neue Meta-Versuch trainiert zunächst Wort-, Zeichen- und MiniLM-
Klassifikatoren für je 14 Frames und eine binäre None-Klasse. Für jeden
Frame erhält der Meta-Klassifikator entweder alle 45 Ausgaben oder sechs
Werte: drei Wahrscheinlichkeiten für genau diesen Frame und drei None-
Wahrscheinlichkeiten. Eine eigene, erneut gruppierte OOF-Runde innerhalb
jedes Auswahlfolds verhindert, dass die Meta-Trainingsmerkmale indirekt
Labels der Meta-Validierung enthalten.

Ausgewählt wurden die sechs lokalen Merkmale, standardisierte logistische
Regression, C=0,1, keine Klassengewichtung und Schwelle 0,25. Die Suche
umfasste C=0,1/1/10 und balancierte/unbalancierte Modelle. Die oben genannten
Meta-OOF-Werte bleiben **Auswahlwerte**, weil Modell und Schwelle auf diesen
Vorhersagen gewählt wurden; sie stehen deshalb nicht in der unabhängigen
3×3-CV-Tabelle. Auf dem alten Holdout sagt dieses Modell Morality und
Cultural_identity überhaupt nicht positiv voraus und trifft Public_opinion
nicht. None erreicht F1=0,4394, bei 73 Vorhersagen gegenüber 59 Goldfällen
und 44 falschen None-Zuweisungen. Ein guter Einzelwert für None genügt hier
also nicht für ein gutes Gesamtergebnis.

Die Ausgangsmodelle trainieren bereits **einen binären Ja/Nein-Klassifikator
pro Frame**. Der zusätzliche Versuch liegt in den neuen Repräsentationen,
Schwellen und der Verknüpfung ihrer Ausgaben. Synthetische Daten, POS-
Ablationen, Entscheidungsbäume und Prolog-Regeln wurden in dieser Serie
nicht getestet; ihnen wird hier kein Ergebnis zugeschrieben.

## Klassenweise Analyse der verschachtelten CV

F1 auf den zusammengeführten äußeren CV-Vorhersagen; Gold ist die Zahl
positiver Absätze im 1.038-Zeilen-Trainingspool.

| Frame | Gold | Bisheriges Blend | Qwen-LR | Qwen-RBF |
| --- | ---: | ---: | ---: | ---: |
| Economic | 74 | 0,5030 | 0,4878 | 0,5157 |
| Capacity_and_resources | 84 | 0,3395 | 0,3010 | 0,3865 |
| Morality | 62 | 0,1810 | 0,2019 | 0,2121 |
| Fairness_and_equality | 77 | 0,2744 | 0,3432 | 0,3600 |
| Legality_Constitutionality_and_jurisprudence | 68 | 0,3738 | 0,4146 | 0,4286 |
| Policy_prescription_and_evaluation | 73 | 0,2776 | 0,3061 | 0,3168 |
| Crime_and_punishment | 96 | 0,4014 | 0,4319 | 0,4078 |
| Security_and_defense | 181 | 0,4132 | 0,4890 | 0,5043 |
| Health_and_safety | 96 | 0,3429 | 0,3836 | 0,3650 |
| Quality_of_life | 98 | 0,3108 | 0,3102 | 0,2979 |
| Cultural_identity | 28 | 0,0000 | 0,0000 | 0,1250 |
| Public_opinion | 40 | 0,1143 | 0,1791 | 0,2273 |
| Political | 179 | 0,4941 | 0,5087 | 0,5066 |
| External_regulation_and_reputation | 81 | 0,3435 | 0,3519 | 0,3824 |
| None | 265 | 0,1977 | 0,3103 | 0,2584 |

RBF verbessert hier unter anderem seltene Cultural_identity- und
Public_opinion-Fälle, bleibt aber bei Quality_of_life hinter der Referenz
und bei None hinter Qwen-LR. Ein höherer Macro-F1 bedeutet somit nicht,
dass jede Klasse besser erkannt wurde.

## Klassenweise Kontrolle auf dem historischen Holdout

### Ausgewählter Qwen-LR-Endpunkt gegenüber dem bisherigen Blend

Der bereits gesperrte Qwen-LR-Kandidat erreicht auf denselben 222 Absätzen
**0,420348 Micro / 0,381604 Macro**; die historische Blend-Referenz erreicht
**0,406386 / 0,350512**. Die Differenzen betragen **+0,013962 Micro** und
**+0,031092 Macro**. Das ist eine nachträgliche Fehleranalyse auf einem bereits
bekannten Holdout und kein Kriterium der oben dokumentierten Familienauswahl.

Die Schlüssel `(Dokument, Start, Ende)`, Reihenfolge und Goldlabels sind in
beiden Gold- und Vorhersage-TSVs identisch. Qwen-LR-TSV und gespeicherter NPZ
stimmen exakt überein; alle aggregierten und Klassenwerte wurden aus den
Vorhersagen reproduziert. Quellen, Einzelprüfungen und SHA256-Hashes stehen in
`outputs/selected-holdout-comparison-20261208.md`. Die Blend-Schwelle ist
0,525; sie ist von der alten offiziellen Abgabe mit 0,55 zu unterscheiden.

`TP`: richtig positiv, `FP`: fälschlich positiv, `FN`: übersehene Goldlabels. `Goldanzahl = TP + FN`. `None` wird genau dann positiv, wenn kein Frame vorliegt; es wird nicht zusätzlich zu einem Frame vergeben.

| Label | Blend F1 | Qwen-LR F1 | Differenz | Goldanzahl | Qwen-LR TP | Qwen-LR FP | Qwen-LR FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Economic | 0.565217 | 0.566038 | +0.000820 | 16 | 15 | 22 | 1 |
| Capacity_and_resources | 0.076923 | 0.235294 | +0.158371 | 13 | 4 | 17 | 9 |
| Morality | 0.000000 | 0.137931 | +0.137931 | 6 | 2 | 21 | 4 |
| Fairness_and_equality | 0.428571 | 0.352941 | -0.075630 | 4 | 3 | 10 | 1 |
| Legality_Constitutionality_and_jurisprudence | 0.604651 | 0.653061 | +0.048410 | 23 | 16 | 10 | 7 |
| Policy_prescription_and_evaluation | 0.384615 | 0.222222 | -0.162393 | 24 | 5 | 16 | 19 |
| Crime_and_punishment | 0.133333 | 0.190476 | +0.057143 | 7 | 2 | 12 | 5 |
| Security_and_defense | 0.446809 | 0.510638 | +0.063830 | 45 | 24 | 25 | 21 |
| Health_and_safety | 0.408163 | 0.440678 | +0.032515 | 27 | 13 | 19 | 14 |
| Quality_of_life | 0.423077 | 0.419355 | -0.003722 | 25 | 13 | 24 | 12 |
| Cultural_identity | 0.222222 | 0.166667 | -0.055556 | 8 | 1 | 3 | 7 |
| Public_opinion | 0.333333 | 0.571429 | +0.238095 | 15 | 10 | 10 | 5 |
| Political | 0.471910 | 0.464646 | -0.007264 | 36 | 23 | 40 | 13 |
| External_regulation_and_reputation | 0.341463 | 0.500000 | +0.158537 | 18 | 14 | 24 | 4 |
| None | 0.417391 | 0.292683 | -0.124708 | 59 | 12 | 11 | 47 |

### Drei auffällige Veränderungen

1. **Public_opinion verbessert sich deutlich:** F1 0,333333 → 0,571429 (+0,238095). Qwen-LR erkennt 10 von 15 Goldvorkommen, erzeugt aber 10 Fehlalarme.
2. **Policy_prescription_and_evaluation verschlechtert sich am stärksten:** F1 0,384615 → 0,222222 (−0,162393). Nur 5 von 24 Goldvorkommen werden erkannt; 19 bleiben unerkannt, dazu kommen 16 Fehlalarme.
3. **None verschlechtert sich ebenfalls:** F1 0,417391 → 0,292683 (−0,124708). Qwen-LR findet nur 12 der 59 Absätze ohne Frame und weist 47 davon mindestens einen Frame zu. Der höhere Gesamtwert bedeutet daher keine Verbesserung bei allen Klassen.

### Ergänzende historische RBF-Kontrolle

| Frame | Gold | Qwen-LR F1 | Qwen-RBF F1 | RBF TP | RBF FP | RBF FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Economic | 16 | 0,5660 | 0,6154 | 16 | 20 | 0 |
| Capacity_and_resources | 13 | 0,2353 | 0,2667 | 4 | 13 | 9 |
| Morality | 6 | 0,1379 | 0,1224 | 3 | 40 | 3 |
| Fairness_and_equality | 4 | 0,3529 | 0,3000 | 3 | 13 | 1 |
| Legality_Constitutionality_and_jurisprudence | 23 | 0,6531 | 0,5581 | 12 | 8 | 11 |
| Policy_prescription_and_evaluation | 24 | 0,2222 | 0,2128 | 5 | 18 | 19 |
| Crime_and_punishment | 7 | 0,1905 | 0,1111 | 2 | 27 | 5 |
| Security_and_defense | 45 | 0,5106 | 0,4717 | 25 | 36 | 20 |
| Health_and_safety | 27 | 0,4407 | 0,4384 | 16 | 30 | 11 |
| Quality_of_life | 25 | 0,4194 | 0,4262 | 13 | 23 | 12 |
| Cultural_identity | 8 | 0,1667 | 0,2667 | 2 | 5 | 6 |
| Public_opinion | 15 | 0,5714 | 0,5405 | 10 | 12 | 5 |
| Political | 36 | 0,4646 | 0,4082 | 20 | 42 | 16 |
| External_regulation_and_reputation | 18 | 0,5000 | 0,4194 | 13 | 31 | 5 |
| None | 59 | 0,2927 | 0,2025 | 8 | 12 | 51 |

RBF produziert auf diesem Holdout viele positive Frames, darunter 40 falsche
Morality-Treffer bei nur sechs Goldfällen. Es erkennt nur acht der 59
None-Absätze. Das erklärt einen Teil seines Micro-Rückgangs trotz höherem
Macro gegenüber der alten Referenz. Wenige Goldfälle wie bei
Fairness_and_equality machen einzelne Klassen-F1 besonders empfindlich.

## Unsicherheit und Stabilität

Die gepaarte Bootstrap-Auswertung zieht **2.000-mal dieselben vollständigen
Dokumentgruppen** für beide Verfahren mit Zurücklegen. Es sind 92 Gruppen,
Seed 42. Das folgende 95-%-Perzentilintervall bezieht sich jeweils auf
`Kandidat minus Vergleich` der festen äußeren CV-Vorhersagen.

| Vergleich | Delta Micro | 95-%-Intervall Micro | Delta Macro | 95-%-Intervall Macro |
| --- | ---: | --- | ---: | --- |
| Qwen-LR minus altes Blend | +0,03837 | [+0,01798; +0,05857] | +0,03014 | [+0,00829; +0,04939] |
| Qwen-RBF minus altes Blend | +0,03824 | [+0,01715; +0,05973] | +0,04848 | [+0,02145; +0,07108] |
| Qwen-RBF minus Qwen-LR | −0,00013 | [−0,01496; +0,01547] | +0,01834 | [−0,00259; +0,03789] |

Die Bootstrap-Ergebnisse unterstützen eine Verbesserung gegenüber der alten
Methode auf den beobachteten Gruppen. Für RBF gegenüber LR umfassen beide
Intervalle null. Die vorliegende Auswertung belegt daher keinen eindeutigen
Vorsprung des einen Qwen-Klassifikators gegenüber dem anderen.

Diese Intervalle sind bedingt auf bereits trainierte Modelle und vorhandene
Gruppen. Sie erfassen weder die Unsicherheit neuer Trainingsläufe noch die
gesamte Suche über Modellfamilien; außerdem überlappen die Trainingsmengen
der CV-Folds. Sie sind keine Prognoseintervalle für Codabench. Der gespeicherte
Anteil positiver Bootstrap-Differenzen ist eine Beschreibung dieser Ziehungen,
kein p-Wert. Drei Folds und eine Aufteilung erlauben auch keine belastbare
Aussage, dass der neue Ansatz bei jeder anderen Aufteilung stabiler wäre.

## Modelle, Auswahlregel und festgehaltene Schwellen

`qwen3-embedding:4b` erzeugt eingefrorene, L2-normalisierte Vektoren mit 2.560
Dimensionen. Vor jedem Absatz steht die feste Instruktion
`Classify the issue frames expressed in the following English news paragraph.`
Ollama erhält `truncate=false` und `num_ctx=4096`. Es werden keine
Goldlabels in diesen Eingabetext eingefügt und der Encoder wird nicht
feintrainiert. MiniLM verwendet 384 Dimensionen.

Für Qwen-LR werden C=0,1/1/10 und Klassengewichtung an/aus geprüft. RBF
prüft C=1/10/100 und Gewichtung an/aus; Gamma entspricht `scale` und wird
jeweils ausschließlich aus der aktuellen Trainingsmenge berechnet.
RBF wendet eine Sigmoidfunktion auf die SVM-Entscheidungswerte an. Diese
Werte sind **nicht kalibrierte Klassenwahrscheinlichkeiten**.

Die Embedding-Verfahren suchen globale Schwellen von 0,05 bis 0,75 in
Schritten von 0,025. Für Labels mit mindestens acht positiven inneren
Trainingsfällen werden eigene OOF-Schwellen geschätzt. Die endgültige
Schwelle mischt globale und individuelle Schwelle mit Anteilen
0/0,25/0,5. Unter Kandidaten, deren Micro-F1 höchstens **0,005** unter dem
besten Micro liegt, gewinnt der höchste Macro-F1; danach entscheiden Micro
und geringere individuelle Anpassung.

Die feste Auswahl auf dem gesamten 1.038-Zeilen-Trainingspool ergibt für
LR und RBF jeweils C=1 und balancierte Klassen. LR hat globale Schwelle
0,625, RBF 0,525; beide verwenden individuelle Schwellen mit Anteil 0,5:

| Frame | Qwen-LR | Qwen-RBF |
| --- | ---: | ---: |
| Economic | 0,6625 | 0,5625 |
| Capacity_and_resources | 0,6250 | 0,5000 |
| Morality | 0,6500 | 0,5250 |
| Fairness_and_equality | 0,6375 | 0,5250 |
| Legality_Constitutionality_and_jurisprudence | 0,6750 | 0,5375 |
| Policy_prescription_and_evaluation | 0,6375 | 0,5000 |
| Crime_and_punishment | 0,6250 | 0,5000 |
| Security_and_defense | 0,5875 | 0,5125 |
| Health_and_safety | 0,6125 | 0,5125 |
| Quality_of_life | 0,5750 | 0,5500 |
| Cultural_identity | 0,5625 | 0,4250 |
| Public_opinion | 0,5875 | 0,4625 |
| Political | 0,5625 | 0,5125 |
| External_regulation_and_reputation | 0,5875 | 0,5125 |

Beim anschließenden Training auf allen 1.260 Goldabsätzen bleiben die im
jeweiligen Auswahlbericht gespeicherten Parameter und Schwellen fest.
Das ausgewählte Qwen-LR-Modell wurde so in **1,192 s** auf allen Goldabsätzen
trainiert. Seine Development-ZIP enthält **558 Zeilen, 41 None-Vorhersagen
und 1.231 positive Frame-Zuweisungen**. Das offizielle Format ist lokal gültig;
Development-Goldlabels liegen für eine lokale F1-Berechnung nicht vor.
Der Bericht liegt in `outputs/qwen4b-lr-final-20261208/report.json`, das
Upload-Paket trägt den Namen `semeval_en_qwen4b_lr_nested_20261208.zip`.
SHA256 der ZIP:
`f4f084fc939ffb94cc80032f7eb6d6df0159df58200ae945f64da1e907f04188`.
Diese Datei wurde unverändert für Submission **1312** verwendet. Die Website
zeigt den gekürzten Namen `semeval_en_qwen4b_lr_nested_2026120.zip` an.
Der lokale Dateiname und die Prüfsumme bleiben unverändert.

Die vorher vorläufig vorbereitete, nicht ausgewählte RBF-ZIP enthält
558 Zeilen, 35 None-Vorhersagen und 1.371 positive Frame-Zuweisungen.
Diese Anzahlen beschreiben die Ausgaben und sind keine Gütemaße.

## DeBERTa und Hybrid: festgelegtes Protokoll und abgeschlossene Auswertung

DeBERTa wird für die 14 Frames feintrainiert. Das feste Ausgangsmodell ist
`microsoft/deberta-v3-base`, Hugging-Face-Revision
`8ccc9b6f36199bec6961081d44eb72fb3f7353f3`. Der Trainingscode lädt Modell
und Tokenizer ausschließlich aus dem vorher vollständig heruntergeladenen
lokalen Cache. Die Modellgewichte und Konfigurationsdateien werden zusätzlich
per SHA256 im Experimentmanifest festgehalten.

Das aktuelle **Versuchsrezept v3** steht in `deberta_experiment.Recipe`.
Diese lokale Rezeptsrevision ist zusätzlich zum Modellnamen DeBERTa-v3 zu
verstehen; Caches älterer Rezepte dürfen nicht mit ihr vermischt werden.

| Einstellung | Festgelegter Wert |
| --- | --- |
| Encoder und Ausgabe | DeBERTa-v3-base, neuer Klassifikationskopf mit 14 Logits |
| Texte | Englische Absätze; maximal 256 Tokens einschließlich Spezialtokens |
| Padding | Dynamisch bis zum längsten Text des aktuellen Batches (`longest`) |
| Batch und Akkumulation | Batchgröße 8, Gradientenakkumulation 2; regulär 16 Beispiele je Optimierungsschritt |
| Trainingsdauer | Genau 3 Epochen; kein Early Stopping anhand äußerer Prüflabels |
| Optimierer | AdamW, Lernrate `2e-5`, Weight Decay `0.01` |
| Lernratenverlauf | 10 % Warmup, anschließend linearer Verlauf |
| Verlust | `BCEWithLogitsLoss` für mehrere gleichzeitig mögliche Frames |
| Positive Klassengewichte | Negative/positive Trainingsfälle je Frame, bei 10 gedeckelt; nur aus dem jeweiligen Fit-Training berechnet |
| Gradienten | Norm auf 1,0 begrenzt; Gradient Checkpointing aktiviert |
| Numerik | FP32-Modellparameter, gemischte Präzision mit FP16-Autocast und GradScaler auf CUDA |
| Seed | 42; deterministische Einstellungen, Warnung bei nichtdeterministischen Operationen |
| Referenzumgebung | Python 3.13.13, Torch 2.11.0+cu128, Transformers 5.24.1, SentencePiece 0.2.3, NumPy 2.5.4, scikit-learn 1.9.1 |

Die letzten unvollständigen Akkumulationsgruppen werden anhand ihrer
tatsächlichen Beispielzahl gewichtet. Überlange Texte werden abgeschnitten;
der jeweilige Fit-Bericht dokumentiert die Anzahl und Länge dieser Fälle.
Das Rezept bleibt über alle Folds gleich. Es findet keine Suche nach Epochen,
Lernrate oder Modellrevision auf den äußeren Prüfdaten statt.

Auch hier bleiben die historischen 222 Holdout-Absätze vollständig außerhalb
des Trainings und der Bewertung. Auf den übrigen 1.038 Absätzen werden drei
äußere Dokument-Folds geprüft. Jeder äußere Fold benötigt drei eigene innere
DeBERTa-Fits für die Schwellenauswahl und anschließend einen Fit auf seinem
gesamten äußeren Training: insgesamt **zwölf Fits** für die vollständige
3×3-CV. `None` entsteht, wenn alle 14 Frame-Entscheidungen negativ sind.
Schwellensuche, individuelle Schwellenanteile und Macro-Auswahl innerhalb
von 0,005 Micro-Toleranz entsprechen dem oben dokumentierten Verfahren.

Die drei äußeren Fits liefern zugleich die gewöhnlichen OOF-Vorhersagen für
den gesamten Trainingspool. Nach abgeschlossener äußerer Auswertung werden
diese für die spätere feste Schwellenauswahl wiederverwendet; dafür werden
keine drei zusätzlichen DeBERTa-Trainingsläufe benötigt. Ein Teillauf mit nur
einem äußeren Fold ist ausdrücklich keine vollständige CV. Erst ein Bericht
mit `nested_cv_complete=true` und allen 1.038 ausgewerteten Zeilen ist mit
den vollständigen Tabellen oben vergleichbar.

Der **Hybrid** kombiniert einzelne Ja/Nein-Entscheidungen aus DeBERTa und
einem festen Qwen-RBF-Klassifikator mit C=1, balancierter Gewichtung und
Gamma=`scale`. Er trainiert keinen weiteren Transformer und verwendet nur
die überprüften DeBERTa-Caches. Für jeden Frame werden zuerst DeBERTa- und
Qwen-Schwellen unabhängig auf den inneren OOF-Vorhersagen gewählt. Danach
prüft die Regel den Abstand des DeBERTa-Wertes zu dessen eigener Schwelle:

```text
Wenn abs(DeBERTa-Wert − DeBERTa-Schwelle) < Marge:
    verwende die Ja/Nein-Entscheidung von Qwen an der eigenen Qwen-Schwelle
sonst:
    verwende die Ja/Nein-Entscheidung von DeBERTa
```

Geprüft werden Margen **0 / 0,025 / 0,05 / 0,10 / 0,15** sowie ausschließlich
Qwen. Marge 0 entspricht reinem DeBERTa. Auch diese Auswahl erfolgt nur auf
den jeweiligen inneren OOF-Daten: höchster Macro innerhalb der festgelegten
Micro-Toleranz, danach höherer Micro, weniger Weiterleitungen und kleinere
Marge. Der Abstand zur DeBERTa-Schwelle ist eine Entscheidungsregel und
kein kalibriertes Maß für Fehlerwahrscheinlichkeit. Die unkalibrierten
Qwen-SVM-Werte werden nicht numerisch mit DeBERTa-Werten verglichen.

Jeder DeBERTa-Cache wird gegen den tatsächlichen Trainingssplit, den exakten
Evaluationstext, das Rezept, die Modell-Dateihashes, Gerät, Laufzeitversionen
und Labelreihenfolge geprüft. OOF-Aggregate werden aus den einzelnen
bestätigten Fits rekonstruiert. Qwen-Cache und Hybrid-Lauf besitzen ebenfalls
Manifeste. Die äußere Hybrid-Auswertung dokumentiert reines DeBERTa, reines
Qwen-RBF, die ausgewählte Regel sowie Weiterleitungen je Absatz und Frame.
Das ermöglicht später zu prüfen, ob der Fallback überhaupt hilft und wie
häufig er Entscheidungen verändert.

### Gemessenes Ergebnis des DeBERTa-Rezepts v3

Der vollständige Bericht bestätigt `nested_cv_complete=true` und alle
**1.038 äußeren Prüfabsätze**. Die zwölf Fits benötigten zusammen
**895,43 s** Trainingszeit, einschließlich der wiederverwendeten fertigen
Fits. DeBERTa erreicht gepoolt **0,209174 Micro / 0,077255 Macro**.
Über die drei Folds beträgt Micro **0,208657 ± 0,030707** und Macro
**0,066373 ± 0,034971** (Mittel ± Stichproben-Standardabweichung).

Das Modell gibt in der äußeren CV für 691 Absätze `None` aus, obwohl nur
265 Goldabsätze ohne Frame sind: 198 richtige und 493 falsche None-Zuweisungen.
Neun der 14 Frames erreichen F1=0. Dieses konkrete Rezept ist deutlich
schwächer als die eingefrorenen Embeddings. Daraus folgt keine allgemeine
Aussage, dass DeBERTa ungeeignet wäre; andere Trainingsrezepte oder Focal Loss
wurden nicht ausprobiert. Eine nachträgliche Anpassung an diesen äußeren
Fehlern gehört nicht zur abgeschlossenen Vergleichsserie.

### Gemessenes Ergebnis der Weiterleitungsregel

In **allen drei äußeren Folds** und bei der abschließenden Auswahl auf dem
gesamten Trainingspool gewinnt die Option **`pure_qwen`**. Deshalb sind die
1.038 äußeren Hybrid-Vorhersagen identisch mit Qwen-RBF:
**0,378736 Micro / 0,352953 Macro**. Fold-Mittel und Stichproben-Streuung
betragen **0,378258 ± 0,023021** bzw. **0,339258 ± 0,035028**.

Der äußere Hybrid leitet sämtliche **14.532 Labelentscheidungen** an Qwen
weiter. Gegenüber reinem DeBERTa ändern sich dadurch **2.309 Entscheidungen
(15,889 %)**. Eine zusätzliche Verbesserung durch die Kombination beider
Modelle wurde somit nicht gefunden. Das ist ein negativer Befund für die
getestete Weiterleitungsregel; ein gelerntes DeBERTa-/Qwen-Meta-Modell wurde
nicht trainiert. Für DeBERTa und Hybrid wurde kein historischer Holdout
ausgewertet und keine eigene Development-Abgabe vorbereitet.

## Runde 2: eingefrorenes NLI, Wortmerkmale und Qwen

Das Protokoll `outputs/round-two-protocol-20261208.json` wurde am
**8. Dezember 2026 um 16:00:42 UTC** vor den Ergebnissen dieser Runde
festgehalten. Hypothesen, Merkmalsfamilien, C-Werte und Auswahlregel waren
damit vor der Auswertung bestimmt. Codabench und der historische Holdout
wurden für diese Suche nicht verwendet.

### NLI als semantische Zusatzmerkmale

Das eingefrorene Modell
[`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)
wurde aus Revision **`6f5cf0a2b59cabb106aca4c287eed12e357e90eb`** lokal
geladen. Dieses bereits auf NLI trainierte Modell wird hier nicht auf den
Frame-Goldlabels feintrainiert. Es prüft jeden Absatz zusammen mit je einer
festen englischen Frame-Hypothese aus
[`configs/frame-hypotheses-en.json`](../configs/frame-hypotheses-en.json).
Die 14 Hypothesen sind eigene kurze Formulierungen anhand der
[offiziellen Frame-Liste](https://propaganda.math.unipd.it/semeval2027task9/data/framing-labels.txt)
und der Frame-Definitionen in
[Tabelle 5 der Definitionsquelle](https://aclanthology.org/2024.acl-srw.21.pdf#page=12).
Die Zuordnung `Public Sentiment` zu `Public_opinion` ist in der Konfiguration
vermerkt. Nach Einsicht in Scores wurden die Hypothesen nicht verändert.

| Eigenschaft | Gemessener oder festgelegter Wert |
| --- | --- |
| Eingaben | 1.260 Trainingsabsätze + 558 Development-Absätze; keine Nutzung ihrer Goldlabels |
| Paarzahl | 1.818 × 14 = 25.452 Absatz–Hypothese-Paare |
| Inferenz | `torch.inference_mode`, CUDA FP16, Batch 16, dynamisches Padding |
| Länge | Maximal 384 Tokens; nur der Absatz wird gekürzt, die Hypothese bleibt erhalten |
| Geprüfte Modellzuordnung | Entailment=0, Neutral=1, Contradiction=2 |
| Rohdaten | Logits mit Form `[1818,14,3]` in der Reihenfolge Entailment, Neutral, Contradiction |
| Zusatzmerkmale | 14 Rohmargen `Entailment − Contradiction`; im Cache nicht normalisiert |
| Zusätzliche Scores | `sigmoid(Entailment − Contradiction)`, keine kalibrierten Frame-Wahrscheinlichkeiten |
| Laufzeit / maximal belegter GPU-Speicher | **79,26 s / 0,821 GiB** |

Prüfsummen des Referenzlaufs:

- Hypothesen-Datei: `0d4fbda25416dbd00c6b1679a15120b1a159c35895b6f67888615df3536ea55b`
- Modellgewichte `model.safetensors`: `06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707`
- `features.npz`: `e398170cf9d05430ebfaff065a6ebf6f53b03d112dc280d103f0d250effcdff1`

Der Cache enthält Schlüssel und SHA256-Hashes der exakten Texte. Seine
Datenidentität hängt ausschließlich von Schlüsseln und Texten ab; Goldlabels
werden vom Textloader gar nicht eingelesen. Das UTF-8-Manifest protokolliert
Modell-, Konfigurations-, Hypothesen-, Code- und Runtime-Hashes sowie
`complete=true`. Alle Features sind endlich; die Rohmargen reichen von
−9,472656 bis 7,185547. Diese Inferenz allein berechnet keine F1-Metrik.

### Kontrollierter Vergleich und negativer Befund

Die Suche enthält **15 Kandidaten**: fünf Merkmalsfamilien mal drei C-Werte
**0,1 / 1 / 10**, jeweils mit balancierter logistischer Regression:

| Familie | Eingaben |
| --- | --- |
| `qwen` | Qwen-Embeddings |
| `qwen_word` | Qwen + Wort-TF-IDF |
| `qwen_nli` | Qwen + NLI-Margen |
| `qwen_word_nli` | Qwen + Wort-TF-IDF + NLI-Margen |
| `nli` | Nur NLI-Margen |

Qwen und Wort-TF-IDF werden jeweils L2-normalisiert. Wortvokabular und IDF
werden ausschließlich auf dem jeweiligen Fit-Training gelernt. NLI verwendet
einen ebenfalls nur dort angepassten `StandardScaler`, danach Division durch
√14. Alle Blöcke erhalten Gewicht 1. Die ursprünglichen NLI-Cachewerte bleiben
unverändert. Familienwahl, C und die bekannte Schwellenregel werden in den
inneren OOF-Folds ausgewählt; die äußeren drei Dokument-Folds bleiben gleich.

| Messung der gesamten Runde-2-Auswahlprozedur | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| Gepoolte äußere CV | **0,3619099295** | **0,3459455407** |
| Fold-Mittel ± Stichproben-Std. | 0,362744 ± 0,012520 | 0,338231 ± 0,004931 |

Die CPU-Auswertung benötigte **140,73 s**. Sie ist schlechter als das
ausgewählte Verfahren aus Runde 1 (**0,378075 / 0,360540**).
Die äußeren Folds wählen der Reihe nach Qwen, Qwen+NLI und Qwen+Wort+NLI,
jeweils C=1. Der gemeinsame abschließende Vergleich in
`outputs/round-two-final-comparison-20261208.json` bestätigt nach derselben
0,005-Micro-Toleranz erneut das Verfahren `qwen_minilm_fusion` aus Runde 1.
Die abschließende Trainings-OOF-Auswahl der zweiten Runde landet erneut bei
**Qwen-LR, C=1, balanciert**, globaler Schwelle 0,625 und individuellem Anteil
0,5. Der Audit `round1_endpoint_equivalence.json` bestätigt dieselben
Parameter, Schwellen, Absatzschlüssel, Goldlabels und bitgleichen OOF-Scores
wie in Runde 1; maximale Score-Abweichung **0,0**.

**Die zusätzlichen NLI-/Wortmerkmale liefern in diesem vorab begrenzten
Vergleich keinen Gewinn.** Die unterschiedlichen CV-Zahlen beschreiben
unterschiedliche Auswahlprozeduren, obwohl deren endgültige Trainingspool-
Auswahl identisch ist. Deshalb ist kein erneuter Upload derselben bereits
als **1312** bewerteten ZIP erforderlich. Für Runde 2 wurde keine weitere
Codabench-Abgabe und keine neue Holdout-Bewertung durchgeführt.

### Einordnung der recherchierten Publikationen

Pierre Delice und Mitautoren verwenden im finalen
[PoliticHeadlinES-2026-System](https://ceur-ws.org/Vol-4273/PoliticHeadlinES2026_paper8.pdf)
**Qwen2.5-7B-Instruct mit 4-bit QLoRA**, um zehn spanische Überschriften gemeinsam
zu sortieren. Das ist eine andere Aufgabe mit einer Rankingmetrik; die dortigen
Werte sind keine F1-Werte unserer Multilabel-Aufgabe. Die Publikation belegt
kein bekanntes Rezept seiner aktuellen SemEval-2027-Abgabe. Die NLI-Runde ist
ein eigener kontrollierter Versuch, keine Reproduktion seines finalen Systems.

Fachlich näher liegt
[mCPT bei SemEval 2023 Task 3](https://aclanthology.org/2023.semeval-1.130/):
ebenfalls 14 Frames und multilabel Klassifikation, mit labelbewusstem
kontrastivem Transformer-Training. Das ist eine mögliche fachliche Alternative
für spätere Arbeit. Sie wurde hier nicht implementiert oder bewertet; aus den
Publikationen folgt keine Zusage für F1 ≥ 0,5 auf unseren Daten.

## Weitere Ideen: Gewichtung, Focal Loss und Stacking

**Bereits verwendet: Gewichtung in der multilabel BCE.** DeBERTa trainiert
14 unabhängige Frame-Ausgaben mit `BCEWithLogitsLoss`. Für jedes Label gilt
`pos_weight = min(n_negative / max(n_positive, 1), 10)`. Die Häufigkeiten
stammen ausschließlich aus dem jeweiligen Trainingsfold. Dadurch erhalten
positive Beispiele seltener Frames mehr Gewicht; die Begrenzung auf 10
verhindert beliebig große Gewichte. Das ist bereits Teil des oben festgelegten
Rezepts. `pos_weight` gewichtet den positiven Term der binären Kreuzentropie
je Klasse; daraus folgt keine garantierte Verbesserung des Macro-F1.
[PyTorch-Dokumentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)

**Noch nicht ausgeführt: Focal Loss.** Der zusätzliche Faktor
`(1 - p_t)^gamma` verringert den Beitrag bereits leicht richtig klassifizierter
Beispiele; `p_t` ist die vorhergesagte Wahrscheinlichkeit der korrekten binären
Antwort. `gamma` steuert diese Konzentration auf schwierige Beispiele,
während `alpha` positive und negative Beispiele unterschiedlich gewichtet.
Bei `gamma = 0` entfällt der Focal-Faktor: Mit unveränderter Klassen-Gewichtung
entspricht das wieder der Basis-BCE. Eine künftige lokale Ablation könnte
`gamma = 0 / 1 / 2` bei sonst gleichem Rezept vergleichen. Zusätzliche
`alpha`-Gewichte müssen mit dem vorhandenen `pos_weight` abgestimmt werden,
damit seltene Labels nicht unbeabsichtigt doppelt verstärkt werden. Die
ursprüngliche Arbeit untersucht Objekterkennung; ein Gewinn für unsere
Frame-Klassifikation ist bisher nicht gemessen.
[Focal-Loss-Paper](https://arxiv.org/html/1708.02002v2)

**Noch nicht gemessen: DeBERTa/Qwen-Stacking.** Ein Meta-Klassifikator könnte
pro Absatz 28 Eingaben erhalten: 14 DeBERTa-Sigmoidwerte oder Logits sowie
14 Qwen-Scores. Seine Trainingsdaten müssen aus OOF-Vorhersagen stammen,
deren Basismodelle die jeweiligen Zielgruppen nicht gesehen haben. Auch die
Auswahl von Meta-Modell und Schwellen benötigt verschachtelte Gruppenfolds;
der historische Holdout bleibt davon ausgeschlossen. Das Prinzip, einen
Meta-Klassifikator auf kreuzvalidierten Basisvorhersagen zu trainieren, ist
in der [Stacking-Dokumentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
beschrieben. Die hier benötigte Gruppentrennung und multilabel Auswertung
müssen ausdrücklich umgesetzt werden.

Ein globaler Label-Prior als konstante Zusatzspalte liefert einem separaten
Ja/Nein-Klassifikator je Label kaum zusätzliches Signal zur Unterscheidung
von Absätzen; mit einem Intercept ist er redundant. Häufigkeiten sind eher
für Verlustgewichte oder die Initialisierung des Intercepts sinnvoll und
dürfen ebenfalls nur aus den jeweiligen Trainingsdaten stammen. Das bereits
gemessene Meta-Experiment mit Wort-TF-IDF, Zeichen-TF-IDF und MiniLM war
schwächer als die Vergleichsverfahren. Daraus folgt noch kein Ergebnis für
DeBERTa/Qwen-Stacking: Dieses wurde nicht ausgeführt. Der abgeschlossene
DeBERTa/Qwen-Vergleich untersuchte die oben beschriebene Weiterleitungsregel
und wählte ausschließlich Qwen-RBF.

## Provenienz, Versionen und Prüfungen

Die neuen Qwen-LR/RBF-Versuche verwenden Python 3.13.13, NumPy 2.5.4 und
scikit-learn 1.9.1 in `.venv`. Meta und Fusion liefen zunächst in der
vorhandenen `.sbert-venv` mit NumPy 2.4.4 und scikit-learn 1.9.0. Deshalb
wurde die verschachtelte alte Baseline zusätzlich unverändert in `.venv`
wiederholt: **Keys, Goldlabels, Vorhersagen, Wahrscheinlichkeiten und
Fold-Auswahl sind bitgenau gleich**, maximale Wahrscheinlichkeitsdifferenz
0. Der Bericht `baseline-nested-pinned-20261208/version_comparison.json`
belegt diesen konkreten Vergleich. Er beweist keine allgemeine Gleichheit
aller Modellfamilien zwischen den Bibliotheksversionen.

Die Berichte speichern Daten-, Konfigurations-, Split- und Cache-Hashes.
Neue Embedding-Caches enthalten Absatzschlüssel und Hashes des exakten
UTF-8-Textes; beim Laden wird nach Schlüsseln zugeordnet. Ein historischer
roher NPY-Cache wird im Meta-Modul nur akzeptiert, wenn sowohl sein
bekannter Dateihash als auch beide geordneten Datenhashes stimmen.

Der neu erzeugte MiniLM-Keyedcache unterscheidet sich numerisch um maximal
1,36×10⁻⁷ vom alten Cache. Für die optionale Fusion-Finalisierung wird
daher die Originalquelle anhand ihres eingefrorenen Dateihashes geprüft.
Nur bei Abweichungen bis absolut 10⁻⁶ dürfen ihre **exakten alten Goldvektoren**
wiederverwendet werden; Development bleibt schlüsselgeprüft. Größere
Abweichungen und geänderte Texte werden abgewiesen. Die Prüfung wurde ohne
neuen Modelllauf durchgeführt und protokolliert.

Die offiziellen Releases enthalten drei Development-Absätze, deren
normalisierter Text auch im Training vorkommt; die Dokument-IDs sind
verschieden. Die Finalisierung belässt die veröffentlichten Daten und
protokolliert diese Wiederholungen. Es werden keine Labels kopiert.
Die lokalen Folds behandeln solche Duplikatverbindungen weiterhin strikt
als gemeinsame Gruppen.

Gezielte Tests prüfen unter anderem doppelte und umsortierte Cache-Schlüssel,
geänderte Texte, Meta-Leakage durch indirekte Trainingsquellen, konstante
Frame-Spalten sowie die unveränderte Übernahme gespeicherter Parameter und
Schwellen bei der Fusion-Finalisierung. Lokale Metriken und Vorhersageformate
wurden für die gemessenen Auswertungen gegen den unveränderten offiziellen
Scorer geprüft. Daten, Cache-Vektoren, Modelle und vollständige Vorhersagen
bleiben in ignorierten lokalen Verzeichnissen.

Nach der Finalisierung wurden Modell und Daten in einem frischen Prozess
erneut geladen: alle 558 Development-Labelmengen sind identisch; die maximale
Score-Abweichung beträgt **5,55e-16**. Nach den Erweiterungen bestand der
vollständige Testsatz in der gepinnten GPU-Umgebung: **74 Tests bestanden in
18,532 s**, mit Torch 2.11.0+cu128, NumPy 2.5.4 und scikit-learn 1.9.1.
Diese Prüfungen bestätigen die technische Reproduktion; die Development-
Genauigkeit wurde separat durch Codabench als Submission 1312 gemessen.
Die UI-Prüfung ist lokal durch `codabench-result.json` und `codabench-1312.png`
im Ordner des Qwen-LR-Pakets dokumentiert.

## Reproduktion (PowerShell)

Im Repository auf Branch `exp/robust-meta-december` arbeiten. Zuerst die
Einrichtung und das Baseline-Training aus dem [README](../README.md)
abschließen. Dadurch existieren `.venv`, vorbereitete Daten und
`outputs/latest-run.txt`. Ollama muss separat installiert und gestartet
sein. Der folgende Ablauf verwendet überall die gepinnte Projektumgebung
für Klassifikation und erstellt neue Ausgabeordner.

```powershell
git switch exp/robust-meta-december
$baselineRun = (Get-Content outputs/latest-run.txt -Raw).Trim()
$split = Join-Path $baselineRun 'split.json'
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
$embeddingOut = "outputs/qwen4b-$runId"
$lrOut = "outputs/qwen4b-lr-$runId"
$lrPackageOut = "outputs/qwen4b-lr-package-$runId"
$rbfOut = "outputs/qwen4b-rbf-$runId"
$rbfHoldoutOut = "outputs/qwen4b-rbf-holdout-$runId"
$rbfPackageOut = "outputs/qwen4b-rbf-package-$runId"

ollama pull qwen3-embedding:4b
.\.venv\Scripts\python.exe -m semeval_framing.ollama_embeddings --config configs/november-2026-en.json --model qwen3-embedding:4b --batch-size 16 --output "$embeddingOut/embeddings.npz"
.\.venv\Scripts\python.exe -m semeval_framing.embedding_experiment --config configs/november-2026-en.json --split $split --embeddings "$embeddingOut/embeddings.npz" --family logistic --skip-holdout --output $lrOut
.\.venv\Scripts\python.exe -m semeval_framing.embedding_experiment --config configs/november-2026-en.json --split $split --embeddings "$embeddingOut/embeddings.npz" --family rbf --skip-holdout --output $rbfOut
```

`report.json` enthält die verschachtelten CV-Werte und die gesonderten
Auswahlwerte. Die dokumentierte erste Runde wählte nach dem gemeinsamen
Familienvergleich den reinen Qwen-LR-Endpunkt. Um dessen bereits gesperrtes
Rezept ohne erneute Auswahl auf allen Goldabsätzen zu trainieren, wird der
oben erzeugte Qwen-LR-Bericht mit genau seinem Embedding-Cache verwendet:

```powershell
$selectedLrReport = "$lrOut/report.json"
$selectedQwenCache = "$embeddingOut/embeddings.npz"
.\.venv\Scripts\python.exe -m semeval_framing.embedding_experiment --config configs/november-2026-en.json --embeddings $selectedQwenCache --finalize --selection $selectedLrReport --output $lrPackageOut
Write-Output "$lrPackageOut/submission_EN_dev.zip"
```

Diese Folge verwendet die Dateien des eigenen Reproduktionslaufs. Die historische
Abgabe verwendete stattdessen das zusammengehörige Paar
`outputs/qwen4b-nested-20261208/report.json` und
`outputs/qwen4b-20261208/embeddings.npz`. Unterschiedliche Cache-Dateien dürfen
nicht vermischt werden. Der Finalizer übernimmt die gespeicherten Parameter und Schwellen.
Er erstellt eine ZIP und führt keinen Upload aus. Die dokumentierte Runde-1-ZIP
wurde separat auf ausdrückliche Nutzeranweisung als Submission 1312 hochgeladen.

**Optionale historische RBF-Reproduktion:** Die folgenden Befehle reproduzieren
die bereits dokumentierte RBF-Holdout-Kontrolle und Paketvorbereitung. RBF
wurde in Runde 1 nicht ausgewählt; diese Befehle wählen keine neuen Parameter
und laden nichts zu Codabench hoch:

```powershell
.\.venv\Scripts\python.exe -m semeval_framing.embedding_experiment --config configs/november-2026-en.json --split $split --embeddings "$embeddingOut/embeddings.npz" --holdout-only --selection "$rbfOut/report.json" --output $rbfHoldoutOut
.\.venv\Scripts\python.exe -m semeval_framing.embedding_experiment --config configs/november-2026-en.json --embeddings "$embeddingOut/embeddings.npz" --finalize --selection "$rbfOut/report.json" --output $rbfPackageOut
Write-Output "$rbfPackageOut/submission_EN_dev.zip"
```

Die CPU-Klassifikation dauert auf dem Referenzrechner ungefähr 30 s für
Qwen-LR und 9 s für RBF, jeweils nach Erzeugung der Embeddings. Der lokale
Qwen-Cache mit 1.818 Absätzen benötigte etwa 337 s; die tatsächliche Dauer
hängt von Hardware und laufenden Prozessen ab. Verwendet wurden Ollama
0.32.14 und der Modelldigest
`df5bd2e3c74cd8d069d21dc038f1b359fcdc9458fce1c99bd43c9eb1518ff907`.
Ein späterer `ollama pull` kann einen anderen Modelldigest liefern; die
Manifestdatei neben dem Cache dokumentiert den tatsächlich verwendeten Stand.

Für den fairen alten Vergleich ist ein **keyed MiniLM-NPZ** nötig oder der
exakt verifizierte historische NPY-Cache dieses Rechners. Ein beliebiger neu
erzeugter NPY-Cache wird absichtlich nicht anhand der Zeilenzahl akzeptiert.
Mit dem vorhandenen keyed Cache:

```powershell
$baselineCvOut = "outputs/baseline-cv-$runId"
$metaOut = "outputs/meta-cv-$runId"
$fusionOut = "outputs/fusion-cv-$runId"
$miniCache = 'outputs/minilm-keyed-20261208/embeddings.npz'
.\.venv\Scripts\python.exe -m semeval_framing.meta_experiment --baseline-nested --config configs/november-2026-en.json --split $split --embeddings $miniCache --output $baselineCvOut --threads 2
.\.venv\Scripts\python.exe -m semeval_framing.meta_experiment --config configs/november-2026-en.json --split $split --embeddings $miniCache --output $metaOut --threads 2
.\.venv\Scripts\python.exe -m semeval_framing.fusion_experiment --config configs/november-2026-en.json --split $split --qwen-embeddings "$embeddingOut/embeddings.npz" --minilm-embeddings $miniCache --output $fusionOut
.\.venv\Scripts\python.exe -m semeval_framing.paired_bootstrap --config configs/november-2026-en.json --split $split --baseline "$baselineCvOut/nested_predictions.npz" --candidate "$rbfOut/nested_predictions.npz" --output "$rbfOut/paired_bootstrap_vs_baseline.json" --resamples 2000 --seed 42
```

Diese Zusatzfolge setzt den genannten vorhandenen MiniLM-Cache voraus; er
ist nicht Teil des Git-Repositories. Er kann mit
`semeval_framing.sentence_embeddings` aus einem lokal gecachten
SentenceTransformer erstellt werden. Die Hauptfolge für Qwen benötigt
keinen MiniLM-Cache. Ein neu erzeugter Cache kann minimale numerische
Unterschiede gegenüber den historischen Referenzvektoren aufweisen.

### DeBERTa-Rezept v3: GPU-Umgebung und fixierter Modellcache

Diese Befehle setzen ebenfalls das eingerichtete Repository und den Baseline-
Split voraus. Für das dokumentierte CUDA-Rezept wird eine NVIDIA-GPU mit
passendem Treiber benötigt; der Referenzrechner verwendet eine RTX 4060
mit 8 GB. Eine neue, eigene Python-Umgebung vermeidet Änderungen an einem
bereits laufenden Experiment. Installation und Modelldownload brauchen
Internetzugang; die anschließenden Fits laden ausschließlich lokal.

```powershell
$baselineRun = (Get-Content outputs/latest-run.txt -Raw).Trim()
$split = Join-Path $baselineRun 'split.json'
$deepRunId = Get-Date -Format 'yyyyMMdd-HHmmss'
$gpuEnv = "outputs/.deberta-venv-$deepRunId"
$gpuPy = Join-Path $gpuEnv 'Scripts/python.exe'
$modelCache = 'outputs/deberta-v3-base-cache-8ccc9b6'
$debertaOut = "outputs/deberta-v3-base-nested-v3-$deepRunId"
$hybridOut = "outputs/deberta-qwen-hybrid-$deepRunId"

py.exe -3.13 -m venv $gpuEnv
& $gpuPy -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
& $gpuPy -m pip install -e . 'transformers==5.24.1' 'sentencepiece==0.2.3' 'protobuf==7.36.2' 'huggingface-hub==2.6.0' 'tokenizers==0.23.3' 'safetensors==0.8.0'
& $gpuPy -c "import torch; assert torch.cuda.is_available(), 'CUDA ist in dieser Python-Umgebung nicht verfügbar'; print(torch.__version__, torch.cuda.get_device_name(0))"
& $gpuPy -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id='microsoft/deberta-v3-base', revision='8ccc9b6f36199bec6961081d44eb72fb3f7353f3', local_dir=sys.argv[1], allow_patterns=['config.json', 'pytorch_model.bin', 'spm.model', 'tokenizer_config.json'])" $modelCache
& $gpuPy -m pip freeze | Set-Content "outputs/deberta-environment-$deepRunId.txt" -Encoding utf8
```

Der Cache muss danach `config.json`, `pytorch_model.bin`, `spm.model` und
`tokenizer_config.json` enthalten. Die festgehaltene Gewichtsdatei des
Referenzversuchs hat SHA256
`691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33`.
Der tatsächliche Fit prüft und speichert alle relevanten Modelldateihashes.
Die Paketliste allein garantiert keine bitgleichen Ergebnisse auf einer
anderen GPU; Gerät und Laufzeitversionen werden deshalb mit protokolliert.

Vollständige verschachtelte Auswertung samt späterer Schwellenauswahl:

```powershell
& $gpuPy -m semeval_framing.deberta_experiment --config configs/november-2026-en.json --split $split --model-cache $modelCache --output $debertaOut --device cuda --batch-size 8 --gradient-accumulation 2 --pool-oof
```

Dieser Befehl umfasst die drei äußeren Folds und zwölf Fits. Für eine erste
Laufzeitprüfung kann zunächst derselbe Befehl mit `--outer-fold 0` anstelle
von `--pool-oof` ausgeführt werden. Anschließend den vollständigen Befehl
mit **demselben** `$debertaOut` verwenden: abgeschlossene Einzel-Fits werden
nach Identitätsprüfung wiederverwendet. Bei geändertem Rezept, Datensatz,
Modell oder Runtime ist ein neuer Ausgabeordner erforderlich. Unvollständige
Fits gelten nicht als wiederverwendbare fertige Modelle.

Der Hybrid benötigt zusätzlich den vollständigen Qwen-Cache aus der
Qwen-Reproduktion oben. Erst nach vollständigem DeBERTa-Lauf einschließlich
`--pool-oof` ausführen; `$embeddingOut` bezeichnet den dort gewählten
Qwen-Ausgabeordner:

```powershell
$qwenCache = "$embeddingOut/embeddings.npz"
.\.venv\Scripts\python.exe -m semeval_framing.hybrid_experiment --config configs/november-2026-en.json --split $split --embeddings $qwenCache --deberta $debertaOut --output $hybridOut
```

Der Hybrid selbst läuft in der gepinnten CPU-Umgebung `.venv` und startet
kein weiteres DeBERTa-Training. `report.json` enthält nach vollständigem Lauf
die äußeren Vergleichswerte und Fallback-Anteile; `selection.json` enthält
die anschließend auf Trainings-OOF festgelegten Schwellen und die Regel.
Es entsteht damit keine Codabench-Abgabe. Das Ergebnis des dokumentierten
Laufs ist oben festgehalten: alle äußeren Folds sowie die Trainingspool-
Auswahl verwenden ausschließlich Qwen-RBF. Eine spätere neue Versuchsreihe
muss als eigener Vergleich mit eigener Auswahlentscheidung dokumentiert werden.

### Runde 2: eingefrorene NLI-Merkmale und CPU-Fusion

Die GPU-Umgebung aus dem vorherigen Abschnitt muss eingerichtet sein;
`$gpuPy` verweist weiterhin auf deren Python-Interpreter. Die übrigen
Variablen werden für diese Runde neu gesetzt. Die
gepinnten NLI-Dateien werden einmal heruntergeladen; die Feature-Erzeugung
selbst lädt ausschließlich lokal und trainiert keinen Transformer.

```powershell
git switch exp/robust-meta-december
$baselineRun = (Get-Content outputs/latest-run.txt -Raw).Trim()
$split = Join-Path $baselineRun 'split.json'
$nliRunId = Get-Date -Format 'yyyyMMdd-HHmmss'
$nliCache = 'outputs/deberta-nli-base-cache'
$nliOut = "outputs/nli-frame-features-$nliRunId"
$nliFusionOut = "outputs/nli-fusion-nested-$nliRunId"
$qwenCache = "$embeddingOut/embeddings.npz"

& $gpuPy -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id='MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli', revision='6f5cf0a2b59cabb106aca4c287eed12e357e90eb', local_dir=sys.argv[1], allow_patterns=['config.json', 'model.safetensors', 'spm.model', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json'])" $nliCache
& $gpuPy -m semeval_framing.nli_features --config configs/november-2026-en.json --model-cache $nliCache --hypotheses configs/frame-hypotheses-en.json --output $nliOut --batch-size 16 --max-length 384
.\.venv\Scripts\python.exe -m semeval_framing.nli_fusion_experiment --config configs/november-2026-en.json --split $split --embeddings $qwenCache --nli-features "$nliOut/features.npz" --output $nliFusionOut --threads 2
```

Auf dem Referenzrechner war `$gpuPy` gleich
`outputs/.deberta-venv/Scripts/python.exe`. `$qwenCache` muss zum verwendeten
Datensatz passen; bei vollständiger neuer
Reproduktion den zuvor erzeugten Qwen-NPZ verwenden. Modelle, Featurecaches,
Vorhersagen und die Protokolle unter `outputs` bleiben lokal. `report.json`
enthält die vollständige verschachtelte Auswertung; `selection.json` die
Auswahlwerte auf Trainings-OOF. Diese Befehle erstellen keine Submission.

## Lokale Ergebnisdateien und Abschlussstand

Alle Pfade in der Tabelle sind relativ zum Repository; die Dateien bleiben
lokal und werden nicht ins Git-Repository aufgenommen.

| Versuch/Prüfung | Ergebnisordner oder Datei |
| --- | --- |
| Alte Baseline, verschachtelt, ursprüngliche Umgebung | `outputs/baseline-nested-20261208/` |
| Alte Baseline, gepinnte Umgebung + Versionsvergleich | `outputs/baseline-nested-pinned-20261208/` |
| Meta + verschachtelte Basis-OOF | `outputs/meta-nested-20261208/` |
| Qwen-Embedding-Cache und Manifest | `outputs/qwen4b-20261208/` |
| Qwen-LR + Bootstrap gegen Baseline | `outputs/qwen4b-nested-20261208/` |
| Runde-1-Qwen-LR-Paket, eingereicht als ID 1312 | `outputs/qwen4b-lr-final-20261208/` |
| Offizielles Ergebnis und UI-Nachweis | `outputs/qwen4b-lr-final-20261208/codabench-result.json`, `codabench-1312.png` |
| Ausführlicher gesperrter LR-/Blend-Holdout-Vergleich | `outputs/selected-holdout-comparison-20261208.md` |
| Qwen-RBF + Bootstrap gegen Baseline und LR | `outputs/qwen4b-rbf-nested-20261208/` |
| Gesperrte RBF-Holdout-Auswertung | `outputs/qwen4b-rbf-holdout-20261208/` |
| Vorbereitete RBF-ZIP, nicht eingereicht | `outputs/qwen4b-rbf-final-20261208/` |
| Größenabhängiges LR-C | `outputs/qwen4b-scaled-lr-nested-20261208/` |
| Qwen-/MiniLM-Fusion + Migrationsprüfung | `outputs/fusion-nested-20261208/` |
| Keyed MiniLM-Cache | `outputs/minilm-keyed-20261208/` |
| Lokaler DeBERTa-Modellcache des Referenzlaufs | `outputs/deberta-v3-base-cache/` |
| DeBERTa-Rezept v3, vollständige Auswertung | `outputs/deberta-v3-base-nested-20261208-v3/` |
| Vollständiger DeBERTa-/Qwen-Hybrid | `outputs/deberta-qwen-hybrid-20261208/` |
| Vorab festgehaltene Runde-1-Auswahlregel | `outputs/final-selection-protocol-20261208.json` |
| Sechs-Verfahren-Vergleich, Identitätsaudit und Runde-1-Entscheidung | `outputs/final-family-comparison-20261208.json` |
| DeBERTa-GPU-Paketversionen des Referenzlaufs | `outputs/deberta-environment-20261208.txt` |
| Vorab festgehaltenes Runde-2-Protokoll | `outputs/round-two-protocol-20261208.json` |
| Abschließender gemeinsamer Vergleich beider Runden | `outputs/round-two-final-comparison-20261208.json` |
| Eingefrorener NLI-Modellcache | `outputs/deberta-nli-base-cache/` |
| NLI-Features, vollständiges Manifest und Textschlüssel | `outputs/nli-frame-features-20261208/` |
| Vollständiger Runde-2-Vergleich | `outputs/nli-fusion-nested-20261208/` |
| Identitätsprüfung des endgültigen Endpunkts | `outputs/nli-fusion-nested-20261208/round1_endpoint_equivalence.json` |

Beide lokalen Vergleichsrunden sind abgeschlossen. Die ausdrücklich angeordnete
Zwischenabgabe **1312** bestätigt offiziell **0,4155 Micro / 0,3806 Macro** und
**Platz 31 von 60** beim Abruf am 8. Dezember 2026 um 17:04 Uhr Europe/Berlin.
Die zweite Runde brachte keinen besseren Kandidaten; ihr endgültiger Endpunkt
ist identisch zur eingereichten Qwen-LR-Variante. Eine doppelte Einreichung
derselben ZIP wurde deshalb nicht vorgenommen. Top 5 und F1 ≥ 0,5 wurden
in diesen Versuchen nicht erreicht.

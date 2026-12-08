# Unabhängiger Claude-Code-Audit und lokale Gegenprüfungen

**8. Dezember 2026.** Claude Opus erhielt ausschließlich einen isolierten
Snapshot der 68 bereits öffentlich versionierten Repository-Dateien und den
[Audit-Auftrag](claude-independent-audit-brief.md). Die lokalen Rohdaten,
Vorhersagen, Modellgewichte und unversionierten Dateien waren nicht im
Snapshot. Claude arbeitete lesend im Plan-Modus. Seine Vorschläge wurden
anschließend lokal geprüft; Claudes eigene Aussagen sind keine Messwerte.

## Vorschlag 1: `None` durch Margin-Regel häufiger vorhersagen

Der bisherige verschachtelte Qwen-LR-Lauf sagt bei 1.038 Absätzen 154-mal
`None` voraus; Gold enthält 265 solche Absätze. Claude schlug einen
CPU-Decoder für die bereits gespeicherten Wahrscheinlichkeiten vor: `None`,
wenn keine Frame-Wahrscheinlichkeit ihre bisherige Schwelle um mindestens
`delta` übertrifft, sonst höchstens `k` Frames. `delta` aus
`{0, 0,025, ..., 0,2}` und `k` aus `{1, 2, 3, 14}` wurden jeweils auf den
inneren gruppengetrennten OOF-Vorhersagen ausgewählt und auf den äußeren Fold
angewandt. `delta=0, k=14` reproduzierte die Referenz exakt.

| Äußere Fold-Vorhersagen, gepoolt | Micro-F1 | Macro-F1 | `None`-Vorhersagen |
| --- | ---: | ---: | ---: |
| Bisheriges Qwen-LR | 0,3789 | 0,3346 | 154 |
| Margin-Decoder | 0,3836 | 0,3378 | 253 |

Der Micro-Gewinn beträgt nur **0,0047**. Das gepaarte 95-%-Perzentilintervall
eines 2.000-fachen Dokumentgruppen-Bootstraps für die Differenz ist
**[-0,0059; 0,0161]**. Die vorab gesetzte Grenze (+0,015 und positive
Intervalluntergrenze, Macro-Rückgang höchstens 0,02) wurde verfehlt. Keine
Codabench-Abgabe. Lokale Details liegen unter
`outputs/none-margin-pilot-20261208/`.

## Vorschlag 2: Dokumentkontext

Nach den Gegenbefunden schlug Claude vor, andere Absätze desselben Dokuments
als Kontext einzubauen. Sein eigener kurzer Vorfilter sagte für jeden Absatz
die Vereinigungsmenge der **Goldframes der anderen Absätze** desselben
Dokuments voraus. Auf dem Trainingspool erzielte diese hypothetische
Zuordnung **0,2738 Micro-F1 / 0,2524 Macro-F1**. Sie verfehlte Claudes
Stop-Grenze von 0,379; der nachfolgende Kontextmodell-Lauf wurde nicht
gestartet. Die Goldlabel-Vereinigung ist nur eine Diagnose für die
Gleichförmigkeit innerhalb eines Dokuments, **keine mathematische Obergrenze**
für ein Modell, das Text und Kontext gemeinsam nutzt.

Claude konnte einen früheren lokalen Versuch mit Titel- und Nachbarabsatz-
Embeddings nicht sehen, weil dessen Skript und Auswertung unter ignorierten
`outputs/` liegen. Dieser Vorversuch hatte auf dem gruppierten OOF-Lauf
keinen Gewinn gezeigt. Claudes Behauptung, Kontext sei im Projekt nie
ausprobiert worden, gilt daher nur für die öffentlich versionierten Dateien.

## Weitere geprüfte Vermutung

Die Hauptdaten nehmen den Absatztext aus der bereitgestellten Annotation,
Development nimmt Rohtextausschnitte. `read_gold` meldet jedoch nur **4
normalisierte Textabweichungen unter 1.036 Haupttrainingsabsätzen**. Ein
großer Effekt durch diesen Unterschied ist damit nicht belegt.

## Schluss für die nächste Runde

Keiner der beiden Claude-Vorschläge rechtfertigt eine weitere Codabench-
Abgabe. Die weiteren Fehler liegen wahrscheinlich stärker in der Zuordnung
konkreter Frames als in der bloßen Anzahl vorhergesagter Frames. Das ist
eine Hypothese, keine gemessene Verbesserung. Der offizielle Bestwert bleibt
Submission **1312: 0,4155 Micro-F1 / 0,3806 Macro-F1**.

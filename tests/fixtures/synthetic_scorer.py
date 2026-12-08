"""Tiny original scorer fixture for workflow tests without competition downloads.

This is not the organizer's implementation. Production runs still load the
configured official scorer. Here sklearn independently checks the matrix-score
implementation while the fixture checks TSV key coverage and label spelling.
"""

import csv

from semeval_framing.baseline_tfidf import official_style_metrics


def _read_csv_input_file(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, delimiter="\t"))


def correct_format(predictions, gold, labels):
    def keyed(rows):
        result = {}
        for row in rows:
            if len(row) < 3 or not row[0] or not set(row[3:]).issubset(labels):
                raise ValueError("Invalid fixture row")
            key = row[0], int(row[1]), int(row[2])
            if key in result or key[1] > key[2]:
                raise ValueError("Duplicate/invalid fixture span")
            result[key] = tuple(row[3:])
        return result
    try:
        predicted = keyed(predictions)
        return bool(predicted) and (gold is None or predicted.keys() == keyed(gold).keys())
    except (ValueError, TypeError):
        return False


def evaluate(predictions, gold, labels):
    predicted = {tuple(row[:3]): tuple(row[3:]) for row in predictions}
    metrics = official_style_metrics([tuple(row[3:]) for row in gold],
                                     [predicted[tuple(row[:3])] for row in gold])
    return metrics["macro_f1"], metrics["micro_f1"]

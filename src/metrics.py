"""Manual classification metrics; no sklearn dependency."""
from pathlib import Path
import csv
import json


def confusion_matrix(y_true, y_pred, num_classes):
    actual, predicted = list(y_true), list(y_pred)
    if num_classes < 1 or len(actual) != len(predicted):
        raise ValueError("Positive class count and equal-length labels are required.")
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for a, p in zip(actual, predicted):
        if a not in range(num_classes) or p not in range(num_classes):
            raise ValueError("Unexpected class ID.")
        matrix[int(a)][int(p)] += 1
    return matrix


def metrics_from_confusion(matrix):
    n = len(matrix)
    if not n or any(len(row) != n or any(v < 0 for v in row) for row in matrix):
        raise ValueError("Expected a nonnegative square confusion matrix.")
    rows = [sum(row) for row in matrix]
    cols = [sum(matrix[i][j] for i in range(n)) for j in range(n)]
    total = sum(rows)
    correct = sum(matrix[i][i] for i in range(n))
    per_class = []
    for i in range(n):
        tp = matrix[i][i]
        precision = tp / cols[i] if cols[i] else 0.0
        recall = tp / rows[i] if rows[i] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class_id": i, "support": rows[i], "predicted_count": cols[i],
                          "correct": tp, "precision": precision, "recall": recall, "f1": f1})
    acc = correct / total if total else 0.0
    # For single-label multiclass classification, micro F1 equals accuracy.
    summary = {"samples": total, "correct": correct, "accuracy": acc,
               "micro_f1": acc, "macro_f1": sum(row["f1"] for row in per_class) / n,
               "macro_precision": sum(row["precision"] for row in per_class) / n,
               "macro_recall": sum(row["recall"] for row in per_class) / n}
    return summary, per_class


def evaluate_predictions(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, num_classes)
    summary, per_class = metrics_from_confusion(cm)
    return summary, cm, per_class


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty result table.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

"""Checks for the reusable pipeline and the archived experiment evidence."""
import ast
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.config import TrainConfig, target_module_names
from src.data import prepare_splits, text_key, audit_dataset, read_raw
from src.metrics import evaluate_predictions, metrics_from_confusion
from src.visualization import plot_single_confusion

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class DataTests(unittest.TestCase):
    def setUp(self):
        def frame(rows):
            return pd.DataFrame([(text, "category", poet) for text, poet in rows], columns=["text","cat","poet"])
        self.raw = {
            "train": frame([("يكي", "A"), ("یکی", "A"), ("sample B", "B"), (None,"A")]),
            "val": frame([("یکی","A"), ("val A","A"), ("val B","B")]),
            "test": frame([("val A","A"), ("test B","B"), ("test A","A")]),
        }

    def test_normalization(self):
        self.assertEqual(text_key("  يكي\u200c  ديگر "), "یکی دیگر")

    def test_clean_splits(self):
        clean, labels = prepare_splits(self.raw, "clean")
        self.assertEqual(labels, ["A","B"])
        self.assertEqual([len(x) for x in clean.values()], [2,2,2])
        keys = [text_key(t) for frame in clean.values() for t in frame.text]
        self.assertEqual(len(keys), len(set(keys)))

    def test_historical_and_audit(self):
        hist, _ = prepare_splits(self.raw, "historical")
        self.assertEqual([len(x) for x in hist.values()], [3,3,3])
        split_rows, overlaps, class_rows, _ = audit_dataset(self.raw)
        self.assertEqual(split_rows[0]["missing_text"], 1)
        self.assertEqual(overlaps[0]["shared_unique_texts"], 1)
        self.assertEqual(len(class_rows), 6)

    def test_conflicting_label(self):
        self.raw["val"].loc[0,"poet"] = "B"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare_splits(self.raw)

    def test_unknown_test_label(self):
        self.raw["test"].loc[0,"poet"] = "C"
        with self.assertRaisesRegex(ValueError, "absent from train"):
            prepare_splits(self.raw)

    def test_csv_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split, frame in self.raw.items():
                frame.to_csv(Path(tmp) / f"{split.title()}.csv", index=False)
            result = read_raw(tmp)
            self.assertEqual(len(result["train"]),4)


class MetricTests(unittest.TestCase):
    def test_known_matrix(self):
        summary, matrix, classes = evaluate_predictions([0,0,1,1], [0,1,1,1], 2)
        self.assertEqual(matrix, [[1,1],[0,2]])
        self.assertAlmostEqual(summary["accuracy"],.75)
        self.assertAlmostEqual(summary["macro_f1"], (2/3 + .8)/2)
        self.assertEqual(classes[1]["support"],2)

    def test_zero_predictions(self):
        summary, rows = metrics_from_confusion([[2,0],[1,0]])
        self.assertEqual(rows[1]["precision"], 0)
        self.assertEqual(rows[1]["f1"], 0)
        self.assertEqual(summary["micro_f1"], summary["accuracy"])

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([0], [2], 2)

    def test_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            plot_single_confusion([[2,1],[0,3]], path)
            self.assertGreater(path.stat().st_size, 1000)


class ConfigurationTests(unittest.TestCase):
    def test_scope(self):
        names = ["h.0.attn.c_attn","h.0.attn.c_proj","h.0.mlp.c_proj","h.0.mlp.c_fc","lm_head"]
        self.assertEqual(target_module_names(names), names[:2])
        self.assertEqual(target_module_names(names, "original"), names[:3])

    def test_config(self):
        self.assertEqual(TrainConfig().validate().split_policy, "clean")
        with self.assertRaises(ValueError):
            TrainConfig(rank=0).validate()


class ArchiveTests(unittest.TestCase):
    def test_four_confusion_matrices(self):
        reported = pd.read_csv(RESULTS / "metrics.csv")
        counts = pd.read_csv(RESULTS / "confusion_matrices.csv")
        per_class = pd.read_csv(RESULTS / "class_metrics.csv")
        distribution = pd.read_csv(RESULTS / "class_distribution.csv")
        test_support = distribution.loc[distribution.split == "test"].sort_values("class_id").historical_count.tolist()
        self.assertEqual(len(reported),4)
        self.assertEqual(len(counts),1600)
        self.assertEqual(len(per_class),80)
        for (method, rank), group in counts.groupby(["method","rank"]):
            matrix = group.pivot(index="actual_id",columns="predicted_id",values="count").to_numpy().tolist()
            summary, classes = metrics_from_confusion(matrix)
            row = reported.loc[(reported.method == method) & (reported["rank"] == rank)].iloc[0]
            self.assertEqual(summary["samples"],2000)
            self.assertEqual(summary["correct"],row.test_correct)
            self.assertAlmostEqual(summary["accuracy"],row.test_accuracy, places=4)
            self.assertLessEqual(abs(summary["macro_f1"]-row.test_macro_f1),0.00005)
            self.assertEqual([r["support"] for r in classes], test_support)
            actual = per_class.loc[(per_class.method == method) & (per_class["rank"] == rank)].sort_values("class_id")
            for got, expected in zip(actual.f1, [r["f1"] for r in classes]):
                self.assertAlmostEqual(got,expected)

    def test_audit_and_history(self):
        audit = pd.read_csv(RESULTS / "dataset_audit.csv")
        self.assertEqual(audit.raw_rows.tolist(),[10000,5000,2000])
        self.assertEqual(audit.historical_rows.tolist(),[9997,5000,2000])
        self.assertEqual(audit.clean_rows.tolist(),[9976,4974,1983])
        history = pd.read_csv(RESULTS / "training_history.csv")
        self.assertEqual(len(history),20)
        for _, group in history.groupby(["method","rank"]):
            self.assertEqual(group.epoch.tolist(),[1,2,3,4,5])
            self.assertEqual(group.val_macro_f1.idxmax(),group.index[-1])

    def test_notebooks(self):
        files = sorted((ROOT/"notebooks").glob("*.ipynb"))
        self.assertEqual(len(files),4)
        for path in files:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(notebook["nbformat"],4)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]),filename=str(path))
                    self.assertFalse(cell["outputs"])


if __name__ == "__main__":
    unittest.main()

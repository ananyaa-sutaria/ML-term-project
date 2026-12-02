import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from experiment1_roc import macro_roc, model_curve


class MacroRocTests(unittest.TestCase):
    def test_auc_is_mean_of_one_vs_rest_aucs(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        scores = np.array([
            [0.8, 0.1, 0.3], [0.2, 0.5, 0.2],
            [0.5, 0.7, 0.2], [0.1, 0.4, 0.8],
            [0.3, 0.2, 0.5], [0.4, 0.3, 0.6],
        ])
        fpr, tpr, area = macro_roc(labels, scores, [0, 1, 2])
        expected = np.mean([
            roc_auc_score(labels == i, scores[:, i]) for i in range(3)
        ])
        self.assertAlmostEqual(area, expected)
        self.assertEqual(fpr[-1], 1)
        self.assertEqual(tpr[-1], 1)

    def test_rejects_missing_class_and_invalid_scores(self):
        with self.assertRaises(ValueError):
            macro_roc([0, 1], np.ones((2, 3)), [0, 1, 2])
        with self.assertRaises(ValueError):
            macro_roc([0, 1], [[0.1, float("nan")], [0.3, 0.4]], [0, 1])

    def test_rejects_predictions_that_differ_from_saved_run(self):
        class Model:
            def predict(self, features):
                return np.array([1, 0])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            np.savez(path, y_true=[0, 1], y_pred=[0, 1])
            with patch("experiment1_roc.joblib.load", return_value=Model()):
                with self.assertRaisesRegex(ValueError, "predictions do not match"):
                    model_curve("model.joblib", path, np.zeros((2, 1)), np.array([0, 1]), False)


if __name__ == "__main__":
    unittest.main()

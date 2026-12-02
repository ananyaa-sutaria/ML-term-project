import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

import data
import experiment1_cnn_features as experiment


class CNNFeatureTests(unittest.TestCase):
    def test_batch_preprocessing_and_input_validation(self):
        batches = []

        def extractor(batch, training):
            self.assertFalse(training)
            batches.append(batch.numpy())
            return tf.reduce_mean(batch, axis=(1, 2))

        images = np.zeros((3, 64, 64, 3), dtype=np.uint8)
        images[1] = 255
        features = experiment.extract_features(images, extractor, batch_size=2)
        self.assertEqual([len(batch) for batch in batches], [2, 1])
        np.testing.assert_allclose(features[0], -1)
        np.testing.assert_allclose(features[1], 1)
        for invalid in (images.astype(float), images[:0], images[:, :32]):
            with self.assertRaises(ValueError):
                experiment.extract_features(invalid, extractor)

    def test_run_uses_fixed_subset_and_keeps_outputs_separate(self):
        labels = {
            "train": np.tile(np.arange(3), 4),
            "val": np.arange(3),
            "test": np.arange(3),
        }
        manifests = {
            split: pd.DataFrame({
                "y": y, "subset10k": [True] * 6 + [False] * 6 if split == "train" else False,
                "path": [f"{i}.jpg" for i in range(len(y))],
                "lighting": "normal", "blur_flag": False, "confusable_hash": False,
            }) for split, y in labels.items()
        }

        def load_split(split, **kwargs):
            images = np.zeros((len(labels[split]), 64, 64, 3), dtype=np.uint8)
            images[:, 0, 0, 0] = labels[split]
            return images, labels[split]

        def extract(images, extractor, batch_size):
            return np.eye(3, dtype=np.float32)[images[:, 0, 0, 0]]

        def models(n_train):
            return {
                "logistic_regression": LogisticRegression(max_iter=1000),
                "random_forest": RandomForestClassifier(n_estimators=5, random_state=42),
                "linear_svm": LinearSVC(dual=False, random_state=42),
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rgb64.npy").touch()
            output = root / "results"
            with patch.object(data, "CACHE_DIR", root), \
                    patch.object(data, "load_manifest", side_effect=lambda split: manifests[split]), \
                    patch.object(data, "load_split", side_effect=load_split), \
                    patch.object(experiment, "extract_features", side_effect=extract), \
                    patch.object(experiment, "make_cnn_models", side_effect=models), \
                    patch.object(experiment.tf.keras.applications, "MobileNetV2"):
                result = experiment.run(output)
                self.assertEqual(len(result), 6)
                self.assertEqual(sorted(result["n_train"]), [6] * 3 + [12] * 3)
                self.assertEqual(len(pd.read_csv(output / "comparison.csv")), 6)
                self.assertTrue((output / "comparison.png").is_file())
                self.assertTrue((output / "cnn_features_linear_svm_full_test.json").is_file())
                with self.assertRaises(FileExistsError):
                    experiment.run(output)


if __name__ == "__main__":
    unittest.main()

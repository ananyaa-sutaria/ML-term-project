"""Recreate Experiment 1 test ROC curves from the saved fitted models."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve
from threadpoolctl import threadpool_limits

import data
from traditional_model import extract_features as extract_hog_features


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = (
    ("logistic_regression", "Logistic regression", "C0"),
    ("random_forest", "Random forest", "C1"),
    ("linear_svm", "Linear SVM", "C2"),
)


def macro_roc(labels, scores, classes):
    """Average one-vs-rest ROC curves, giving each class equal weight."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    classes = np.asarray(classes)
    if scores.shape != (len(labels), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite matrix with one column per class")
    if len(np.unique(classes)) != len(classes) or not np.array_equal(
        np.sort(np.unique(labels)), np.sort(classes)
    ):
        raise ValueError("test labels must contain every model class exactly by label")
    curves = []
    for index, label in enumerate(classes):
        fpr, tpr, _ = roc_curve(labels == label, scores[:, index], drop_intermediate=False)
        curves.append((fpr, tpr))
    grid = np.unique(np.concatenate([curve[0] for curve in curves]))
    fpr = np.repeat(grid, 2)
    interpolated = []
    for x, y in curves:
        left = np.searchsorted(x, grid, side="left")
        right = np.searchsorted(x, grid, side="right")
        values = np.repeat(np.interp(grid, x, y), 2)
        exact = left < right
        values[0::2][exact] = y[left[exact]]
        values[1::2][exact] = y[right[exact] - 1]
        interpolated.append(values)
    tpr = np.mean(interpolated, axis=0)
    return fpr, tpr, auc(fpr, tpr)


def model_curve(model_path, predictions_path, features, labels, traditional):
    model = joblib.load(model_path)
    if traditional:
        model = model.estimator
    with np.load(predictions_path) as saved:
        expected_labels, expected_predictions = saved["y_true"], saved["y_pred"]
    if not np.array_equal(labels, expected_labels):
        raise ValueError(f"test labels do not match {predictions_path}")
    with threadpool_limits(limits=1):
        predictions = model.predict(features)
        if not np.array_equal(predictions, expected_predictions):
            raise ValueError(f"model predictions do not match {predictions_path}")
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(features)
        else:
            scores = model.decision_function(features)
    return macro_roc(labels, scores, model.classes_)


def save_figure(features, labels, traditional):
    directory = RESULTS / ("experiment1" if traditional else "experiment1_cnn_features_sgd")
    title = "HOG + color features" if traditional else "Frozen MobileNetV2 features"
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, display, color in MODELS:
        for size, style in (("10k", "--"), ("full", "-")):
            run = f"experiment1_{name}_{size}" if traditional else f"cnn_features_{name}_{size}"
            model_dir = RESULTS if traditional else directory
            fpr, tpr, area = model_curve(
                model_dir / f"{run}_model.joblib",
                model_dir / f"{run}_test_predictions.npz",
                features, labels, traditional,
            )
            ax.plot(fpr, tpr, color=color, linestyle=style,
                    label=f"{display} ({size}): AUC {area:.3f}")
            print(f"{title} - {display} ({size}): macro AUC {area:.4f}", flush=True)
    ax.plot([0, 1], [0, 1], color="0.5", linestyle=":", label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate",
           ylabel="True positive rate", title=f"Experiment 1 test ROC: {title}\n"
           "Macro-average, one-vs-rest (29 classes)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(directory / "roc_auc.png", dpi=150)
    plt.close(fig)


def main():
    images, labels = data.load_split("test", size=64, color=True, dtype="uint8")
    print("Extracting HOG and color features...", flush=True)
    hog_features = extract_hog_features(images)
    save_figure(hog_features, labels, traditional=True)
    del hog_features

    import tensorflow as tf
    from experiment1_cnn_features import extract_features as extract_cnn_features

    print("Extracting MobileNetV2 features...", flush=True)
    with tf.device("/CPU:0"):
        extractor = tf.keras.applications.MobileNetV2(
            input_shape=(64, 64, 3), include_top=False, pooling="avg", weights="imagenet"
        )
        extractor.trainable = False
        cnn_features = extract_cnn_features(images, extractor)
    save_figure(cnn_features, labels, traditional=False)


if __name__ == "__main__":
    main()

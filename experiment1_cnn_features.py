"""Repeat Experiment 1 with frozen ImageNet MobileNetV2 features."""

import argparse
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import tensorflow as tf
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import data
import evaluate
from experiment1 import make_models, save_error_analysis


def make_cnn_models(n_train):
    models = make_models()
    models["linear_svm"] = make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="squared_hinge", alpha=1 / n_train, max_iter=1000,
                      random_state=data.SEED),
    )
    return models


def extract_features(images, extractor, batch_size=128):
    """Extract pooled MobileNetV2 features from already-preprocessed RGB images."""
    if images.ndim != 4 or images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8:
        raise ValueError("images must be uint8 RGB with shape (N, 64, 64, 3)")
    if not len(images) or batch_size < 1:
        raise ValueError("images must not be empty and batch_size must be positive")
    batches = []
    for start in range(0, len(images), batch_size):
        batch = tf.convert_to_tensor(images[start:start + batch_size], dtype=tf.float32)
        batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
        batches.append(extractor(batch, training=False).numpy())
    return np.concatenate(batches).astype(np.float32, copy=False)


def validate_inputs(output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    cache = data.CACHE_DIR / f"rgb{data.CACHE_SIZE}.npy"
    if not cache.is_file() and not data.TRAIN_DIR.is_dir():
        raise FileNotFoundError(
            f"No image cache at {cache} or raw training images at {data.TRAIN_DIR}; "
            "set ASL_CACHE_DIR or ASL_DATA_DIR."
        )
    if not cache.is_file() and not np.array_equal(
        data.list_images()["path"].to_numpy(), data.load_manifest()["path"].to_numpy()
    ):
        raise ValueError("raw image paths do not match the manifest")


def load_all_features(extractor, batch_size):
    features, labels, timing = {}, {}, {}
    test_images = None
    for split in ("train", "val", "test"):
        start = time.perf_counter()
        images, labels[split] = data.load_split(split, size=64, color=True, dtype="uint8")
        load_seconds = time.perf_counter() - start
        manifest = data.load_manifest(split)
        if not np.array_equal(manifest["y"].to_numpy(), labels[split]):
            raise ValueError(f"{split} labels do not match the manifest")
        if split == "test":
            indices = np.linspace(0, len(images) - 1, min(200, len(images)), dtype=int)
            test_images = images[indices]
        start = time.perf_counter()
        with tf.device("/CPU:0"):
            features[split] = extract_features(images, extractor, batch_size)
        timing[split] = {
            "n_samples": len(images), "load_seconds": load_seconds,
            "feature_extraction_seconds": time.perf_counter() - start,
        }
        print(f"{split}: extracted {features[split].shape} in "
              f"{timing[split]['feature_extraction_seconds']:.1f}s", flush=True)
        del images
    return features, labels, timing, test_images


def run(output_dir, batch_size=128):
    output_dir = Path(output_dir)
    validate_inputs(output_dir)
    tf.keras.utils.set_random_seed(data.SEED)
    with tf.device("/CPU:0"):
        extractor = tf.keras.applications.MobileNetV2(
            input_shape=(64, 64, 3), include_top=False, pooling="avg", weights="imagenet"
        )
    extractor.trainable = False

    features, labels, timing, test_images = load_all_features(extractor, batch_size)

    train_manifest = data.load_manifest("train")
    test_manifest = data.load_manifest("test").reset_index(drop=True)
    subset_mask = train_manifest["subset10k"].to_numpy(dtype=bool)
    if len(subset_mask) != len(labels["train"]) or not subset_mask.any():
        raise ValueError("10k subset does not match the training features")
    output_dir.mkdir(parents=True)
    rows = []
    for size, mask in (("10k", subset_mask), ("full", slice(None))):
        x_train, y_train = features["train"][mask], labels["train"][mask]
        for name, model in make_cnn_models(len(y_train)).items():
            run_id = f"cnn_features_{name}_{size}"
            print(f"Training {run_id} ({len(y_train)} images)...", flush=True)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                warnings.simplefilter("always")
                model.fit(x_train, y_train)
            train_time = time.perf_counter() - start
            fit_warnings = [str(w.message) for w in caught]
            for warning in fit_warnings:
                print(f"Training warning: {warning}", flush=True)
            settings = {
                "model": name, "training_size": size, "n_train": len(y_train),
                "seed": data.SEED, "features": "frozen ImageNet MobileNetV2, "
                "64x64 RGB, global average pooled (1280 features)",
                "estimator": repr(model), "tensorflow_version": tf.__version__,
                "scikit_learn_version": sklearn.__version__, "data_timing": timing,
                "fit_warnings": fit_warnings, "inference_device": "CPU",
                "inference_batch_size": 1,
                "inference_scope": "64x64 RGB CNN feature extraction and classifier prediction; "
                "excludes image loading and resizing",
            }
            joblib.dump(model, output_dir / f"{run_id}_model.joblib", compress=3)

            def predict_one(image, estimator=model):
                with tf.device("/CPU:0"):
                    image_features = extract_features(image[None, ...], extractor, batch_size=1)
                return estimator.predict(image_features)

            reports = {}
            for split in ("val", "test"):
                with threadpool_limits(limits=1):
                    predictions = model.predict(features[split])
                kwargs = {"predict_one": predict_one, "timing_inputs": test_images} if split == "test" else {}
                with threadpool_limits(limits=1):
                    reports[split] = evaluate.evaluate(
                        labels[split], predictions, name=f"{run_id}_{split}",
                        settings=settings, train_time_s=train_time, split=split,
                        results_dir=output_dir, **kwargs
                    )
                if split == "test":
                    save_error_analysis(output_dir, run_id, test_manifest, labels[split],
                                        predictions, reports[split])
            result = reports["test"]
            rows.append({
                "model": name, "training_size": size, "n_train": len(y_train),
                "val_accuracy": reports["val"]["accuracy"], "test_accuracy": result["accuracy"],
                "test_macro_precision": result["macro_precision"],
                "test_macro_recall": result["macro_recall"], "test_macro_f1": result["macro_f1"],
                "train_time_s": train_time,
                "inference_ms": result["inference_ms_per_image"]["mean"],
            })
            pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False)
            print(f"{run_id}: validation={reports['val']['accuracy']:.4f}, "
                  f"test={result['accuracy']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    labels = table["model"] + "\n" + table["training_size"]
    positions = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for offset, (column, label) in enumerate((
        ("test_accuracy", "Accuracy"),
        ("test_macro_precision", "Macro precision"),
        ("test_macro_recall", "Macro recall"),
        ("test_macro_f1", "Macro F1"),
    )):
        axes[0].bar(
            positions + (offset - 1.5) * 0.2,
            table[column],
            width=0.2,
            label=label,
        )
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Test metrics")
    axes[0].legend()
    for ax, column, title in zip(
        axes[1:],
        ("train_time_s", "inference_ms"),
        ("Training time (seconds)", "CPU batch-1 inference (ms/image)"),
    ):
        ax.bar(labels, table[column])
        ax.set_title(title)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=150)
    plt.close(fig)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=evaluate.RESULTS_DIR / "experiment1_cnn_features_sgd")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    run(args.output_dir, args.batch_size)

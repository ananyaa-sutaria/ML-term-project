# Sign Language Detector

Intro to ML final project. This project compares image classification approaches on the color [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) dataset (87,000 images, 29 classes): traditional machine learning, custom CNNs, and transfer learning using ResNet18, MobileNetV3 Small, and YOLO11n-cls. Models are evaluated using fixed dataset splits and personal ASL photos, with a live webcam demonstration using the selected YOLO model.

Team: Ananyaa Sutaria, Amanda Tantalean, Divya Verma, Nancy Vutuan, Allison Tivvis

## Team rules (short version)
- **One split.** `processed/asl_alphabet_manifest.csv` (owned by Role 1). Train on `train`, tune on `val`, report on `test`.
- **Fixed class order.** `data.CLASSES`: A to Z, then `del`, `nothing`, `space`.
- **One loader.** `from data import load_split` (below). **One seed:** `SEED = 42`.
- Results go to `results/<experiment_name>.json`; every final model exposes `predict(rgb_image) -> (letter, confidence)`.

## Getting the data
Raw images stay out of git (1.2 GB). Download once, outside OneDrive:

```bash
kaggle datasets download -d grassknoted/asl-alphabet -p ~/ml-data/asl-alphabet --unzip
```

Use another location (for example a shared Drive folder on Colab) with the `ASL_DATA_DIR` environment variable,
and `ASL_CACHE_DIR` for the cache the loader builds on first use (about 1 GB).
On Colab, keep the dataset archive in the team's shared Google Drive folder and point
`ASL_DATA_DIR` at its extracted image folder; do not download the archive again for each session.

```bash
python -m venv ~/ml-venv && source ~/ml-venv/bin/activate
pip install -r requirements.txt
```

## Using the shared loader

```python
from data import load_split, class_names, augment, augment_copies, load_real_world, CLASSES

X_train, y_train = load_split("train", size=64, color=True)      # float32 in [0, 1], shape (N, 64, 64, 3)
X_val, y_val = load_split("val")
X_test, y_test = load_split("test")

load_split("train", subset="10k")        # 10,005 training images (val/test unchanged): full vs small data
load_split("val", subset="10class")      # only A, B, E, L, M, N, S, V, W, Y with labels 0-9; class_names("10class")
load_split("train", size=224, subset="10k", dtype="uint8")  # sizes above 64 are decoded from the JPEGs
load_split("train", size=28, color=False)                    # grey, shape (N, 28, 28, 1)

X_aug = augment(X_train)                 # training images only; rotate, zoom, shift, brightness, contrast
X_real, y_real = load_real_world()       # photos taken by the team (webcam-style test set)
```

Use another location (for example a shared Drive folder on Colab) with the `ASL_DATA_DIR` environment variable,
and `ASL_CACHE_DIR` for the cache the loader builds on first use (about 1 GB).

```bash
python -m venv ~/ml-venv && source ~/ml-venv/bin/activate
pip install -r requirements.txt
```

## Using the shared loader

```python
from data import load_split, class_names, augment, augment_copies, load_real_world, CLASSES

X_train, y_train = load_split("train", size=64, color=True)      # float32 in [0, 1], shape (N, 64, 64, 3)
X_val, y_val = load_split("val")
X_test, y_test = load_split("test")

load_split("train", subset="10k")        # 10,005 training images (val/test unchanged): full vs small data
load_split("val", subset="10class")      # only A, B, E, L, M, N, S, V, W, Y with labels 0-9; class_names("10class")
load_split("train", size=224, subset="10k", dtype="uint8")  # sizes above 64 are decoded from the JPEGs
load_split("train", size=28, color=False)                    # grey, shape (N, 28, 28, 1)

X_aug = augment(X_train)                 # training images only; rotate, zoom, shift, brightness, contrast
X_real, y_real = load_real_world()       # photos taken by the team (webcam-style test set)
```

## Notebooks and Demonstration

| File | Role | What |
|---|---|---|
| `01_data.ipynb` | 1 | Data exploration, leakage prevention, cleaning, augmentation, and dataset splits |
| `02_traditional_ml.ipynb` | 2 | Traditional ML features, models, scoring, comparison, and error analysis |
| `03_cnn.ipynb` | 3 | Custom CNN architectures, data variations, model evaluation, and training curves |
| `04_transfer.ipynb` | 4 | ResNet18, MobileNetV3 Small, YOLO11n, fine-tuning, and real-world testing |
| `webcam.py` | 5 | Live ASL recognition using the trained YOLO classification model |
| `final_submission.ipynb` | Combined | Data analysis and traditional ML and CNN experiment comparisons |

## What is in the data work (Role 1)
- **The old random split leaked.** Images are consecutive video frames, so near-identical frames sat in both train and test; a
  1-nearest-neighbour lookup on raw pixels scored 99.7%. The new split cuts each letter into 150-frame blocks, gives every
  split blocks from each lighting condition (dim / normal / bright), and drops 25 frames at every boundary. The same lookup now scores about 45%.
- **Split sizes:** train 54,900 / val 9,225 / test 8,875, with 14,000 buffer frames unused.
- **Blue border:** every original has a 1-3 px blue line on its edges. The loader trims 4 px per side (200 to 192) before resizing.
- **Cleaning:** no unreadable files, no exact duplicates, no empty-frame mislabels. Dark and blurry frames are a real dim recording session,
  so they are flagged (`blur_flag`) and kept; use brightness augmentation.
- **Caveat:** all images show the same hand and room, so test scores will look better than a live webcam. Add photos to the real-world
  test set: `data.ingest_real_world("folder_with_one_subfolder_per_letter", person="yourname")` (JPG/PNG; convert iPhone HEIC first).
- **YOLO classification layout:** `data.make_yolo_folders()` writes `~/ml-data/asl-yolo-cls/{train,val,test}/<letter>/`.
## Notebooks
| File | Role | What |
|---|---|---|
| `01_data.ipynb` | 1 | Exploration, the leak, the new split, cleaning, augmentation, subsets |
| `02_traditional_ml.ipynb` | 2 | Traditional ML features, models, scoring, comparison, and error analysis |
| `03_cnn.ipynb` | 3 | (to come) |
| `04_transfer.ipynb` | 4 | (to come) |
| `05_webcam/` | 5 | (to come) |

## What is in the data work (Role 1)
- **The old random split leaked.** Images are consecutive video frames, so near-identical frames sat in both train and test; a
  1-nearest-neighbour lookup on raw pixels scored 99.7%. The new split cuts each letter into 150-frame blocks, gives every
  split blocks from each lighting condition (dim / normal / bright), and drops 25 frames at every boundary. The same lookup now scores about 45%.
- **Split sizes:** train 54,900 / val 9,225 / test 8,875, with 14,000 buffer frames unused.
- **Blue border:** every original has a 1-3 px blue line on its edges. The loader trims 4 px per side (200 to 192) before resizing.
- **Cleaning:** no unreadable files, no exact duplicates, no empty-frame mislabels. Dark and blurry frames are a real dim recording session,
  so they are flagged (`blur_flag`) and kept; use brightness augmentation.
- **Caveat:** all images show the same hand and room, so test scores will look better than a live webcam. Add photos to the real-world
  test set: `data.ingest_real_world("folder_with_one_subfolder_per_letter", person="yourname")` (JPG/PNG; convert iPhone HEIC first).
- **YOLO classification layout:** `data.make_yolo_folders()` writes `~/ml-data/asl-yolo-cls/{train,val,test}/<letter>/`.

## Experiment 1: Traditional ML

After downloading the dataset and installing `requirements.txt`, run:

```bash
python experiment1.py
```

The script loads the project's fixed splits at 64x64 and extracts grayscale HOG
(9 orientations, 16x16 cells, 2x2 blocks) and eight-bin normalized RGB histograms.
It trains logistic regression, a random forest, and a linear SVM on the full training
set and the manifest's 10,005-image training subset. Both use the same validation
and test sets. The linear models fit their scalers on training features only.
Settings are fixed, not tuned: use validation results for future tuning, not test.

All models use `evaluate.py` to save validation and test JSON reports and prediction
arrays under `results/`. Reports include accuracy, macro and weighted precision,
recall and F1, per-class scores, confusion matrices, training time and warnings.
For test inference timing, 200 images spaced across the test manifest are timed
one at a time on CPU, including feature extraction and prediction but excluding image
loading and resizing. Mean, median and 95th-percentile latency are reported. This
timing is not end-to-end webcam latency. Loading and feature extraction times are
also recorded separately; training features are extracted once for the full set and
reused for the 10k subset.

`results/experiment1/` contains the comparison chart and table, normalized confusion
plots, ranked confusion pairs, prediction paths and error rates by lighting and quality
flags. `results/experiment_log.csv` is the shared run log; its rows are assembled from
the saved evaluation JSON reports. Each run also saves a model artifact exposing
`predict(rgb_image) -> (letter, confidence)`. The wrapper accepts one 64x64 `uint8`
RGB image from the shared preprocessing; SVM confidence is a softmax of decision scores
and is not calibrated. To export wrappers for an existing run without rewriting its
reports, use `python experiment1.py --export-models`.
The dataset has one signer and room, so test scores do not establish webcam performance.
Existing output is not overwritten; use `--results-dir` to choose a new location.
The full run may take substantial time and memory.
The image cache is built in bounded batches and is replaced only after a successful build.
See the completed run's [error analysis](results/experiment1/error_analysis.md).

To rebuild the manifest: `python make_manifest.py` (runs the leak checks and fails if the split is not clean).

### Experiment 1 with pretrained CNN features

Run `python experiment1_cnn_features.py` to repeat the six classifier/size combinations
using frozen ImageNet MobileNetV2 features instead of HOG and color histograms. The
same 64x64 images and manifest splits are used; the 1,280 pooled features are extracted
once per split. Logistic regression and random forest retain the original settings.
For speed, the linear SVM is approximated with an SGD squared-hinge classifier rather
than the baseline's exact LinearSVC solver; its regularization is set to `1 / n_train`.
It is a different optimizer, so the comparison changes both features and SVM fitting.
ImageNet weights are downloaded on first use. The output directory
defaults to `results/experiment1_cnn_features_sgd/` and must not already exist; select a
different directory with `--output-dir`. Reports and `comparison.csv` contain validation
and test metrics, classifier training time, and batch-one CPU inference time including
CNN extraction. Extraction time is recorded separately in the reports. The saved
joblib files contain classifiers that accept CNN feature vectors, not image wrappers.
The comparison in `final_submission.ipynb` joins these results to the HOG baseline.

To regenerate the two Experiment 1 ROC figures, run `python experiment1_roc.py`.
This requires the fixed test images, saved models and test prediction arrays, and the
MobileNetV2 ImageNet weights. It checks reconstructed test labels and predictions
against the saved runs before plotting. Each figure overlays all three models and both
training sizes; curves and AUC are macro-averaged one-vs-rest across the 29 classes.
Logistic regression and random forest use class probabilities; SVMs use decision scores.
The HOG models were saved with scikit-learn 1.6.1 and the CNN-feature models with 1.9.0;
loading models across versions is unsupported by scikit-learn, even if predictions match.


## Experiment 2: CNN and Transfer Learning

After downloading the dataset and installing `requirements.txt`, run:

```bash
python experiment2.py
```

The script compares two custom CNN architectures trained from scratch and a pretrained MobileNetV2 with a frozen ImageNet backbone. All models use the project's fixed manifest splits, random seed 42, Adam optimizer, sparse categorical cross-entropy, batch size 32, and 10 training epochs.

Seven configurations are evaluated:

- Simple CNN (64x64 RGB)
- Complex CNN (64x64 RGB)
- Complex CNN with training data augmentation
- Complex CNN with grayscale images
- Complex CNN with reduced resolution (32x32 RGB)
- Complex CNN with a 10-class subset
- Pretrained MobileNetV2 (64x64 RGB)

The complex CNN serves as the baseline for the data variation experiments. Augmentation is applied only to the training set. The 10-class configuration is treated as a separate classification task.

All models use `evaluate.py` to save validation and test JSON reports and prediction arrays under `results/`. Reports include accuracy, macro and weighted precision, recall and F1, per-class scores, confusion matrices, training time, and CPU inference latency. Inference timing uses 200 individual test images with a batch size of one.

Training histories, training curves, confusion matrices, and the comparison table are saved under `results/experiment2/`. Experimental results are also recorded in the shared `results/experiment_log.csv`.

The best configuration, selected by final validation accuracy, is the complex CNN with 64x64 RGB images and no augmentation. It achieves 88.89% validation accuracy, 86.78% test accuracy, and 86.54% test macro F1.

Trained models are saved as `.keras` files under `results/`. The selected model is:

`results/experiment2_complex_cnn_rgb64_model.keras`

The `CNNASLModel` wrapper in `cnn_model.py` provides the shared `predict(rgb_image)` interface, returning the predicted letter and confidence for a preprocessed 64x64 RGB image.

See `03_cnn.ipynb` for experimental methodology, model comparisons, training curves, confusion analysis, and limitations. The notebook reads saved results without retraining the models.

To reproduce the experiments without overwriting existing results, run:

```bash
python experiment2.py --results-dir results/experiment2_rerun
```

To run an individual configuration, use:

```bash
python experiment2.py --experiment complex_cnn_rgb64 --results-dir results/experiment2_rerun
```
## Experiment 3: Transfer Learning

See `04_transfer.ipynb` for model training, fine-tuning, evaluation, and real-world testing. Experiments were conducted using Google Colab with a Tesla T4 GPU.

Three pretrained architectures are evaluated:

- ResNet18
- MobileNetV3 Small
- YOLO11n-cls

### ResNet18 and MobileNetV3 Small

Both models use pretrained ImageNet weights with the final classification layer replaced for the 29 ASL classes. Images are resized to 224x224 and normalized using ImageNet statistics.

Training is divided into two stages:

- Baseline: freeze the pretrained layers and train the final classification layer for 5 epochs using Adam with a learning rate of 0.001.
- Fine-tuning: unfreeze Layer 4 of ResNet18 or the last three feature blocks of MobileNetV3 Small, along with the classification layers, and train for 5 additional epochs with a learning rate of 0.0001.

Both models use cross-entropy loss.

| Model | Baseline Validation | Fine-Tuned Validation | Test Accuracy | Test F1 |
|---|---:|---:|---:|---:|
| ResNet18 | 76.81% | 95.46% | 93.05% | 92.96% |
| MobileNetV3 Small | 81.00% | 92.85% | 93.16% | 93.10% |

Fine-tuning improves validation accuracy for both models. MobileNetV3 Small achieves slightly higher test accuracy while requiring fewer parameters and less storage.

ResNet18 reaches 100% training accuracy after fine-tuning, suggesting potential overfitting.

### Data Augmentation and Real-World Testing

The models are evaluated on 52 usable personal ASL photos collected by team members to measure generalization beyond the Kaggle dataset.

Several preprocessing methods are compared:

- Original resizing
- Resizing with padding
- Resizing with center cropping
- Horizontal flipping with padding

| Preprocessing | ResNet18 | MobileNetV3 Small |
|---|---:|---:|
| Original | 13.46% | 30.77% |
| Padded | 21.15% | 30.77% |
| Resize + center crop | 13.46% | 19.23% |
| Flipped + padded | 21.15% | 26.92% |

An additional MobileNetV3 Small model is trained using data augmentation.

| Model | Validation Accuracy | Test Accuracy | Personal Photo Accuracy |
|---|---:|---:|---:|
| Original MobileNetV3 | 92.85% | 93.16% | 30.77% |
| Augmented MobileNetV3 | 91.38% | 90.94% | 28.85% |

The tested augmentation strategy does not improve generalization. Despite high accuracy on the Kaggle test set, both architectures struggle with unfamiliar signers, backgrounds, and lighting conditions.

### YOLO Classification

YOLO11n-cls is evaluated using both the 10,005-image training subset and the full 54,900-image training set. Both experiments use the same validation and test splits.

Training settings:

- Image size: 224x224
- Epochs: 10
- Batch size: 32
- Random seed: 42
- Horizontal flipping disabled

YOLO achieves the highest Kaggle test accuracy among the evaluated architectures. Additional experiments investigate image padding and MediaPipe hand detection and cropping for real-world photos.

The selected YOLO model is saved as `yolo_original_best.pt` and used in the live webcam demonstration.

## Live Webcam Demonstration

The webcam demonstration uses OpenCV, MediaPipe, and the trained YOLO11n classification model to recognize ASL hand signs.

Required files:

- `webcam.py`
- `yolo_original_best.pt`
- `hand_landmarker.task`

Install the additional dependencies:

```bash
pip install ultralytics opencv-python mediapipe
```

Run the demonstration:

```bash
python webcam.py
```

Press `q` to exit the webcam.

## Limitations and Future Work

- The Kaggle dataset contains limited variation in signers and backgrounds.
- High dataset accuracy does not necessarily translate to high webcam accuracy.
- Increasing validation loss in some CNN experiments suggests overfitting.
- Additional regularization, early stopping, and hyperparameter tuning could improve generalization.
- A larger and more diverse real-world dataset is needed to evaluate performance across different users and environments.
- Static image classification does not fully capture dynamic ASL letters such as J and Z.
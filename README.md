# Facial Expression Recognition: leak-free CNN + real-time webcam demo

[![tests](https://github.com/SwAsTiK6937/Facial-Expression-Detection-using-CNN/actions/workflows/tests.yml/badge.svg)](https://github.com/SwAsTiK6937/Facial-Expression-Detection-using-CNN/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10–3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-5C3EE8?logo=opencv&logoColor=white)

> **The baseline claimed 81% accuracy, but 62% of its test images were copies of training images.
> I found the leak, rebuilt the evaluation on clean splits, and shipped a real-time webcam demo that reports honest numbers.**

<!-- DEMO GIF: record with `python webcam_test.py --output demo.mp4`, convert with
     ffmpeg -i demo.mp4 -vf "fps=12,scale=640:-1" -loop 0 docs/demo.gif
     then replace the confusion-matrix image below with: ![Demo](docs/demo.gif) -->
<p align="center"><img src="models/v1/confusion_matrix.png" width="640" alt="Normalised confusion matrix on the FER2013 PrivateTest set"></p>

## At a glance

| | Baseline (original protocol) | This project |
|---|---|---|
| Test set | random 10% of oversampled data | official FER2013 PrivateTest (3,589 images) |
| Train/test overlap | **~62%** of test images seen in training | **none** |
| Test accuracy | 81.3% (inflated) | **56.0%** (57.6% with class-prior correction) |
| Macro-F1 | 0.81 (inflated) | **0.496** (0.520 with correction) |

For scale: human accuracy on FER2013 is reported at about 65 ± 5%, and the best published single models reach the mid-70s.

## Key features

- **Leak detection.** Exact-duplicate hashing shows which test images also appear in training. 100% of *disgust* test images were copies, which explains the baseline's 0.99 precision on the hardest class.
- **Leak-free training.** Official splits (Training / PublicTest / PrivateTest), duplicates removed from training, class-weighted loss instead of oversampling, augmentation, early stopping.
- **Real-time demo.** YuNet face detection (Haar cascade as fallback), batched inference, per-face temporal smoothing, a confidence sidebar and FPS. It also runs on `--video` or `--image` input when there's no webcam.
- **Regression tests in CI.** `pytest` recreates the leak on synthetic data and checks that the leak-free split has zero overlap, on every push.
- **One-click Windows setup.** `run_demo.bat` creates the environment and launches the demo.

## Tech stack

**Model:** TensorFlow / Keras CNN (FER2013, 48×48 grayscale, 7 classes) · **Vision:** OpenCV, YuNet ONNX face detector · **Evaluation:** scikit-learn, pandas · **Training:** Google Colab (T4 GPU) · **Testing:** pytest, GitHub Actions

## Setup

**Requirements:** Python 3.10–3.13 (TensorFlow has no build for 3.14 yet) and a webcam (optional).

```bash
git clone https://github.com/SwAsTiK6937/Facial-Expression-Detection-using-CNN.git
cd Facial-Expression-Detection-using-CNN
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python webcam_test.py                                  # q / Esc quit · p pause · s screenshot
```

**Windows shortcut:** double-click `run_demo.bat`. The first run installs everything (about 5–10 minutes).

**Useful flags:** `--camera 1` · `--video clip.mp4` · `--image face.jpg` · `--output out.mp4` · `--detector haar` · `--smooth 0`

**Evaluate:** `python evaluate.py --csv data/fer2013/fer2013.csv` writes a report, metrics JSON and confusion matrix to `results/evaluation/`.

**Retrain (Colab, about 15–25 minutes):** open `notebooks/train_fer_colab.ipynb` with a T4 GPU, set `CSV_PATH` to your `fer2013.csv`, then run all cells. Put the `fer_model.keras` it produces in `models/v1/`.

**Tests:** `pip install pytest && pytest -q`

## Roadmap

- [ ] Record the demo GIF and add it above
- [ ] Publish PrivateTest results for the VGG-style `improved` network (notebook section 6)
- [ ] Catch *near*-duplicates (perceptual hashing), not just exact copies
- [ ] Cross-dataset check on RAF-DB to measure generalisation beyond FER2013
- [ ] Export to ONNX / TFLite and host a browser demo (Hugging Face Space)

<details>
<summary><b>What I changed from the baseline (full details)</b></summary>

### Evaluation
The baseline duplicated minority-class images across the *whole* dataset and only then split it into train and test, so copies landed on both sides. Recreating that protocol shows about 62% of test rows have an exact copy in training: 100% for *disgust* (547 images duplicated about 16×) and 0% for *happy* (never duplicated). The reported 81.3% measures memorisation. The original `fer.h5` even scores 89% on PrivateTest, because it was trained on those images.

### Demo fixes (`webcam_test.py`)
| Problem in the original | Fix |
|---|---|
| Keras 2.12 JSON can't be loaded by Keras 3 | architecture defined in code (`fer_model.py`) |
| `cv2.destroyAllWindows` missing `()` | fixed, with cleanup in `finally` |
| Face crop had width and height swapped | `[y:y+h, x:x+w]` |
| Infinite loop with no camera | clear error, exits after repeated read failures |
| `model.predict()` per face per frame | one batched call per frame |
| Labels flicker | per-face temporal smoothing |
| Haar misses tilted faces | YuNet CNN detector, Haar as fallback |
| Non-square boxes squashed to 48×48 | square boxes around the face centre |

### Documentation corrections
The baseline README said the dense layer had 200 units (the code uses 250) and reported 81.39% (the notebook shows 81.31%).

</details>

## Project structure
```
├── webcam_test.py      real-time demo
├── fer_model.py        model definition + version-independent loading
├── evaluate.py         full evaluation report
├── data_checks.py      leakage checks + leak-free split
├── tests/              pytest suite (runs in CI)
├── models/v1/          leak-free model, metrics, plots
├── models/baseline/    original fer.h5 (leaky, fallback only)
├── models/detectors/   YuNet (OpenCV Zoo, MIT) + Haar cascade
├── notebooks/          Colab training notebook + original baseline notebook
└── run_demo.bat        one-click Windows launcher
```

*Built on [shivamsingh96/Facial-Expression-Detection-using-CNN](https://github.com/shivamsingh96/Facial-Expression-Detection-using-CNN). The evaluation, demo and tests are my rework.*

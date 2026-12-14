# Lab # 13: ML × AR — Gesture Recognition

- **Course:** Machine Learning (Practical) [AI-3202]
- **Department:** Artificial Intelligence, Dawood University of Engineering & Technology, Karachi

## Objective

To understand how Machine Learning classifiers recognize hand gestures from 21-keypoint hand landmark coordinates and trigger real-time Augmented Reality (AR) overlays and menu actions (`Open`, `Close`, and `Pointer`).

## Abstract

Controller-free hand gesture recognition enables natural interaction inside Augmented Reality environments without physical controllers. Because Unity, AR Foundation, and a Meta Quest headset were simulated locally in Python, this lab implements the complete gesture classification and AR action-trigger pipeline using **9,000** labeled static hand-landmark samples from the Zenodo Hand Gesture Recognition Dataset (record `20032888`). Following the lab manual specification, three interaction gestures were selected—**Open** (`0`), **Close** (`1`), and **Pointer** (`2`). Each sample's 21 2D landmarks (`42` features) were translated relative to the wrist and scaled to `[-1, 1]` for position and size invariance. On a stratified 80/20 split (`7,200` training / `1,800` test samples), **Random Forest** (`200` trees), **KNN** (`K = 5`), and **SVM** (`RBF`) all achieved **99.94%** test accuracy, with Random Forest producing only 1 misclassification out of 1,800 test samples. Recognized gestures trigger simulated AR responses: `Open` displays the holographic menu, `Close` closes the menu, and `Pointer` highlights a target 3D object with a virtual arrow.

## Introduction & Theoretical Background

### 1. Hand Gesture Recognition in AR

Modern AR headsets such as the Meta Quest Pro extract a 21-keypoint anatomical hand skeleton (1 wrist joint + 4 joints per finger) using onboard optical tracking. Classifying compact numeric keypoint coordinates rather than raw video frames dramatically reduces compute overhead and makes gesture recognition resilient to background clutter.

### 2. Landmark Normalization

Raw 2D hand coordinates vary depending on where the hand appears in the frame and how close it is to the camera. To make the classifier invariant to hand position and scale:
1. Subtract the wrist landmark `(x0, y0)` from all 21 points so the wrist sits at `(0, 0)`.
2. Divide all coordinates by the maximum absolute coordinate magnitude in that sample so features lie in `[-1, 1]`.

### 3. Gesture-to-AR Action Mapping

Following Lab 13 Task 4 of the manual, each recognized gesture controls a distinct AR interface action:
- **Open** (Open hand) → Holographic menu appears
- **Close** (Fist) → Menu closes
- **Pointer** (Pointing) → Virtual arrow highlights nearby 3D object

## Dataset & Classifier Overview

| Item | Detail |
| --- | --- |
| Dataset | Hand Gesture Recognition Dataset: Static and Dynamic Landmarks (Zenodo `20032888`) |
| Full Static Samples | `15,029` samples across 5 classes (`Open`, `Close`, `Pointer`, `Ok`, `Nice`) |
| Selected Subset | `9,000` samples (`Open`: `3,000`, `Close`: `3,026`, `Pointer`: `2,974`) |
| Feature Vector | `42` normalized coordinates (`21` 2D hand landmarks, wrist-centered, `[-1, 1]` scaled) |
| Train / Test Split | Stratified 80/20 (`7,200` train / `1,800` test) |
| Classifiers Compared | Random Forest (`n_estimators=200`), KNN (`K=5`), SVM (`RBF`, `C=10.0`) |

## Lab Tasks

1. **Task 1 & 2 — Dataset Acquisition:** Downloaded and extracted `data.zip` from Zenodo record `20032888` into `lab13_assets/`.
2. **Task 3 — Gesture Selection & AR Mapping:** Filtered the static gesture CSV for `Open` (`0`), `Close` (`1`), and `Pointer` (`2`) (`9,000` samples) and mapped each to its AR menu/target action.
3. **Task 4 — Landmark Normalization & Split:** Translated coordinates relative to the wrist (`[0.0, 0.0]`), scaled to `[-1.0, 1.0]`, verified `0` missing values, and created an 80/20 stratified split.
4. **Task 5 — Classifier Training & Benchmarking:** Trained Random Forest, KNN (`K=5`), and SVM (`RBF`) and recorded test accuracy, training time, and inference latency per 1,000 samples.
5. **Task 6 — Evaluation & Visualization:** Generated the classification report, monochrome confusion matrix ([lab13_confusion_matrix.png](lab13_confusion_matrix.png)), classifier comparison plot ([lab13_model_comparison.png](lab13_model_comparison.png)), and representative 21-keypoint hand skeletons ([lab13_skeletons.png](lab13_skeletons.png)).
6. **Task 7 — AR Interaction Simulation:** Evaluated test gestures with predicted confidence scores and rendered the 3-panel AR interaction overlay ([lab13_output.png](lab13_output.png)).

## Results

### Normalized Hand Landmark Skeletons

![Normalized Hand Skeletons](lab13_skeletons.png)

### Classifier Performance & Latency Comparison

![Classifier Comparison](lab13_model_comparison.png)

| Model | Test Accuracy | Train Time (ms) | Inference (ms / 1k samples) |
| --- | ---: | ---: | ---: |
| Random Forest (`200` trees) | 99.94% | 1740.7 | 59.18 |
| KNN (`K = 5`) | 99.94% | 1.8 | 1038.47 |
| SVM (`RBF` kernel) | 99.94% | 100.3 | 14.52 |

### Random Forest Confusion Matrix (`n = 1,800`)

![Confusion Matrix](lab13_confusion_matrix.png)

```text
         Open  Close  Pointer
Open      600      0        0
Close       0    604        1
Pointer     0      0      595
```

All three classifiers achieved **99.94%** accuracy on the 1,800 test samples, with Random Forest making only 1 error (one `Close` sample predicted as `Pointer`). **SVM (`RBF`)** delivered the fastest inference (`14.52 ms` per 1,000 samples), followed by **Random Forest** (`59.18 ms`), whereas **KNN** (`1038.47 ms`) is substantially slower at inference time because it computes distances against all 7,200 training samples.

### AR Interaction Simulation Output

![AR Gesture Interaction Output](lab13_output.png)

| Actual | Predicted | Confidence | Triggered AR Action |
| --- | --- | ---: | --- |
| Open | Open | 100.0% | Holographic menu appears |
| Close | Close | 100.0% | Menu closes |
| Pointer | Pointer | 100.0% | Virtual arrow highlights nearby 3D object |

### Reflection Highlights

- **Decision Mechanism:** Decision trees in the Random Forest separate gestures using normalized fingertip-to-wrist geometry—extended fingers in `Open`, curled fingertips in `Close`, and an isolated extended index finger in `Pointer`.
- **Real-World Error Sources:** Live camera pipelines can misclassify when poor lighting, steep viewing angles, motion blur, or finger self-occlusion distort the upstream landmark detector.
- **Applications:** Touchless AR gesture control directly benefits sterile surgical rooms (**healthcare**), interactive 3D visualizations (**education**), and intuitive teleoperation (**robotics**).

## Conclusion

In this lab, three hand gestures—`Open`, `Close`, and `Pointer`—were classified from wrist-normalized 21-keypoint hand landmark data with **99.94%** test accuracy across Random Forest, KNN, and SVM. Mapping each prediction to its AR action (opening a holographic menu, closing the menu, and highlighting a 3D object with a virtual arrow) demonstrates how lightweight ML models bridge human hand poses and responsive AR interaction.

## Lab Outcomes

- Understood how 21-keypoint hand landmarks enable controller-free AR interaction.
- Applied translation- and scale-invariant wrist normalization to landmark features.
- Trained, evaluated, and benchmarked Random Forest, KNN, and SVM gesture classifiers.
- Mapped recognized gestures to simulated AR UI responses and visual overlays.

## Files

- [lab13.py](lab13.py) — Standalone Python script
- [lab13.ipynb](lab13.ipynb) — Executed Jupyter Notebook with inline outputs and plots
- [lab13_output.txt](lab13_output.txt) — Captured console & evaluation output
- [lab13_skeletons.png](lab13_skeletons.png) — Normalized 21-keypoint hand skeletons
- [lab13_confusion_matrix.png](lab13_confusion_matrix.png) — Random Forest confusion matrix
- [lab13_model_comparison.png](lab13_model_comparison.png) — Classifier accuracy & inference latency comparison
- [lab13_output.png](lab13_output.png) — Simulated AR interaction overlay output
- [Lab13_Report.pdf](Lab13_Report.pdf) / [Lab13_Report.docx](Lab13_Report.docx) — Simple white-and-black academic report

## Technologies

Python, NumPy, Pandas, Matplotlib, Scikit-learn, Jupyter Notebook.

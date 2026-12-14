"""
Lab 13: ML x AR -- Gesture Recognition
Course: Machine Learning (Practical) [AI-3202]
Department of Artificial Intelligence, DUET

Implements hand gesture classification from 21 normalized 2D hand landmarks
(Zenodo record 20032888) for the three gestures specified in the Lab Manual:
  0: Open   (Open hand) -> Holographic menu appears
  1: Close  (Fist)      -> Menu closes
  2: Pointer (Pointing) -> Virtual arrow highlights a nearby 3D object

Trains and compares Random Forest, KNN, and SVM classifiers, generates clean
black-and-white evaluation figures, and renders an AR interaction simulation.
"""

import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]

AR_ACTION_MAP = {
    "Open": "Holographic menu appears",
    "Close": "Menu closes",
    "Pointer": "Virtual arrow highlights nearby 3D object",
}


def download_and_extract(url: str, zip_path: Path, extract_dir: Path) -> None:
    """Download and extract the gesture landmark dataset if not already cached."""
    static_csv = extract_dir / "data" / "static_gestures" / "static_gestures_v3.csv"
    if static_csv.exists():
        print(f"Using cached dataset at {static_csv}")
        return
    if not zip_path.exists():
        print(f"Downloading {zip_path.name} from Zenodo...")
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                )
            },
        )
        with urllib.request.urlopen(req) as resp:
            zip_path.write_bytes(resp.read())
        print(f"Downloaded {zip_path.name} ({zip_path.stat().st_size / 1024:.1f} KB)")
    with zipfile.ZipFile(zip_path) as zf:
        print("Archive contents:")
        for name in zf.namelist():
            print(f"  - {name}")
        zf.extractall(extract_dir)


def normalize_landmarks(raw_coords: np.ndarray):
    """Translate landmarks relative to wrist (index 0) and scale to [-1, 1]."""
    points = raw_coords.reshape(-1, 21, 2).astype(np.float64)
    points = points - points[:, 0:1, :]
    scale = np.max(np.abs(points), axis=(1, 2), keepdims=True)
    scale = np.where(scale == 0, 1.0, scale)
    points = points / scale
    return points.reshape(-1, 42), points


def plot_confusion_matrix_bw(cm: np.ndarray, class_names: list, out_path: Path) -> None:
    """Plot a crisp black-and-white / grayscale confusion matrix."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6), facecolor="white")
    im = ax.imshow(cm, cmap="Greys", interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors="black")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, color="black", fontsize=10)
    ax.set_yticklabels(class_names, color="black", fontsize=10)
    ax.set_xlabel("Predicted Gesture", color="black", fontsize=10, fontweight="bold")
    ax.set_ylabel("Actual Gesture", color="black", fontsize=10, fontweight="bold")
    ax.set_title("Random Forest Confusion Matrix", color="black", fontsize=12, fontweight="bold", pad=10)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bw(results_df: pd.DataFrame, out_path: Path) -> None:
    """Plot monochrome accuracy and inference time comparison across classifiers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), facecolor="white")
    models = results_df["Model"].tolist()

    bars1 = ax1.bar(models, results_df["Accuracy (%)"], color=["#111111", "#666666", "#B0B0B0"], edgecolor="black", width=0.5)
    ax1.set_title("Gesture Classification Accuracy", fontsize=11, fontweight="bold", color="black")
    ax1.set_ylabel("Test Accuracy (%)", color="black")
    ax1.set_ylim(95.0, 100.8)
    ax1.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    ax1.set_axisbelow(True)
    for bar, val in zip(bars1, results_df["Accuracy (%)"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, color="black")

    bars2 = ax2.bar(models, results_df["Inference (ms / 1k samples)"], color=["#111111", "#666666", "#B0B0B0"], edgecolor="black", width=0.5)
    ax2.set_title("Batch Inference Latency (per 1,000 samples)", fontsize=11, fontweight="bold", color="black")
    ax2.set_ylabel("Time (ms)", color="black")
    ax2.set_ylim(0, results_df["Inference (ms / 1k samples)"].max() * 1.25)
    ax2.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    ax2.set_axisbelow(True)
    for bar, val in zip(bars2, results_df["Inference (ms / 1k samples)"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + results_df["Inference (ms / 1k samples)"].max() * 0.03, f"{val:.2f} ms", ha="center", va="bottom", fontsize=9, color="black")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="black")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_representative_skeletons_bw(
    points: np.ndarray, y: np.ndarray, selected_codes: list, label_mapping: dict, out_path: Path
) -> None:
    """Plot representative 21-landmark hand skeletons for Open, Close, and Pointer."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), facecolor="white")
    for ax, code in zip(axes, selected_codes):
        class_pts = points[y == code]
        mean_pts = class_pts.mean(axis=0)
        dists = np.sum((class_pts - mean_pts) ** 2, axis=(1, 2))
        sample = class_pts[np.argmin(dists)]

        for s, e in HAND_CONNECTIONS:
            ax.plot([sample[s, 0], sample[e, 0]], [-sample[s, 1], -sample[e, 1]], color="#222222", linewidth=2.0)
        ax.scatter(sample[:, 0], -sample[:, 1], s=28, facecolor="white", edgecolor="black", linewidth=1.4, zorder=3)
        # Highlight wrist landmark (0)
        ax.scatter([sample[0, 0]], [-sample[0, 1]], s=50, color="black", zorder=4)

        gname = label_mapping[code]
        ax.set_title(f"{gname} (Code {code})\n-> {AR_ACTION_MAP[gname]}", fontsize=9.5, fontweight="bold", color="black", pad=8)
        ax.set_aspect("equal")
        ax.axis("off")

    plt.suptitle("Normalized 21-Keypoint Hand Skeletons per Target Gesture", fontsize=12, fontweight="bold", color="black", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_ar_interaction_output_bw(
    model, X_test: np.ndarray, y_test: np.ndarray, points_test: np.ndarray,
    selected_codes: list, label_mapping: dict, out_path: Path
) -> list:
    """Render a crisp 3-panel black-and-white AR Interaction Simulation for all 3 gestures."""
    probs = model.predict_proba(X_test)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.8), facecolor="white")
    sim_rows = []

    for col_idx, (ax, code) in enumerate(zip(axes, selected_codes)):
        positions = np.where(y_test == code)[0]
        class_col = list(model.classes_).index(code)
        best_pos = positions[np.argmax(probs[positions, class_col])]
        sample_pts = points_test[best_pos]
        pred_code = model.classes_[np.argmax(probs[best_pos])]
        pred_name = label_mapping[pred_code]
        conf = float(probs[best_pos].max()) * 100.0
        action = AR_ACTION_MAP[pred_name]

        sim_rows.append(
            {
                "Actual": label_mapping[code],
                "Predicted": pred_name,
                "Confidence (%)": round(conf, 2),
                "Triggered AR Action": action,
            }
        )

        # Dark AR viewport card with crisp white/light-gray skeleton on left and HUD widget on right
        ax.set_facecolor("#141414")
        xs = sample_pts[:, 0]
        ys = -sample_pts[:, 1]
        # Shift hand skeleton into left region so it never collides with AR widget on right
        x_center = (xs.min() + xs.max()) / 2.0
        y_center = (ys.min() + ys.max()) / 2.0
        xs_shifted = (xs - x_center) * 0.72 - 0.36
        ys_shifted = (ys - y_center) * 0.85

        for s, e in HAND_CONNECTIONS:
            ax.plot([xs_shifted[s], xs_shifted[e]], [ys_shifted[s], ys_shifted[e]], color="#EAEAEA", linewidth=2.4)
        ax.scatter(xs_shifted, ys_shifted, s=36, facecolor="#141414", edgecolor="white", linewidth=1.6, zorder=3)
        ax.scatter([xs_shifted[0]], [ys_shifted[0]], s=55, color="white", zorder=4)

        # Simulated AR widget graphic cleanly placed in right half
        if pred_name == "Open":
            rect = patches.FancyBboxPatch((0.54, 0.34), 0.40, 0.32, boxstyle="round,pad=0.02",
                                          transform=ax.transAxes, facecolor="white", edgecolor="white", alpha=0.95)
            ax.add_patch(rect)
            ax.text(0.74, 0.50, "AR MENU\n[OPEN]\n- Tools\n- Settings", transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, fontweight="bold", color="black")
        elif pred_name == "Close":
            rect = patches.FancyBboxPatch((0.54, 0.38), 0.40, 0.24, boxstyle="round,pad=0.02",
                                          transform=ax.transAxes, facecolor="#242424", edgecolor="#AAAAAA", linestyle="--", linewidth=1.5)
            ax.add_patch(rect)
            ax.text(0.74, 0.50, "AR MENU\n[CLOSED]", transform=ax.transAxes, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color="#DDDDDD")
        elif pred_name == "Pointer":
            rect = patches.Rectangle((0.66, 0.38), 0.24, 0.24, transform=ax.transAxes,
                                     facecolor="#202020", edgecolor="white", linewidth=2.2)
            ax.add_patch(rect)
            ax.text(0.78, 0.50, "3D OBJ\n[TARGET]", transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white")
            ax.annotate("", xy=(0.64, 0.50), xytext=(0.45, 0.50), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="white", lw=2.4))

        ax.set_title(
            f"Gesture: {pred_name} ({conf:.1f}%)\nAR Action: {action}",
            color="black",
            fontsize=10,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.85, 0.85)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(1.5)

    plt.suptitle("Lab 13: AR Gesture Recognition & Live Interaction Simulation", fontsize=13, fontweight="bold", color="black", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return sim_rows


def main():
    base_dir = Path(__file__).resolve().parent
    assets_dir = base_dir / "lab13_assets"
    assets_dir.mkdir(exist_ok=True)

    dataset_url = "https://zenodo.org/api/records/20032888/files/data.zip/content"
    zip_path = assets_dir / "data.zip"

    print("=== Task 1 & 2: Dataset Acquisition ===")
    download_and_extract(dataset_url, zip_path, assets_dir)

    static_dir = assets_dir / "data" / "static_gestures"
    label_names = (static_dir / "static_gestures_label.csv").read_text(encoding="utf-8-sig").splitlines()
    label_mapping = {idx: name for idx, name in enumerate(label_names)}
    print(f"Label mapping: {label_mapping}")

    data = pd.read_csv(static_dir / "static_gestures_v3.csv", header=None)
    print(f"Full static dataset shape: {data.shape}")
    print("Full dataset counts per gesture:")
    print(data[0].map(label_mapping).value_counts().to_string())

    print("\n=== Task 3: Select Manual Gestures (Open, Close, Pointer) ===")
    selected_codes = [0, 1, 2]
    gesture_names = [label_mapping[c] for c in selected_codes]
    selected = data[data[0].isin(selected_codes)].reset_index(drop=True)
    print(f"Selected gestures: {gesture_names} -> Total samples: {len(selected)}")
    print(selected[0].map(label_mapping).value_counts().to_string())
    print("\nAR Interaction Mapping:")
    for g in gesture_names:
        print(f"  - {g:8s} -> {AR_ACTION_MAP[g]}")

    print("\n=== Task 4: Landmark Normalization & Stratified Split ===")
    X_raw = selected.iloc[:, 1:].values
    y = selected[0].values
    X_norm, points = normalize_landmarks(X_raw)
    print(f"Normalized feature matrix shape: {X_norm.shape}")
    print(f"Wrist landmark after translation: {points[0, 0]}")
    print(f"Feature range: [{X_norm.min():.3f}, {X_norm.max():.3f}] | Missing values: {int(np.isnan(X_norm).sum())}")

    X_train, X_test, y_train, y_test, pts_train, pts_test = train_test_split(
        X_norm, y, points, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    print("\n=== Task 5: Train & Compare ML Classifiers ===")
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "KNN (K=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(kernel="rbf", C=10.0, random_state=42),
    }

    comparison_rows = []
    rf_pred = None
    rf_model = None
    for name, clf in models.items():
        t_train0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t_train0) * 1000.0

        t_pred0 = time.perf_counter()
        preds = clf.predict(X_test)
        pred_ms_per_1k = (time.perf_counter() - t_pred0) * 1000.0 * (1000.0 / len(X_test))

        acc = accuracy_score(y_test, preds) * 100.0
        comparison_rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(acc, 2),
                "Train Time (ms)": round(train_ms, 1),
                "Inference (ms / 1k samples)": round(pred_ms_per_1k, 2),
            }
        )
        if name == "Random Forest":
            rf_pred = preds
            rf_model = clf

    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df.to_string(index=False))

    print("\n=== Task 6: Evaluation (Random Forest) ===")
    print("Classification Report:")
    print(classification_report(y_test, rf_pred, labels=selected_codes, target_names=gesture_names, digits=4))

    cm = confusion_matrix(y_test, rf_pred, labels=selected_codes)
    print("Confusion Matrix (rows=Actual, cols=Predicted):")
    print(pd.DataFrame(cm, index=gesture_names, columns=gesture_names).to_string())

    plot_confusion_matrix_bw(cm, gesture_names, base_dir / "lab13_confusion_matrix.png")
    plot_model_comparison_bw(comp_df, base_dir / "lab13_model_comparison.png")
    plot_representative_skeletons_bw(points, y, selected_codes, label_mapping, base_dir / "lab13_skeletons.png")

    print("\n=== Task 7: AR Interaction Simulation Output ===")
    sim_rows = plot_ar_interaction_output_bw(
        rf_model, X_test, y_test, pts_test, selected_codes, label_mapping, base_dir / "lab13_output.png"
    )
    print(pd.DataFrame(sim_rows).to_string(index=False))
    print(f"\nSaved figures to {base_dir}")


if __name__ == "__main__":
    main()

"""
Lab 12: ML x AR -- Real-Time Object Classification Overlay
Course: Machine Learning (Practical) [AI-3202]
Department of Artificial Intelligence, DUET

Simulates an AR real-time object classification overlay pipeline in Python using
a pretrained YOLOv8n ONNX model (COCO, 80 classes) via ONNX Runtime on CPU.
Outputs console logs, summary metrics, and visualization PNGs.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def download_if_missing(url: str, dest: Path) -> None:
    """Download a file to dest if it is not already cached."""
    if dest.exists():
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
        return
    print(f"Downloading {dest.name}...")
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
        dest.write_bytes(resp.read())
    print(f"Saved {dest} ({dest.stat().st_size / 1024:.1f} KB)")


def letterbox(img: np.ndarray, size: int = 640):
    """Resize image with aspect-ratio-preserving letterbox padding."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def prepare_tensor(img: np.ndarray, size: int = 640):
    """Convert BGR image to normalized NCHW float32 tensor."""
    canvas, scale, pad_x, pad_y = letterbox(img, size=size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
    return tensor, scale, pad_x, pad_y


def run_inference_benchmark(session, input_name: str, blob: np.ndarray, runs: int = 10):
    """Warm up and measure average inference latency in milliseconds."""
    session.run(None, {input_name: blob})
    latencies = []
    outputs = None
    for _ in range(runs):
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: blob})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return outputs, float(np.mean(latencies)), float(np.std(latencies)), latencies


def decode_detections(
    raw_output: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
):
    """Decode YOLOv8 raw output (1, 84, N) and apply Non-Maximum Suppression."""
    preds = raw_output[0].T  # (N, 84)
    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)

    selected = np.where(confidences > conf_thresh)[0]
    boxes = []
    for idx in selected:
        cx, cy, bw, bh = preds[idx, :4]
        x_min = (cx - bw / 2.0 - pad_x) / scale
        y_min = (cy - bh / 2.0 - pad_y) / scale
        boxes.append([float(x_min), float(y_min), float(bw / scale), float(bh / scale)])

    if len(boxes) == 0:
        return pd.DataFrame(columns=["label", "confidence", "x_min", "y_min", "x_max", "y_max"]), 0

    keep = cv2.dnn.NMSBoxes(boxes, confidences[selected].tolist(), conf_thresh, iou_thresh)
    keep = np.array(keep).flatten()

    rows = []
    for j in keep:
        orig_idx = selected[j]
        x, y, w, h = boxes[j]
        rows.append(
            {
                "label": COCO_CLASSES[class_ids[orig_idx]],
                "confidence": round(float(confidences[orig_idx]), 3),
                "x_min": int(round(x)),
                "y_min": int(round(y)),
                "x_max": int(round(x + w)),
                "y_max": int(round(y + h)),
            }
        )
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False).reset_index(drop=True)
    return df, len(selected)


def draw_ar_overlay(image: np.ndarray, detections: pd.DataFrame, latency_ms: float) -> np.ndarray:
    """Draw monochrome/high-contrast AR HUD, bounding boxes, and floating confidence labels."""
    hud_h = 72
    h, w = image.shape[:2]
    hud = np.full((hud_h, w, 3), (18, 18, 18), dtype=np.uint8)
    cv2.line(hud, (0, hud_h - 1), (w, hud_h - 1), (255, 255, 255), 2)

    overlay = np.vstack([hud, image.copy()])
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    hud_text = (
        f"AR OVERLAY | YOLOv8n (CPU) | Objects: {len(detections)} | "
        f"Latency: {latency_ms:.1f} ms ({fps:.1f} FPS)"
    )
    cv2.putText(
        overlay, hud_text, (22, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA
    )

    # Two-pass rendering: draw all bounding boxes first, then all floating labels on top
    box_specs = []
    for _, row in detections.iterrows():
        x1, y1 = max(0, int(row["x_min"])), max(hud_h, int(row["y_min"]) + hud_h)
        x2, y2 = min(w - 1, int(row["x_max"])), min(h + hud_h - 1, int(row["y_max"]) + hud_h)
        conf = float(row["confidence"])
        tier = "HIGH" if conf >= 0.85 else "MED"
        label = f"{row['label'].upper()} {conf:.2f} [{tier}]"
        box_specs.append((x1, y1, x2, y2, label))

        # Outer black outline + inner white box for universal visibility
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), 5)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)

        # Corner reticles (AR style)
        c_len = 18
        for px, py, dx, dy in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(overlay, (px, py), (px + dx * c_len, py), (255, 255, 255), 4)
            cv2.line(overlay, (px, py), (px, py + dy * c_len), (255, 255, 255), 4)

    for x1, y1, x2, y2, label in box_specs:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        tag_x1 = max(2, min(x1, w - tw - 18))
        tag_y1 = max(hud_h + 2, y1 - th - 14)
        tag_y2 = tag_y1 + th + 14
        cv2.rectangle(overlay, (tag_x1, tag_y1), (tag_x1 + tw + 14, tag_y2), (18, 18, 18), -1)
        cv2.rectangle(overlay, (tag_x1, tag_y1), (tag_x1 + tw + 14, tag_y2), (255, 255, 255), 1)
        cv2.putText(
            overlay,
            label,
            (tag_x1 + 7, tag_y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return overlay


def save_clean_image(img_bgr: np.ndarray, title: str, out_path: Path) -> None:
    """Save an image figure with a crisp white background and black title."""
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor="white")
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title, color="black", fontsize=12, fontweight="bold", pad=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_latency_comparison(bench_df: pd.DataFrame, out_path: Path) -> None:
    """Create a monochrome bar chart comparing input resolution vs latency and FPS."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), facecolor="white")
    labels = bench_df["input_size"].tolist()

    bars1 = ax1.bar(labels, bench_df["avg_latency_ms"], color=["#222222", "#666666", "#AAAAAA"], edgecolor="black", width=0.52)
    ax1.set_title("Inference Latency by Input Size (CPU)", fontsize=11, fontweight="bold", color="black")
    ax1.set_ylabel("Latency (ms)", color="black")
    ax1.set_xlabel("Input Tensor Resolution", color="black")
    ax1.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    ax1.set_axisbelow(True)
    for bar, val in zip(bars1, bench_df["avg_latency_ms"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 8, f"{val:.1f} ms", ha="center", va="bottom", fontsize=9, color="black")
    ax1.set_ylim(0, bench_df["avg_latency_ms"].max() * 1.18)

    bars2 = ax2.bar(labels, bench_df["fps"], color=["#AAAAAA", "#666666", "#222222"], edgecolor="black", width=0.52)
    ax2.set_title("Throughput (FPS) by Input Size (CPU)", fontsize=11, fontweight="bold", color="black")
    ax2.set_ylabel("Frames Per Second (FPS)", color="black")
    ax2.set_xlabel("Input Tensor Resolution", color="black")
    ax2.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    ax2.set_axisbelow(True)
    for bar, val in zip(bars2, bench_df["fps"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.1f} FPS", ha="center", va="bottom", fontsize=9, color="black")
    ax2.set_ylim(0, bench_df["fps"].max() * 1.22)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="black")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    assets_dir = base_dir / "lab12_assets"
    assets_dir.mkdir(exist_ok=True)

    image_url = "https://images.pexels.com/photos/1586996/pexels-photo-1586996.jpeg?auto=compress&cs=tinysrgb&w=1280"
    model_url = "https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/dynamic/yolov8n.onnx"

    image_path = assets_dir / "scene.jpg"
    model_path = assets_dir / "yolov8n.onnx"

    print("=== Task 1 & 2: Scene & Model Setup ===")
    download_if_missing(image_url, image_path)
    download_if_missing(model_url, model_path)

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to load image at {image_path}")
    print(f"Loaded scene image shape (H, W, C): {image.shape}")
    save_clean_image(image, "Input Camera Feed (Sample Indoor Scene)", base_dir / "lab12_scene.png")

    print("\n=== Task 3: Preprocessing & Model Loading ===")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"Model input : {input_name} {session.get_inputs()[0].shape}")
    print(f"Model output: {session.get_outputs()[0].name} {session.get_outputs()[0].shape}")

    blob_640, scale_640, pad_x_640, pad_y_640 = prepare_tensor(image, size=640)
    print(f"Preprocessed input tensor shape (640x640): {blob_640.shape}")

    print("\n=== Task 4: Inference & Latency Benchmark ===")
    outputs_640, avg_ms, std_ms, _ = run_inference_benchmark(session, input_name, blob_640, runs=10)
    fps_640 = 1000.0 / avg_ms
    print(f"Average inference latency (640x640, 10 runs): {avg_ms:.2f} +/- {std_ms:.2f} ms")
    print(f"Approximate throughput: {fps_640:.2f} FPS")
    print(f"Raw output shape: {outputs_640[0].shape}")

    print("\n=== Task 5: Decoding Detections & Non-Maximum Suppression ===")
    detections, n_candidates = decode_detections(
        outputs_640[0], scale_640, pad_x_640, pad_y_640, conf_thresh=0.40, iou_thresh=0.45
    )
    print(f"Number of COCO classes: {len(COCO_CLASSES)}")
    print(f"Candidate detections (> 0.40 confidence): {n_candidates}")
    print(f"Final detections after NMS (IoU 0.45): {len(detections)}")
    print("\nDetections Table:")
    print(detections.to_string(index=False))

    print("\n=== Task 6: Render AR Overlay ===")
    overlay = draw_ar_overlay(image, detections, avg_ms)
    cv2.imwrite(str(base_dir / "lab12_output.png"), overlay)
    print(f"Saved AR overlay output image: {base_dir / 'lab12_output.png'} (shape={overlay.shape})")

    print("\n=== Task 7: Resolution vs Latency Experiment (Optimization Study) ===")
    bench_rows = []
    for res in [640, 416, 320]:
        b_res, s_res, px_res, py_res = prepare_tensor(image, size=res)
        out_res, mean_res, std_res, _ = run_inference_benchmark(session, input_name, b_res, runs=8)
        det_res, _ = decode_detections(out_res[0], s_res, px_res, py_res, conf_thresh=0.40, iou_thresh=0.45)
        bench_rows.append(
            {
                "input_size": f"{res}x{res}",
                "avg_latency_ms": round(mean_res, 2),
                "std_ms": round(std_res, 2),
                "fps": round(1000.0 / mean_res, 2),
                "detections": len(det_res),
            }
        )
    bench_df = pd.DataFrame(bench_rows)
    print(bench_df.to_string(index=False))
    plot_latency_comparison(bench_df, base_dir / "lab12_latency.png")
    print(f"Saved latency comparison chart: {base_dir / 'lab12_latency.png'}")


if __name__ == "__main__":
    main()

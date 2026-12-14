# Lab # 12: ML × AR — Real-Time Object Classification Overlay

- **Course:** Machine Learning (Practical) [AI-3202]
- **Department:** Artificial Intelligence, Dawood University of Engineering & Technology, Karachi

## Objective

To demonstrate how a Machine Learning object detection model processes a real-world camera feed in an Augmented Reality (AR) environment and augments the user's view with real-time visual feedback (bounding boxes, class labels, confidence scores, and a heads-up status overlay), while analyzing the impact of inference latency on AR usability.

## Abstract

Augmented Reality (AR) combines digital annotations with live physical environments, and Machine Learning provides the visual scene understanding required to anchor labels to real-world objects. Because Unity, AR Foundation, and a Meta Quest headset were simulated locally in Python, this lab implements the complete ML-to-AR inference and rendering pipeline using a pretrained **YOLOv8n** detector exported to ONNX and executed on CPU via **ONNX Runtime**. Evaluated on a `1280 x 854` indoor workspace scene featuring a male user at a desk (`640 x 640` letterboxed input), the model filtered 49 candidate detections (confidence > `0.40`) through Non-Maximum Suppression (`IoU = 0.45`) to yield six detections: `person` (`0.921`), `laptop` (`0.848`), two `cup` instances (`0.841` and `0.787`), `potted plant` (`0.763`), and `tie` (`0.619`). Average CPU inference latency was `190.10 ms` (`5.26 FPS`) at `640 x 640`; reducing input resolution to `416 x 416` and `320 x 320` lowered latency to `169.33 ms` (`5.91 FPS`) and `58.04 ms` (`17.23 FPS`), respectively, illustrating the speed–accuracy tradeoff essential for responsive AR overlays.

## Introduction & Theoretical Background

### 1. Augmented Reality and Machine Learning

Augmented Reality overlays virtual labels, icons, or 3D objects onto a live camera feed from a headset or mobile device. For digital elements to attach meaningfully to physical items, the system must detect what objects are present and estimate their spatial bounding coordinates in real time.

### 2. Single-Stage Object Detection (YOLOv8n)

Unlike whole-image classification, object detection predicts both a class label and a 2D bounding box for every object in a scene. **YOLOv8** (You Only Look Once, version 8) predicts all candidate boxes and class probabilities in a single forward pass. The nano variant (**YOLOv8n**, `12.5 MB` in ONNX format, pretrained on 80 COCO classes) targets edge and AR devices where compute and memory are constrained.

### 3. Preprocessing & Non-Maximum Suppression (NMS)

The ONNX model accepts a fixed tensor shape of `(1, 3, 640, 640)` normalized to `[0, 1]`. **Letterbox padding** preserves the original aspect ratio (`1280 x 854`) by scaling proportionally and filling margins with constant pixel value `114`. Raw predictions (`8,400` anchors) are filtered by confidence threshold (`0.40`) and deduplicated via **Non-Maximum Suppression (NMS)** (`IoU = 0.45`), collapsing `49` raw candidates into `6` clean detections.

### 4. Latency in AR

Inference latency is the delay between capturing a camera frame and rendering its overlay. When a headset user turns their head, high inference latency causes bounding boxes to lag behind physical objects and jitter visually. Optimizing latency via smaller input tensors, INT8 quantization, GPU/NPU execution providers, and temporal box smoothing is critical in production AR systems.

## Model & Scene Configuration

| Item | Detail |
| --- | --- |
| Model | YOLOv8n, pretrained on COCO (80 classes), exported to ONNX |
| Execution Provider | ONNX Runtime (`CPUExecutionProvider`) |
| Model Input Tensor | `(1, 3, 640, 640)` RGB float32 normalized to `[0, 1]` |
| Confidence Threshold | `0.40` |
| NMS IoU Threshold | `0.45` |
| Sample Scene | Indoor male workspace desk (`1280 x 854 x 3`, Pexels photo `1586996`) |

## Lab Tasks

1. **Task 1 — Scene & Model Setup:** Downloaded and cached the indoor male workspace scene (`scene.jpg`) and pretrained `yolov8n.onnx` model.
2. **Task 2 — Input Scene Inspection:** Loaded the `1280 x 854` camera frame and saved [lab12_scene.png](lab12_scene.png).
3. **Task 3 — Preprocessing & Model Loading:** Applied aspect-ratio-preserving letterbox padding and loaded the ONNX session on CPU.
4. **Task 4 — Inference & Latency Benchmark:** Performed warmup + 10 timed forward passes, recording average latency and FPS.
5. **Task 5 — Decoding & NMS:** Decoded `(1, 84, 8400)` raw outputs, filtered 49 candidates above `0.40`, and applied NMS (`IoU = 0.45`) to retain 6 detections.
6. **Task 6 — AR Overlay Rendering:** Rendered a high-contrast AR Heads-Up Display (HUD), corner-reticle bounding boxes, and floating confidence tags in [lab12_output.png](lab12_output.png).
7. **Task 7 — Resolution Optimization Study:** Benchmarked `640x640`, `416x416`, and `320x320` input sizes and plotted latency vs. FPS in [lab12_latency.png](lab12_latency.png).

## Results

### Input Scene & AR Overlay Output

![Input Camera Feed](lab12_scene.png)

![AR Overlay Simulation Output](lab12_output.png)

### Detections After Non-Maximum Suppression (`640 x 640`)

| Label | Confidence | `x_min` | `y_min` | `x_max` | `y_max` |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 0.921 | 241 | 103 | 691 | 692 |
| laptop | 0.848 | 503 | 522 | 892 | 758 |
| cup | 0.841 | 398 | 656 | 494 | 738 |
| cup | 0.787 | 263 | 706 | 356 | 788 |
| potted plant | 0.763 | 1068 | 485 | 1238 | 710 |
| tie | 0.619 | 488 | 368 | 550 | 658 |

### Input Resolution vs. Latency Benchmark (CPU)

![Latency and FPS Benchmark](lab12_latency.png)

| Input Size | Avg Latency (ms) | Std Dev (ms) | Throughput (FPS) | Detections |
| --- | ---: | ---: | ---: | ---: |
| `640x640` | 193.83 | 15.33 | 5.16 | 6 |
| `416x416` | 169.33 | 87.92 | 5.91 | 5 |
| `320x320` | 58.04 | 9.43 | 17.23 | 4 |

On CPU, `640 x 640` achieved `190.10 ms` (`5.26 FPS`) across the initial 10-run benchmark and detected all 6 scene objects cleanly. Lowering the input resolution to `320 x 320` reduced inference latency by ~3.3x to `58.04 ms` (`17.23 FPS`), though two smaller/secondary detections were dropped—demonstrating the accuracy-latency tradeoff in AR vision pipelines.

## Conclusion

In this lab, a pretrained YOLOv8n ONNX detector was integrated into a simulated AR object classification overlay pipeline. The system detected six objects (`person`, `laptop`, two `cup`s, `potted plant`, and `tie`) and rendered spatial bounding boxes, confidence tags, and a live HUD panel. Benchmarking multiple tensor resolutions confirmed that input size reduction, alongside quantization and hardware acceleration, is essential to reach real-time AR frame rates.

## Lab Outcomes

- Understood the closed loop between camera sensing, ML inference, and AR visual overlays.
- Deployed a pretrained YOLOv8n ONNX model via ONNX Runtime on CPU.
- Implemented letterbox preprocessing, confidence thresholding, and Non-Maximum Suppression.
- Evaluated CPU inference latency across resolutions and analyzed AR speed–accuracy tradeoffs.

## Files

- [lab12.py](lab12.py) — Standalone Python script
- [lab12.ipynb](lab12.ipynb) — Executed Jupyter Notebook with inline outputs and plots
- [lab12_output.txt](lab12_output.txt) — Captured console & tabular output
- [lab12_scene.png](lab12_scene.png) — Input camera scene image
- [lab12_output.png](lab12_output.png) — AR overlay simulation output image
- [lab12_latency.png](lab12_latency.png) — Resolution vs. latency & FPS chart
- [Lab12_Report.pdf](Lab12_Report.pdf) / [Lab12_Report_MaleScene.docx](Lab12_Report_MaleScene.docx) — Simple white-and-black academic report

## Technologies

Python, OpenCV, NumPy, Pandas, Matplotlib, ONNX Runtime, Jupyter Notebook.

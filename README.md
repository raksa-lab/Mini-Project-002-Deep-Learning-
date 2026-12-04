# FaintWatch: Zone-Aware Human Fainting & Fall Detection

**Mini-Project 002 — Deep Learning**

**FaintWatch** is an AI-powered human fainting and fall monitoring system that detects sudden collapses, monitors whether a person remains on the floor, and confirms recovery across monitored zones (**Room**, **Hallway**, and **Public area**).

This repository implements and benchmarks **3 distinct deep learning architectures** trained across **9 human activity classes** and evaluated on a unified **3-Output Safety Framework**:

- **0 — Not Fainting:** `Standing`, `Sitting`, `Walking`, `Running`, `Bending`, `Exercising`
- **1 — Possible Fainting:** `Falling`, `Losing Balance` *(triggers Floor Monitoring)*
- **2 — Lying / Recovery:** `Lying` *(triggers **Help Alert** if remaining on the floor, or **Recovery** when returning to `Sitting` / `Standing`)*

---

## 1. Three Models at a Glance (Image vs. Video Training)

| Model | Training Data Type | Dataset Size & Splits | Architecture | Input Representation | Total Model Size | Folder |
| --- | --- | --- | --- | --- | ---: | --- |
| **Model 1: YOLO26s** | **Images** (Object Detection) | **8,014 labeled images** (`15,995` boxes)<br>`train`: 5,611 \| `val`: 802 \| `test`: 1,601 | **YOLO26s** (`120` layers, `9.47M` params, `20.8` GFLOPs) + ByteTrack & rule engine | Raw RGB images (`640×640`) | `19.37 MB` (`best.pt`) | [Model Yolo26s](Model%20Yolo26s/) |
| **Model 2: YOLO-Pose + Bi-LSTM** | **Videos** (Temporal Sequence) | **7,545 labeled videos** (`Video V2`)<br>`train`: 5,283 \| `val`: 752 \| `test`: 1,510<br>(`13,688` / `2,572` / `6,051` windows) | `yolo26n-pose.pt` + **2-Layer Bidirectional LSTM** | `87` skeleton features / frame × `30`-frame window (17 COCO keypoints, coords, velocities, conf, torso angle) | `9.01 MB` (`yolo26n-pose.pt` + `.keras`) | [Model YoloPose + LSTM](Model%20YoloPose%20+%20LSTM/) |
| **Model 3: MediaPipe Pose + CNN-BiLSTM-Attn** | **Videos** (Temporal Sequence) | **7,545 labeled videos** (`Video V2`)<br>`train`: 5,283 \| `val`: 752 \| `test`: 1,510<br>(`13,339` [2× aug `26,678`] / `2,505` / `5,939` windows) | MediaPipe `PoseLandmarker Lite` + **1D-CNN + Bi-LSTM + Multi-Head Attention** (Focal Loss) | `121` skeleton features / frame × `30`-frame window (33→17 keypoints + coords, velocities, **accelerations**, conf, torso) | **`7.75 MB`** (`.task` + `.keras`) | [Model MediaPipe Pose+ LSTM](Model%20MediaPipe%20Pose+%20LSTM/) |

> **Important Distinction — Image vs. Video Training:**
> - **YOLO26s** is trained on **single-frame labeled images** (`Dataset/split/Image`) for end-to-end bounding-box + activity detection, then paired with **ByteTrack** and a temporal rule engine at video inference time.
> - **YOLO-Pose + Bi-LSTM** and **MediaPipe Pose + CNN-BiLSTM-Attention** are trained directly on **video sequences** (`Video V2`) by extracting 17-keypoint normalized human skeletons over **30-frame sliding windows (stride 15)** so the temporal network learns motion velocity/acceleration directly.

---

## 2. Master Evaluation Matrix (Test Set)

All metrics below are taken directly from each model's held-out **test split** evaluation reports (reproducible via [Compare_Models.ipynb](Compare%20Model/Compare_Models.ipynb)).

### Overall Performance & Weighted Ranking

| Rank | Model | Data Type | 3-Out Accuracy | 3-Out Macro F1 | 3-Out Weighted F1 | Fainting Precision | Fainting Recall | Fainting F1 | Lying / Rec F1 | 9-Class Accuracy | 9-Class Macro F1 | Size (MB) | Composite Score* |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **YOLO26s** | Images (`3,163` test boxes) | 79.8% | **80.2%** | 81.8% | 79.2% | **89.7%** | 84.2% | **73.1%** | 79.8% | **85.7%** | 19.37 | **0.842** |
| **2** | **YOLO-Pose + Bi-LSTM** | Videos (`6,051` test windows) | **87.0%** | 79.0% | **87.0%** | 92.0% | 81.0% | **86.0%** | 61.0% | **81.0%** | 63.0% | 9.01 | 0.816 |
| **3** | **MediaPipe Pose + CNN-BiLSTM-Attn** | Videos (`5,939` test windows) | 80.0% | 68.0% | 80.0% | **95.0%** | 64.0% | 77.0% | 44.0% | 76.0% | 60.0% | **7.75** | 0.713 |

*\*Safety-first Composite Score weights: `30%` Fainting F1 + `25%` Fainting Recall + `20%` 3-Output Accuracy + `15%` 3-Output Macro F1 + `10%` 9-Class Macro F1.*

#### Additional Official Object Detection Metrics — YOLO26s (`test` split: 1,601 images / 3,163 instances)

| Precision (Box P) | Recall (Box R) | Overall F1 | mAP@50 | mAP@50-95 | Inference Latency | Approx. FPS (Tesla T4) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **86.2%** | **86.4%** | **86.3%** | **89.2%** | **74.0%** | `8.70 ms / img` | **`88.4 FPS`** |

> **Evaluation Protocol Note:** `YOLO-Pose + Bi-LSTM` and `MediaPipe Pose + CNN-BiLSTM-Attn` are evaluated as temporal sequence classifiers on 30-frame test windows (`Video V2/test`), whereas `YOLO26s` is evaluated as an object detector on single-frame RGB test images (`Ultralytics .val(split='test')`). For `YOLO26s`, the 3-output grouped Precision/Recall/F1 values aggregate its official per-class test detection scores weighted by test instance support (`3,163` ground-truth boxes).

---

### 3-Output Safety Breakdown (Precision / Recall / F1)

| Output Class | YOLO26s (P / R / F1) | YOLO-Pose + Bi-LSTM (P / R / F1) | MediaPipe + CNN-BiLSTM-Attn (P / R / F1) |
| --- | :---: | :---: | :---: |
| **0: Not Fainting** | 0.88 / 0.80 / 0.83 | **0.86 / 0.94 / 0.89** | 0.77 / **0.95** / 0.85 |
| **1: Possible Fainting** | 0.79 / **0.90** / 0.84 | 0.92 / 0.81 / **0.86** | **0.95** / 0.64 / 0.77 |
| **2: Lying / Recovery** | **0.75 / 0.71 / 0.73** | 0.55 / 0.69 / 0.61 | 0.33 / 0.64 / 0.44 |

---

### 9-Class Per-Class F1-Score Matrix

| Action Class | YOLO26s (Image) | YOLO-Pose + Bi-LSTM (Video) | MediaPipe + CNN-BiLSTM-Attn (Video) |
| --- | ---: | ---: | ---: |
| `Standing` | 0.54 | **0.58** | 0.56 |
| `Sitting` | **0.98** | 0.84 | 0.70 |
| `Walking` | **0.96** | 0.66 | 0.55 |
| `Running` | 0.91 | **0.92** | 0.91 |
| `Bending` | **0.88** | 0.29 | 0.29 |
| `Falling` | 0.82 | **0.86** | 0.80 |
| `Lying` | **0.73** | 0.50 | 0.37 |
| `Losing Balance` | **0.99** | 0.19 | 0.39 |
| `Exercising` | **0.90** | 0.88 | 0.85 |
| **Macro Avg F1** | **0.86** | 0.63 | 0.60 |

---

## 3. Visual Evaluation Charts

### Overall Metrics Comparison
![Overall Model Evaluation Comparison](Compare%20Model/comparison_outputs/overall_metrics_comparison.png)

### 3-Output Safety Breakdown
![3-Output Grouped Classification Breakdown](Compare%20Model/comparison_outputs/3output_metrics_comparison.png)

### 9-Class F1-Score Heatmap & Comparison
![9-Class F1-Score Heatmap](Compare%20Model/comparison_outputs/9class_f1_heatmap.png)

### Side-by-Side Test Confusion Matrices
![Confusion Matrices Side by Side](Compare%20Model/comparison_outputs/confusion_matrices_side_by_side.png)

---

## 4. Key Takeaways & Which Model to Choose

- **Best for Multi-Person RGB Detection & High Fainting Recall — `YOLO26s`:**
  - Highest **Fainting Recall (`89.7%`)**, **9-Class Macro F1 (`85.7%`)**, and **Lying/Recovery F1 (`73.1%`)**, with **`89.2%` mAP@50** at **`~88.4 FPS`** on GPU.
  - Excels on subtle posture classes like `Bending` (`0.88`), `Losing Balance` (`0.99`), and `Sitting` (`0.98`) because it sees full visual context (floor, furniture, body orientation) rather than skeleton points alone.
  - Trade-off: larger weight size (`19.37 MB`), lower Fainting Precision (`79.2%`) due to background false positives, and relies on a rule engine rather than learned temporal weights for multi-frame dynamics.
- **Best for True Video Sequence Classification — `YOLO-Pose + Bi-LSTM`:**
  - Highest **3-Output Video Accuracy (`87.0%`)**, **3-Output Weighted F1 (`87.0%`)**, and **Fainting F1 (`86.0%`)** on `6,051` real video windows, with strong `Falling` F1 (`0.86`) and a compact **`9.01 MB`** footprint.
  - Privacy-preserving (operates on anonymized skeleton keypoints) and camera-distance invariant via torso normalization.
- **Best for Lightweight CPU Deployment & Minimal False Alarms — `MediaPipe Pose + CNN-BiLSTM-Attention`:**
  - Highest **Fainting Precision (`95.0%`)** (fewest false alarms) and **smallest total size (`7.75 MB`)**, running smoothly on CPU without requiring a GPU.
  - Doubles `Losing Balance` F1 (`0.39` vs `0.19`) compared to YOLO-Pose + Bi-LSTM thanks to 1D-CNN + Multi-Head Attention + acceleration features, though its lower Fainting Recall (`64.0%`) reflects MediaPipe's stricter single-person landmark detection on occluded/side-angle falls.

---

## 5. Repository Structure

```text
Mini-Project-002-Deep-Learning-/
├── README.md
├── Model Yolo26s/
│   ├── Faint_Detection_Model_YOLO26s.ipynb          # Full YOLO26s training (98 epochs) + test eval
│   ├── YOLO26s Results and Configurations.zip       # best.pt, args.yaml, CSV metrics & test plots
│   └── evaluation_metrics.json                      # Structured test evaluation summary
├── Model YoloPose + LSTM/
│   ├── YOLO_Pose_+_LSTM Model.ipynb                 # YOLO-Pose + Bi-LSTM training & evaluation
│   └── YOLO_Pose + LSTM Results and Configurations.zip
├── Model MediaPipe Pose+ LSTM/
│   ├── MediaPipe_Pose+_LSTM.ipynb                   # MediaPipe + CNN-BiLSTM-Attn training, eval & Streamlit app
│   └── MediaPipe_Pose + LSTM Results and Configurations.zip
└── Compare Model/
    ├── Compare_Models.ipynb                         # Automated 3-model evaluation & chart generator
    ├── yolo26_metrics_template.json                 # Schema template for plugging in new models
    └── comparison_outputs/                          # Exported CSV/MD matrices & 300-DPI PNG charts
```

---

## 6. Quick Start

### Re-run the 3-Model Comparison Dashboard
```bash
pip install pandas numpy matplotlib seaborn pillow
jupyter notebook "Compare Model/Compare_Models.ipynb"
```
Running all cells automatically reads each model's results archive (`*.zip`) and regenerates all tables and plots in `Compare Model/comparison_outputs/`.

### Run the Interactive FaintWatch Streamlit Demo (MediaPipe Pose + CNN-BiLSTM-Attn)
1. Unzip `Model MediaPipe Pose+ LSTM/MediaPipe_Pose + LSTM Results and Configurations.zip`.
2. Install dependencies and launch:
   ```bash
   pip install streamlit opencv-python-headless mediapipe tensorflow numpy
   streamlit run FaintWatch_MediaPipe_Outputs/app.py --server.headless true
   ```
3. Open `http://127.0.0.1:8501` in your browser and upload a test video clip.

---

> **Disclaimer:** FaintWatch is an academic deep learning prototype developed for **Mini-Project 002 (AI Engineering, Year 4)** and is not a certified medical or emergency-response system.

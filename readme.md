# 🥊 Real-Time Fight & Violence Detection System

A real-time computer vision and deep learning pipeline that detects violent altercations in both **live webcam feeds** and **recorded video files**. The system combines a **MobileNetV2 + LSTM** spatiotemporal classifier to detect violent motion with **YOLOv8** to localize individuals on screen.

---

## 📊 Performance Highlights (2,000-Video Dataset)

Trained on a balanced dataset of **2,000 videos** (1,000 Violence, 1,000 Non-Violence) using a stratified **70% Train / 15% Validation / 15% Test** split:

* **Overall Test Accuracy:** `87.0%` (260 / 300 unseen test videos correctly classified)
* **Fight Recall (Sensitivity):** `91.0%` (136 / 150 real fights successfully caught)
* **Non-Fight Precision:** `90.0%`
* **F1-Score:** `0.87`
* **Optimal Convergence:** Epoch 3 (`val_loss: 0.3044`) via `EarlyStopping` & `ModelCheckpoint`

---

## 🏗️ System Architecture & Workflow

```text
[Video / Webcam Input]
         │
         ├──► Frame Sampling (FPS Sync + 64x64 Resize + float32 Normalization)
         │           │
         │           ▼
         │    16-Frame Sliding Window Buffer
         │           │
         │           ▼
         │    MobileNetV2 (Spatial Feature Extractor)
         │           │
         │           ▼
         │    LSTM (Temporal Motion Analyzer) ──► Fight Probability (0.0 to 1.0)
         │
         └──► YOLOv8n (Object Detector) ────────► Person Bounding Boxes (Class 0)
                     │
                     ▼
        [Annotated Real-Time Display] (Red Box = FIGHT | Green Box = Safe)
```

---

## 🔄 Evolution: Previous Prototype vs. Final Production Version

| Feature / Area | Previous Prototype (v1) | Final Version (v2) | Why v2 Outperforms v1 |
| :--- | :--- | :--- | :--- |
| **Dataset Scale** | 400 videos (200 per class) | **2,000 videos** (1,000 per class) | 5x more training variety reduces overfitting to specific backgrounds or lighting. |
| **Data Splitting** | 2-Way Split (80% Train / 20% Test) | **3-Way Stratified Split** (70% Train / 15% Val / 15% Test) | Prevents data leakage; keeps a locked final test set untouched during tuning. |
| **Memory Efficiency** | Default `float64` arrays | **`float32` NumPy arrays + `.npy` caching** | Cuts RAM usage in half (preventing Google Colab crashes) and reloads preprocessed frames in 2 seconds. |
| **Training Control** | Fixed 10 epochs (saved final epoch) | **`EarlyStopping` + `ModelCheckpoint`** | Automatically halted overfitting at Epoch 8 and restored peak weights from Epoch 3 (`val_loss: 0.3044`). |
| **Evaluation** | Basic accuracy print only | **Loss/Accuracy Curves + Confusion Matrix** | Exposed high Fight Recall (`91%`) and verified generalization before deployment. |
| **Inference Pipeline** | Single-clip offline prediction | **Sliding Window Buffer + YOLOv8 + FPS Sync** | Continuously analyzes the latest 16 frames in real time and draws bounding boxes around people. |

---

## 🧩 Code Breakdown: What Each Function Does

### 1. Data Preprocessing (`preprocess.py` / Colab)
* **`get_frames_fast(video_path, seq_len=16)`**
  * Opens a video file via OpenCV (`cv2.VideoCapture`) and reads up to 80 frames.
  * Uses `np.linspace` to pick **16 evenly spaced frames** from start to finish so the model captures the full action regardless of video length.
  * Resizes each frame to `64x64`, normalizes pixel values to `[0, 1]`, and casts to `np.float32` to save memory.
* **`load_data(folder, label)`**
  * Loops through the `Violence` (`1`) and `NonViolence` (`0`) directories, extracts 16-frame sequences, filters out corrupted/short clips, and compiles the final dataset arrays (`X_data.npy` and `y_data.npy`).

### 2. Model Architecture & Training (`train.py` / Colab)
* **`TimeDistributed(MobileNetV2)` + `GlobalAveragePooling2D()`**
  * Applies a pre-trained **MobileNetV2** (ImageNet weights, frozen base) across all 16 frames independently to extract spatial features (limbs, posture, proximity) without heavy computation.
* **`LSTM(64)` + `Dropout(0.3)` + `Dense(1, activation='sigmoid')`**
  * Analyzes how spatial features change *over time* across the 16 frames to distinguish sudden punches/kicks from normal walking or hugging, outputting a single fight probability.
* **`ModelCheckpoint` & `EarlyStopping`**
  * Monitors `val_loss` after every epoch, saves only the lowest-loss weights (`best_fight_model.h5`), and halts training if validation loss fails to improve for 5 consecutive epochs.

### 3. Real-Time Inference (`detect_fight.py` / VS Code)
* **FPS Synchronization (`skip = max(1, int(fps / 30))`)**
  * Normalizes playback speed for high-FPS videos (e.g., 60 FPS) so temporal motion matches the ~30 FPS speed seen during training.
* **Rolling 16-Frame Buffer (`buffer.pop(0)`)**
  * Maintains a real-time queue of the 16 most recent frames. As each new frame arrives, the oldest frame drops out and `best_fight_model.h5` predicts the updated fight score (`pred_score > 0.50`).
* **YOLOv8 Person Localization (`yolo_model(frame)`)**
  * Detects all humans (`class == 0`) in the 640x360 frame and draws **Red (`FIGHT`)** or **Green (`Safe`)** bounding boxes with live confidence percentages.

---

## 🚀 How to Run Locally (VS Code)

### 1. Project Structure
```text
Fight-Detection-Project/
├── best_fight_model.h5   # Trained MobileNetV2 + LSTM weights
├── yolov8n.pt            # YOLOv8 Nano weights (auto-downloads on first run)
├── detect_fight.py       # Real-time webcam & video inference script
└── README.md             # Project documentation
```

### 2. Install Dependencies
```bash
pip install opencv-python numpy tensorflow ultralytics scikit-learn matplotlib
```

### 3. Run Inference
Open `detect_fight.py` and set your video source on Line 11:
* **Webcam:** `cap = cv2.VideoCapture(0)`
* **Video File:** `cap = cv2.VideoCapture("your_video.mp4")`

Then run:
```bash
python detect_fight.py
```
Press **`q`** on the video window to exit.

---

## 🛠️ Tech Stack
* **Deep Learning:** TensorFlow / Keras (MobileNetV2, LSTM)
* **Object Detection:** Ultralytics YOLOv8
* **Computer Vision:** OpenCV (`cv2`), NumPy
* **Evaluation & Visualization:** Scikit-Learn, Matplotlib

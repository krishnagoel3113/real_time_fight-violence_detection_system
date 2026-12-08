import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# 1. Load both models 
yolo_model = YOLO("yolov8n.pt")
fight_model = load_model("best_fight_model.h5")

# 2. Choose input: 
# Use 0 for Laptop Webcam, or "V_162.mp4" for a video file
# cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("V_213.mp4")
cap = cv2.VideoCapture("testVideo.mp4")


# Sync frame rate ,so high-FPS videos match training speed
fps = cap.get(cv2.CAP_PROP_FPS)
skip = max(1, int(fps / 30)) if fps > 0 else 1

buffer = []
is_fight = False
pred_score = 0.0
frame_count = 0

print("Press 'q' on the video window to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % skip != 0:
        continue

    # Resize display frame to standard 640x360
    frame = cv2.resize(frame, (640, 360))

    # --- Step A: Fight Classification (MobileNetV2 + LSTM) ---
    small = (cv2.resize(frame, (64, 64)) / 255.0).astype(np.float32)
    buffer.append(small)
    
    # Keep a rolling window of the latest 16 frames
    if len(buffer) > 16:
        buffer.pop(0)
    
    if len(buffer) == 16:
        pred_score = fight_model.predict(np.array([buffer]), verbose=0)[0][0]
        is_fight = pred_score > 0.50  # Matches your 87% test threshold

    # Step B: Person Detection (YOLOv8)
    results = yolo_model(frame, verbose=False)
    
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # Class 0 = Person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 0, 255) if is_fight else (0, 255, 0)
                label = f"FIGHT ({pred_score*100:.0f}%)" if is_fight else f"Safe ({(1-pred_score)*100:.0f}%)"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Real-Time Fight Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

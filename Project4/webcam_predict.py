import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

# Load trained CNN model
model = load_model("model/asl_model.h5")

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"]

cap = cv2.VideoCapture(0)

# Prediction smoothing
pred_queue = deque(maxlen=10)
CONFIDENCE_THRESHOLD = 30  # low because ASL CNNs are weak on webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI (same as dataset hand position)
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    # Preprocessing (MUST MATCH TRAINING)
    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype("float32") / 255.0
    roi = np.reshape(roi, (1, 64, 64, 3))

    preds = model.predict(roi, verbose=0)[0]
    confidence = np.max(preds) * 100
    index = np.argmax(preds)

    if confidence >= CONFIDENCE_THRESHOLD:
        pred_queue.append(index)
        final_index = max(set(pred_queue), key=pred_queue.count)
        label = labels[final_index]
    else:
        label = "NOTHING"

    # UI
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
    cv2.putText(
        frame,
        f"{label} {confidence:.1f}%",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,0),
        2
    )

    cv2.imshow("ASL Webcam CNN", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
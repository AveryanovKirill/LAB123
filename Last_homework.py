import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")
cap = cv2.VideoCapture(0)

print("ESC = выход")

COLOR = (80, 200, 255)
ALPHA = 0.45

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    overlay = frame.copy()

    for r in results:
        if r.masks is None:
            continue

        for i in range(len(r.masks.data)):
            if model.names[int(r.boxes.cls[i])] != "person":
                continue

            mask = r.masks.data[i].cpu().numpy()
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            mask = mask > 0.5

            color_layer = np.zeros_like(frame)
            color_layer[mask] = COLOR

            overlay = cv2.addWeighted(overlay, 1.0, color_layer, ALPHA, 0)

            # bounding box
            x1, y1, x2, y2 = map(int, r.boxes.xyxy[i])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR, 2)

    cv2.imshow("Hand Segmentation", overlay)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

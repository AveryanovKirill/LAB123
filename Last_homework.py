import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")
cap = cv2.VideoCapture(0)

TARGET_AREA = 60000
KP_ANG, KP_LIN = 0.003, 0.000002
DEAD_X, DEAD_A = 15, 3000
COLOR, ALPHA = (80, 200, 255), 0.45


while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w = frame.shape[:2]
    cx_img = w / 2

    r = model(frame, conf=0.4, verbose=False)[0]
    overlay = frame.copy()

    status = "NO TARGET"
    turn = dist = "—"
    lin = ang = 0.0
    area = 0

    if r.masks is not None:
        best_mask = None
        best_area = 0
        best_i = -1

        for i in range(len(r.masks.data)):
            if model.names[int(r.boxes.cls[i])] != "person":
                continue
            m = r.masks.data[i].cpu().numpy()
            m = cv2.resize(m, (w, h)) > 0.5
            a = int(m.sum())
            if a > best_area:
                best_area, best_mask, best_i = a, m, i

        if best_i != -1:
            status = "TRACKING"
            area = best_area

            layer = np.zeros_like(frame)
            layer[best_mask] = COLOR
            overlay = cv2.addWeighted(overlay, 1.0, layer, ALPHA, 0)

            x1, y1, x2, y2 = map(int, r.boxes.xyxy[best_i])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR, 2)

            ys, xs = np.where(best_mask)
            if len(xs) > 0:
                cx = float(xs.mean())
                cy = float(ys.mean())
                cv2.circle(overlay, (int(cx), int(cy)), 5, (0, 0, 255), -1)

                err_x = cx - cx_img
                err_a = area - TARGET_AREA
                if abs(err_x) < DEAD_X: err_x = 0.0
                if abs(err_a) < DEAD_A: err_a = 0.0

                ang = -KP_ANG * err_x
                lin = -KP_LIN * err_a

                turn = "LEFT" if err_x < 0 else "RIGHT" if err_x > 0 else "OK"
                dist = "TOO FAR" if err_a < 0 else "TOO CLOSE" if err_a > 0 else "OK"

    cv2.putText(overlay, f"STATUS: {status}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"TURN: {turn}   DIST: {dist}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)


    cv2.imshow("Servo", overlay)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key == ord('s'):
        cv2.imwrite("servo.png", overlay)
        print("Saved: servo.png")
    if key in (ord('+'), ord('=')):
        TARGET_AREA += 5000
        print("TARGET_AREA =", TARGET_AREA)
    if key in (ord('-'), ord('_')):
        TARGET_AREA = max(5000, TARGET_AREA - 5000)
        print("TARGET_AREA =", TARGET_AREA)

cap.release()
cv2.destroyAllWindows()

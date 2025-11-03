import cv2
import numpy as np
import math

src = 0
color = "red"
show_tracks = True

PRESETS = {
    "red": [(161, 155, 84), (179, 255, 255)],
    "blue": [(94, 70, 2), (126, 255, 255)],
    "green": [(36, 0, 0), (86, 255, 255)],
    "yellow": [(20, 110, 110), (40, 255, 255)],
}

(hmin, smin, vmin), (hmax, smax, vmax) = PRESETS[color]
lower = np.array([hmin, smin, vmin], np.uint8)
upper = np.array([hmax, smax, vmax], np.uint8)


cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Не удалось открыть камеру")
    exit()

print("Камера запущена. Нажми Q для выхода.")

if show_tracks:
    cv2.namedWindow("Trackbars")
    cv2.createTrackbar("H min", "Trackbars", hmin, 179, lambda x: None)
    cv2.createTrackbar("S min", "Trackbars", smin, 255, lambda x: None)
    cv2.createTrackbar("V min", "Trackbars", vmin, 255, lambda x: None)
    cv2.createTrackbar("H max", "Trackbars", hmax, 179, lambda x: None)
    cv2.createTrackbar("S max", "Trackbars", smax, 255, lambda x: None)
    cv2.createTrackbar("V max", "Trackbars", vmax, 255, lambda x: None)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось считать кадр")
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if show_tracks:
        lower = np.array([cv2.getTrackbarPos("H min", "Trackbars"),
                          cv2.getTrackbarPos("S min", "Trackbars"),
                          cv2.getTrackbarPos("V min", "Trackbars")], np.uint8)
        upper = np.array([cv2.getTrackbarPos("H max", "Trackbars"),
                          cv2.getTrackbarPos("S max", "Trackbars"),
                          cv2.getTrackbarPos("V max", "Trackbars")], np.uint8)

    mask = cv2.inRange(hsv, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = frame.copy()

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area > 300:
            cv2.drawContours(overlay, [cnt], -1, (0,255,0), 2)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"]/M["m00"])
                cy = int(M["m01"]/M["m00"])
                cv2.circle(overlay, (cx, cy), 5, (0,0,255), -1)

    cv2.imshow("Mask", mask)
    cv2.imshow("Detection", overlay)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
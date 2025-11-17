import cv2
import numpy as np
import pandas as pd
import glob
import os

image_folder = "aruco_images"
image_files = glob.glob(os.path.join(image_folder, "*.*"))
print(f"Найдено изображений: {len(image_files)}")

fx = 933.0
fy = 945.0
cx = 472.86
cy = 604.33

camera_matrix = np.array([[fx, 0, cx],
                           [0, fy, cy],
                           [0, 0, 1]], dtype=np.float32)

dist_coeffs = np.zeros(5, dtype=np.float32)
marker_size = 0.1

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

results = []

for filename in image_files:
    print(f"\nОбработка: {filename}")
    image = cv2.imread(filename)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        print("Маркер не найден")
        results.append({"Изображение": os.path.basename(filename),
                        "Расстояние по ArUco, м": None})
        continue

    obj_points = np.array([
        [-marker_size/2,  marker_size/2, 0],
        [ marker_size/2,  marker_size/2, 0],
        [ marker_size/2, -marker_size/2, 0],
        [-marker_size/2, -marker_size/2, 0]
    ], dtype=np.float32)

    img_points = corners[0].reshape(4, 2)

    success, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)

    if not success:
        results.append({"Изображение": os.path.basename(filename),
                        "Расстояние по ArUco, м": None})
        continue

    distance = np.linalg.norm(tvec)
    print(f"Маркер ID {ids[0][0]} найден")
    print(f"Расстояние: {distance:.3f} м")

    results.append({"Изображение": os.path.basename(filename),
                    "Расстояние по ArUco, м": round(distance, 3)})

df = pd.DataFrame(results)
print("Таблица")
print(df.to_string(index=False))



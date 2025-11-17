import cv2
import glob
import numpy as np
import os

image_folder = 'chessboard_images'

chessboard_size = (8, 5)
square_size = 2.0
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints = []

images = glob.glob(os.path.join(image_folder, '*.jpg'))
print(f"Найдено изображений: {len(images)}")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
    if ret:
        objpoints.append(objp)
        imgpoints.append(corners)
    else:
        print(f"Углы не найдены на изображении: {fname}")


ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)


print("\nМатрица камеры")
print(mtx)


fx = mtx[0, 0]
fy = mtx[1, 1]
cx = mtx[0, 2]
cy = mtx[1, 2]

print("\nФокусные расстояния")
print(f"fx = {fx}")
print(f"fy = {fy}")

print("\nКоординаты оптического центра")
print(f"cx = {cx}")
print(f"cy = {cy}")
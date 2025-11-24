import os
import glob
import cv2
import torch
import numpy as np
import pandas as pd
from depth_anything_v2.dpt import DepthAnythingV2

device = "cuda" if torch.cuda.is_available() else "cpu"

model = DepthAnythingV2(
    encoder="vits",
    features=64,
    out_channels=[48, 96, 192, 384]
)
state = torch.load("depth_anything_v2_vits.pth", map_location=device)
model.load_state_dict(state)
model.to(device).eval()

folder = "aruco_images_2"
image_files = sorted(glob.glob(os.path.join(folder, "*.*")))

fx = 933.0
fy = 945.0
cx = 472.86
cy = 604.33
camera_matrix = np.array([[fx, 0, cx],
                           [0, fy, cy],
                           [0, 0, 1]], dtype=np.float32)
dist_coeffs = np.zeros(5, dtype=np.float32)
marker_size = 0.05

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, params)

rows = []

for image_path in image_files:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        continue
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        depth_metric = model.infer_image(img_rgb)

    depth_metric = np.array(depth_metric)
    depth_rel = (depth_metric - depth_metric.min()) / (depth_metric.max() - depth_metric.min() + 1e-8)

    corners, ids, _ = detector.detectMarkers(img_rgb)
    if ids is None:
        continue

    ids_flat = ids.flatten()
    order = np.argsort(ids_flat)
    ids_flat = ids_flat[order]
    corners = [corners[i] for i in order]

    ids_flat = ids_flat[:3]
    corners = corners[:3]

    for i, mid in enumerate(ids_flat):
        pts = corners[i][0]

        obj = np.array([
            [-marker_size / 2, marker_size / 2, 0],
            [marker_size / 2, marker_size / 2, 0],
            [marker_size / 2, -marker_size / 2, 0],
            [-marker_size / 2, -marker_size / 2, 0],
        ], dtype=np.float32)

        ok, rvec, tvec = cv2.solvePnP(obj, pts, camera_matrix, dist_coeffs)
        if not ok:
            continue

        d_cv = float(np.linalg.norm(tvec))
        cx_pix = int(np.mean(pts[:, 0]))
        cy_pix = int(np.mean(pts[:, 1]))
        d_metric = float(depth_metric[cy_pix, cx_pix])
        d_rel = float(depth_rel[cy_pix, cx_pix])

        rows.append([
            os.path.basename(image_path),
            int(mid),
            round(d_metric, 3),
            round(d_cv, 3),
            round(d_rel, 3)
        ])

df = pd.DataFrame(rows, columns=["Image", "MarkerID", "DepthAnything_m", "OpenCV_m", "RelativeDepth"])
print(df.to_string(index=False))

results = {}
for img in df["Image"].unique():
    sub = df[df["Image"] == img].sort_values("MarkerID")
    if len(sub) >= 3:
        d1, d2, d3 = sub["OpenCV_m"].values[:3]
        r1, r2, r3 = sub["RelativeDepth"].values[:3]
        ratio_cv = (d1 - d2) / (d2 - d3)
        ratio_rel = (r1 - r2) / (r2 - r3)
        results[img] = (round(ratio_cv, 3), round(ratio_rel, 3))

print("\nОтношения (1-2)/(2-3):")
for img, (cv_r, rel_r) in results.items():
    print(f"{img}: OpenCV={cv_r}, RelativeDepth={rel_r}")

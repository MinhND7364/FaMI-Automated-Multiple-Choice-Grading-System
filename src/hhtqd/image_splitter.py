from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (2255, 3151)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(input_dir: str | Path) -> list[Path]:
    directory = Path(input_dir)
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )


def split_image(image_path: str | Path, json_dir: str | Path, debug: bool = True):
    image_path = Path(image_path)
    json_dir = Path(json_dir)
    json_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")

    image = cv2.resize(image, IMAGE_SIZE)
    img_debug = image.copy() if debug else None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_candidates = []
    small_candidates = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h
        if rect_area < 250 or rect_area > 6500:
            continue

        aspect = float(w) / h
        rect = cv2.minAreaRect(cnt)
        box_area = rect[1][0] * rect[1][1]
        if box_area == 0:
            continue

        extent_rot = cv2.contourArea(cnt) / float(box_area)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
        vertices = len(approx)

        if 0.75 <= aspect <= 1.35 and extent_rot > 0.81 and vertices <= 6:
            score = extent_rot - abs(1.0 - aspect)
            rect_value = [x, y, x + w, y + h]
            if 1900 < rect_area < 5500:
                large_candidates.append({"rect": rect_value, "score": score})
            elif 350 < rect_area < 1800:
                small_candidates.append({"rect": rect_value, "score": score})

    if len(large_candidates) < 4:
        raise ValueError(f"Không tìm đủ 4 neo lớn ({len(large_candidates)}/4).")

    large_candidates.sort(key=lambda item: item["score"], reverse=True)
    best_large = [item["rect"] for item in large_candidates[:4]]
    large_contours = np.array(best_large)
    large_contours = large_contours[large_contours[:, 1].argsort()]
    top_left = large_contours[:2][large_contours[:2, 0].argsort()][0]
    bottom_left = min(large_contours[2:], key=lambda x: x[0])

    valid_small = []
    for item in small_candidates:
        rect = item["rect"]
        if top_left[1] + 25 < rect[1] < bottom_left[1] - 25:
            valid_small.append(item)

    if len(valid_small) < 15:
        raise ValueError(f"Thiếu neo phụ (tìm thấy {len(valid_small)}).")

    valid_small.sort(key=lambda item: item["score"], reverse=True)
    best_small_rects = [item["rect"] for item in valid_small[:19]]

    small_contours = np.array(best_small_rects)
    pts_sorted_by_y = small_contours[small_contours[:, 1].argsort()]
    row_3 = pts_sorted_by_y[-5:]
    row_3 = row_3[row_3[:, 0].argsort()]
    row_2 = pts_sorted_by_y[-10:-5]
    row_2 = row_2[row_2[:, 0].argsort()]
    row_1 = pts_sorted_by_y[-15:-10]
    row_1 = row_1[row_1[:, 0].argsort()]
    upper_points = pts_sorted_by_y[:-15]

    def get_cx(square):
        return int(square[0] + (square[2] - square[0]) // 2)

    cx1 = [get_cx(point) for point in row_1]
    cx2 = [get_cx(point) for point in row_2]
    coords = {}

    if len(upper_points) > 2:
        y_top_header = int(np.min(upper_points[:, 1])) - 15
    else:
        y_top_header = int(np.min(row_1[:, 1])) - 650

    y_mid1 = int(np.min(row_1[:, 1])) - 15
    y_mid2 = int(np.min(row_2[:, 1])) - 15
    y_bot = int(np.max(row_3[:, 1])) + 25

    left_bound = int(top_left[2]) - 10
    mid_anchors = upper_points[upper_points[:, 1].argsort()][-2:]
    mid_anchors = mid_anchors[mid_anchors[:, 0].argsort()]

    if len(mid_anchors) >= 2:
        divider_x = int(mid_anchors[0][0]) + 20
        made_right_x = int(mid_anchors[1][2])
    else:
        divider_x = int(cx1[0] + (cx1[1] - cx1[0]) * 0.15)
        made_right_x = int(cx1[1])

    coords["MSSV"] = [left_bound, y_top_header, divider_x, y_mid1]
    coords["Ma_De"] = [divider_x, y_top_header, made_right_x, y_mid1]

    for idx in range(4):
        right_x = int(cx1[idx + 1]) if idx < 3 else int(cx1[idx] + (cx1[idx] - cx1[idx - 1]))
        coords[f"PHAN_I_cum_{idx + 1}"] = [int(cx1[idx]), y_mid1, right_x, y_mid2]

    for idx in range(4):
        right_x = int(cx2[idx + 1]) if idx < 3 else int(cx2[idx] + (cx2[idx] - cx2[idx - 1]))
        coords[f"PHAN_II_cum_{idx + 1}"] = [int(cx2[idx]), y_mid2, right_x, y_bot]

    (json_dir / f"{image_path.stem}.json").write_text(
        json.dumps(coords, indent=2), encoding="utf-8"
    )

    cropped_images = {}
    for key, (x1, y1, x2, y2) in coords.items():
        y1, y2 = max(0, y1), min(image.shape[0], y2)
        x1, x2 = max(0, x1), min(image.shape[1], x2)
        cropped_images[key] = image[y1:y2, x1:x2]

    if img_debug is not None:
        for x1, y1, x2, y2 in best_large:
            cv2.rectangle(img_debug, (x1, y1), (x2, y2), (0, 255, 0), 4)
        for x1, y1, x2, y2 in best_small_rects:
            cv2.rectangle(img_debug, (x1, y1), (x2, y2), (0, 0, 255), 4)
        for key, (x1, y1, x2, y2) in coords.items():
            cv2.rectangle(img_debug, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(
                img_debug,
                key,
                (x1 + 10, y1 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2,
            )

    return cropped_images, img_debug, image

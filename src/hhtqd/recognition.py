from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class RecognitionResult:
    boxes: list[tuple[float, float, int, float]]
    debug_image: np.ndarray


def prepare_canvas(image: np.ndarray) -> np.ndarray:
    image_h, image_w = image.shape[:2]
    if image_w > 640 or image_h > 640:
        if image_w > image_h:
            new_w = 640
            new_h = int(image_h / image_w * 640)
        else:
            new_h = 640
            new_w = int(image_w / image_h * 640)
        image = cv2.resize(image, (new_w, new_h))
    else:
        new_w, new_h = image_w, image_h

    pad_w = 640 - new_w
    pad_h = 640 - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[255, 255, 255]
    )


def run_yolo(
    model,
    image: np.ndarray,
    info_block: bool = False,
    conf: float = 0.5,
) -> RecognitionResult:
    canvas = prepare_canvas(image)
    results = model(canvas, agnostic_nms=True, conf=conf, verbose=False)
    boxes_out: list[tuple[float, float, int, float]] = []
    filtered = []
    centers = []

    for result in results:
        boxes = result.boxes.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        for idx in range(len(boxes)):
            box = boxes[idx]
            class_id = int(class_ids[idx])
            score = float(scores[idx])
            x_min, y_min, x_max, y_max = box.xyxy[0]
            width = x_max - x_min
            height = y_max - y_min
            min_size = min(width, height)
            max_size = max(width, height)

            if info_block:
                keep = min_size > 28 and max_size < 45
                if class_id == 0 and score < 0.85:
                    class_id = 1
            else:
                keep = min_size > 31 and max_size < 60
                if class_id == 0 and score < 0.8:
                    class_id = 1

            if not keep:
                continue

            center_x = float((x_min + x_max) / 2)
            center_y = float((y_min + y_max) / 2)
            if info_block:
                boxes_out.append((center_x, center_y, class_id, score))
            else:
                centers.append(center_x)
                filtered.append((box, class_id, score, center_x, center_y))

    if not info_block and filtered:
        centers.sort()
        columns = []
        current = [centers[0]]
        for idx in range(1, len(centers)):
            if centers[idx] - centers[idx - 1] <= 5:
                current.append(centers[idx])
            else:
                columns.append(current)
                current = [centers[idx]]
        columns.append(current)
        columns_to_keep = [col for col in columns if len(col) >= 4]
        for box, class_id, score, center_x, center_y in filtered:
            if any(center_x in col for col in columns_to_keep):
                boxes_out.append((center_x, center_y, class_id, score))

    for center_x, center_y, class_id, score in boxes_out:
        side = 18
        x1 = int(center_x - side)
        y1 = int(center_y - side)
        x2 = int(center_x + side)
        y2 = int(center_y + side)
        color = (0, 0, 255) if class_id == 0 else (255, 0, 0)
        label = "Filled" if class_id == 0 else "Empty"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"{label}: {score:.2f}",
            (x1, max(y1 - 5, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    return RecognitionResult(boxes_out, canvas)


def kmeans_processing(
    boxes: list[tuple[float, float, int, float]],
    num_center_x: int,
    num_center_y: int,
) -> np.ndarray:
    if not boxes:
        return np.ones((num_center_y, num_center_x), dtype=int)

    arr = np.array(boxes)
    list_x = arr[:, 0]
    list_y = arr[:, 1]
    n_clusters_x = min(num_center_x, len(np.unique(list_x)))
    n_clusters_y = min(num_center_y, len(np.unique(list_y)))
    if n_clusters_x < num_center_x or n_clusters_y < num_center_y:
        return np.ones((num_center_y, num_center_x), dtype=int)

    kmeans_x = KMeans(n_clusters=num_center_x, n_init=10, random_state=0).fit(list_x.reshape(-1, 1))
    kmeans_y = KMeans(n_clusters=num_center_y, n_init=10, random_state=0).fit(list_y.reshape(-1, 1))
    matrix = np.ones((num_center_y, num_center_x), dtype=int)

    sorted_centers_x = np.sort(kmeans_x.cluster_centers_.flatten())
    sorted_centers_y = np.sort(kmeans_y.cluster_centers_.flatten())

    for point in boxes:
        x_value, y_value, class_id, _score = point
        center_idx_x = np.argmin(np.abs(sorted_centers_x - x_value))
        center_idx_y = np.argmin(np.abs(sorted_centers_y - y_value))
        matrix[center_idx_y, center_idx_x] = int(class_id)

    return matrix


def decode_number(matrix: np.ndarray) -> str:
    filled = 1 - matrix
    result = ""
    for col in range(filled.shape[1]):
        filled_count = int(np.sum(filled[:, col] > 0))
        if filled_count != 1:
            result += "-"
        else:
            result += str(int(np.argmax(filled[:, col])))
    return result


def decode_part1(matrix: np.ndarray) -> list[str]:
    filled = 1 - matrix
    options = ["A", "B", "C", "D"]
    answers = []
    for row in range(filled.shape[0]):
        filled_count = int(np.sum(filled[row, :] > 0))
        if filled_count != 1:
            answers.append("-")
        else:
            answers.append(options[int(np.argmax(filled[row, :]))])
    return answers


def decode_part2(matrix: np.ndarray) -> tuple[list[str], list[str]]:
    filled = 1 - matrix
    q1_matrix = filled[:, 0:2]
    q2_matrix = filled[:, 2:4]

    def process(q_mat: np.ndarray) -> list[str]:
        answers = []
        for row in range(q_mat.shape[0]):
            filled_count = int(np.sum(q_mat[row, :] > 0))
            if filled_count != 1:
                answers.append("-")
            else:
                idx = int(np.argmax(q_mat[row, :]))
                answers.append("Đ" if idx == 0 else "S")
        return answers

    return process(q1_matrix), process(q2_matrix)

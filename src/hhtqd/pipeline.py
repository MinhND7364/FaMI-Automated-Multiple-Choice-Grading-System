from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .grading import grade_answers, load_answer_key, records_to_excel
from .image_splitter import list_images, split_image
from .recognition import (
    decode_number,
    decode_part1,
    decode_part2,
    kmeans_processing,
    run_yolo,
)


@dataclass
class PipelineConfig:
    input_dir: Path
    answer_key_path: Path
    model_path: Path
    output_dir: Path
    conf: float = 0.5


def create_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "crops": output_dir / "crops",
        "json": output_dir / "json_coords",
        "debug": output_dir / "debug",
        "reports": output_dir / "reports",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def stack_debug_images(images: list[np.ndarray]) -> np.ndarray | None:
    valid = [img for img in images if img is not None and img.size > 0]
    if not valid:
        return None
    resized = [cv2.resize(img, (320, 320)) for img in valid]
    rows = []
    for idx in range(0, len(resized), 3):
        row = resized[idx:idx + 3]
        while len(row) < 3:
            row.append(np.full_like(resized[0], 255))
        rows.append(cv2.hconcat(row))
    return cv2.vconcat(rows)


def process_image(image_path: Path, model, answer_key, paths: dict[str, Path], conf: float = 0.5) -> dict:
    warnings = []
    answers: dict[str, str] = {}
    debug_tiles = []

    try:
        cropped, split_debug, _normalized = split_image(image_path, paths["json"], debug=True)
    except Exception as exc:
        return {
            "Tên file ảnh": image_path.name,
            "MSSV": "",
            "Mã đề": "",
            "Điểm số": 0.0,
            "Chi tiết đáp án từng câu": "",
            "Trạng thái": "Cần chú ý",
            "Cảnh báo": f"Lỗi cắt ảnh: {exc}",
            "Ảnh debug": "",
        }

    for name, crop in cropped.items():
        crop_path = paths["crops"] / f"{image_path.stem}_{name}.png"
        cv2.imwrite(str(crop_path), crop)

    mssv_result = run_yolo(model, cropped["MSSV"], info_block=True, conf=conf)
    made_result = run_yolo(model, cropped["Ma_De"], info_block=True, conf=conf)
    debug_tiles.extend([mssv_result.debug_image, made_result.debug_image])

    mssv = decode_number(kmeans_processing(mssv_result.boxes, 9, 10))
    exam_code = decode_number(kmeans_processing(made_result.boxes, 3, 10))

    part1_answers = []
    for idx in range(1, 5):
        result = run_yolo(model, cropped[f"PHAN_I_cum_{idx}"], conf=conf)
        debug_tiles.append(result.debug_image)
        matrix = kmeans_processing(result.boxes, 4, 4)
        part1_answers.extend(decode_part1(matrix))

    part2_answers = []
    for idx in range(1, 5):
        result = run_yolo(model, cropped[f"PHAN_II_cum_{idx}"], conf=conf)
        debug_tiles.append(result.debug_image)
        matrix = kmeans_processing(result.boxes, 4, 6)
        q1, q2 = decode_part2(matrix)
        part2_answers.extend([q1, q2])

    for idx, answer in enumerate(part1_answers, start=1):
        answers[f"P1_{idx:02d}"] = answer
    for idx, answer in enumerate(part2_answers, start=1):
        answers[f"P2_{idx:02d}"] = ",".join(answer)

    score, grade_warnings, question_details = grade_answers(exam_code, answers, answer_key)
    warnings.extend(grade_warnings)
    if "-" in mssv:
        warnings.append("MSSV tô sai hoặc bỏ trống")
    if "-" in exam_code:
        warnings.append("Mã đề tô sai hoặc bỏ trống")

    debug_mosaic = stack_debug_images(debug_tiles)
    debug_path = paths["debug"] / f"{image_path.stem}_debug.jpg"
    if debug_mosaic is not None:
        split_debug_small = cv2.resize(split_debug, (960, 1340))
        debug_mosaic = cv2.resize(debug_mosaic, (960, max(320, debug_mosaic.shape[0])))
        final_debug = cv2.vconcat([split_debug_small, debug_mosaic])
        cv2.imwrite(str(debug_path), final_debug)
    else:
        cv2.imwrite(str(debug_path), split_debug)

    detail = "; ".join([f"{k}={v}" for k, v in answers.items()])
    correct_detail = "; ".join(
        [f"{q}={d['dap_an_chuan']}" for q, d in question_details.items()]
    )
    score_detail = "; ".join(
        [f"{q}={d['diem_duoc']}" for q, d in question_details.items()]
    )
    return {
        "Tên file ảnh": image_path.name,
        "MSSV": mssv,
        "Mã đề": exam_code,
        "Điểm số": score,
        "Chi tiết đáp án từng câu": detail,
        "Đáp án chuẩn từng câu": correct_detail,
        "Điểm từng câu": score_detail,
        "Trạng thái": "Cần chú ý" if warnings else "Hợp lệ",
        "Cảnh báo": "; ".join(warnings),
        "Ảnh debug": str(debug_path),
    }


def run_batch(
    config: PipelineConfig,
    progress_callback=None,
) -> tuple[list[dict], Path]:
    paths = create_dirs(config.output_dir)
    answer_key = load_answer_key(config.answer_key_path)
    model = YOLO(str(config.model_path))
    image_paths = list(list_images(config.input_dir))
    total = len(image_paths)
    records = []
    for idx, image_path in enumerate(image_paths):
        records.append(process_image(image_path, model, answer_key, paths, conf=config.conf))
        if progress_callback is not None:
            progress_callback(idx + 1, total)
    report_path = records_to_excel(records, paths["reports"] / "ket_qua_cham_bai.xlsx")
    return records, report_path

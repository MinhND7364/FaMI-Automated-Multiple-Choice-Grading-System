from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import PipelineConfig, run_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chấm bài trắc nghiệm HHTQĐ hàng loạt.")
    parser.add_argument("--input", required=True, help="Thư mục chứa ảnh bài thi.")
    parser.add_argument("--answer-key", required=True, help="File đáp án .csv hoặc .xlsx.")
    parser.add_argument("--model", default="best.pt", help="File model YOLO .pt.")
    parser.add_argument("--output", default="outputs", help="Thư mục lưu kết quả.")
    parser.add_argument("--conf", type=float, default=0.5, help="Ngưỡng confidence YOLO.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig(
        input_dir=Path(args.input),
        answer_key_path=Path(args.answer_key),
        model_path=Path(args.model),
        output_dir=Path(args.output),
        conf=args.conf,
    )
    records, report_path = run_batch(config)
    print(f"Đã xử lý {len(records)} ảnh.")
    print(f"Đã xuất Excel: {report_path}")


if __name__ == "__main__":
    main()

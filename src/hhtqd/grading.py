from __future__ import annotations

from pathlib import Path

import pandas as pd


def normalize_answer(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    return text.replace("Đ", "D")


def load_answer_key(path: str | Path) -> dict[str, dict[str, dict[str, float | str]]]:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    required = {"ma_de", "cau", "dap_an"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"File đáp án thiếu cột: {', '.join(sorted(missing))}")

    answer_key: dict[str, dict[str, dict[str, float | str]]] = {}
    for _, row in df.iterrows():
        exam_code = normalize_answer(row["ma_de"])
        question = normalize_answer(row["cau"])
        answer = normalize_answer(row["dap_an"])
        raw_score = row["diem"] if "diem" in df.columns else None
        score = None if pd.isna(raw_score) else float(raw_score)
        answer_key.setdefault(exam_code, {})[question] = {
            "answer": answer,
            "score": score,
        }
    return answer_key


def grade_part2(student: str, correct: str, max_score: float = 0.75) -> float:
    """Chấm điểm Phần II theo cơ chế nhị phân:
    - Có ô trống hoặc tô đúp  → 0 điểm
    - Đúng hết mọi ý          → max_score
    - Sai bất kỳ ý nào         → 0 điểm
    """
    student_values = [normalize_answer(item) for item in student.replace("|", ",").split(",")]
    correct_values = [normalize_answer(item) for item in correct.replace("|", ",").split(",")]
    student_values = [item for item in student_values if item]
    correct_values = [item for item in correct_values if item]

    # Có ô trống hoặc tô đúp → 0 điểm ngay
    if any(v in {"-", "_"} for v in student_values):
        return 0.0

    if not correct_values or len(student_values) != len(correct_values):
        return 0.0

    # Phải đúng hết mọi ý mới được điểm
    all_correct = all(s == c for s, c in zip(student_values, correct_values))
    return max_score if all_correct else 0.0


def grade_answers(
    exam_code: str,
    answers: dict[str, str],
    answer_key,
) -> tuple[float, list[str], dict[str, dict]]:
    """Trả về (tổng điểm, danh sách cảnh báo, chi tiết từng câu).

    Chi tiết từng câu có dạng:
        {question: {"dap_an_chuan": str, "diem_duoc": float, "diem_toi_da": float}}
    """
    exam_code = normalize_answer(exam_code)
    if exam_code not in answer_key:
        return 0.0, [f"Không có đáp án cho mã đề {exam_code}"], {}

    score = 0.0
    warnings = []
    question_details: dict[str, dict] = {}
    key = answer_key[exam_code]

    for question, student_answer in answers.items():
        student_answer = normalize_answer(student_answer)

        if question not in key:
            warnings.append(f"{question}: thiếu đáp án chuẩn")
            question_details[question] = {"dap_an_chuan": "?", "diem_duoc": 0.0, "diem_toi_da": 0.0}
            continue

        correct = normalize_answer(key[question]["answer"])
        question_score = key[question]["score"]
        if question_score is None:
            question_score = 0.75 if question.startswith("P2_") else 0.25
        question_score = float(question_score)

        if question.startswith("P2_"):
            q_earned = grade_part2(student_answer, correct, question_score)
        elif student_answer == correct and student_answer not in {"-", "_"}:
            q_earned = question_score
        else:
            q_earned = 0.0

        score += q_earned
        question_details[question] = {
            "dap_an_chuan": correct,
            "diem_duoc": round(q_earned, 4),
            "diem_toi_da": question_score,
        }

    return round(score, 4), warnings, question_details


def records_to_excel(records: list[dict], output_path: str | Path) -> Path:
    """Xuất kết quả ra file Excel với định dạng chuyên nghiệp."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df = df.rename(columns={"Tên file ảnh": "Tên Ảnh"})
    df.insert(0, "TT", range(1, len(df) + 1))

    # Tự động bung chuỗi đáp án ra thành các cột để không cần sửa pipeline.py
    for i, row in df.iterrows():
        detail_str = row.get("Chi tiết đáp án từng câu", "")
        if isinstance(detail_str, str):
            parts = [p.strip() for p in detail_str.split(";") if p.strip()]
            for p in parts:
                if "=" not in p: continue
                k, v = p.split("=", 1)
                if k.startswith("P1_"):
                    q_num = int(k.split("_")[1])
                    df.at[i, f"Câu {q_num}"] = v
                elif k.startswith("P2_"):
                    q_num = int(k.split("_")[1])
                    sub_answers = v.split(",")
                    for sub_idx, ans in enumerate(sub_answers):
                        letter = chr(ord('a') + sub_idx)
                        df.at[i, f"Câu {q_num}_{letter}"] = ans

    # Xây dựng danh sách cột theo đúng yêu cầu
    desired_cols = ["TT", "Tên Ảnh", "MSSV", "Mã đề"]
    for idx in range(1, 17):
        desired_cols.append(f"Câu {idx}")
    for q_idx in range(1, 9):
        for letter in ['a', 'b', 'c', 'd', 'e', 'f']:
            desired_cols.append(f"Câu {q_idx}_{letter}")
            
    # Bổ sung các cột nghiệp vụ ở cuối để quản lý
    for col in ["Điểm số", "Trạng thái", "Cảnh báo"]:
        if col in df.columns:
            desired_cols.append(col)
            
    # Lọc và sắp xếp lại dataframe
    df = df.reindex(columns=desired_cols)
    columns = list(df.columns)

    wb = Workbook()
    ws = wb.active
    ws.title = "Ket qua cham bai"

    # ── Màu sắc & Style ────────────────────────────────────────────────────────
    HEADER_FILL   = PatternFill("solid", fgColor="1E3A5F")
    VALID_FILL    = PatternFill("solid", fgColor="DCFCE7")
    WARN_FILL     = PatternFill("solid", fgColor="FEE2E2")
    HEADER_FONT   = Font(color="FFFFFF", bold=True, size=11)
    VALID_FONT    = Font(color="166534", bold=True)
    WARN_FONT     = Font(color="B91C1C", bold=True)
    THIN          = Side(style="thin", color="D1D5DB")
    BORDER        = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
    CENTER        = Alignment(horizontal="center", vertical="center", wrap_text=True)
    CENTER_NW     = Alignment(horizontal="center", vertical="center", wrap_text=False)
    LEFT_WRAP     = Alignment(horizontal="left", vertical="top", wrap_text=True)

    # ── Độ rộng cột ────────────────────────────────────────────────────────────
    CENTER_COLS = {"TT", "MSSV", "Mã đề", "Điểm số", "Trạng thái"}

    # ── Dòng tiêu đề ───────────────────────────────────────────────────────────
    for ci, col in enumerate(columns, 1):
        cell = ws.cell(row=1, column=ci, value=col)
        cell.fill      = HEADER_FILL
        cell.font      = HEADER_FONT
        cell.alignment = CENTER
        cell.border    = BORDER
        
        # Độ rộng cột động
        if col == "Tên Ảnh":
            width = 28
        elif col in ["Cảnh báo"]:
            width = 45
        elif col in ["TT", "MSSV", "Mã đề", "Điểm số", "Trạng thái"]:
            width = 14
        else:
            width = 8 # Cho các cột Câu 1, Câu 1_a...
            
        ws.column_dimensions[get_column_letter(ci)].width = width
        
    ws.row_dimensions[1].height = 30


    # Chỉ số cột quan trọng
    status_ci = (columns.index("Trạng thái") + 1) if "Trạng thái" in columns else None
    score_ci  = (columns.index("Điểm số")    + 1) if "Điểm số"    in columns else None

    # ── Dòng dữ liệu ───────────────────────────────────────────────────────────
    for ri, row_vals in enumerate(df.itertuples(index=False), 2):
        vals = list(row_vals)
        raw_status = vals[status_ci - 1] if status_ci else ""
        is_warn  = str(raw_status) == "Cần chú ý"
        is_valid = str(raw_status) == "Hợp lệ"

        for ci, value in enumerate(vals, 1):
            col_name = columns[ci - 1]

            # Điểm số: làm tròn 2 chữ số
            if ci == score_ci:
                try:
                    cell = ws.cell(row=ri, column=ci, value=round(float(value), 2))
                    cell.number_format = "0.00"
                except (ValueError, TypeError):
                    cell = ws.cell(row=ri, column=ci, value=value)
            else:
                cell = ws.cell(row=ri, column=ci, value=value)

            # Tô màu cột Trạng thái
            if ci == status_ci:
                cell.fill = WARN_FILL if is_warn else (VALID_FILL if is_valid else PatternFill())
                cell.font = WARN_FONT  if is_warn else (VALID_FONT if is_valid else Font())
                cell.alignment = CENTER
            elif col_name in CENTER_COLS:
                cell.alignment = CENTER_NW
            else:
                cell.alignment = LEFT_WRAP

            cell.border = BORDER

    # ── Freeze & AutoFilter ─────────────────────────────────────────────────────
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}1"

    wb.save(output_path)
    return output_path

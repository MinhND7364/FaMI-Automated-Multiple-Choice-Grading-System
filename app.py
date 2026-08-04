from __future__ import annotations

from pathlib import Path

import re

import pandas as pd
import streamlit as st

from src.hhtqd.pipeline import PipelineConfig, run_batch

# ── Hằng số cố định ────────────────────────────────────────────────────────────
MODEL_PATH = Path("best.pt")
OUTPUT_DIR = Path("outputs")
CONF       = 0.5          # Ngưỡng confidence cố định

# ── Cấu hình trang ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HHTQĐ — Chấm bài trắc nghiệm",
    layout="wide",
    page_icon="🎓",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Header */
h1 { font-weight: 700 !important; letter-spacing: -0.5px; }

/* Metric cards */
[data-testid="stMetricValue"]  { font-size: 1.9rem !important; font-weight: 700; }
[data-testid="stMetricLabel"]  { font-size: 0.8rem !important; opacity: 0.65; }
[data-testid="metric-container"] {
    background: #f8faff;
    border: 1px solid #e3eaff;
    border-radius: 12px;
    padding: 16px 20px 12px;
}


/* Download button */
.stDownloadButton button { border-radius: 10px !important; }

/* Divider */
hr { border-color: #e2e8f0 !important; margin: 1.5rem 0 !important; }

/* Status badges in dataframe */
.stDataFrame { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Tiêu đề ────────────────────────────────────────────────────────────────────
st.markdown("# 🎓 Hệ thống Chấm thi Thông minh")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Cấu hình")

    st.markdown("##### 📂 Bước 1 — Ảnh bài thi")
    uploaded_images = []
    
    raw_uploads = st.file_uploader(
        "Ảnh bài thi",
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if raw_uploads:
        # Lọc chỉ lấy file ảnh (đề phòng user kéo cả thư mục chứa file rác)
        uploaded_images = [f for f in raw_uploads if f.name.lower().endswith(('.png', '.jpg', '.jpeg'))]
        st.caption(f"✅ Đã nhận diện **{len(uploaded_images)}** ảnh hợp lệ từ dữ liệu tải lên")

    st.markdown("##### 📋 Bước 2 — File đáp án chuẩn")
    uploaded_answer_key = st.file_uploader(
        "File đáp án",
        type=["csv", "xlsx"],
        label_visibility="collapsed",
        help="File .csv hoặc .xlsx chứa ma trận đáp án và barem điểm",
    )
    if uploaded_answer_key:
        st.caption(f"✅ **{uploaded_answer_key.name}**")

    st.divider()

    can_run = bool(uploaded_images and uploaded_answer_key)
    run_clicked = st.button(
        "🚀 Khởi chạy chấm bài",
        type="primary",
        use_container_width=True,
        disabled=not can_run,
    )
    if not can_run:
        missing = []
        if not uploaded_images:     missing.append("ảnh bài thi")
        if not uploaded_answer_key: missing.append("file đáp án")
        st.caption(f"⚠️ Cần có: {' và '.join(missing)}.")

# ── Bước 3: Chạy Pipeline ─────────────────────────────────────────────────────
if run_clicked and uploaded_images and uploaded_answer_key:
    temp_dir = OUTPUT_DIR / "temp_upload"
    temp_dir.mkdir(parents=True, exist_ok=True)
    for f in temp_dir.glob("*"):
        if f.is_file():
            try: f.unlink()
            except: pass

    progress = st.progress(0, text="Đang chuẩn bị dữ liệu...")
    progress.progress(5, text="Đang lưu ảnh tải lên...")
    n = len(uploaded_images)
    for i, img in enumerate(uploaded_images):
        (temp_dir / img.name).write_bytes(img.read())
        if n > 0:
            progress.progress(int((i + 1) / n * 30), text=f"Đang lưu ảnh {i + 1}/{n}...")
    input_dir_for_pipeline = temp_dir

    suffix = Path(uploaded_answer_key.name).suffix
    answer_key_path = temp_dir / f"answer_key{suffix}"
    answer_key_path.write_bytes(uploaded_answer_key.read())
    progress.progress(35, text="Đang khởi tạo pipeline...")

    config = PipelineConfig(
        input_dir=input_dir_for_pipeline,
        answer_key_path=answer_key_path,
        model_path=MODEL_PATH,
        output_dir=OUTPUT_DIR,
        conf=CONF,
    )

    try:
        def on_progress(current: int, total: int) -> None:
            pct = 35 + int(current / total * 65)
            progress.progress(pct, text=f"Đang xử lý ảnh {current}/{total}...")

        records, report_path = run_batch(config, progress_callback=on_progress)
        progress.progress(100, text="✅ Hoàn tất!")
        st.success(f"✅ Đã xử lý **{len(records)}** bài thi thành công!")
        st.session_state.update({
            "records": records,
            "report_path": str(report_path),
            "temp_dir": str(temp_dir),
        })
    except Exception as exc:
        progress.empty()
        st.error(f"❌ Không thể chạy pipeline: {exc}")

# ── Kết quả ───────────────────────────────────────────────────────────────────
records      = st.session_state.get("records")
temp_dir_str = st.session_state.get("temp_dir", "")

if records:
    df       = pd.DataFrame(records)
    total    = len(df)
    attention = int((df["Trạng thái"] == "Cần chú ý").sum())
    valid    = total - attention

    # ── Thống kê tổng quan ────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("📊 Tổng bài thi", total)
    c2.metric("✅ Hợp lệ",       valid)
    c3.metric("⚠️ Cần chú ý",   attention)

    st.divider()

    # ── Bảng tổng hợp ─────────────────────────────────────────────────────────
    st.subheader("📋 Bảng tổng hợp kết quả")

    summary_cols = ["Tên file ảnh", "MSSV", "Mã đề", "Điểm số", "Trạng thái"]
    summary_df   = df[[c for c in summary_cols if c in df.columns]].copy()

    def _color_status(val: str) -> str:
        if val == "Hợp lệ":
            return "background-color:#dcfce7;color:#166534;font-weight:600"
        if val == "Cần chú ý":
            return "background-color:#fee2e2;color:#b91c1c;font-weight:700"
        return ""

    summary_df["Điểm số"] = summary_df["Điểm số"].apply(
        lambda x: f"{float(x):.2f}" if pd.notna(x) else ""
    )
    styled_summary = summary_df.style.map(_color_status, subset=["Trạng thái"])
    # Tính chiều cao: 35px/dòng + 38px header, tối đa không giới hạn để hiện full
    tbl_height = min(38 + len(summary_df) * 35, 1200)
    st.dataframe(
        styled_summary,
        use_container_width=True,
        hide_index=True,
        height=tbl_height,
        column_config={
            "Điểm số": st.column_config.TextColumn("Điểm số"),
        },
    )

    # ── Tải Excel ─────────────────────────────────────────────────────────────
    report_path_saved = st.session_state.get("report_path")
    if report_path_saved and Path(report_path_saved).exists():
        st.download_button(
            "⬇️ Tải xuống file Excel kết quả",
            data=Path(report_path_saved).read_bytes(),
            file_name=Path(report_path_saved).name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    st.divider()

    # ── Kiểm duyệt từng bài ───────────────────────────────────────────────────
    st.subheader("🔍 Kiểm duyệt từng bài thi")

    col_filter, col_select = st.columns([1, 3])
    with col_filter:
        only_attention = st.toggle("Lọc bài ⚠️ Cần chú ý", value=False, help="Chỉ hiển thị những bài thi bị lỗi, bỏ trống hoặc tô đúp")
    with col_select:
        file_list = (
            df[df["Trạng thái"] == "Cần chú ý"]["Tên file ảnh"].tolist()
            if only_attention
            else df["Tên file ảnh"].tolist()
        )
        if not file_list:
            st.success("🎉 Không có bài thi nào cần chú ý!")
            st.stop()
        selected_file = st.selectbox("Chọn bài thi:", file_list, label_visibility="collapsed")

    row = df[df["Tên file ảnh"] == selected_file].iloc[0]

    # Thông tin bài thi
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("MSSV",       row["MSSV"]   or "—")
    i2.metric("Mã đề",      row["Mã đề"]  or "—")
    i3.metric("Điểm số",    f"{float(row['Điểm số']):.2f}")
    status_icon = "✅" if row["Trạng thái"] == "Hợp lệ" else "⚠️"
    i4.metric("Trạng thái", f"{status_icon} {row['Trạng thái']}")

    canh_bao = row.get("Cảnh báo", "")
    if canh_bao:
        all_items = [item.strip() for item in re.split(r";", canh_bao) if item.strip()]
        if all_items:
            if len(all_items) > 1:
                bullet_md = "\n".join(f"- {item}" for item in all_items)
                st.warning(f"⚠️ **Cảnh báo:**\n\n{bullet_md}")
            else:
                st.warning(f"⚠️ **Cảnh báo:** {all_items[0]}")

    # ── Ảnh gốc | Bảng kết quả ────────────────────────────────────────────────
    img_col, tbl_col = st.columns([2, 3])

    with img_col:
        st.markdown("**🖼️ Ảnh bài thi gốc**")
        orig = Path(temp_dir_str) / selected_file if temp_dir_str else None
        if orig and orig.exists():
            st.image(str(orig), use_container_width=True)
        else:
            st.warning("Không tìm thấy ảnh gốc.")

    with tbl_col:
        st.markdown("**📝 Chi tiết đáp án từng câu**")

        def _kv(s: str) -> dict:
            out = {}
            for item in str(s).split(";"):
                if "=" in item:
                    k, v = item.strip().split("=", 1)
                    out[k.strip()] = v.strip()
            return out

        student_map = _kv(row.get("Chi tiết đáp án từng câu", ""))
        correct_map = _kv(row.get("Đáp án chuẩn từng câu",    ""))
        score_map   = _kv(row.get("Điểm từng câu",             ""))

        if student_map:
            rows_out = []
            for q_key, a_val in student_map.items():
                # Tên câu hỏi
                if q_key.startswith("P1_"):
                    q_label = f"Câu {int(q_key[3:]):d} — Phần I"
                elif q_key.startswith("P2_"):
                    q_label = f"Câu {int(q_key[3:]):d} — Phần II"
                else:
                    q_label = q_key

                # Đáp án máy chọn
                positions = a_val.split(",")
                if len(positions) > 1:
                    # Phần II: Câu nhiều đáp án -> Hiển thị dạng ký hiệu gốc để không bị tràn
                    a_label = a_val
                else:
                    # Phần I: Câu 1 đáp án -> Hiển thị nhãn thân thiện
                    if a_val == "-":
                        a_label = "— Bỏ trống/Tô đúp"
                    else:
                        a_label = a_val

                # Hiển thị màu vàng cho câu có đáp án tô đúp hoặc không tô
                has_warn = "-" in positions

                # Điểm nhận được
                correct_val = correct_map.get(q_key, "?")
                try:
                    s_num = float(score_map.get(q_key, "0"))
                    s_label = f"+{s_num:.2f}" if s_num > 0 else "0.00"
                    is_ok = s_num > 0
                except (ValueError, TypeError):
                    s_label = "?"
                    is_ok = False

                rows_out.append({
                    "Câu hỏi":       q_label,
                    "Máy chọn":      a_label,
                    "Đáp án chuẩn":  correct_val,
                    "Điểm":          s_label,
                    "_ok":           is_ok,
                    "_warn":         has_warn,
                })

            detail_df = pd.DataFrame(rows_out)

            def _style(row_s):
                # Vàng luôn ưu tiên cao nhất (có ô trống / tô đúp)
                if row_s["_warn"]:
                    css = "background-color:#fef9c3;color:#854d0e"
                elif row_s["_ok"]:
                    css = "background-color:#dcfce7;color:#166534"
                else:
                    css = "background-color:#fee2e2;color:#991b1b"
                return [css] * len(row_s)

            styled_detail = detail_df.style.apply(_style, axis=1)
            # Tính chiều cao động: 35px/dòng + 38px header → hiện full, không cuộn
            detail_height = 38 + len(detail_df) * 35
            st.dataframe(
                styled_detail,
                use_container_width=True,
                hide_index=True,
                height=detail_height,
                column_config={
                    "_ok": None,
                    "_warn": None
                }
            )
        else:
            st.info("Không có dữ liệu chi tiết.")

else:
    # ── Trang chào ────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;">
        <div style="font-size:5rem;">🎓</div>
        <h2 style="color:#1e293b;font-weight:700;margin-top:16px;">
            Sẵn sàng chấm bài
        </h2>
        <p style="color:#64748b;font-size:1.05rem;max-width:480px;margin:12px auto 0;">
            Tải ảnh bài thi và file đáp án vào thanh bên trái,
            sau đó nhấn <strong>Khởi chạy chấm bài</strong> để bắt đầu.
        </p>
    </div>
    """, unsafe_allow_html=True)

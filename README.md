# Hệ thống Chấm thi Thông minh

Hệ thống này được đóng gói lại từ các notebook nghiên cứu thành một ứng dụng hoàn chỉnh có thể chạy cục bộ, bao gồm giao diện web và giao diện dòng lệnh.

## Tính năng chính

- Nạp hàng loạt ảnh bài thi từ thư mục (`.jpg`, `.jpeg`, `.png`).
- Cắt vùng **MSSV**, **Mã đề** và các cụm câu trả lời bằng OpenCV.
- Nhận diện ô tô / bỏ trống / tô đúp bằng mô hình **YOLOv11** tùy chỉnh.
- Gom tọa độ bằng **K-Means** và giải mã thành chuỗi đáp án.
- Đối chiếu với đáp án chuẩn, tính điểm và gán trạng thái bài thi.
- Xuất file **Excel** định dạng đẹp (tiêu đề màu sắc, bộ lọc, tô màu theo trạng thái).
- **Dashboard Streamlit** cho phép kiểm duyệt từng bài thi: xem ảnh gốc song song với bảng đáp án chi tiết có tô màu đúng/sai.

## Cấu trúc dự án

```text
app.py                         Dashboard Streamlit (giao diện web)
requirements.txt               Thư viện cần cài đặt
best.pt                        File model YOLO (đặt ở thư mục gốc)
sample_answer_key.csv          Mẫu file đáp án chuẩn
src/hhtqd/
  cli.py                       Chạy pipeline bằng dòng lệnh
  grading.py                   Đọc đáp án chuẩn, chấm điểm, xuất Excel
  image_splitter.py            Cắt vùng ảnh bằng OpenCV
  pipeline.py                  Điều phối xử lý hàng loạt
  recognition.py               YOLO + K-Means + giải mã đáp án
outputs/
  reports/                     File Excel kết quả chấm bài
  crops/                       Ảnh đã cắt vùng
  debug/                       Ảnh debug từng bài thi
```

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

File model mặc định là `best.pt`, đặt ở thư mục gốc của dự án.

## Chạy Dashboard (Giao diện Web)

```powershell
streamlit run app.py
```

Sau khi chạy, truy cập `http://localhost:8501` trên trình duyệt. Luồng sử dụng:

1. **Bước 1 — Tải ảnh bài thi lên:** Chọn nhiều file `.jpg`/`.png` cùng lúc hoặc kéo thả vào ô "Bước 1".
2. **Bước 2 — Tải file đáp án lên:** Chọn file `.csv` hoặc `.xlsx` vào ô "Bước 2".
3. Nhấn nút **🚀 Khởi chạy chấm bài** để bắt đầu.

Sau khi xử lý xong:
- Xem **bảng tổng hợp** điểm số và trạng thái toàn bộ bài thi.
- Dùng phần **Kiểm duyệt từng bài thi** để xem ảnh gốc và bảng đáp án chi tiết song song.
- Tải xuống file **Excel kết quả** bằng nút "⬇️ Tải xuống".

## Chạy bằng Dòng Lệnh (CLI)

```powershell
python -m src.hhtqd.cli `
  --input data `
  --answer-key sample_answer_key.csv `
  --model best.pt `
  --output outputs
```

| Tham số | Mô tả | Mặc định |
|---|---|---|
| `--input` | Thư mục chứa ảnh bài thi | *(bắt buộc)* |
| `--answer-key` | File đáp án chuẩn `.csv` hoặc `.xlsx` | *(bắt buộc)* |
| `--model` | File model YOLO `.pt` | `best.pt` |
| `--output` | Thư mục lưu kết quả | `outputs` |
| `--conf` | Ngưỡng confidence của YOLO (0.0 – 1.0) | `0.5` |

Kết quả Excel được lưu tại:

```text
outputs/reports/ket_qua_cham_bai.xlsx
```

## Định dạng File Đáp Án

File `.csv` hoặc `.xlsx` cần có các cột sau:

```text
ma_de, cau, dap_an, diem
```

| Cột | Mô tả |
|---|---|
| `ma_de` | Mã đề thi (ví dụ: `101`, `102`) |
| `cau` | Mã câu hỏi (ví dụ: `P1_01`, `P2_03`) |
| `dap_an` | Đáp án chuẩn |
| `diem` | Điểm tối đa cho câu đó (có thể bỏ trống) |

**Quy tắc định dạng đáp án:**
- `P1_01` đến `P1_16`: Đáp án một chữ cái `A`, `B`, `C`, hoặc `D`.
- `P2_01` đến `P2_08`: Chuỗi đúng/sai cho từng ý, ví dụ `D,S,D,S,D,S`.

Nếu cột `diem` bị bỏ trống, hệ thống dùng barem mặc định:
- **Phần I:** `0.25` điểm/câu.
- **Phần II:** `0.75` điểm/câu (được điểm khi đúng **tất cả** các ý, sai hoặc bỏ trống bất kỳ ý nào → 0 điểm).

## Trạng Thái Bài Thi

Hệ thống gán một trong hai trạng thái sau cho mỗi bài thi:

| Trạng thái | Ý nghĩa |
|---|---|
| ✅ **Hợp lệ** | Không phát hiện lỗi nào trong quá trình nhận diện |
| ⚠️ **Cần chú ý** | Có ít nhất một dấu hiệu bất thường cần kiểm tra thủ công |

Các nguyên nhân dẫn đến trạng thái **Cần chú ý**:
- Thí sinh tô sai hoặc bỏ trống **Mã số sinh viên (MSSV)**.
- Thí sinh tô sai hoặc bỏ trống **Mã đề**.
- Không cắt được vùng ảnh (ảnh chụp lệch, mờ, thiếu góc).
- Mã đề không có trong file đáp án chuẩn, hoặc thiếu đáp án câu hỏi.

## Định Dạng File Excel Xuất Ra

File Excel được tự động định dạng chuyên nghiệp khi xuất:

- **Dòng tiêu đề:** Nền xanh đậm, chữ trắng, in đậm.
- **Bộ lọc (AutoFilter):** Bật sẵn trên tất cả các cột.
- **Cố định dòng tiêu đề (Freeze Panes):** Tiêu đề luôn hiển thị khi cuộn.
- **Tô màu trạng thái:** Nền đỏ nhạt cho "Cần chú ý", nền xanh lá cho "Hợp lệ".
- **Điểm số:** Luôn hiển thị 2 chữ số thập phân (ví dụ: `1.50`, `0.75`).

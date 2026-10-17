# Nhận diện giọng nói tiếng Việt 🎙️

Công cụ nhận diện giọng nói tiếng Việt tự động (Speech-to-Text ASR) chạy hoàn toàn **offline trên CPU**, sử dụng mô hình tiên tiến [g-group-ai-lab/gipformer1.5-68M-rnnt](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) từ G-Group AI Lab.

Ứng dụng được thiết kế giao diện **Sun-Valley Fluent Theme** hiện đại, thanh thoát, khởi động tức thì, tự động lưu kết quả vào thư mục `output/`, tự động thu hồi toàn bộ bộ nhớ RAM về trạng thái **Idle (< 10 MB)** sau khi xử lý xong, và được đóng gói thành **1 file `.exe` duy nhất (~69 MB)**.

---

## ✨ Điểm nổi bật & Cải tiến mới

- **Giao diện Sun-Valley Fluent Design hiện đại**:
  - Tích hợp theme **Sun-Valley** (`sv_ttk` & `TKinterModernThemes`) bo góc mềm mại chuẩn phong cách Windows 11.
  - Hỗ trợ đổi nhanh giữa 2 giao diện Sáng / Tối (`☀ / 🌙`).
  - Tích hợp Logo & Favicon sắc nét từ file `logo.png` / `logo.ico`.
- **Thanh trượt điều chỉnh số luồng CPU (Slider)**:
  - Thanh trượt mượt mà (`ttk.Scale`) cho phép kéo chọn từ 1 đến N luồng CPU của máy.
  - Nhãn hiển thị tức thời số luồng đang chọn kèm dải gợi ý cấu hình tối ưu.
- **Output dạng TXT cách dòng thoáng mắt**:
  - Mỗi phân đoạn câu thoại được tách biệt bằng khoảng cách dòng đôi (`\n\n`), giúp việc đọc, kiểm tra và sao chép văn bản trở nên dễ nhìn và khoa học hơn.
- **Modal Tải Mô hình thông minh**:
  - Tự động đánh dấu chọn sẵn (`default selected`) tất cả các mô hình mà máy tính chưa có.
  - Hiển thị % tiến trình tải chi tiết thời gian thực: dung lượng đã tải (MB), tốc độ (MB/s) và thời gian còn lại (ETA).
- **Thanh tiến trình hiển thị % xử lý chính xác của tệp**:
  - Tiến độ % trên thanh Progress Bar phản ánh trực tiếp tỷ lệ thời lượng âm thanh đã xử lý so với tổng thời lượng tệp (`0.0%` đến `100.0%`).
  - Hiển thị rõ số phút giây đã xử lý: `Đã xử lý: MM:SS / MM:SS`.
- **Đóng gói siêu gọn (~69 MB)**:
  - Chỉ nhúng sẵn mô hình Silero VAD (~1.5 MB) vào trong file `.exe`.
  - Không nhúng sẵn mô hình nhận diện giọng nói cồng kềnh vào binary, giúp file `.exe` nhỏ gọn và dễ chia sẻ.
- **Tự động thu hồi RAM (Auto Memory Reclamation & Idle Reset)**:
  - Ngay sau khi xử lý xong file hoặc khi người dùng bấm dừng, ứng dụng tự động giải phóng toàn bộ mô hình và gọi Windows API `EmptyWorkingSet` để thu hồi toàn bộ bộ nhớ về hệ điều hành, đưa chương trình trở về trạng thái **Idle (< 10 MB RAM)**.
- **Tự động lưu file vào thư mục `output/`**:
  - Không cần bấm lưu thủ công: kết quả tự động lưu thành `<tên_file_gốc>.txt` và `<tên_file_gốc>.srt` vào thư mục `output/`.
  - Có nút bấm **📂 Mở thư mục Output** để mở nhanh Explorer chỉ với 1 cú click.

---

## 🚀 Hướng dẫn sử dụng File .EXE độc lập

File thực thi nằm tại:
```
dist/gipformer_stt.exe
```

1. **Khởi chạy**: Nhấp đúp vào `dist/gipformer_stt.exe`. Ứng dụng mở ngay lập tức ở giao diện Sun-Valley hiện đại (không hiện cửa sổ đen console).
2. **Tải mô hình (lần đầu tiên)**:
   - Nếu chưa có mô hình trong thư mục `models/`, một hộp thoại tải mô hình sẽ tự động xuất hiện.
   - Các mô hình chưa có sẽ được tích chọn sẵn mặc định.
   - Bấm **⬇ Bắt đầu tải mô hình**. Sau khi tải xong, nhấn **✓ Hoàn tất & Bắt đầu sử dụng**.
3. **Thao tác nhận diện**:
   - Bấm **📁 Duyệt tệp...** để chọn file âm thanh/video.
   - Chọn chế độ: **Nhẹ (INT8)** hoặc **Mạnh (FP32)**.
   - Kéo thanh trượt để chọn số luồng CPU mong muốn.
   - Chọn đầu ra: **Cả TXT & SRT**, **Chỉ TXT**, hoặc **Chỉ SRT**.
   - Bấm **▶ BẮT ĐẦU NHẬN DIỆN**.
4. **Kết quả**:
   - Theo dõi % xử lý và thời gian âm thanh đã hoàn tất trực tiếp trên thanh tiến độ.
   - Kết quả xuất hiện ở Tab `.TXT` (cách dòng mỗi đoạn rõ ràng) và Tab `.SRT` (chuẩn phụ đề thời gian).
   - Khi hoàn tất, các file kết quả tự động lưu vào thư mục `output/`.

---

## 🛠️ Chạy ở chế độ phát triển với `uv`

```bash
# Cài đặt môi trường
uv sync

# Chạy giao diện
uv run python main.py

# Đóng gói lại thành file .EXE
uv run python build_exe.py
```

---

## 📁 Cấu trúc thư mục

```
tool-spt/
├── dist/
│   ├── gipformer_stt.exe          # File EXE độc lập duy nhất (69.7 MB)
│   ├── output/                    # Thư mục tự động lưu kết quả nhận diện
│   ├── models/                    # Thư mục lưu mô hình tải về
│   ├── logo.ico                   # Biểu tượng Favicon
│   └── logo.png                   # Hình ảnh Logo
├── models/
│   ├── gipformer1.5-68M-rnnt/     # Trọng số INT8 và FP32
│   └── vad/                       # Mô hình Silero VAD
├── stt_engine/                    # Bộ nhân xử lý ASR cốt lõi
│   ├── model_manager.py          # Quản lý đường dẫn & streaming download mô hình
│   ├── audio_processor.py        # Giải mã âm thanh đa định dạng & đọc duration nhanh
│   ├── vad_chunker.py            # Phân đoạn giọng nói bằng Silero VAD
│   ├── memory_cleaner.py         # Cơ chế thu hồi RAM & reset Idle cho OS
│   └── transcriber.py            # Pipeline nhận diện & xuất kết quả
├── gui.py                         # Giao diện ứng dụng Sun-Valley Fluent
├── main.py                        # Điểm khởi chạy ứng dụng
├── build_exe.py                   # Script tự động hoá đóng gói PyInstaller
├── logo.png                       # Logo gốc của ứng dụng
├── logo.ico                       # Favicon đa độ phân giải
├── README.md                      # Tài liệu hướng dẫn
└── pyproject.toml                 # Quản lý thư viện bằng uv
```

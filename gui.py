import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional

from PIL import Image, ImageTk
import sv_ttk
import TKinterModernThemes

from stt_engine import (
    get_model_path_for_precision,
    stream_transcribe,
    process_audio,
    get_audio_duration,
    free_all_resources,
    is_model_ready,
    check_models_status,
    download_models_generator,
)


def get_base_dir() -> Path:
    """Return base directory whether running in development or as frozen PyInstaller exe."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


def get_output_dir() -> Path:
    """Return output directory where results will be automatically saved."""
    out_dir = get_base_dir() / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def format_seconds_mmss(seconds: float) -> str:
    """Format seconds into MM:SS string."""
    m, s = divmod(int(max(0, seconds)), 60)
    return f"{m:02d}:{s:02d}"


def apply_window_icon(window: tk.Toplevel | tk.Tk) -> None:
    """Apply application logo/favicon from logo.ico or logo.png to window."""
    base_dir = get_base_dir()
    ico_path = base_dir / "logo.ico"
    png_path = base_dir / "logo.png"

    if sys.platform == "win32" and ico_path.exists():
        try:
            window.iconbitmap(str(ico_path))
            return
        except Exception:
            pass

    if png_path.exists():
        try:
            icon_img = tk.PhotoImage(file=str(png_path))
            window.iconphoto(True, icon_img)
            # keep reference to prevent garbage collection
            window._icon_photo_ref = icon_img
        except Exception:
            pass


class ModelDownloadDialog(tk.Toplevel):
    """Modal dialog to download Gipformer 1.5 speech recognition models with progress display."""

    def __init__(
        self, parent, target_precision: Optional[str] = None, auto_start: bool = False
    ):
        super().__init__(parent)
        self.parent = parent
        self.target_precision = target_precision
        self.auto_start = auto_start

        self.title("Tải mô hình nhận diện giọng nói (Gipformer 1.5)")
        apply_window_icon(self)

        # Center relative to parent window
        win_w, win_h = 580, 430
        pw = parent.winfo_width() or 760
        ph = parent.winfo_height() or 580
        px = parent.winfo_rootx()
        py = parent.winfo_rooty()
        pos_x = max(0, px + (pw - win_w) // 2)
        pos_y = max(0, py + (ph - win_h) // 2)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.cancel_event = threading.Event()
        self.is_downloading = False
        self.download_queue = queue.Queue()
        self.download_thread = None

        # Check existing models
        status = check_models_status()
        self.has_int8 = status.get("int8", False)
        self.has_fp32 = status.get("fp32", False)

        # Requirement: Cứ model nào chưa có là để default selected hết
        self.int8_var = tk.BooleanVar(value=not self.has_int8)
        self.fp32_var = tk.BooleanVar(value=not self.has_fp32)

        # If a specific precision was explicitly targeted and missing, ensure it is selected
        if target_precision == "fp32" and not self.has_fp32:
            self.fp32_var.set(True)
        elif target_precision == "int8" and not self.has_int8:
            self.int8_var.set(True)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_window_close)
        self.after(80, self._process_download_queue)

        if self.auto_start:
            self.after(350, self._start_download)

    def _build_ui(self):
        container = ttk.Frame(self, padding="16 14 16 14")
        container.pack(fill="both", expand=True)

        # 1. Header Frame with small logo
        header_frame = ttk.Frame(container)
        header_frame.pack(fill="x", pady=(0, 12))

        base_dir = get_base_dir()
        png_path = base_dir / "logo.png"
        if png_path.exists():
            try:
                im = Image.open(png_path).resize((36, 36), Image.Resampling.LANCZOS)
                self.modal_logo_img = ImageTk.PhotoImage(im)
                logo_lbl = ttk.Label(header_frame, image=self.modal_logo_img)
                logo_lbl.pack(side="left", padx=(0, 10))
            except Exception:
                pass

        header_text_frame = ttk.Frame(header_frame)
        header_text_frame.pack(side="left", fill="x", expand=True)

        title_lbl = ttk.Label(
            header_text_frame,
            text="Tải mô hình nhận diện giọng nói (Gipformer 1.5)",
            font=("Segoe UI", 11, "bold"),
        )
        title_lbl.pack(anchor="w", pady=(0, 2))

        sub_lbl = ttk.Label(
            header_text_frame,
            text="Mô hình được lưu cục bộ trong thư mục 'models/' và chỉ cần tải 1 lần duy nhất.",
            font=("Segoe UI", 9),
        )
        sub_lbl.pack(anchor="w")

        # 2. Options Frame
        opt_frame = ttk.LabelFrame(
            container, text=" Danh sách mô hình ", padding="12 10 12 12"
        )
        opt_frame.pack(fill="x", pady=(0, 12))

        # Row INT8
        int8_text = "Mô hình Nhẹ (INT8 - ~73 MB) • Khuyên dùng, tối ưu CPU, chạy nhanh"
        if self.has_int8:
            int8_text += "  ✓ [ĐÃ CÓ SẴN]"
        self.cb_int8 = ttk.Checkbutton(
            opt_frame,
            text=int8_text,
            variable=self.int8_var,
        )
        self.cb_int8.pack(anchor="w", pady=(0, 8))

        # Row FP32
        fp32_text = (
            "Mô hình Mạnh (FP32 - ~271 MB) • Độ chính xác cao nhất cho giọng khó"
        )
        if self.has_fp32:
            fp32_text += "  ✓ [ĐÃ CÓ SẴN]"
        self.cb_fp32 = ttk.Checkbutton(
            opt_frame,
            text=fp32_text,
            variable=self.fp32_var,
        )
        self.cb_fp32.pack(anchor="w")

        # 3. Progress Frame
        prog_frame = ttk.LabelFrame(
            container, text=" Tiến trình tải xuống ", padding="12 10 12 12"
        )
        prog_frame.pack(fill="x", pady=(0, 12))

        self.dl_status_label = ttk.Label(
            prog_frame,
            text="Sẵn sàng tải mô hình từ Hugging Face...",
            font=("Segoe UI", 9, "bold"),
        )
        self.dl_status_label.pack(anchor="w", pady=(0, 6))

        self.dl_prog_bar = ttk.Progressbar(prog_frame, mode="determinate", maximum=100)
        self.dl_prog_bar.pack(fill="x", pady=(0, 6))

        self.dl_detail_label = ttk.Label(
            prog_frame,
            text="Tổng tiến trình: 0.0% • Tốc độ: 0.0 MB/s • Còn lại: --",
            font=("Segoe UI", 9),
        )
        self.dl_detail_label.pack(anchor="w")

        # 4. Buttons
        btn_frame = ttk.Frame(container)
        btn_frame.pack(fill="x", side="bottom")

        self.btn_action = ttk.Button(
            btn_frame,
            text="⬇ BẮT ĐẦU TẢI MÔ HÌNH",
            style="Accent.TButton",
            command=self._start_download,
        )
        self.btn_action.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_cancel = ttk.Button(
            btn_frame,
            text="Đóng",
            command=self._on_window_close,
        )
        self.btn_cancel.pack(side="right")

    def _start_download(self):
        if self.is_downloading:
            return

        selected_precisions = []
        if self.int8_var.get():
            selected_precisions.append("int8")
        if self.fp32_var.get():
            selected_precisions.append("fp32")

        if not selected_precisions:
            messagebox.showwarning(
                "Chưa chọn mô hình", "Vui lòng chọn ít nhất một mô hình để tải về!"
            )
            return

        self.is_downloading = True
        self.cancel_event.clear()

        self.btn_action.configure(state="disabled", text="⏳ ĐANG TẢI XUỐNG...")
        self.btn_cancel.configure(text="Hủy tải")
        self.cb_int8.configure(state="disabled")
        self.cb_fp32.configure(state="disabled")
        self.dl_prog_bar["value"] = 0

        self.download_thread = threading.Thread(
            target=self._download_worker,
            args=(selected_precisions,),
            daemon=True,
        )
        self.download_thread.start()

    def _download_worker(self, precisions):
        try:
            for event in download_models_generator(
                precisions, cancel_flag=self.cancel_event
            ):
                self.download_queue.put(event)
        except Exception as e:
            self.download_queue.put({"type": "error", "message": str(e)})

    def _process_download_queue(self):
        while not self.download_queue.empty():
            try:
                event = self.download_queue.get_nowait()
            except queue.Empty:
                break

            etype = event.get("type")

            if etype == "start":
                cnt = event.get("total_files", 0)
                tot_mb = event.get("total_bytes", 0) / (1024 * 1024)
                self.dl_status_label.configure(
                    text=f"Bắt đầu tải {cnt} tệp mô hình ({tot_mb:.1f} MB)..."
                )

            elif etype == "progress":
                msg = event.get("message", "")
                overall_pct = event.get("overall_percent", 0.0)
                speed = event.get("speed_mbps", 0.0)
                eta = event.get("eta_seconds", 0)
                tot_dl_mb = event.get("total_downloaded", 0) / (1024 * 1024)
                tot_mb = event.get("total_bytes", 0) / (1024 * 1024)

                self.dl_prog_bar["value"] = overall_pct
                self.dl_status_label.configure(text=msg)

                eta_m, eta_s = divmod(int(eta), 60)
                eta_str = f"{eta_m:02d}:{eta_s:02d}" if eta_m > 0 else f"{eta_s}s"
                self.dl_detail_label.configure(
                    text=f"Tổng tiến trình: {overall_pct:.1f}% ({tot_dl_mb:.1f} / {tot_mb:.1f} MB) • Tốc độ: {speed:.1f} MB/s • Còn ~{eta_str}"
                )

            elif etype == "file_done":
                fname = event.get("filename", "")
                idx = event.get("file_index", 0)
                tot = event.get("total_files", 0)
                self.dl_status_label.configure(
                    text=f"✓ Đã lưu thành công tệp {fname} ({idx}/{tot})"
                )

            elif etype == "complete":
                self.is_downloading = False
                self.dl_prog_bar["value"] = 100
                self.dl_status_label.configure(
                    text="✓ Đã tải hoàn tất toàn bộ mô hình thành công!"
                )
                self.dl_detail_label.configure(
                    text="Mô hình đã sẵn sàng hoạt động ngoại tuyến (offline)."
                )
                self.btn_action.configure(
                    state="normal",
                    text="✓ HOÀN TẤT & BẮT ĐẦU SỬ DỤNG",
                    command=self._on_finish_success,
                )
                self.btn_cancel.configure(text="Đóng", state="normal")
                if hasattr(self.parent, "_on_models_updated"):
                    self.parent._on_models_updated()

            elif etype == "cancelled":
                self.is_downloading = False
                self.dl_status_label.configure(text="Quá trình tải đã bị hủy.")
                self.btn_action.configure(
                    state="normal", text="⬇ THỬ TẢI LẠI", command=self._start_download
                )
                self.btn_cancel.configure(text="Đóng", state="normal")
                self.cb_int8.configure(state="normal")
                self.cb_fp32.configure(state="normal")

            elif etype == "error":
                self.is_downloading = False
                err_msg = event.get("message", "Lỗi mạng hoặc kết nối thất bại.")
                self.dl_status_label.configure(text=f"Lỗi: {err_msg}")
                self.btn_action.configure(
                    state="normal", text="⬇ THỬ TẢI LẠI", command=self._start_download
                )
                self.btn_cancel.configure(text="Đóng", state="normal")
                self.cb_int8.configure(state="normal")
                self.cb_fp32.configure(state="normal")
                messagebox.showerror(
                    "Lỗi tải mô hình",
                    f"Không thể tải mô hình:\n{err_msg}\n\nVui lòng kiểm tra kết nối Internet!",
                )

        self.after(80, self._process_download_queue)

    def _on_finish_success(self):
        self.destroy()

    def _on_window_close(self):
        if self.is_downloading:
            confirm = messagebox.askyesno(
                "Hủy tải mô hình",
                "Mô hình đang được tải xuống. Bạn có chắc chắn muốn hủy quá trình tải không?",
            )
            if confirm:
                self.cancel_event.set()
                self.destroy()
        else:
            self.destroy()


class GipformerSimpleApp(tk.Tk):
    def __init__(self):
        super().__init__()

        # Requirement: Đổi tên ứng dụng thành: Nhận diện giọng nói tiếng Việt
        self.title("Nhận diện giọng nói tiếng Việt")

        # Requirement: Áp dụng theme Sun-Valley qua sv_ttk & TKinterModernThemes
        try:
            sv_ttk.set_theme("light")
        except Exception:
            pass

        # Requirement: Đổi logo và favicon thành logo.png / logo.ico
        apply_window_icon(self)

        # Set compact default window size and center on screen
        win_w, win_h = 780, 590
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(660, 500)

        # State
        self.selected_file_path = None
        self.audio_duration = 0.0
        self.is_running = False
        self.cancel_requested = False
        self.event_queue = queue.Queue()

        self.total_cpu_threads = os.cpu_count() or 4
        default_threads = min(self.total_cpu_threads, 8)

        self.mode_var = tk.StringVar(value="int8")
        self.format_var = tk.StringVar(value="both")
        self.threads_var = tk.StringVar(value=str(default_threads))
        self.threads_slider_var = tk.DoubleVar(value=float(default_threads))

        self.full_txt_result = ""
        self.full_srt_result = ""

        self._build_ui()

        # Queue processing
        self.after(80, self._process_event_queue)

        # Startup check: verify if models exist
        self.after(250, self._check_models_on_startup)

    def _build_ui(self):
        main_container = ttk.Frame(self, padding="14 10 14 10")
        main_container.pack(fill="both", expand=True)

        # -------------------------------------------------------------
        # 0. Modern App Header with Logo & Theme Toggle
        # -------------------------------------------------------------
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill="x", pady=(0, 8))

        header_left = ttk.Frame(header_frame)
        header_left.pack(side="left", fill="x", expand=True)

        base_dir = get_base_dir()
        png_path = base_dir / "logo.png"
        if png_path.exists():
            try:
                im = Image.open(png_path).resize((38, 38), Image.Resampling.LANCZOS)
                self.header_logo_img = ImageTk.PhotoImage(im)
                logo_lbl = ttk.Label(header_left, image=self.header_logo_img)
                logo_lbl.pack(side="left", padx=(0, 10))
            except Exception:
                pass

        header_titles = ttk.Frame(header_left)
        header_titles.pack(side="left")

        app_title_lbl = ttk.Label(
            header_titles,
            text="Nhận diện giọng nói tiếng Việt",
            font=("Segoe UI", 12, "bold"),
        )
        app_title_lbl.pack(anchor="w")

        app_sub_lbl = ttk.Label(
            header_titles,
            text="Chuyển đổi âm thanh & video sang văn bản / phụ đề offline trên CPU (Gipformer 1.5)",
            font=("Segoe UI", 8),
        )
        app_sub_lbl.pack(anchor="w")

        # Theme toggle button on top right
        btn_theme = ttk.Button(
            header_frame,
            text="🌓 Dark Mode",
            command=self._toggle_theme,
        )
        btn_theme.pack(side="right")

        # -------------------------------------------------------------
        # 1. File Selection Frame
        # -------------------------------------------------------------
        file_frame = ttk.LabelFrame(
            main_container, text=" Chọn tệp âm thanh / video ", padding="10 8 10 10"
        )
        file_frame.pack(fill="x", pady=(0, 8))

        file_row = ttk.Frame(file_frame)
        file_row.pack(fill="x", pady=(0, 4))

        self.file_entry = ttk.Entry(file_row, font=("Segoe UI", 9))
        self.file_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        btn_browse = ttk.Button(
            file_row, text="📁 Duyệt tệp...", command=self._on_browse_file
        )
        btn_browse.pack(side="right")

        self.file_info_label = ttk.Label(
            file_frame,
            text="Chưa chọn tệp (Hỗ trợ MP3, WAV, M4A, FLAC, MP4, WEBM, MKV, AAC...)",
            font=("Segoe UI", 8),
        )
        self.file_info_label.pack(anchor="w")

        # -------------------------------------------------------------
        # 2. Options Frame (Mode, Output Format & CPU Threads Slider)
        # -------------------------------------------------------------
        opt_frame = ttk.LabelFrame(
            main_container, text=" Cấu hình hoạt động ", padding="10 8 10 10"
        )
        opt_frame.pack(fill="x", pady=(0, 8))

        # Row 0: Mode options & Manage Models Button
        mode_label = ttk.Label(opt_frame, text="Chế độ:", font=("Segoe UI", 9, "bold"))
        mode_label.grid(row=0, column=0, sticky="w", padx=(0, 10))

        self.rb_int8 = ttk.Radiobutton(
            opt_frame,
            text="Nhẹ (INT8 - ~73MB, Nhanh)",
            variable=self.mode_var,
            value="int8",
            command=self._on_mode_changed,
        )
        self.rb_int8.grid(row=0, column=1, sticky="w", padx=(0, 12))

        self.rb_fp32 = ttk.Radiobutton(
            opt_frame,
            text="Mạnh (FP32 - ~271MB, Chuẩn)",
            variable=self.mode_var,
            value="fp32",
            command=self._on_mode_changed,
        )
        self.rb_fp32.grid(row=0, column=2, sticky="w", padx=(0, 14))

        btn_manage_models = ttk.Button(
            opt_frame,
            text="⬇ Tải / Quản lý mô hình...",
            command=self._open_model_download_dialog,
        )
        btn_manage_models.grid(row=0, column=3, sticky="e")

        # Row 1: Output format
        fmt_label = ttk.Label(opt_frame, text="Đầu ra:", font=("Segoe UI", 9, "bold"))
        fmt_label.grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(6, 0))

        rb_both = ttk.Radiobutton(
            opt_frame, text="Cả TXT & SRT", variable=self.format_var, value="both"
        )
        rb_both.grid(row=1, column=1, sticky="w", padx=(0, 12), pady=(6, 0))

        rb_txt = ttk.Radiobutton(
            opt_frame, text="Chỉ TXT", variable=self.format_var, value="txt"
        )
        rb_txt.grid(row=1, column=2, sticky="w", padx=(0, 14), pady=(6, 0))

        rb_srt = ttk.Radiobutton(
            opt_frame, text="Chỉ SRT", variable=self.format_var, value="srt"
        )
        rb_srt.grid(row=1, column=3, sticky="w", pady=(6, 0))

        # Row 2: CPU Threads SLIDER (Requirement: Số luồng cpu dùng thanh trượt để điều chỉnh)
        thread_label = ttk.Label(
            opt_frame, text="Số luồng CPU:", font=("Segoe UI", 9, "bold")
        )
        thread_label.grid(row=2, column=0, sticky="w", padx=(0, 10), pady=(8, 0))

        thread_frame = ttk.Frame(opt_frame)
        thread_frame.grid(row=2, column=1, columnspan=3, sticky="we", pady=(8, 0))

        # Slider (ttk.Scale)
        self.threads_scale = ttk.Scale(
            thread_frame,
            from_=1,
            to=max(1, self.total_cpu_threads),
            variable=self.threads_slider_var,
            orient="horizontal",
            command=self._on_threads_scale_change,
        )
        self.threads_scale.pack(side="left", fill="x", expand=True, padx=(0, 10))

        # Dynamic badge label showing current selected threads
        self.threads_val_label = ttk.Label(
            thread_frame,
            text=f"{self.threads_var.get()} luồng",
            font=("Segoe UI", 9, "bold"),
            width=8,
        )
        self.threads_val_label.pack(side="left", padx=(0, 6))

        rec_str = f"{min(self.total_cpu_threads, 4)} - {min(self.total_cpu_threads, 8)}"
        self.thread_info_label = ttk.Label(
            thread_frame,
            text=f"/ {self.total_cpu_threads} luồng trên máy (Khuyên dùng: {rec_str})",
            font=("Segoe UI", 8),
        )
        self.thread_info_label.pack(side="left")

        # -------------------------------------------------------------
        # 3. Action & Progress Frame (File Percentage Display)
        # -------------------------------------------------------------
        action_frame = ttk.Frame(main_container)
        action_frame.pack(fill="x", pady=(0, 8))

        btn_container = ttk.Frame(action_frame)
        btn_container.pack(fill="x", pady=(0, 6))

        self.btn_transcribe = ttk.Button(
            btn_container,
            text="▶  BẮT ĐẦU NHẬN DIỆN",
            style="Accent.TButton",
            command=self._on_start_transcribe,
        )
        self.btn_transcribe.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_cancel = ttk.Button(
            btn_container,
            text="⏹ Dừng",
            state="disabled",
            command=self._on_cancel,
        )
        self.btn_cancel.pack(side="right")

        # Progress Header Row: Status on left, File Percentage on right
        prog_header_row = ttk.Frame(action_frame)
        prog_header_row.pack(fill="x", pady=(2, 2))

        self.status_label = ttk.Label(
            prog_header_row,
            text="Sẵn sàng",
            font=("Segoe UI", 9, "bold"),
        )
        self.status_label.pack(side="left")

        self.percent_label = ttk.Label(
            prog_header_row,
            text="0.0% của tệp",
            font=("Segoe UI", 10, "bold"),
        )
        self.percent_label.pack(side="right")

        self.progress_bar = ttk.Progressbar(
            action_frame, mode="determinate", maximum=100
        )
        self.progress_bar.pack(fill="x", pady=(2, 4))

        # Telemetry Row: Elapsed time & processed seconds
        prog_info_row = ttk.Frame(action_frame)
        prog_info_row.pack(fill="x")

        self.telemetry_label = ttk.Label(
            prog_info_row,
            text="Thời gian: 00:00 • Phân đoạn: 0/0",
            font=("Segoe UI", 8),
        )
        self.telemetry_label.pack(side="left")

        self.processed_time_label = ttk.Label(
            prog_info_row,
            text="Đã xử lý: 00:00 / 00:00",
            font=("Segoe UI", 8),
        )
        self.processed_time_label.pack(side="right")

        # -------------------------------------------------------------
        # 4. Results Notebook (TXT & SRT Tabs)
        # -------------------------------------------------------------
        res_frame = ttk.Frame(main_container)
        res_frame.pack(fill="both", expand=True, pady=(0, 8))

        self.notebook = ttk.Notebook(res_frame)
        self.notebook.pack(fill="both", expand=True)

        # Tab TXT
        tab_txt = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab_txt, text="  Văn bản (.TXT)  ")

        txt_scroll = ttk.Scrollbar(tab_txt)
        txt_scroll.pack(side="right", fill="y")
        self.txt_text = tk.Text(
            tab_txt,
            wrap="word",
            font=("Segoe UI", 10),
            yscrollcommand=txt_scroll.set,
            relief="flat",
            padx=8,
            pady=8,
        )
        self.txt_text.pack(side="left", fill="both", expand=True)
        txt_scroll.config(command=self.txt_text.yview)

        # Tab SRT
        tab_srt = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab_srt, text="  Phụ đề (.SRT)  ")

        srt_scroll = ttk.Scrollbar(tab_srt)
        srt_scroll.pack(side="right", fill="y")
        self.srt_text = tk.Text(
            tab_srt,
            wrap="none",
            font=("Consolas", 9),
            yscrollcommand=srt_scroll.set,
            relief="flat",
            padx=8,
            pady=8,
        )
        self.srt_text.pack(side="left", fill="both", expand=True)
        srt_scroll.config(command=self.srt_text.yview)

        # -------------------------------------------------------------
        # 5. Bottom Toolbar & Auto-Save Notice
        # -------------------------------------------------------------
        bottom_frame = ttk.Frame(main_container)
        bottom_frame.pack(fill="x")

        self.save_notice_label = ttk.Label(
            bottom_frame,
            text="Tự động lưu: file .txt / .srt sẽ tự lưu vào thư mục 'output/'",
            font=("Segoe UI", 8),
        )
        self.save_notice_label.pack(side="left", fill="x", expand=True)

        btn_open_output = ttk.Button(
            bottom_frame, text="📂 Mở thư mục Output", command=self._on_open_output
        )
        btn_open_output.pack(side="right", padx=(6, 0))

        btn_copy = ttk.Button(bottom_frame, text="📋 Sao chép", command=self._on_copy)
        btn_copy.pack(side="right", padx=(6, 0))

    # -----------------------------------------------------------------
    # Logic & Event Handlers
    # -----------------------------------------------------------------
    def _toggle_theme(self):
        """Toggle between Sun-Valley Light and Dark themes."""
        try:
            sv_ttk.toggle_theme()
        except Exception:
            pass

    def _on_threads_scale_change(self, val):
        """Callback when CPU threads slider moves."""
        int_val = max(1, min(self.total_cpu_threads, int(round(float(val)))))
        self.threads_slider_var.set(int_val)
        self.threads_var.set(str(int_val))
        self.threads_val_label.configure(text=f"{int_val} luồng")

    def _check_models_on_startup(self):
        """Check if speech recognition models exist on startup, if not show download modal."""
        status = check_models_status()
        has_int8 = status.get("int8", False)
        has_fp32 = status.get("fp32", False)

        if not has_int8 and not has_fp32:
            self.status_label.configure(
                text="⚠ Chưa có mô hình nhận diện giọng nói. Vui lòng tải mô hình để tiếp tục!"
            )
            # Pop up modal dialog automatically
            self._open_model_download_dialog(auto_start=False)
        elif not has_int8:
            self.status_label.configure(text="ℹ Mô hình INT8 chưa tải (đã có FP32).")
        else:
            self.status_label.configure(text="Sẵn sàng • Mô hình đã sẵn sàng")

    def _open_model_download_dialog(
        self, target_precision: Optional[str] = None, auto_start: bool = False
    ):
        """Open the Model Download Modal Dialog."""
        ModelDownloadDialog(
            self, target_precision=target_precision, auto_start=auto_start
        )

    def _on_models_updated(self):
        """Callback when models are downloaded or updated."""
        status = check_models_status()
        if status.get("int8", False) or status.get("fp32", False):
            self.status_label.configure(text="Sẵn sàng • Mô hình đã sẵn sàng")

    def _on_mode_changed(self):
        """When user switches precision mode, check if that model is available."""
        mode = self.mode_var.get()
        if not is_model_ready(mode):
            confirm = messagebox.askyesno(
                "Mô hình chưa có sẵn",
                f"Mô hình {mode.upper()} chưa được tải về máy.\n\nBạn có muốn mở hộp thoại tải mô hình {mode.upper()} ngay bây giờ không?",
            )
            if confirm:
                self._open_model_download_dialog(target_precision=mode, auto_start=True)

    def _on_browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Chọn tệp âm thanh hoặc video",
            filetypes=[
                (
                    "Tệp âm thanh & video",
                    "*.mp3 *.wav *.m4a *.flac *.ogg *.aac *.opus *.mp4 *.webm *.mkv *.avi *.mov *.wma",
                ),
                ("Mọi tệp", "*.*"),
            ],
        )
        if file_path:
            self.selected_file_path = file_path
            self.file_entry.delete(0, "end")
            self.file_entry.insert(0, file_path)

            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            filename = os.path.basename(file_path)

            try:
                dur = get_audio_duration(file_path)
                self.audio_duration = dur
                if dur > 0:
                    dur_str = format_seconds_mmss(dur)
                    self.file_info_label.configure(
                        text=f"✓ {filename} ({dur_str} • {file_size_mb:.1f} MB)"
                    )
                    self.processed_time_label.configure(
                        text=f"Đã xử lý: 00:00 / {dur_str}"
                    )
                else:
                    self.file_info_label.configure(
                        text=f"✓ {filename} ({file_size_mb:.1f} MB)"
                    )
            except Exception:
                self.audio_duration = 0.0
                self.file_info_label.configure(
                    text=f"✓ {filename} ({file_size_mb:.1f} MB)"
                )

    def _on_start_transcribe(self):
        file_path = self.file_entry.get().strip()
        if not file_path or not os.path.exists(file_path):
            messagebox.showwarning(
                "Chưa chọn tệp",
                "Vui lòng chọn một tệp âm thanh hoặc video hợp lệ trước khi bắt đầu!",
            )
            return

        precision = self.mode_var.get()
        if not is_model_ready(precision):
            confirm = messagebox.askyesno(
                "Chưa có mô hình",
                f"Mô hình {precision.upper()} chưa được tải về máy.\n\nBạn có muốn tải mô hình {precision.upper()} ngay bây giờ không?",
            )
            if confirm:
                dialog = ModelDownloadDialog(
                    self, target_precision=precision, auto_start=True
                )
                self.wait_window(dialog)
                if not is_model_ready(precision):
                    return
            else:
                return

        if self.is_running:
            return

        self.is_running = True
        self.cancel_requested = False
        self.btn_transcribe.configure(state="disabled", text="⏳ ĐANG XỬ LÝ...")
        self.btn_cancel.configure(state="normal")
        self.progress_bar["value"] = 0
        self.percent_label.configure(text="0.0% của tệp")
        self.status_label.configure(text="Đang bắt đầu...")
        self.save_notice_label.configure(text="Đang nhận diện âm thanh...")

        self.txt_text.delete("1.0", "end")
        self.srt_text.delete("1.0", "end")
        self.full_txt_result = ""
        self.full_srt_result = ""

        try:
            num_threads = int(self.threads_var.get())
        except Exception:
            num_threads = min(self.total_cpu_threads, 4)

        thread = threading.Thread(
            target=self._transcribe_worker,
            args=(file_path, precision, num_threads),
            daemon=True,
        )
        thread.start()

    def _on_cancel(self):
        if self.is_running:
            self.cancel_requested = True
            self.status_label.configure(text="Đang yêu cầu dừng...")

    def _transcribe_worker(self, file_path, precision, num_threads):
        stream_gen = None
        try:
            filename = os.path.basename(file_path)
            stream_gen = stream_transcribe(
                input_source=file_path,
                original_filename=filename,
                precision=precision,
                decoder="modified_beam_search",
                num_threads=num_threads,
            )

            for event in stream_gen:
                if self.cancel_requested:
                    self.event_queue.put({"type": "cancelled"})
                    break
                self.event_queue.put(event)

        except Exception as e:
            self.event_queue.put({"type": "error", "message": str(e)})
        finally:
            if stream_gen is not None:
                try:
                    stream_gen.close()
                except Exception:
                    pass
                del stream_gen
            free_all_resources()

    def _auto_save_results(
        self, file_path: str, txt_content: str, srt_content: str
    ) -> list:
        """Automatically save txt and srt to output folder using input filename."""
        out_dir = get_output_dir()
        base_name = Path(file_path).stem
        fmt = self.format_var.get()

        saved = []
        if fmt in ("txt", "both") and txt_content.strip():
            txt_path = out_dir / f"{base_name}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(txt_content)
            saved.append(txt_path.name)

        if fmt in ("srt", "both") and srt_content.strip():
            srt_path = out_dir / f"{base_name}.srt"
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)
            saved.append(srt_path.name)

        return saved

    def _process_event_queue(self):
        while not self.event_queue.empty():
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                break

            etype = event.get("type")

            if etype == "status":
                msg = event.get("message", "")
                self.status_label.configure(text=msg)

            elif etype == "chunk":
                file_pct = event.get("file_percent", event.get("percent", 0.0))
                self.progress_bar["value"] = file_pct
                self.percent_label.configure(text=f"{file_pct:.1f}% của tệp")

                cur = event.get("current", 0)
                tot = event.get("total", 0)
                elap = event.get("elapsed", 0)
                eta = event.get("eta", 0)

                proc_sec = event.get("processed_seconds", 0)
                total_sec = event.get("total_seconds", self.audio_duration or 0)
                self.processed_time_label.configure(
                    text=f"Đã xử lý: {format_seconds_mmss(proc_sec)} / {format_seconds_mmss(total_sec)}"
                )

                m, s = divmod(int(elap), 60)
                eta_m, eta_s = divmod(int(eta), 60)
                self.telemetry_label.configure(
                    text=f"Thời gian: {m:02d}:{s:02d} (còn ~{eta_m:02d}:{eta_s:02d}) • Đoạn: {cur}/{tot}"
                )

                txt = event.get("current_text", "")
                srt = event.get("current_srt", "")

                self.txt_text.delete("1.0", "end")
                self.txt_text.insert("1.0", txt)
                self.txt_text.see("end")

                self.srt_text.delete("1.0", "end")
                self.srt_text.insert("1.0", srt)
                self.srt_text.see("end")

            elif etype == "complete":
                self.progress_bar["value"] = 100
                self.percent_label.configure(text="100.0% của tệp")
                res = event.get("result", {})
                self.full_txt_result = res.get("text", "")
                self.full_srt_result = res.get("srt", "")

                self.txt_text.delete("1.0", "end")
                self.txt_text.insert("1.0", self.full_txt_result)

                self.srt_text.delete("1.0", "end")
                self.srt_text.insert("1.0", self.full_srt_result)

                elap = res.get("elapsed", 0)
                rtf = res.get("rtf", 0)
                words = res.get("word_count", 0)

                # Auto save to output/ directory
                file_path = self.file_entry.get().strip()
                saved_files = self._auto_save_results(
                    file_path, self.full_txt_result, self.full_srt_result
                )

                saved_text = " & ".join(saved_files)
                self.status_label.configure(
                    text=f"✓ Xong trong {elap:.1f}s (Tốc độ {rtf:.3f}x • {words} từ) • RAM Idle"
                )
                self.save_notice_label.configure(
                    text=f"✓ Đã tự động lưu vào output/{saved_text}"
                )

                self._finish_transcribe()
                messagebox.showinfo(
                    "Hoàn tất nhận diện",
                    f"Nhận diện âm thanh hoàn tất!\n"
                    f"Thời gian: {elap:.1f}s • Tốc độ: {rtf:.3f}x • Số từ: {words}\n\n"
                    f"✓ Đã tự động lưu file kết quả vào thư mục:\n"
                    f"output/{saved_text}\n\n"
                    f"✓ Bộ nhớ RAM đã được tự động giải phóng hoàn toàn về chế độ Idle.",
                )

            elif etype == "error":
                self.status_label.configure(text="Lỗi: " + event.get("message", ""))
                self._finish_transcribe()
                messagebox.showerror("Lỗi", event.get("message", "Đã xảy ra lỗi."))

            elif etype == "cancelled":
                self.status_label.configure(text="Đã dừng nhận diện • RAM Idle")
                self._finish_transcribe()
                messagebox.showinfo(
                    "Đã dừng", "Quá trình nhận diện đã được dừng theo yêu cầu."
                )

        self.after(80, self._process_event_queue)

    def _finish_transcribe(self):
        self.is_running = False
        self.cancel_requested = False
        self.btn_transcribe.configure(state="normal", text="▶  BẮT ĐẦU NHẬN DIỆN")
        self.btn_cancel.configure(state="disabled")
        try:
            free_all_resources()
        except Exception:
            pass

    def _on_open_output(self):
        out_dir = get_output_dir()
        try:
            if sys.platform == "win32":
                os.startfile(str(out_dir))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(out_dir)])
            else:
                subprocess.run(["xdg-open", str(out_dir)])
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở thư mục: {e}")

    def _on_copy(self):
        selected_tab = self.notebook.tab(self.notebook.select(), "text").strip()
        if "SRT" in selected_tab:
            content = self.srt_text.get("1.0", "end-1c")
        else:
            content = self.txt_text.get("1.0", "end-1c")

        if not content.strip():
            messagebox.showwarning("Rỗng", "Chưa có nội dung để sao chép!")
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        messagebox.showinfo("Đã sao chép", "Đã sao chép nội dung vào bộ nhớ tạm!")


def run_gui():
    app = GipformerSimpleApp()
    app.mainloop()


if __name__ == "__main__":
    run_gui()

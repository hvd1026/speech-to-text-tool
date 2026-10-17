import os
import sys
import time
import urllib.request
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional
import sherpa_onnx

HF_REPO_ID = "g-group-ai-lab/gipformer1.5-68M-rnnt"
VAD_REPO_ID = "csukuangfj/vad"
VAD_FILENAME = "silero_vad.onnx"

SAMPLE_RATE = 16000
FEATURE_DIM = 80

ONNX_FILES = {
    "fp32": {
        "encoder": "encoder.onnx",
        "decoder": "decoder.onnx",
        "joiner": "joiner.onnx",
    },
    "int8": {
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
    },
}
TOKENS_FILE = "tokens.txt"

MODEL_FILE_SIZES = {
    "tokens.txt": 25847,
    "encoder.int8.onnx": 70876359,
    "decoder.int8.onnx": 1308690,
    "joiner.int8.onnx": 1033417,
    "encoder.onnx": 261057847,
    "decoder.onnx": 5165084,
    "joiner.onnx": 4104465,
}


def get_search_directories() -> List[Path]:
    """Return ordered list of directories to look for models."""
    dirs = []

    # 1. Directory of the executable or script
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        dirs.append(exe_dir / "models")
        dirs.append(exe_dir)
    else:
        proj_dir = Path(__file__).resolve().parent.parent
        dirs.append(proj_dir / "models")

    # 2. Current working directory
    cwd = Path.cwd()
    if cwd / "models" not in dirs:
        dirs.append(cwd / "models")

    # 3. Inside PyInstaller bundle (_MEIPASS) - mainly for VAD
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass_dir = Path(sys._MEIPASS) / "models"
        if meipass_dir not in dirs:
            dirs.append(meipass_dir)

    # 4. User AppData / Cache folder
    appdata = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    cache_dir = Path(appdata) / "GipformerSTT" / "models"
    if cache_dir not in dirs:
        dirs.append(cache_dir)

    return dirs


def get_model_path_for_precision(precision: str) -> Optional[Dict[str, str]]:
    """Return dict of paths if all files for precision exist in any search dir, else None."""
    if precision not in ONNX_FILES:
        raise ValueError(f"Unknown precision: {precision}")

    search_dirs = get_search_directories()

    for base_dir in search_dirs:
        candidates = [
            base_dir / "gipformer1.5-68M-rnnt",
            base_dir,
        ]

        for cand in candidates:
            tokens_path = cand / TOKENS_FILE
            if not tokens_path.exists() or tokens_path.stat().st_size < 100:
                continue

            all_exist = True
            paths = {"tokens": str(tokens_path)}
            for key, filename in ONNX_FILES[precision].items():
                fpath = cand / filename
                if not fpath.exists() or fpath.stat().st_size < 1024:
                    all_exist = False
                    break
                paths[key] = str(fpath)

            if all_exist:
                return paths

    return None


def is_model_ready(precision: str) -> bool:
    """Check if model files for precision are fully present and valid."""
    return get_model_path_for_precision(precision) is not None


def check_models_status() -> Dict[str, bool]:
    """Check availability of int8 and fp32 models."""
    return {
        "int8": is_model_ready("int8"),
        "fp32": is_model_ready("fp32"),
    }


def get_vad_path() -> Optional[str]:
    """Return path to silero_vad.onnx if it exists in any search directory, else None."""
    search_dirs = get_search_directories()

    for base_dir in search_dirs:
        candidates = [
            base_dir / "vad" / VAD_FILENAME,
            base_dir / VAD_FILENAME,
        ]
        for c in candidates:
            if c.exists() and c.stat().st_size > 1024:
                return str(c)

    return None


def get_primary_models_dir() -> Path:
    """Return target directory to save newly downloaded models with fallback to %LOCALAPPDATA%."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        target = exe_dir / "models"
    else:
        target = Path(__file__).resolve().parent.parent / "models"

    try:
        target.mkdir(parents=True, exist_ok=True)
        # Test write permission
        test_file = target / ".perm_check"
        test_file.touch()
        test_file.unlink()
        return target
    except Exception:
        # Fallback to local appdata if exe directory is write-protected
        appdata = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        fallback = Path(appdata) / "GipformerSTT" / "models"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def download_models_generator(
    precisions: List[str],
    cancel_flag: Optional[threading.Event] = None,
) -> Generator[Dict[str, Any], None, None]:
    """
    Generator streaming chunked model download progress from Hugging Face:
    Yields events with details on current file, speed, ETA, and overall percentage.
    """
    target_dir = get_primary_models_dir() / "gipformer1.5-68M-rnnt"
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Determine files to download
    files_needed = [TOKENS_FILE]
    for prec in precisions:
        if prec in ONNX_FILES:
            for fname in ONNX_FILES[prec].values():
                if fname not in files_needed:
                    files_needed.append(fname)

    # 2. Filter missing or incomplete files
    missing_files = []
    for fname in files_needed:
        target_f = target_dir / fname
        expected_size = MODEL_FILE_SIZES.get(fname, 0)
        if not target_f.exists() or (expected_size > 0 and target_f.stat().st_size < expected_size * 0.95):
            missing_files.append(fname)

    if not missing_files:
        yield {
            "type": "complete",
            "message": "Toàn bộ các tệp mô hình đã sẵn sàng!",
            "percent": 100,
            "overall_percent": 100,
        }
        return

    total_batch_bytes = sum(MODEL_FILE_SIZES.get(f, 10 * 1024 * 1024) for f in missing_files)
    total_downloaded = 0
    total_count = len(missing_files)

    yield {
        "type": "start",
        "total_files": total_count,
        "total_bytes": total_batch_bytes,
        "missing_files": missing_files,
    }

    start_batch_time = time.time()

    for idx, fname in enumerate(missing_files, 1):
        if cancel_flag and cancel_flag.is_set():
            yield {"type": "cancelled", "message": "Quá trình tải đã bị hủy."}
            return

        url = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{fname}"
        final_path = target_dir / fname
        part_path = target_dir / f"{fname}.part"

        expected_file_size = MODEL_FILE_SIZES.get(fname, 0)
        file_downloaded = 0

        req = urllib.request.Request(url, headers={"User-Agent": "GipformerSTT-Desktop/1.5"})
        chunk_size = 128 * 1024  # 128 KB chunks

        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                remote_size = int(resp.headers.get("Content-Length", expected_file_size))
                if remote_size > 0:
                    expected_file_size = remote_size

                last_tick = time.time()
                last_bytes = 0

                with open(part_path, "wb") as f_out:
                    while True:
                        if cancel_flag and cancel_flag.is_set():
                            f_out.close()
                            if part_path.exists():
                                part_path.unlink()
                            yield {"type": "cancelled", "message": "Quá trình tải đã bị dừng theo yêu cầu."}
                            return

                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break

                        f_out.write(chunk)
                        chunk_len = len(chunk)
                        file_downloaded += chunk_len
                        total_downloaded += chunk_len

                        now = time.time()
                        if now - last_tick >= 0.15:
                            speed_mbps = (file_downloaded - last_bytes) / (now - last_tick) / (1024 * 1024)
                            last_tick = now
                            last_bytes = file_downloaded

                            overall_pct = min(99.9, (total_downloaded / max(1, total_batch_bytes)) * 100)
                            file_pct = min(100.0, (file_downloaded / max(1, expected_file_size)) * 100)

                            remaining_bytes = max(0, total_batch_bytes - total_downloaded)
                            eta_sec = round(remaining_bytes / (speed_mbps * 1024 * 1024 + 1e-5), 1) if speed_mbps > 0 else 0

                            yield {
                                "type": "progress",
                                "filename": fname,
                                "file_index": idx,
                                "total_files": total_count,
                                "file_downloaded": file_downloaded,
                                "file_total": expected_file_size,
                                "file_percent": round(file_pct, 1),
                                "total_downloaded": total_downloaded,
                                "total_bytes": total_batch_bytes,
                                "overall_percent": round(overall_pct, 1),
                                "speed_mbps": round(speed_mbps, 2),
                                "eta_seconds": eta_sec,
                                "message": f"Đang tải {fname} ({idx}/{total_count}): {file_downloaded / (1024*1024):.1f}/{expected_file_size / (1024*1024):.1f} MB ({file_pct:.0f}%)",
                            }

            # Atomic rename on success
            if part_path.exists():
                if final_path.exists():
                    final_path.unlink()
                part_path.rename(final_path)

            yield {
                "type": "file_done",
                "filename": fname,
                "file_index": idx,
                "total_files": total_count,
            }

        except Exception as e:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            yield {
                "type": "error",
                "message": f"Lỗi tải tệp '{fname}': {str(e)}",
            }
            return

    total_time = time.time() - start_batch_time
    yield {
        "type": "complete",
        "message": f"Tải hoàn tất {total_count} tệp mô hình trong {total_time:.1f} giây!",
        "percent": 100,
        "overall_percent": 100,
    }


def download_precision_model(precision: str, status_callback: Optional[Callable[[str, int], None]] = None) -> Dict[str, str]:
    """Compatibility wrapper for automated download of a precision."""
    for event in download_models_generator([precision]):
        etype = event.get("type")
        if etype == "progress" and status_callback:
            msg = event.get("message", "")
            pct = int(event.get("overall_percent", 0))
            status_callback(msg, pct)
        elif etype == "error":
            raise RuntimeError(event.get("message", "Lỗi tải mô hình"))

    paths = get_model_path_for_precision(precision)
    if not paths:
        raise RuntimeError(f"Tải thất bại mô hình {precision}")
    return paths


def download_vad_model(status_callback: Optional[Callable[[str, int], None]] = None) -> str:
    """Download silero_vad.onnx if missing."""
    vad_path = get_vad_path()
    if vad_path:
        return vad_path

    target_dir = get_primary_models_dir() / "vad"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / VAD_FILENAME
    part_file = target_dir / f"{VAD_FILENAME}.part"

    if status_callback:
        status_callback("Đang tải Silero VAD (phát hiện giọng nói)...", 20)

    url = f"https://huggingface.co/{VAD_REPO_ID}/resolve/main/{VAD_FILENAME}"
    req = urllib.request.Request(url, headers={"User-Agent": "GipformerSTT/1.0"})

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            with open(part_file, "wb") as f_out:
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    f_out.write(chunk)
        if part_file.exists():
            if target_file.exists():
                target_file.unlink()
            part_file.rename(target_file)
    except Exception as e:
        if part_file.exists():
            part_file.unlink()
        raise RuntimeError(f"Lỗi tải Silero VAD: {e}")

    if status_callback:
        status_callback("Đã tải xong Silero VAD", 100)

    return str(target_file)


# Recognizer Cache
_RECOGNIZERS: Dict[tuple, sherpa_onnx.OfflineRecognizer] = {}


def get_recognizer(
    precision: str = "int8",
    decoder: str = "modified_beam_search",
    num_threads: int = 4,
    max_active_paths: int = 4,
) -> sherpa_onnx.OfflineRecognizer:
    """Create or return cached OfflineRecognizer for given settings."""
    key = (precision, decoder, num_threads, max_active_paths)
    if key in _RECOGNIZERS:
        return _RECOGNIZERS[key]

    paths = get_model_path_for_precision(precision)
    if not paths:
        raise RuntimeError(
            f"Mô hình nhận diện giọng nói '{precision.upper()}' chưa có trong thư mục models/. "
            f"Vui lòng tải mô hình trước khi nhận diện!"
        )

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=paths["encoder"],
        decoder=paths["decoder"],
        joiner=paths["joiner"],
        tokens=paths["tokens"],
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=FEATURE_DIM,
        decoding_method=decoder,
        max_active_paths=max_active_paths,
    )
    _RECOGNIZERS[key] = recognizer
    return recognizer

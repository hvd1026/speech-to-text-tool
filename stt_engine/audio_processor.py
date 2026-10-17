import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple, Union
import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000


def decode_with_soundfile(file_path_or_bytes: Union[str, Path, bytes]) -> Tuple[np.ndarray, int]:
    """Decode audio using soundfile."""
    if isinstance(file_path_or_bytes, bytes):
        file_obj = io.BytesIO(file_path_or_bytes)
    else:
        file_obj = str(file_path_or_bytes)

    samples, sr = sf.read(file_obj, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, sr


def decode_with_av(file_path_or_bytes: Union[str, Path, bytes], target_sr: int = TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Decode audio/video container to mono 16kHz float32 using PyAV."""
    import av

    if isinstance(file_path_or_bytes, bytes):
        file_obj = io.BytesIO(file_path_or_bytes)
    else:
        file_obj = str(file_path_or_bytes)

    container = av.open(file_obj)
    audio_streams = [s for s in container.streams if s.type == "audio"]
    if not audio_streams:
        container.close()
        raise ValueError("Không tìm thấy luồng âm thanh trong tệp này.")

    stream = audio_streams[0]
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

    samples_list = []
    for frame in container.decode(stream):
        for resampled_frame in resampler.resample(frame):
            samples_list.append(resampled_frame.to_ndarray()[0])

    for resampled_frame in resampler.resample(None):
        samples_list.append(resampled_frame.to_ndarray()[0])

    container.close()

    if not samples_list:
        return np.array([], dtype=np.float32), target_sr

    return np.concatenate(samples_list), target_sr


def decode_with_ffmpeg_cli(file_path: Union[str, Path], target_sr: int = TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Fallback decoding using system ffmpeg executable if present."""
    ffmpeg_cmd = shutil.which("ffmpeg")
    if not ffmpeg_cmd:
        # Check standard common paths on Windows
        common_paths = [
            r"C:\tool\yt-dlp\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
        ]
        for cp in common_paths:
            if os.path.exists(cp):
                ffmpeg_cmd = cp
                break

    if not ffmpeg_cmd:
        raise RuntimeError("ffmpeg CLI không có sẵn.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
        tmp_wav = tmp_out.name

    try:
        subprocess.run(
            [
                ffmpeg_cmd,
                "-i", str(file_path),
                "-map", "0:a:0",
                "-vn",
                "-ar", str(target_sr),
                "-ac", "1",
                "-f", "wav",
                tmp_wav,
                "-y",
                "-loglevel", "error",
            ],
            check=True,
        )
        samples, sr = sf.read(tmp_wav, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return samples, sr
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def resample_if_needed(samples: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample 1D float32 array if orig_sr != target_sr using linear interpolation or sinc."""
    if orig_sr == target_sr:
        return samples

    if len(samples) == 0:
        return samples

    new_length = int(round(len(samples) * float(target_sr) / orig_sr))
    x_old = np.linspace(0, 1, len(samples), endpoint=False)
    x_new = np.linspace(0, 1, new_length, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def process_audio(
    input_source: Union[str, Path, bytes],
    original_filename: str = "audio",
) -> Tuple[np.ndarray, float, Dict]:
    """
    Process any audio input into a clean 16kHz mono float32 array [-1, 1].
    Returns (samples, duration_seconds, info_dict).
    """
    samples = None
    sr = None
    error_msgs = []

    # Strategy 1: soundfile (fast for WAV/FLAC/standard audio)
    try:
        samples, sr = decode_with_soundfile(input_source)
    except Exception as e:
        error_msgs.append(f"soundfile: {e}")

    # Strategy 2: PyAV (supports MP4, MKV, M4A, AAC, WEBM, OPUS, OGG, MP3, etc.)
    if samples is None:
        try:
            samples, sr = decode_with_av(input_source, target_sr=TARGET_SAMPLE_RATE)
        except Exception as e:
            error_msgs.append(f"PyAV: {e}")

    # Strategy 3: ffmpeg CLI (if input is a path)
    if samples is None and not isinstance(input_source, bytes):
        try:
            samples, sr = decode_with_ffmpeg_cli(input_source, target_sr=TARGET_SAMPLE_RATE)
        except Exception as e:
            error_msgs.append(f"ffmpeg-cli: {e}")

    if samples is None:
        raise ValueError(f"Không thể giải mã tệp âm thanh '{original_filename}'. Lỗi: {'; '.join(error_msgs)}")

    # Ensure float32
    if samples.dtype != np.float32:
        samples = samples.astype(np.float32)

    # Resample to 16kHz if needed
    if sr != TARGET_SAMPLE_RATE:
        samples = resample_if_needed(samples, sr, TARGET_SAMPLE_RATE)
        sr = TARGET_SAMPLE_RATE

    # Normalize amplitude if needed
    max_val = np.max(np.abs(samples)) if len(samples) > 0 else 0
    if max_val > 1.0:
        samples = samples / max_val

    duration = float(len(samples)) / float(TARGET_SAMPLE_RATE) if TARGET_SAMPLE_RATE > 0 else 0.0

    info = {
        "filename": original_filename,
        "sample_rate": TARGET_SAMPLE_RATE,
        "duration": round(duration, 2),
        "samples_count": len(samples),
    }

    return samples, duration, info


def get_audio_duration(file_path_or_bytes: Union[str, Path, bytes]) -> float:
    """Get duration of audio file in seconds quickly without loading all frames into RAM."""
    # 1. Try soundfile info (very fast for wav, flac, ogg)
    try:
        if not isinstance(file_path_or_bytes, bytes):
            sf_info = sf.info(str(file_path_or_bytes))
            if sf_info.duration > 0:
                return float(sf_info.duration)
    except Exception:
        pass

    # 2. Try PyAV container duration
    try:
        import av
        if isinstance(file_path_or_bytes, bytes):
            f_obj = io.BytesIO(file_path_or_bytes)
        else:
            f_obj = str(file_path_or_bytes)
        container = av.open(f_obj)
        dur = 0.0
        if container.duration is not None:
            dur = float(container.duration) / float(av.time_base)
        else:
            for s in container.streams:
                if s.type == "audio" and s.duration and s.time_base:
                    dur = float(s.duration * s.time_base)
                    break
        container.close()
        if dur > 0:
            return dur
    except Exception:
        pass

    return 0.0


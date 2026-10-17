import time
from typing import Any, Dict, Generator, List, Optional, Tuple, Union
import numpy as np
import sherpa_onnx

from .audio_processor import process_audio
from .model_manager import get_recognizer
from .vad_chunker import AudioChunk, chunk_audio


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SubRip subtitle format: HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0.0
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis >= 1000:
        millis = 999
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def capitalize_sentences(text: str) -> str:
    """Capitalize the first letter of each sentence in Vietnamese text."""
    if not text:
        return ""

    sentences = text.split(". ")
    capitalized = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        # Capitalize first character
        s = s[0].upper() + s[1:] if len(s) > 1 else s.upper()
        capitalized.append(s)

    return ". ".join(capitalized)


def punctuate_result(result: Any, pauses: List[Tuple[float, float]]) -> str:
    """
    Format tokens and apply pause-based punctuation.
    """
    tokens = list(getattr(result, "tokens", []))
    timestamps = list(getattr(result, "timestamps", []))

    if not tokens:
        raw = getattr(result, "text", "").strip()
        return capitalize_sentences(raw.lower()) if raw else ""

    if len(tokens) != len(timestamps) or not pauses:
        raw = getattr(result, "text", "").strip()
        return capitalize_sentences(raw.lower()) if raw else ""

    pending_pauses = sorted(start for start, _end in pauses)
    out_tokens = []
    seen_word = False

    for token, stamp in zip(tokens, timestamps):
        starts_word = token.startswith((" ", "\u2581", " "))
        if pending_pauses and stamp >= pending_pauses[0] and starts_word and seen_word:
            out_tokens.append(". ")
            while pending_pauses and stamp >= pending_pauses[0]:
                pending_pauses.pop(0)

        seen_word = seen_word or starts_word
        out_tokens.append(token)

    joined = "".join(out_tokens).replace("  ", " ").strip()
    return capitalize_sentences(joined.lower())


def build_srt_content(chunks_data: List[Dict]) -> str:
    """Build standard SubRip (.srt) subtitle string from chunk transcription results."""
    srt_entries = []
    entry_num = 1

    for chunk in chunks_data:
        text = chunk.get("text", "").strip()
        if not text:
            continue

        start_time = format_srt_timestamp(chunk["start"])
        end_time = format_srt_timestamp(chunk["end"])

        # Clean trailing dot for cleaner subtitle display if single line
        entry = f"{entry_num}\n{start_time} --> {end_time}\n{text}\n"
        srt_entries.append(entry)
        entry_num += 1

    return "\n".join(srt_entries)


def build_txt_content(chunks_data: List[Dict]) -> str:
    """Build formatted paragraphs for text (.txt) export with clear blank line between each segment."""
    paragraphs = []
    for chunk in chunks_data:
        text = chunk.get("text", "").strip()
        if not text:
            continue
        if not text.endswith((".", "!", "?", "…", ":", ";")):
            text += "."
        paragraphs.append(text)

    return "\n\n".join(paragraphs)


def stream_transcribe(
    input_source: Union[str, bytes],
    original_filename: str = "audio",
    precision: str = "int8",
    decoder: str = "modified_beam_search",
    num_threads: int = 4,
) -> Generator[Dict[str, Any], None, None]:
    """
    Generator yielding real-time progress events for SSE:
    - {'type': 'status', 'phase': 'decode', 'percent': 5, ...}
    - {'type': 'status', 'phase': 'vad', 'percent': 15, ...}
    - {'type': 'chunk', 'current': i, 'total': N, 'percent': ..., 'chunk': {...}}
    - {'type': 'complete', 'full_text': ..., 'srt': ..., 'stats': {...}}
    """
    start_total_time = time.time()
    recognizer = None
    samples = None
    chunks = None

    try:
        # Step 1: Decode Audio
        yield {
            "type": "status",
            "phase": "decode",
            "percent": 5,
            "message": "Đang đọc và chuyển đổi tệp âm thanh sang chuẩn 16 kHz mono...",
        }

        try:
            samples, duration, info = process_audio(input_source, original_filename)
        except Exception as e:
            yield {
                "type": "error",
                "message": f"Lỗi đọc âm thanh: {str(e)}",
            }
            return

        if duration < 0.2:
            yield {
                "type": "error",
                "message": "Âm thanh quá ngắn hoặc không có tín hiệu (thời lượng < 0.2s).",
            }
            return

        yield {
            "type": "status",
            "phase": "vad",
            "percent": 12,
            "message": f"Đã nạp âm thanh ({duration:.1f}s). Đang chạy phân đoạn giọng nói (VAD)...",
            "audio_info": {
                "duration": round(duration, 2),
                "filename": original_filename,
            },
        }

        # Step 2: VAD Chunking
        chunks = chunk_audio(samples)
        total_chunks = len(chunks)

        yield {
            "type": "status",
            "phase": "ready_recognizer",
            "percent": 18,
            "message": f"Đã phân tách thành {total_chunks} phân đoạn thoại. Đang khởi tạo mô hình Gipformer ({precision.upper()})...",
            "total_chunks": total_chunks,
        }

        # Step 3: Check & Load Recognizer
        try:
            from .model_manager import get_model_path_for_precision, download_precision_model
            if get_model_path_for_precision(precision) is None:
                yield {
                    "type": "status",
                    "phase": "download_model",
                    "percent": 15,
                    "message": f"Chưa có sẵn mô hình {precision.upper()} trên máy. Đang tải tự động từ HuggingFace...",
                }
                download_precision_model(precision)

            recognizer = get_recognizer(
                precision=precision,
                decoder=decoder,
                num_threads=num_threads,
            )
        except Exception as e:
            yield {
                "type": "error",
                "message": f"Lỗi khởi tạo mô hình ({precision}): {str(e)}",
            }
            return

        # Step 4: Transcribe Chunks iteratively
        processed_chunks = []
        chunk_decode_times = []

        for idx, chunk in enumerate(chunks, 1):
            chunk_start_time = time.time()

            stream = recognizer.create_stream()
            stream.accept_waveform(chunk.sample_rate, chunk.samples)
            recognizer.decode_streams([stream])

            chunk_text = punctuate_result(stream.result, chunk.pauses)

            chunk_elapsed = time.time() - chunk_start_time
            chunk_decode_times.append(chunk_elapsed)

            chunk_data = {
                "index": idx,
                "start": round(chunk.start_time, 2),
                "end": round(chunk.end_time, 2),
                "duration": round(chunk.duration, 2),
                "text": chunk_text,
            }
            processed_chunks.append(chunk_data)

            elapsed_so_far = time.time() - start_total_time
            avg_time_per_chunk = np.mean(chunk_decode_times)
            remaining_chunks = total_chunks - idx
            eta_seconds = round(remaining_chunks * avg_time_per_chunk, 1)

            # Exact percentage of audio file processed
            processed_sec = min(duration, chunk.end_time)
            file_pct = min(100.0, max(0.0, (processed_sec / duration) * 100.0)) if duration > 0 else 0.0

            # Accumulated full text and srt preview
            current_full_txt = build_txt_content(processed_chunks)
            current_srt = build_srt_content(processed_chunks)

            yield {
                "type": "chunk",
                "phase": "transcribing",
                "percent": round(file_pct, 1),
                "file_percent": round(file_pct, 1),
                "processed_seconds": round(processed_sec, 1),
                "total_seconds": round(duration, 1),
                "current": idx,
                "total": total_chunks,
                "chunk": chunk_data,
                "current_text": current_full_txt,
                "current_srt": current_srt,
                "elapsed": round(elapsed_so_far, 1),
                "eta": eta_seconds,
                "message": f"Đang nhận diện: {file_pct:.1f}% ({processed_sec:.1f}s / {duration:.1f}s)...",
            }

        # Step 5: Finalize
        total_elapsed = time.time() - start_total_time
        rtf = round(total_elapsed / duration, 3) if duration > 0 else 0.0

        final_txt = build_txt_content(processed_chunks)
        final_srt = build_srt_content(processed_chunks)
        word_count = len(final_txt.split()) if final_txt else 0

        yield {
            "type": "complete",
            "phase": "done",
            "percent": 100.0,
            "file_percent": 100.0,
            "processed_seconds": round(duration, 1),
            "total_seconds": round(duration, 1),
            "message": f"Hoàn tất nhận diện trong {total_elapsed:.1f}s (Tốc độ RTF: {rtf:.3f}x)!",
            "result": {
                "text": final_txt,
                "srt": final_srt,
                "duration": round(duration, 2),
                "elapsed": round(total_elapsed, 2),
                "rtf": rtf,
                "precision": precision,
                "decoder": decoder,
                "total_chunks": total_chunks,
                "word_count": word_count,
                "chunks": processed_chunks,
            },
        }

    finally:
        recognizer = None
        samples = None
        chunks = None
        try:
            from .memory_cleaner import free_all_resources
            free_all_resources()
        except Exception:
            pass


"""
Gipformer Speech-to-Text Engine
Vietnamese ASR with Zipformer Transducer running on CPU via sherpa-onnx.
"""

from .model_manager import (
    get_model_path_for_precision,
    get_vad_path,
    download_precision_model,
    download_vad_model,
    get_recognizer,
    is_model_ready,
    check_models_status,
    download_models_generator,
)
from .audio_processor import process_audio, get_audio_duration
from .vad_chunker import chunk_audio
from .transcriber import stream_transcribe, format_srt_timestamp, build_srt_content, build_txt_content
from .memory_cleaner import free_all_resources, trim_os_memory

__all__ = [
    "get_model_path_for_precision",
    "get_vad_path",
    "download_precision_model",
    "download_vad_model",
    "get_recognizer",
    "is_model_ready",
    "check_models_status",
    "download_models_generator",
    "process_audio",
    "get_audio_duration",
    "chunk_audio",
    "stream_transcribe",
    "format_srt_timestamp",
    "build_srt_content",
    "build_txt_content",
    "free_all_resources",
    "trim_os_memory",
]

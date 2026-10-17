from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np
import sherpa_onnx

from .model_manager import get_vad_path, download_vad_model

MAX_CHUNK_SECONDS = 15.0   # Target max seconds per merged speech chunk
HARD_CUT_SECONDS = 25.0    # Absolute max seconds for a single chunk
MIN_CHUNK_SECONDS = 0.4    # Discard noise bursts shorter than this
PAD_SECONDS = 0.12         # Padding before and after speech boundaries
PAUSE_SECONDS = 0.65       # Silence length considered a sentence or phrase break
SAMPLE_RATE = 16000
VAD_WINDOW = 512           # Silero frame window (samples at 16kHz)


@dataclass
class AudioChunk:
    """A slice of audio with its timing offset relative to the original recording."""
    samples: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float
    index: int
    pauses: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


_VAD_DETECTOR: Optional[sherpa_onnx.VoiceActivityDetector] = None


def get_vad_detector() -> Optional[sherpa_onnx.VoiceActivityDetector]:
    """Initialize and return the cached Silero VAD detector."""
    global _VAD_DETECTOR
    if _VAD_DETECTOR is not None:
        return _VAD_DETECTOR

    vad_model_path = get_vad_path()
    if not vad_model_path:
        try:
            vad_model_path = download_vad_model()
        except Exception as e:
            print(f"[VAD] Không thể tải VAD: {e}")
            return None

    try:
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(vad_model_path)
        config.silero_vad.threshold = 0.5
        config.silero_vad.min_silence_duration = 0.2
        config.silero_vad.min_speech_duration = 0.2
        config.silero_vad.max_speech_duration = MAX_CHUNK_SECONDS
        config.sample_rate = SAMPLE_RATE
        _VAD_DETECTOR = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        return _VAD_DETECTOR
    except Exception as e:
        print(f"[VAD] Lỗi khởi tạo VAD detector: {e}")
        return None


def _speech_segments_vad(samples: np.ndarray, vad: sherpa_onnx.VoiceActivityDetector) -> List[Tuple[int, int]]:
    """Run Silero VAD over the full audio signal, returning list of (start_idx, end_idx)."""
    vad.reset()
    segments: List[Tuple[int, int]] = []

    def drain():
        while not vad.empty():
            segment = vad.front
            start_s = segment.start
            end_s = start_s + len(segment.samples)
            segments.append((start_s, end_s))
            vad.pop()

    for pos in range(0, len(samples), VAD_WINDOW):
        frame = samples[pos:pos + VAD_WINDOW]
        if len(frame) < VAD_WINDOW:
            frame = np.pad(frame, (0, VAD_WINDOW - len(frame)))
        vad.accept_waveform(frame)
        drain()

    vad.flush()
    drain()

    return segments


def _hard_cut(samples: np.ndarray, start_idx: int, end_idx: int, start_chunk_idx: int) -> List[AudioChunk]:
    """Slice oversized segment into fixed-length chunks."""
    width = int(HARD_CUT_SECONDS * SAMPLE_RATE)
    chunks = []
    pos = start_idx
    while pos < end_idx:
        stop = min(pos + width, end_idx)
        if (stop - pos) / SAMPLE_RATE >= MIN_CHUNK_SECONDS:
            chunk = AudioChunk(
                samples=samples[pos:stop].copy(),
                sample_rate=SAMPLE_RATE,
                start_time=round(pos / SAMPLE_RATE, 3),
                end_time=round(stop / SAMPLE_RATE, 3),
                index=start_chunk_idx + len(chunks),
                pauses=[],
            )
            chunks.append(chunk)
        pos = stop
    return chunks


def chunk_audio(samples: np.ndarray, max_chunk_s: float = MAX_CHUNK_SECONDS) -> List[AudioChunk]:
    """
    Segment 16kHz mono audio into natural speech chunks with timestamps.
    Falls back to windowed slicing if VAD is not available.
    """
    total_duration = len(samples) / SAMPLE_RATE
    if total_duration <= max_chunk_s:
        return [AudioChunk(
            samples=samples.copy(),
            sample_rate=SAMPLE_RATE,
            start_time=0.0,
            end_time=round(total_duration, 3),
            index=0,
            pauses=[],
        )]

    vad = get_vad_detector()
    segments = []
    if vad is not None:
        try:
            segments = _speech_segments_vad(samples, vad)
        except Exception as e:
            print(f"[VAD] Quá trình VAD lỗi, chuyển sang fallback: {e}")
            segments = []

    # If VAD failed or found no speech, use hard cutting
    if not segments:
        return _hard_cut(samples, 0, len(samples), 0)

    # Merge nearby segments up to max_chunk_s
    chunks: List[AudioChunk] = []
    pad = int(PAD_SECONDS * SAMPLE_RATE)
    group: List[Tuple[int, int]] = [segments[0]]

    def append_group(grp: List[Tuple[int, int]]):
        start = max(0, grp[0][0] - pad)
        end = min(len(samples), grp[-1][1] + pad)
        if (end - start) / SAMPLE_RATE < MIN_CHUNK_SECONDS:
            return
        # Calculate relative pause positions for punctuation
        pauses = [
            (round((prev[1] - start) / SAMPLE_RATE, 3), round((nxt[0] - start) / SAMPLE_RATE, 3))
            for prev, nxt in zip(grp, grp[1:])
            if (nxt[0] - prev[1]) / SAMPLE_RATE >= PAUSE_SECONDS
        ]
        chunks.append(AudioChunk(
            samples=samples[start:end].copy(),
            sample_rate=SAMPLE_RATE,
            start_time=round(start / SAMPLE_RATE, 3),
            end_time=round(end / SAMPLE_RATE, 3),
            index=len(chunks),
            pauses=pauses,
        ))

    for segment in segments[1:]:
        if (segment[1] - group[0][0]) / SAMPLE_RATE > max_chunk_s:
            append_group(group)
            group = [segment]
        else:
            group.append(segment)
    if group:
        append_group(group)

    # Any chunk that still exceeds HARD_CUT_SECONDS gets sliced
    final_chunks: List[AudioChunk] = []
    for chunk in chunks:
        if chunk.duration > HARD_CUT_SECONDS:
            begin_idx = int(chunk.start_time * SAMPLE_RATE)
            end_idx = int(chunk.end_time * SAMPLE_RATE)
            final_chunks.extend(_hard_cut(samples, begin_idx, end_idx, len(final_chunks)))
        else:
            chunk.index = len(final_chunks)
            final_chunks.append(chunk)

    for i, c in enumerate(final_chunks):
        c.index = i

    return final_chunks

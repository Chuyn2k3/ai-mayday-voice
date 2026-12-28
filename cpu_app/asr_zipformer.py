"""Chép lời bằng VietASR Zipformer (68M tham số, huấn luyện 70.000 giờ tiếng Việt, giấy phép Apache 2.0).

Đo ngày 28/12/2026 trên 60 đoạn giọng người thật 10 tỉnh: sai 11,9% số từ, Whisper turbo sai 18,2%
(miền Trung 12,5% so với hơn 20%), nhanh hơn khoảng 15 lần. Đổi lại: không có dấu câu, và chưa bật
từ gợi ý (hotwords) nên tên thuốc tiếng Anh vẫn hay sai.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ID = "csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20"
SAMPLE_RATE = 16000
MAX_CHUNK_SEC = 20


def _model_dir() -> Path:
    local = os.getenv("LOCAL_ZIPFORMER_PATH")
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO_ID, allow_patterns=["*.onnx", "tokens.txt"]))


def _load(threads: int) -> Any:
    import sherpa_onnx

    folder = _model_dir()

    def pick(part: str) -> str:
        found = sorted(folder.glob(f"{part}*.int8.onnx")) or sorted(folder.glob(f"{part}*.onnx"))
        if not found:
            raise FileNotFoundError(f"Thiếu tệp {part}*.onnx trong {folder}")
        return str(found[0])

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"),
        tokens=str(folder / "tokens.txt"), num_threads=threads,
    )


def tokens_to_words(tokens: list[str], times: list[float], offset: float, end: float) -> list[dict[str, Any]]:
    """Ghép mảnh chữ thành từ. Mảnh mở đầu từ mới có dấu cách (hoặc ▁) ở trước."""
    words: list[dict[str, Any]] = []
    for token, t in zip(tokens, times):
        piece = token.replace("▁", " ")
        if piece.startswith(" ") or not words:
            words.append({"word": " " + piece.strip(), "start": offset + t, "end": end})
            if len(words) > 1:
                # Mô hình chỉ cho mốc bắt đầu: từ trước kết thúc muộn nhất 0,4 giây sau khi bắt đầu
                words[-2]["end"] = min(offset + t, words[-2]["start"] + 0.4)
        else:
            words[-1]["word"] += piece
    if words:
        words[-1]["end"] = min(end, words[-1]["start"] + 0.4)
    return [w for w in words if w["word"].strip()]


def transcribe(audio: Any, threads: int = 4) -> list[dict[str, Any]]:
    """`audio`: float32 mono 16 kHz. Trả các đoạn {"start", "end", "text", "words"}."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    recognizer = _load(threads)
    speech = get_speech_timestamps(
        audio, VadOptions(max_speech_duration_s=MAX_CHUNK_SEC, min_silence_duration_ms=300, speech_pad_ms=200)
    )
    segments: list[dict[str, Any]] = []
    for span in speech:
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio[span["start"] : span["end"]])
        recognizer.decode_stream(stream)
        start, end = span["start"] / SAMPLE_RATE, span["end"] / SAMPLE_RATE
        words = tokens_to_words(stream.result.tokens, stream.result.timestamps, start, end)
        if words:
            text = "".join(w["word"] for w in words).strip().lower()
            segments.append({"start": start, "end": end, "text": text, "words": [{**w, "word": w["word"].lower()} for w in words]})
    return segments

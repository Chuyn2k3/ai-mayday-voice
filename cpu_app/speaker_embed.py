"""Tách hai người nói bằng "vân giọng" CAM++ của từng câu, gom nhóm Ward. Chạy CPU, không cần PyTorch.

Đo ngày 28/12/2026 trên hội thoại ghép từ giọng người thật 10 tỉnh, có tiếng ồn: các cuộc từ 10 câu trở
lên đúng 90–100% số từ, MFCC trước đây phần lớn chỉ 50–70%. Mô hình 28 MB, giấy phép Apache 2.0.
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

_NAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{_NAME}"
SAMPLE_RATE = 16000
MIN_CLIP_SEC = 0.3


def _model_path() -> str:
    local = os.getenv("LOCAL_SPEAKER_MODEL_PATH")
    if local:
        return local
    target = Path.home() / ".cache" / "ai-mayday-voice" / _NAME
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        # Tải ra tệp tạm rồi đổi tên, để lần tải đứt giữa chừng không để lại tệp hỏng
        fd, tmp = tempfile.mkstemp(dir=target.parent)
        os.close(fd)
        try:
            urllib.request.urlretrieve(_URL, tmp)
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return str(target)


def label_sentences(audio: Any, sentences: list[dict[str, Any]], num_speakers: int = 2, threads: int = 4) -> list[dict[str, Any]]:
    """Trả {"start", "end", "speaker"} cho từng câu đủ dài. Câu quá ngắn bị bỏ, bước sau gán theo câu gần nhất."""
    import numpy as np
    import sherpa_onnx
    from sklearn.cluster import AgglomerativeClustering

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=_model_path(), num_threads=threads)
    )
    kept, vectors = [], []
    for sentence in sentences:
        clip = audio[int(sentence["start"] * SAMPLE_RATE) : int(sentence["end"] * SAMPLE_RATE)]
        if len(clip) < MIN_CLIP_SEC * SAMPLE_RATE:
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, clip)
        stream.input_finished()
        vector = np.array(extractor.compute(stream))
        vectors.append(vector / np.linalg.norm(vector))
        kept.append(sentence)
    if len(kept) < num_speakers:
        labels = [0] * len(kept)
    else:
        labels = AgglomerativeClustering(num_speakers, linkage="ward").fit_predict(np.vstack(vectors))
    return [{"start": s["start"], "end": s["end"], "speaker": f"SPEAKER_{int(k):02d}"} for s, k in zip(kept, labels)]

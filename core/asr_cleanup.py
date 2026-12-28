"""Dọn bản chép lời trước khi chia vai: bỏ câu Whisper tự bịa, cắt đoạn dài thành từng câu."""

from __future__ import annotations

import re
from typing import Any

# Câu lấy từ phụ đề YouTube mà Whisper hay sinh ra khi đoạn âm thanh im lặng hoặc khó nghe.
# Không ai nói những câu này trong buổi khám. Đây là lọc rác của máy, không phải luật điền bệnh án.
_HALLUCINATIONS = re.compile(
    r"subscribe|ghiền mì gõ|đăng ký kênh|cảm ơn các bạn đã (theo dõi|xem)|hẹn gặp lại các bạn trong những video|"
    r"video (tiếp theo|hấp dẫn)",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.?!]$")
PAUSE_SEC = 0.3  # đo ngày 28/12/2026: cắt ở 0,3 giây tách giọng tốt hơn 0,6; câu cùng người được ghép lại sau


def drop_hallucinations(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    kept, warnings = [], []
    for seg in segments:
        if _HALLUCINATIONS.search(seg["text"]):
            warnings.append(
                f"Giây {seg['start']:.0f}–{seg['end']:.0f}: máy nghe không rõ và tự bịa câu, đã bỏ. Cần nghe lại đoạn này."
            )
        else:
            kept.append(seg)
    return kept, warnings


def split_sentences(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cắt theo dấu hết câu hoặc khoảng lặng, dựa vào mốc thời gian từng từ.

    Whisper hay gộp câu hỏi và câu trả lời vào một đoạn ("Có hen không? Không."). Để nguyên thì cả đoạn bị
    tính cho một người. Đoạn không có mốc từng từ thì giữ nguyên.
    """
    out: list[dict[str, Any]] = []
    for seg in segments:
        words = seg.get("words") or []
        if not words:
            out.append(seg)
            continue
        cur: list[dict[str, Any]] = []
        for i, word in enumerate(words):
            cur.append(word)
            pause = words[i + 1]["start"] - word["end"] if i + 1 < len(words) else PAUSE_SEC
            if _SENTENCE_END.search(word["word"].strip()) or pause >= PAUSE_SEC:
                text = "".join(w["word"] for w in cur).strip()
                if text:
                    out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": text})
                cur = []
    return out

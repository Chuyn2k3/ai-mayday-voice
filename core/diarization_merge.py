"""Thuật toán ghép mốc thời gian ASR với nhãn người nói & đánh số dòng BS / BN."""

from __future__ import annotations

import re
from typing import Any

_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\s+(BS|BN)\s*:\s*(.*)$", re.IGNORECASE)


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _pick_speaker_for_segment(
    start: float,
    end: float,
    speaker_turns: list[dict[str, Any]],
) -> str:
    if not speaker_turns:
        return "SPEAKER_00"

    overlap_by_speaker: dict[str, float] = {}
    for turn in speaker_turns:
        t_start = float(turn.get("start", 0.0))
        t_end = float(turn.get("end", t_start))
        speaker = str(turn.get("speaker", "SPEAKER_00"))
        overlap = max(0.0, min(end, t_end) - max(start, t_start))
        if overlap > 0.0:
            overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap

    if overlap_by_speaker:
        return max(overlap_by_speaker.items(), key=lambda item: item[1])[0]

    seg_mid = (start + end) / 2.0
    nearest_turn = min(
        speaker_turns,
        key=lambda t: abs(
            ((float(t.get("start", 0.0)) + float(t.get("end", 0.0))) / 2.0) - seg_mid
        ),
    )
    return str(nearest_turn.get("speaker", "SPEAKER_00"))


def merge_asr_and_diarization(
    asr_segments: list[dict[str, Any]],
    speaker_turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Gán nhãn người nói cho từng đoạn ASR và gộp các đoạn liên tiếp cùng người nói."""
    assigned: list[dict[str, Any]] = []
    for seg in asr_segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        speaker = _pick_speaker_for_segment(start, end, speaker_turns)
        if assigned and assigned[-1]["speaker"] == speaker:
            assigned[-1]["end"] = max(float(assigned[-1]["end"]), end)
            assigned[-1]["text"] = f"{assigned[-1]['text']} {text}".strip()
        else:
            assigned.append(
                {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "speaker": speaker,
                    "text": text,
                }
            )
    return assigned


def apply_speaker_roles(
    diarized_segments: list[dict[str, Any]],
    role_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Thay nhãn SPEAKER_xx bằng vai trò do LLM nhận diện (Bác sĩ / Bệnh nhân)."""
    labeled: list[dict[str, Any]] = []
    for seg in diarized_segments:
        raw_speaker = str(seg.get("speaker", "SPEAKER_00"))
        role = role_map.get(raw_speaker, raw_speaker)
        labeled.append(
            {
                "start": seg.get("start", 0.0),
                "end": seg.get("end", 0.0),
                "speaker": role,
                "text": str(seg.get("text", "")).strip(),
            }
        )
    return labeled


def _normalize_short_role(seg: dict[str, Any]) -> str:
    raw = str(seg.get("role") or seg.get("speaker") or "").strip().lower()
    if raw in ("doctor", "bs", "bác sĩ", "bac si"):
        return "BS"
    if raw in ("patient", "bn", "bệnh nhân", "benh nhan"):
        return "BN"
    return "BN" if "bệnh" in raw or "patient" in raw else "BS"


def transcript_to_numbered_lines(
    segments: list[dict[str, Any]],
) -> dict[int, dict[str, str]]:
    """Chuyển danh sách segment hội thoại sang dict {số_dòng: {'role': 'BS'|'BN', 'text': ...}}."""
    lines: dict[int, dict[str, str]] = {}
    idx = 1
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        lines[idx] = {"role": _normalize_short_role(seg), "text": text}
        idx += 1
    return lines


def format_numbered_dialogue(segments: list[dict[str, Any]]) -> str:
    """Xuất lời thoại đánh số dòng chuẩn cho LLM: '1 BS: ...\\n2 BN: ...'."""
    numbered = transcript_to_numbered_lines(segments)
    return "\n".join(
        f"{line_no} {info['role']}: {info['text']}"
        for line_no, info in numbered.items()
    )


def parse_numbered_dialogue(text: str) -> dict[int, dict[str, str]]:
    """Đọc ngược chuỗi hội thoại đánh số dòng thành dict {số_dòng: {'role': 'BS'|'BN', 'text': ...}}."""
    result: dict[int, dict[str, str]] = {}
    for line in text.splitlines():
        match = _NUMBERED_LINE_RE.match(line)
        if not match:
            continue
        line_no = int(match.group(1))
        role = match.group(2).upper()
        body = match.group(3).strip()
        result[line_no] = {"role": role, "text": body}
    return result


def format_dialogue(segments: list[dict[str, Any]]) -> str:
    """Định dạng danh sách đoạn thoại thành văn bản dễ đọc kèm mốc thời gian."""
    lines: list[str] = []
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        speaker = str(seg.get("speaker", "Không rõ"))
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        lines.append(f"[{_format_mmss(start)} - {_format_mmss(end)}] {speaker}: {text}")
    return "\n".join(lines)

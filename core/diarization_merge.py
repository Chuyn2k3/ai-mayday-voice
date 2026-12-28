"""Thuật toán ghép mốc thời gian ASR với nhãn người nói & đánh số dòng BS / BN."""

from __future__ import annotations

import re
from typing import Any

DOCTOR_ROLE = "Bác sĩ"
PATIENT_ROLE = "Bệnh nhân"
MIN_SENTENCES_FOR_VOICE = 10
MAX_LINE_WORDS = 20
MIN_QUESTION_GAP = 0.2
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


def speaker_sample(segments: list[dict[str, Any]], speaker_turns: list[dict[str, Any]], max_lines: int = 40) -> str:
    """Phần đầu buổi khám kèm nhãn SPEAKER_xx, để hỏi AI ai là bác sĩ."""
    lines = [
        f"{_pick_speaker_for_segment(float(s['start']), float(s['end']), speaker_turns)}: {s['text']}"
        for s in segments[:max_lines]
    ]
    return "\n".join(lines)


# Từ để hỏi đứng cuối câu, gồm cả tiếng miền Trung và miền Nam; sau nó có thể còn từ xưng hô.
_QUESTION_END = re.compile(
    r"\b(không|hông|chưa|gì|chi|nào|mô|đâu|sao|răng|bao lâu|bao nhiêu|mấy|nè|rứa|vậy|bao giờ)"
    r"( ạ| em| anh| chị| bác| chú| cô)?$"
)


def guess_doctor_by_questions(segments: list[dict[str, Any]], speaker_turns: list[dict[str, Any]]) -> str | None:
    """Người hay kết câu bằng từ để hỏi hơn hẳn là bác sĩ. None nếu hai người sát nhau.

    Chỉ dùng để biết ai nói, không điền ô bệnh án nào. Dùng thay cho việc hỏi AI vì AI trả lời không ổn định:
    cùng một ghi âm có lần chọn ngược, làm mất gần hết bệnh án mà không báo gì.
    """
    counts: dict[str, list[int]] = {}
    for seg in segments:
        speaker = _pick_speaker_for_segment(float(seg["start"]), float(seg["end"]), speaker_turns)
        text = re.sub(r"[.,!?;:]", "", str(seg["text"]).lower()).strip()
        tally = counts.setdefault(speaker, [0, 0])
        tally[0] += bool(_QUESTION_END.search(text))
        tally[1] += 1
    if len(counts) < 2:
        return None
    (first, name), (second, _) = sorted(((asked / total, spk) for spk, (asked, total) in counts.items()), reverse=True)[:2]
    return name if first - second >= MIN_QUESTION_GAP else None


def assign_roles(
    segments: list[dict[str, Any]],
    speaker_turns: list[dict[str, Any]],
    doctor: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Gắn vai cho từng câu rồi ghép các câu liền nhau của cùng một người.

    `doctor`: nhãn AI chọn là bác sĩ. Sai vai thì validator xoá gần hết bệnh án, nên mọi chỗ không chắc đều
    kèm cảnh báo để bác sĩ xem lại.
    """
    speakers = [_pick_speaker_for_segment(float(s["start"]), float(s["end"]), speaker_turns) for s in segments]
    names = set(speakers)
    warnings: list[str] = []
    if len(names) < 2:
        doctor = None
        warnings.append("Chỉ tách được một giọng nói: mọi câu tạm tính là của bệnh nhân, cần xem lại vai.")
    elif doctor not in names:
        doctor = speakers[0]
        warnings.append("AI không nhận ra ai là bác sĩ: tạm coi người nói đầu tiên là bác sĩ, cần xem lại vai.")
    if len(names) > 1 and len(segments) < MIN_SENTENCES_FOR_VOICE:
        warnings.append("Buổi khám quá ngắn để tách giọng chắc chắn, cần xem lại ai nói câu nào.")

    merged: list[dict[str, Any]] = []
    for seg, speaker in zip(segments, speakers):
        role = DOCTOR_ROLE if speaker == doctor else PATIENT_ROLE
        item = {"start": seg["start"], "end": seg["end"], "speaker": role, "text": str(seg["text"]).strip()}
        # Lượt nói dài vẫn cắt dòng để số dòng dẫn chứng chỉ đúng chỗ
        if merged and merged[-1]["speaker"] == role and len(merged[-1]["text"].split()) < MAX_LINE_WORDS:
            merged[-1]["end"] = item["end"]
            merged[-1]["text"] += f" {item['text']}"
        else:
            merged.append(item)
    return merged, warnings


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

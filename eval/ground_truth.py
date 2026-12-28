"""Bảng đáp án chuẩn cho 2 ca giả lập (case_03, case_04) từ haovu05/ai-benh-an-may-day.

Lưu ý: Đáp án theo bản review 28/12/2026 (Claude soạn, bác sĩ chưa duyệt).
Dùng để tách bạch 3 loại lỗi: điền sai, bỏ sót, lẫn null / kr / khong.
"""

from __future__ import annotations

from typing import Any

# 16 ô chuẩn được chấm trên mỗi ca (tổng 32 ô trên 2 ca)
EVAL_FIELDS: tuple[str, ...] = (
    "mode",
    "triggers",
    "sites",
    "size",
    "dur",
    "time",
    "angioN",
    "angioLoc",
    "prevMeds",
    "coDia",
    "giap",
    "tuMien",
    "diUng",
    "phanVe",
    "viemNhiem",
    "fam",
)

GROUND_TRUTH: dict[str, dict[str, Any]] = {
    "case_03": {
        "mode": {"type": "enum", "accepted": ["cahai"], "label": "cahai"},
        "triggers": {
            "type": "multi_enum",
            "required": ["vandong"],
            "allowed_extra": ["nuoc", "coxat"],
            "label": "vandong (+nuoc/coxat)",
        },
        "sites": {
            "type": "multi_enum",
            "required": ["chitren", "than", "chiduoi"],
            "allowed_extra": [],
            "label": "chitren, than, chiduoi",
        },
        "size": {"type": "enum", "accepted": ["gt5"], "label": "gt5"},
        "dur": {"type": "enum", "accepted": ["2-6h"], "label": "2-6h"},
        "time": {"type": "enum", "accepted": ["dem", "chieu"], "label": "dem | chieu"},
        "angioN": {"type": "int", "accepted": [2], "label": "2"},
        "angioLoc": {
            "type": "text_contains",
            "keywords": ["môi", "mí"],
            "label": "môi, mí mắt",
        },
        "prevMeds": {
            "type": "meds_contains",
            "keywords": ["cetirizine", "10", "10 ngày"],
            "label": "cetirizine 10 mg, 10 ngày",
        },
        "coDia": {"type": "tri", "accepted": ["co"], "label": "co (viêm mũi DƯ)"},
        "giap": {"type": "tri", "accepted": ["kr"], "label": "kr"},
        "tuMien": {"type": "tri", "accepted": [None], "label": "null"},
        "diUng": {"type": "tri", "accepted": ["kr"], "label": "kr (giảm đau)"},
        "phanVe": {"type": "tri", "accepted": ["khong", "kr"], "label": "khong | kr"},
        "viemNhiem": {"type": "tri", "accepted": [None], "label": "null"},
        "fam": {"type": "tri", "accepted": ["kr", "co"], "label": "kr | co (mẹ)"},
    },
    "case_04": {
        "mode": {"type": "enum", "accepted": ["cahai"], "label": "cahai"},
        "triggers": {
            "type": "multi_enum",
            "required": ["vandong"],
            "allowed_extra": [],
            "label": "vandong",
        },
        "sites": {
            "type": "multi_enum",
            "required": ["chitren", "dau", "than"],
            "allowed_extra": [],
            "label": "chitren, dau, than",
        },
        "size": {"type": "enum", "accepted": ["le5"], "label": "le5"},
        "dur": {"type": "enum", "accepted": ["<1h", "1-2h"], "label": "<1h | 1-2h"},
        "time": {"type": "enum", "accepted": [None], "label": "null"},
        "angioN": {"type": "int", "accepted": [0], "label": "0"},
        "angioLoc": {"type": "text_contains", "keywords": [], "expect_null": True, "label": "null"},
        "prevMeds": {
            "type": "meds_contains",
            "keywords": ["3 ngày"],
            "alt_keywords": [["không rõ", "chưa rõ", "chưa biết", "không nhớ"], ["3 ngày", "ba ngày"]],
            "label": "không rõ tên, 3 ngày",
        },
        "coDia": {"type": "tri", "accepted": ["kr", "khong"], "label": "kr | khong"},
        "giap": {"type": "tri", "accepted": ["kr", "khong"], "label": "kr | khong"},
        "tuMien": {"type": "tri", "accepted": ["kr", "khong"], "label": "kr | khong"},
        "diUng": {"type": "tri", "accepted": ["kr"], "label": "kr (amoxicillin)"},
        "phanVe": {"type": "tri", "accepted": ["khong", "kr"], "label": "khong | kr"},
        "viemNhiem": {"type": "tri", "accepted": ["kr", "khong"], "label": "kr | khong"},
        "fam": {"type": "tri", "accepted": ["kr", "co"], "label": "kr | co (anh trai)"},
    },
}

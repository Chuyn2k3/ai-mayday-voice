"""Bộ chấm điểm đọc hiểu tách rời phần nghe trên các ca giả lập chuẩn."""

from __future__ import annotations

from eval.ground_truth import EVAL_FIELDS, GROUND_TRUTH
from eval.scorer import (
    STATUS_BO_SOT,
    STATUS_DIEN_SAI,
    STATUS_DUNG,
    STATUS_LAN,
    format_score_table,
    score_case,
)

__all__ = [
    "EVAL_FIELDS",
    "GROUND_TRUTH",
    "STATUS_BO_SOT",
    "STATUS_DIEN_SAI",
    "STATUS_DUNG",
    "STATUS_LAN",
    "format_score_table",
    "score_case",
]

"""Gợi ý tên thuốc gần giống cho bác sĩ chọn (KHÔNG BAO GIỜ tự thay thế tên nghe được)."""

from __future__ import annotations

import difflib
from typing import Any

# Danh mục thuốc tham khảo thường gặp trong mày đay mạn tính
COMMON_URTICARIA_DRUGS: tuple[str, ...] = (
    "Cetirizine",
    "Levocetirizine",
    "Fexofenadine",
    "Loratadine",
    "Desloratadine",
    "Bilastine",
    "Hydroxyzine",
    "Diphenhydramine",
    "Chlorpheniramine",
    "Prednisolone",
    "Methylprednisolone",
    "Montelukast",
    "Omalizumab",
    "Cyclosporine",
    "Amoxicillin",
)

_UNKNOWN_MARKERS = (
    "không rõ",
    "khong ro",
    "chưa rõ",
    "chua ro",
    "không nhớ",
    "khong nho",
)


def suggest_drug_names(
    heard_name: str | None,
    max_suggestions: int = 3,
    cutoff: float = 0.45,
) -> list[str]:
    """Trả về danh sách tên thuốc chuẩn gần giống nếu tên nghe được nghi sai chính tả.

    Nếu tên rỗng, ghi 'không rõ tên', hoặc đã khớp chính xác 100% tên chuẩn -> trả về [].
    """
    if not isinstance(heard_name, str):
        return []
    cleaned = heard_name.strip()
    if not cleaned:
        return []

    low = cleaned.lower()
    if any(marker in low for marker in _UNKNOWN_MARKERS):
        return []

    lower_map = {drug.lower(): drug for drug in COMMON_URTICARIA_DRUGS}
    if low in lower_map:
        return []

    matches = difflib.get_close_matches(
        low,
        list(lower_map.keys()),
        n=max_suggestions,
        cutoff=cutoff,
    )
    return [lower_map[m] for m in matches]


def find_drug_suggestions(record: dict[str, Any]) -> dict[str, list[str]]:
    """Quét prevMeds trong bệnh án và trả về {tên_nghe_được: [gợi_ý_tên_chuẩn]}.

    KHÔNG sửa đổi trường tenThuoc gốc trong record.
    """
    suggestions: dict[str, list[str]] = {}
    meds = (
        record.get("dotTruocVaThuoc", {})
        .get("prevMeds", {})
        .get("value")
    )
    if not isinstance(meds, list):
        return suggestions

    for item in meds:
        if not isinstance(item, dict):
            continue
        heard = item.get("tenThuoc")
        if not isinstance(heard, str) or not heard.strip():
            continue
        hints = suggest_drug_names(heard)
        if hints:
            suggestions[heard.strip()] = hints

    return suggestions

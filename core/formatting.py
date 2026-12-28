"""Định dạng JSON bệnh án mày đay thành bảng Markdown dễ đọc cho giao diện."""

from __future__ import annotations

from typing import Any

from core.drug_suggestions import find_drug_suggestions
from core.schema import FIELD_LABELS_VI, GROUP_ORDER, PERSONAL_HISTORY_KEYS

# Các ô chữ tự do: TUYỆT ĐỐI KHÔNG tra bảng nhãn enum FIELD_LABELS_VI["values"]
FREE_TEXT_FIELDS = frozenset({"loc", "worse", "angioLoc", "ghiRo"})


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_value(value: Any, is_free_text: bool = False) -> str:
    val_labels: dict[str, str] = FIELD_LABELS_VI["values"]
    if value is None:
        return "— *(Chưa đề cập / null)*"
    if isinstance(value, str):
        if not is_free_text and value in val_labels:
            return f"**{val_labels[value]}** (`{value}`)"
        return _escape_md(value)
    if isinstance(value, int):
        return f"**{value}**"
    if isinstance(value, list):
        if not value:
            return "— *(Chưa đề cập / null)*"
        if all(isinstance(item, str) for item in value):
            parts = [
                f"{val_labels.get(item, item)} (`{item}`)" for item in value
            ]
            return ", ".join(parts)
        formatted_items: list[str] = []
        for item in value:
            if isinstance(item, dict):
                kv = [
                    f"{k}: {v}"
                    for k, v in item.items()
                    if v is not None and str(v).strip()
                ]
                if kv:
                    formatted_items.append("; ".join(kv))
        return (
            _escape_md(" | ".join(formatted_items))
            if formatted_items
            else "— *(Chưa đề cập / null)*"
        )
    return _escape_md(str(value))


def _format_dong(node: dict[str, Any]) -> str:
    dong = node.get("dong")
    if not isinstance(dong, list) or not dong:
        return "—"
    flag = " *(cần xem lại)*" if node.get("needs_review") else ""
    return ", ".join(str(x) for x in dong) + flag


def _format_quote(quote: Any) -> str:
    if quote is None or not str(quote).strip():
        return "—"
    return f'"{_escape_md(str(quote))}"'


def record_to_markdown_table(
    record: dict[str, Any],
    warnings: list[str] | None = None,
) -> str:
    """Chuyển bản ghi bệnh án mày đay JSON 6 nhóm thành bảng Markdown tiếng Việt."""
    group_labels: dict[str, str] = FIELD_LABELS_VI["groups"]
    field_labels: dict[str, str] = FIELD_LABELS_VI["fields"]

    lines: list[str] = [
        "> **Lưu ý:** Kết quả chỉ là gợi ý trích xuất từ **ghi âm giả lập**. "
        "Hệ thống **không** chẩn đoán, **không** phân loại thể bệnh và **không** gợi ý điều trị. "
        "Bác sĩ luôn phải đối chiếu lại câu nói gốc.",
        "",
        "| Nhóm | Mục | Giá trị gợi ý | Dòng | Câu nói gốc (quote) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for group_key in GROUP_ORDER:
        group_name = group_labels.get(group_key, group_key)
        group_data = record.get(group_key, {})
        if not isinstance(group_data, dict):
            continue

        if group_key == "tienSuBanThan":
            for hist_key in PERSONAL_HISTORY_KEYS:
                hist_label = field_labels.get(hist_key, hist_key)
                entry = group_data.get(hist_key, {})
                if not isinstance(entry, dict):
                    continue
                status_node = entry.get("trangThai", {}) or {}
                detail_node = entry.get("ghiRo", {}) or {}
                lines.append(
                    f"| {group_name} | {hist_label} — Trạng thái | "
                    f"{_format_value(status_node.get('value'), is_free_text=False)} | "
                    f"{_format_dong(status_node)} | "
                    f"{_format_quote(status_node.get('quote'))} |"
                )
                lines.append(
                    f"| {group_name} | {hist_label} — Ghi rõ | "
                    f"{_format_value(detail_node.get('value'), is_free_text=True)} | "
                    f"{_format_dong(detail_node)} | "
                    f"{_format_quote(detail_node.get('quote'))} |"
                )
        else:
            for field_key, node in group_data.items():
                field_label = field_labels.get(field_key, field_key)
                if not isinstance(node, dict):
                    node = {}
                lines.append(
                    f"| {group_name} | {field_label} | "
                    f"{_format_value(node.get('value'), is_free_text=field_key in FREE_TEXT_FIELDS)} | "
                    f"{_format_dong(node)} | "
                    f"{_format_quote(node.get('quote'))} |"
                )

    drug_hints = find_drug_suggestions(record)
    if drug_hints:
        lines.append("")
        lines.append("### Gợi ý tên thuốc gần giống (giữ nguyên chữ nghe được, chỉ để bác sĩ chọn)")
        for heard, hints in drug_hints.items():
            lines.append(f"- `{heard}` → gợi ý: {', '.join(f'`{h}`' for h in hints)}")

    if warnings:
        lines.append("")
        lines.append("### Cảnh báo hậu kiểm")
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines)

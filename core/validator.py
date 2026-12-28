"""Hậu kiểm trung thực dựa trên số dòng lời thoại (BS / BN).

NGUYÊN TẮC: Module này KHÔNG BAO GIỜ dò từ khóa trong lời thoại để tự điền giá trị.
Các luật kiểm tra theo bản review 28/12/2026:
1. Số dòng không tồn tại -> loại bỏ; không còn dòng hợp lệ thì xóa ô.
2. value khác null (hoặc []) mà "dong" rỗng -> xóa ô.
3. Chỉ có dòng BS, không có dòng BN nào -> xóa ô.
4. Câu trả lời ngắn của BN (vd "Dạ đúng", "Không ạ") -> giữ dòng BN đó và kèm dòng BS ngay trước vào quote để bác sĩ hiểu ngữ cảnh.
5. Cùng một dòng dùng cho >= 3 ô tiền sử -> KHÔNG xóa, gắn cờ needs_review=True ("cần xem lại").
6. Mọi khóa ngoài schema (chẩn đoán / phân loại / điều trị) bị loại bỏ.
"""

from __future__ import annotations

import json
import re
from typing import Any

from core.diarization_merge import parse_numbered_dialogue
from core.schema import (
    COUNT_VALUES,
    COURSE_VALUES,
    DUR_VALUES,
    GROUP_ORDER,
    HISTORY_STATUS_VALUES,
    MODE_VALUES,
    PERSONAL_HISTORY_KEYS,
    PREG_VALUES,
    SITE_VALUES,
    SIZE_VALUES,
    TIME_VALUES,
    TRIGGER_VALUES,
    YES_NO_VALUES,
    create_empty_record,
    empty_field,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def extract_json_from_text(text: str) -> dict[str, Any]:
    """Bóc tách đối tượng JSON hợp lệ từ chuỗi output của LLM."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Đầu ra LLM rỗng, không thể đọc JSON.")

    candidates: list[str] = [text.strip()]
    for match in _FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc

    raise ValueError(
        f"Không tìm thấy đối tượng JSON hợp lệ trong đầu ra LLM: {last_error}"
    )


def _is_short_patient_reply(text: str) -> bool:
    """Câu trả lời ngắn (<= 5 từ) cần hiển thị kèm câu hỏi BS ngay trước."""
    words = [w for w in _SPACE_RE.split(text.strip()) if w]
    return 0 < len(words) <= 5


def _build_quote_from_lines(
    valid_lines: list[int],
    numbered_lines: dict[int, dict[str, str]],
) -> str:
    """Tạo quote hiển thị từ các số dòng hợp lệ; câu BN ngắn thì kèm dòng BS ngay trước."""
    ordered = sorted(set(valid_lines))
    shown: set[int] = set()
    parts: list[str] = []

    for line_no in ordered:
        info = numbered_lines[line_no]
        role = info["role"]
        text = info["text"]
        if role == "BN" and _is_short_patient_reply(text):
            prev_no = line_no - 1
            if (
                prev_no in numbered_lines
                and numbered_lines[prev_no]["role"] == "BS"
                and prev_no not in shown
            ):
                parts.append(f"[{prev_no} BS] {numbered_lines[prev_no]['text']}")
                shown.add(prev_no)
        if line_no not in shown:
            parts.append(f"[{line_no} {role}] {text}")
            shown.add(line_no)

    return " | ".join(parts)


def _resolve_dong(
    raw_dong: Any,
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> tuple[list[int], str | None]:
    """Kiểm tra mảng số dòng `dong` theo 3 luật cứng: tồn tại, không rỗng, có ít nhất 1 dòng BN."""
    if not isinstance(raw_dong, list) or not raw_dong:
        warnings.append(
            f"[{field_path}] Có giá trị nhưng 'dong' rỗng -> xóa ô."
        )
        return [], None

    valid_lines: list[int] = []
    invalid_items: list[Any] = []
    for item in raw_dong:
        if isinstance(item, int) and not isinstance(item, bool) and item in numbered_lines:
            if item not in valid_lines:
                valid_lines.append(item)
        else:
            invalid_items.append(item)

    if invalid_items:
        warnings.append(
            f"[{field_path}] Loại bỏ số dòng không tồn tại: {invalid_items}."
        )

    if not valid_lines:
        warnings.append(
            f"[{field_path}] Không còn số dòng hợp lệ nào -> xóa ô."
        )
        return [], None

    has_bn = any(numbered_lines[ln]["role"] == "BN" for ln in valid_lines)
    if not has_bn:
        warnings.append(
            f"[{field_path}] Chỉ có dòng BS, không có dòng BN nào ({valid_lines}) -> xóa ô."
        )
        return [], None

    quote = _build_quote_from_lines(valid_lines, numbered_lines)
    return valid_lines, quote


def _extract_dong_value(
    raw_node: Any,
    field_path: str,
    warnings: list[str],
) -> tuple[Any, Any] | None:
    if raw_node is None:
        return None
    if not isinstance(raw_node, dict):
        warnings.append(
            f"[{field_path}] Không phải object {{dong, value}} -> xóa ô."
        )
        return None
    return raw_node.get("dong"), raw_node.get("value")


def _validate_single_enum(
    raw_node: Any,
    allowed: tuple[str, ...],
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> dict[str, Any]:
    pair = _extract_dong_value(raw_node, field_path, warnings)
    if pair is None:
        return empty_field()
    raw_dong, raw_value = pair
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return empty_field()
    if not isinstance(raw_value, str) or raw_value not in allowed:
        warnings.append(
            f"[{field_path}] Giá trị {raw_value!r} không thuộc {list(allowed)} -> xóa ô."
        )
        return empty_field()
    dong, quote = _resolve_dong(raw_dong, field_path, numbered_lines, warnings)
    if not dong:
        return empty_field()
    return {"dong": dong, "value": raw_value, "quote": quote}


def _validate_multi_enum(
    raw_node: Any,
    allowed: tuple[str, ...],
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> dict[str, Any]:
    pair = _extract_dong_value(raw_node, field_path, warnings)
    if pair is None:
        return empty_field()
    raw_dong, raw_value = pair
    if raw_value is None:
        return empty_field()
    if not isinstance(raw_value, list):
        warnings.append(f"[{field_path}] Phải là danh sách -> xóa ô.")
        return empty_field()
    cleaned_items: list[str] = []
    for item in raw_value:
        if isinstance(item, str) and item in allowed:
            if item not in cleaned_items:
                cleaned_items.append(item)
        else:
            warnings.append(f"[{field_path}] Loại bỏ phần tử không hợp lệ {item!r}.")
    if not cleaned_items:
        return empty_field()
    dong, quote = _resolve_dong(raw_dong, field_path, numbered_lines, warnings)
    if not dong:
        return empty_field()
    return {"dong": dong, "value": cleaned_items, "quote": quote}


def _validate_nonneg_int(
    raw_node: Any,
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> dict[str, Any]:
    pair = _extract_dong_value(raw_node, field_path, warnings)
    if pair is None:
        return empty_field()
    raw_dong, raw_value = pair
    if raw_value is None:
        return empty_field()
    if not isinstance(raw_value, int) or isinstance(raw_value, bool) or raw_value < 0:
        warnings.append(
            f"[{field_path}] Giá trị {raw_value!r} không phải số nguyên không âm -> xóa ô."
        )
        return empty_field()
    dong, quote = _resolve_dong(raw_dong, field_path, numbered_lines, warnings)
    if not dong:
        return empty_field()
    return {"dong": dong, "value": raw_value, "quote": quote}


def _validate_free_text(
    raw_node: Any,
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> dict[str, Any]:
    pair = _extract_dong_value(raw_node, field_path, warnings)
    if pair is None:
        return empty_field()
    raw_dong, raw_value = pair
    if raw_value is None:
        return empty_field()
    if not isinstance(raw_value, str) or not raw_value.strip():
        return empty_field()
    dong, quote = _resolve_dong(raw_dong, field_path, numbered_lines, warnings)
    if not dong:
        return empty_field()
    return {"dong": dong, "value": raw_value.strip(), "quote": quote}


def _clean_optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _validate_object_list(
    raw_node: Any,
    item_keys: tuple[str, ...],
    field_path: str,
    numbered_lines: dict[int, dict[str, str]],
    warnings: list[str],
) -> dict[str, Any]:
    pair = _extract_dong_value(raw_node, field_path, warnings)
    if pair is None:
        return empty_field()
    raw_dong, raw_value = pair
    if raw_value is None:
        return empty_field()
    if not isinstance(raw_value, list):
        warnings.append(f"[{field_path}] Phải là danh sách object -> xóa ô.")
        return empty_field()

    cleaned_list: list[dict[str, str | None]] = []
    for idx, item in enumerate(raw_value):
        if not isinstance(item, dict):
            warnings.append(f"[{field_path}[{idx}]] Không phải object -> bỏ qua.")
            continue
        cleaned_item = {k: _clean_optional_str(item.get(k)) for k in item_keys}
        if any(v is not None for v in cleaned_item.values()):
            cleaned_list.append(cleaned_item)

    if not cleaned_list:
        return empty_field()
    dong, quote = _resolve_dong(raw_dong, field_path, numbered_lines, warnings)
    if not dong:
        return empty_field()
    return {"dong": dong, "value": cleaned_list, "quote": quote}


def _flag_shared_history_lines(
    clean_record: dict[str, Any],
    warnings: list[str],
    threshold: int = 3,
) -> None:
    """Cùng 1 dòng dùng cho >= 3 ô tiền sử -> KHÔNG xóa, gắn cờ needs_review='cần xem lại'."""
    line_to_nodes: dict[int, list[tuple[str, dict[str, Any]]]] = {}

    tsbt = clean_record.get("tienSuBanThan", {})
    for key in PERSONAL_HISTORY_KEYS:
        node = tsbt.get(key, {}).get("trangThai", {})
        if node.get("value") is not None:
            for ln in node.get("dong", []):
                line_to_nodes.setdefault(ln, []).append((f"tienSuBanThan.{key}", node))

    fam_node = clean_record.get("tienSuGiaDinh", {}).get("fam", {})
    if fam_node.get("value") is not None:
        for ln in fam_node.get("dong", []):
            line_to_nodes.setdefault(ln, []).append(("tienSuGiaDinh.fam", fam_node))

    for line_no, entries in sorted(line_to_nodes.items()):
        if len(entries) >= threshold:
            names = [name for name, _ in entries]
            for _, node in entries:
                node["needs_review"] = True
            warnings.append(
                f"Cần xem lại: dòng {line_no} được dùng chung cho {len(entries)} ô tiền sử ({', '.join(names)})."
            )


def validate_and_ground_record(
    raw_data: dict[str, Any],
    numbered_dialogue: str | dict[int, dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    """Kiểm tra schema, enum và số dòng bằng chứng cho JSON bệnh án mày đay.

    Tham số `numbered_dialogue` nhận chuỗi '1 BS: ...\\n2 BN: ...' hoặc dict từ
    `transcript_to_numbered_lines`. Trả về (clean_record, warnings).
    """
    clean = create_empty_record()
    warnings: list[str] = []

    if isinstance(numbered_dialogue, str):
        numbered_lines = parse_numbered_dialogue(numbered_dialogue)
    else:
        numbered_lines = numbered_dialogue

    if not isinstance(raw_data, dict):
        warnings.append("Dữ liệu đầu vào không phải object JSON -> trả về khung rỗng.")
        return clean, warnings

    extra_top_keys = sorted(set(raw_data.keys()) - set(GROUP_ORDER))
    if extra_top_keys:
        warnings.append(
            f"Loại bỏ khóa ngoài schema (không chẩn đoán/phân loại/điều trị): {extra_top_keys}"
        )

    def _get_group(name: str) -> dict[str, Any]:
        grp = raw_data.get(name)
        return grp if isinstance(grp, dict) else {}

    # 1. Hoàn cảnh
    hc = _get_group("hoanCanh")
    clean["hoanCanh"]["mode"] = _validate_single_enum(
        hc.get("mode"), MODE_VALUES, "hoanCanh.mode", numbered_lines, warnings
    )
    clean["hoanCanh"]["triggers"] = _validate_multi_enum(
        hc.get("triggers"), TRIGGER_VALUES, "hoanCanh.triggers", numbered_lines, warnings
    )
    clean["hoanCanh"]["sites"] = _validate_multi_enum(
        hc.get("sites"), SITE_VALUES, "hoanCanh.sites", numbered_lines, warnings
    )
    clean["hoanCanh"]["preg"] = _validate_single_enum(
        hc.get("preg"), PREG_VALUES, "hoanCanh.preg", numbered_lines, warnings
    )

    # 2. Sẩn phù
    sp = _get_group("sanPhu")
    clean["sanPhu"]["size"] = _validate_single_enum(
        sp.get("size"), SIZE_VALUES, "sanPhu.size", numbered_lines, warnings
    )
    clean["sanPhu"]["dur"] = _validate_single_enum(
        sp.get("dur"), DUR_VALUES, "sanPhu.dur", numbered_lines, warnings
    )
    clean["sanPhu"]["time"] = _validate_single_enum(
        sp.get("time"), TIME_VALUES, "sanPhu.time", numbered_lines, warnings
    )
    clean["sanPhu"]["count"] = _validate_single_enum(
        sp.get("count"), COUNT_VALUES, "sanPhu.count", numbered_lines, warnings
    )
    clean["sanPhu"]["loc"] = _validate_free_text(
        sp.get("loc"), "sanPhu.loc", numbered_lines, warnings
    )
    clean["sanPhu"]["worse"] = _validate_free_text(
        sp.get("worse"), "sanPhu.worse", numbered_lines, warnings
    )

    # 3. Phù mạch
    pm = _get_group("phuMach")
    clean["phuMach"]["angioN"] = _validate_nonneg_int(
        pm.get("angioN"), "phuMach.angioN", numbered_lines, warnings
    )
    clean["phuMach"]["angioHosp"] = _validate_nonneg_int(
        pm.get("angioHosp"), "phuMach.angioHosp", numbered_lines, warnings
    )
    clean["phuMach"]["throatNow"] = _validate_single_enum(
        pm.get("throatNow"), YES_NO_VALUES, "phuMach.throatNow", numbered_lines, warnings
    )
    clean["phuMach"]["angioLoc"] = _validate_free_text(
        pm.get("angioLoc"), "phuMach.angioLoc", numbered_lines, warnings
    )

    # 4. Đợt trước và thuốc
    dt = _get_group("dotTruocVaThuoc")
    clean["dotTruocVaThuoc"]["prevEp"] = _validate_nonneg_int(
        dt.get("prevEp"), "dotTruocVaThuoc.prevEp", numbered_lines, warnings
    )
    clean["dotTruocVaThuoc"]["course"] = _validate_single_enum(
        dt.get("course"), COURSE_VALUES, "dotTruocVaThuoc.course", numbered_lines, warnings
    )
    clean["dotTruocVaThuoc"]["prevMeds"] = _validate_object_list(
        dt.get("prevMeds"),
        ("tenThuoc", "lieu", "dungBaoLau", "dapUng"),
        "dotTruocVaThuoc.prevMeds",
        numbered_lines,
        warnings,
    )

    # 5. Tiền sử bản thân
    tsbt = _get_group("tienSuBanThan")
    for key in PERSONAL_HISTORY_KEYS:
        entry = tsbt.get(key)
        entry_dict = entry if isinstance(entry, dict) else {}
        clean["tienSuBanThan"][key]["trangThai"] = _validate_single_enum(
            entry_dict.get("trangThai"),
            HISTORY_STATUS_VALUES,
            f"tienSuBanThan.{key}.trangThai",
            numbered_lines,
            warnings,
        )
        clean["tienSuBanThan"][key]["ghiRo"] = _validate_free_text(
            entry_dict.get("ghiRo"),
            f"tienSuBanThan.{key}.ghiRo",
            numbered_lines,
            warnings,
        )

    # 6. Tiền sử gia đình
    tsgd = _get_group("tienSuGiaDinh")
    clean["tienSuGiaDinh"]["fam"] = _validate_single_enum(
        tsgd.get("fam"),
        HISTORY_STATUS_VALUES,
        "tienSuGiaDinh.fam",
        numbered_lines,
        warnings,
    )
    clean["tienSuGiaDinh"]["famList"] = _validate_object_list(
        tsgd.get("famList"),
        ("ai", "benhGi"),
        "tienSuGiaDinh.famList",
        numbered_lines,
        warnings,
    )

    # Luật 5: Cùng 1 dòng dùng cho >= 3 ô tiền sử -> không xóa, gắn cờ cần xem lại
    _flag_shared_history_lines(clean, warnings, threshold=3)

    return clean, warnings

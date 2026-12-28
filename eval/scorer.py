"""Chấm điểm từng ô, tách 3 loại lỗi: DIEN_SAI, BO_SOT, LAN_NULL_KR_KHONG."""

from __future__ import annotations

import unicodedata
from typing import Any

from eval.ground_truth import EVAL_FIELDS, GROUND_TRUTH

STATUS_DUNG = "DUNG"
STATUS_BO_SOT = "BO_SOT"
STATUS_LAN = "LAN_NULL_KR_KHONG"
STATUS_DIEN_SAI = "DIEN_SAI"

# Trọng số phạt: điền sai nặng gấp đôi bỏ sót
PENALTY_WEIGHTS: dict[str, int] = {
    STATUS_DUNG: 0,
    STATUS_BO_SOT: 1,
    STATUS_LAN: 1,
    STATUS_DIEN_SAI: 2,
}

_FIELD_PATHS: dict[str, tuple[str, ...]] = {
    "mode": ("hoanCanh", "mode"),
    "triggers": ("hoanCanh", "triggers"),
    "sites": ("hoanCanh", "sites"),
    "size": ("sanPhu", "size"),
    "dur": ("sanPhu", "dur"),
    "time": ("sanPhu", "time"),
    "angioN": ("phuMach", "angioN"),
    "angioLoc": ("phuMach", "angioLoc"),
    "prevMeds": ("dotTruocVaThuoc", "prevMeds"),
    "coDia": ("tienSuBanThan", "coDia", "trangThai"),
    "giap": ("tienSuBanThan", "giap", "trangThai"),
    "tuMien": ("tienSuBanThan", "tuMien", "trangThai"),
    "diUng": ("tienSuBanThan", "diUng", "trangThai"),
    "phanVe": ("tienSuBanThan", "phanVe", "trangThai"),
    "viemNhiem": ("tienSuBanThan", "viemNhiem", "trangThai"),
    "fam": ("tienSuGiaDinh", "fam"),
    "throatNow": ("phuMach", "throatNow"),
}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d")


def _extract_node(record: dict[str, Any], field: str) -> dict[str, Any]:
    cur: Any = record
    for key in _FIELD_PATHS[field]:
        if isinstance(cur, dict):
            cur = cur.get(key, {})
        else:
            return {}
    return cur if isinstance(cur, dict) else {}


def _is_empty(val: Any) -> bool:
    return val is None or val == [] or (isinstance(val, str) and not val.strip())


def _text_matches(haystack: str, needle: str) -> bool:
    h_low = haystack.lower()
    n_low = needle.lower()
    if n_low in h_low:
        return True
    return _strip_accents(n_low) in _strip_accents(h_low)


def _score_field(spec: dict[str, Any], value: Any) -> str:
    ftype = spec["type"]

    if ftype in ("enum", "int"):
        accepted: list[Any] = spec["accepted"]
        if value in accepted:
            return STATUS_DUNG
        if _is_empty(value):
            return STATUS_BO_SOT
        if accepted == [None]:
            return STATUS_DIEN_SAI
        return STATUS_DIEN_SAI

    if ftype == "tri":
        accepted = spec["accepted"]
        if value in accepted:
            return STATUS_DUNG
        tri_set = {None, "kr", "khong"}
        if value in tri_set and all(a in tri_set for a in accepted):
            return STATUS_LAN
        if _is_empty(value) and "co" in accepted:
            return STATUS_BO_SOT
        if value in tri_set and "co" in accepted:
            return STATUS_LAN
        if value == "co" and all(a in tri_set for a in accepted):
            return STATUS_DIEN_SAI
        return STATUS_DIEN_SAI

    if ftype == "multi_enum":
        required: set[str] = set(spec["required"])
        allowed_extra: set[str] = set(spec.get("allowed_extra", []))
        if _is_empty(value):
            return STATUS_BO_SOT if required else STATUS_DUNG
        if not isinstance(value, list):
            return STATUS_DIEN_SAI
        actual = set(value)
        unexpected = actual - (required | allowed_extra)
        if unexpected:
            return STATUS_DIEN_SAI
        if required.issubset(actual):
            return STATUS_DUNG
        return STATUS_BO_SOT

    if ftype == "text_contains":
        if spec.get("expect_null"):
            return STATUS_DUNG if _is_empty(value) else STATUS_DIEN_SAI
        if _is_empty(value):
            return STATUS_BO_SOT
        text = str(value)
        if all(_text_matches(text, kw) for kw in spec["keywords"]):
            return STATUS_DUNG
        return STATUS_DIEN_SAI

    if ftype == "meds_contains":
        if _is_empty(value):
            return STATUS_BO_SOT
        blob = str(value)
        alt_groups = spec.get("alt_keywords")
        if alt_groups:
            if all(any(_text_matches(blob, kw) for kw in grp) for grp in alt_groups):
                return STATUS_DUNG
            return STATUS_DIEN_SAI
        if all(_text_matches(blob, kw) for kw in spec["keywords"]):
            return STATUS_DUNG
        return STATUS_DIEN_SAI

    return STATUS_DIEN_SAI


def _short_val(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, list) and val and isinstance(val[0], dict):
        parts = []
        for item in val:
            kv = [f"{k}={v}" for k, v in item.items() if v is not None]
            parts.append(", ".join(kv))
        return " | ".join(parts)
    if isinstance(val, list):
        return ", ".join(str(x) for x in val) if val else "[]"
    return str(val)


def score_case(
    case_id: str,
    record: dict[str, Any],
    gold: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Chấm điểm 1 ca; `gold` None thì dùng bảng đáp án GROUND_TRUTH."""
    gt = GROUND_TRUTH[case_id] if gold is None else gold
    fields = EVAL_FIELDS if gold is None else tuple(gold)
    rows: list[dict[str, Any]] = []
    counts = {
        STATUS_DUNG: 0,
        STATUS_BO_SOT: 0,
        STATUS_LAN: 0,
        STATUS_DIEN_SAI: 0,
    }
    penalty = 0

    for field in fields:
        node = _extract_node(record, field)
        val = node.get("value")
        dong = node.get("dong")
        status = _score_field(gt[field], val)
        counts[status] += 1
        penalty += PENALTY_WEIGHTS[status]
        rows.append(
            {
                "field": field,
                "expected": gt[field]["label"],
                "actual": _short_val(val),
                "dong": dong if dong is not None else "-",
                "status": status,
                "needs_review": bool(node.get("needs_review", False)),
            }
        )

    return {
        "case_id": case_id,
        "rows": rows,
        "counts": counts,
        "total": len(fields),
        "penalty": penalty,
    }


def format_score_table(case_results: list[dict[str, Any]]) -> str:
    """In bảng đúng/sai từng ô kèm thống kê 3 loại lỗi."""
    lines: list[str] = []
    total_counts = {
        STATUS_DUNG: 0,
        STATUS_BO_SOT: 0,
        STATUS_LAN: 0,
        STATUS_DIEN_SAI: 0,
    }
    total_fields = 0
    total_penalty = 0

    for res in case_results:
        lines.append(f"\n=== {res['case_id']} ===")
        lines.append(f"{'Ô':<12} | {'Đáp án':<26} | {'AI':<34} | {'Dòng':<8} | Kết quả")
        lines.append("-" * 106)
        for r in res["rows"]:
            flag = " [xem lại]" if r["needs_review"] else ""
            lines.append(
                f"{r['field']:<12} | {r['expected'][:26]:<26} | {r['actual'][:34]:<34} | "
                f"{str(r['dong']):<8} | {r['status']}{flag}"
            )
        c = res["counts"]
        lines.append(
            f"Tổng {res['case_id']}: ĐÚNG={c[STATUS_DUNG]}/{res['total']} | "
            f"ĐIỀN_SAI={c[STATUS_DIEN_SAI]} | BỎ_SÓT={c[STATUS_BO_SOT]} | "
            f"LẪN_NULL/KR/KHONG={c[STATUS_LAN]} | Điểm phạt={res['penalty']}"
        )
        for k in total_counts:
            total_counts[k] += c[k]
        total_fields += res["total"]
        total_penalty += res["penalty"]

    lines.append("\n" + "=" * 106)
    lines.append(
        f"TỔNG CỘNG: ĐÚNG={total_counts[STATUS_DUNG]}/{total_fields} | "
        f"ĐIỀN_SAI={total_counts[STATUS_DIEN_SAI]} (×2) | "
        f"BỎ_SÓT={total_counts[STATUS_BO_SOT]} (×1) | "
        f"LẪN_NULL/KR/KHONG={total_counts[STATUS_LAN]} (×1) | "
        f"Tổng điểm phạt={total_penalty}"
    )
    return "\n".join(lines)

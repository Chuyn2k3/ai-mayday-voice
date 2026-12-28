"""Khung JSON mà AI nhìn thấy, tách khỏi khung lưu trữ ở core/schema.py.

Vì sao tách (đo ngày 28/12/2026):
- Mã không dấu như "co" / "khong" làm AI trả ngược nghĩa ("Không, tôi không có" -> "co").
  Ở đây AI chọn chữ tiếng Việt có dấu, code đổi sang mã sau.
- Ô khó có thêm "y" (tóm tắt lời bệnh nhân) đứng trước "value"; "y" chỉ giúp AI chọn đúng, không lưu.
- Có lựa chọn "không nhắc tới" thay cho null nên AI ít điền bừa ô không ai nói.
- Mọi danh sách và chuỗi đều có giới hạn. Không giới hạn thì AI liệt kê số dòng tới hết lượt,
  JSON đứt giữa chừng và mất cả nhóm ô.

Không có luật dò từ khoá: module này chỉ đổi định dạng câu trả lời của AI.
"""

from __future__ import annotations

from typing import Any

from core.schema import PERSONAL_HISTORY_KEYS

NOT_MENTIONED = "không nhắc tới"
MAX_LINES = 4
MAX_TEXT = 100
MAX_SUMMARY = 60

_YES_NO = {"có": "co", "không": "khong"}
_TRI = {**_YES_NO, "không rõ": "kr"}

# Ô chọn một: tên ô -> {chữ AI thấy: mã lưu}
SINGLE: dict[str, dict[str, str]] = {
    "tuNoi": _TRI,
    "preg": {"không": "khong", "đang có thai": "thai", "đang cho con bú": "bu"},
    "time": {"sáng": "sang", "chiều": "chieu", "tối hoặc đêm": "dem", "lúc nào cũng nổi": "batky"},
    "throatNow": _YES_NO,
    "course": {"gần như liên tục": "lientuc", "từng đợt": "tungdot"},
    "fam": _TRI,
    **{key: _TRI for key in PERSONAL_HISTORY_KEYS},
}
# Ô chọn nhiều
MULTI: dict[str, dict[str, str]] = {
    "triggers": {
        "cọ xát, gãi": "coxat", "lạnh": "lanh", "vận động, ra mồ hôi, tắm nóng": "vandong", "tì đè, đồ chật": "tide",
        "nắng": "nang", "rung": "rung", "chạm nước": "nuoc", "chạm hoá chất, đồ vật": "tiepxuc",
    },
    "sites": {
        "đầu, mặt, cổ": "dau", "ngực, bụng, lưng": "than", "tay": "chitren", "đùi, chân": "chiduoi",
        "sinh dục": "sinhduc", "toàn thân": "toanthan",
    },
}
_INTS = ("angioN", "angioHosp", "prevEp")
# AI chỉ đọc ra con số, code xếp vào khoảng: mô hình 4B đọc đúng "2 hoặc 3 tiếng" nhưng hay chọn sai khoảng.
# Mỗi khoảng: (giới hạn trên, mã lưu). Trên mọi giới hạn thì lấy mã cuối.
BINS: dict[str, tuple[tuple[float, str], ...]] = {
    "size": ((5, "le5"), (float("inf"), "gt5")),
    "dur": ((0.999, "<1h"), (2, "1-2h"), (6, "2-6h"), (12, "6-12h"), (24, "12-24h"), (float("inf"), ">24h")),
    "count": ((19.999, "<20"), (50, "20-50"), (float("inf"), ">50")),
}
_TEXTS = ("loc", "worse", "angioLoc")
_LISTS = {"prevMeds": ("tenThuoc", "lieu", "dungBaoLau", "dapUng"), "famList": ("ai", "benhGi")}

_SUMMARISED = ("tuNoi", "size", "dur", "angioN", "fam")

# Ô nào nằm ở nhóm nào của bản lưu
_GROUP = {
    **{k: "hoanCanh" for k in ("triggers", "sites", "preg")},
    **{k: "sanPhu" for k in ("size", "dur", "time", "count", "loc", "worse")},
    **{k: "phuMach" for k in ("angioN", "angioHosp", "throatNow", "angioLoc")},
    **{k: "dotTruocVaThuoc" for k in ("prevEp", "course", "prevMeds")},
    **{k: "tienSuGiaDinh" for k in ("fam", "famList")},
}

PASS_FIELDS: dict[str, tuple[str, ...]] = {
    "pass1_hoan_canh_san_phu": ("triggers", "tuNoi", "sites", "size", "dur", "time", "count", "loc", "worse", "preg"),
    "pass2_phu_mach_dot_thuoc": ("angioN", "angioLoc", "angioHosp", "throatNow", "prevEp", "course", "prevMeds"),
    "pass3_tien_su": (*PERSONAL_HISTORY_KEYS, "fam", "famList"),
}


def _text(limit: int = MAX_TEXT) -> dict[str, Any]:
    # Phải viết anyOf: khai "type": ["string", "null"] thì llama.cpp bỏ qua maxLength
    return {"anyOf": [{"type": "string", "maxLength": limit}, {"type": "null"}]}


def _value_schema(field: str) -> dict[str, Any]:
    if field in SINGLE:
        return {"type": "string", "enum": [*SINGLE[field], NOT_MENTIONED]}
    if field in MULTI:
        return {"type": "array", "items": {"type": "string", "enum": list(MULTI[field])}, "maxItems": 4}
    if field in _INTS:
        return {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 99}, {"type": "null"}]}
    if field in BINS:
        return {"type": ["number", "null"]}
    if field in _TEXTS:
        return _text()
    keys = _LISTS[field]
    item = {"type": "object", "additionalProperties": False, "required": list(keys), "properties": {k: _text() for k in keys}}
    return {"type": "array", "items": item, "maxItems": 5}


def _field_schema(field: str) -> dict[str, Any]:
    props: dict[str, Any] = {
        "dong": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 999}, "maxItems": MAX_LINES},
    }
    # Tóm tắt lời bệnh nhân TRƯỚC rồi mới chọn giá trị: chọn thẳng thì hay sai khoảng thời gian, kích thước
    if field in PERSONAL_HISTORY_KEYS:
        props["ghiRo"] = _text()
    elif field in _SUMMARISED:
        props["y"] = _text(MAX_SUMMARY)
    props["value"] = _value_schema(field)
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def options_text(field: str) -> str:
    """Danh sách lựa chọn để chèn vào lời ra lệnh.

    Khung JSON chỉ ép đầu ra, AI không đọc được khung. Không liệt kê thì AI viết chữ khác rồi bị ép
    sang một lựa chọn gần giống mặt chữ (từng gặp: "30 phút đến 1 tiếng" -> "trên 24 giờ").
    """
    names = [*SINGLE[field], NOT_MENTIONED] if field in SINGLE else list(MULTI[field])
    return " | ".join(f'"{n}"' for n in names)


def pass_schema(pass_name: str) -> dict[str, Any]:
    """JSON Schema phẳng cho một lượt hỏi."""
    fields = PASS_FIELDS[pass_name]
    return {"type": "object", "additionalProperties": False, "required": list(fields), "properties": {f: _field_schema(f) for f in fields}}


def _to_bin(field: str, value: Any) -> Any:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        return None
    return next(code for limit, code in BINS[field] if value <= limit)


def _mode_of(triggers: dict[str, Any], self_onset: dict[str, Any]) -> dict[str, Any]:
    """Suy hoàn cảnh xuất hiện từ hai câu trả lời của AI: có yếu tố kích thích không, có lúc tự nổi không.

    Bệnh nhân chưa nói có lúc tự nổi hay không thì để trống, không đoán.
    """
    has_trigger, own = bool(triggers.get("value")), self_onset.get("value")
    value = {("co", True): "cahai", ("co", False): "tunhien", ("khong", True): "kichthich", ("kr", True): "khongro", ("kr", False): "khongro"}.get((own, has_trigger))
    lines = [n for node in (self_onset, triggers) if isinstance(node.get("dong"), list) for n in node["dong"]]
    return {"dong": list(dict.fromkeys(lines)), "value": value}


def to_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Đổi câu trả lời phẳng của AI sang bản ghi 6 nhóm (chưa hậu kiểm, đưa tiếp vào core/validator.py)."""
    out: dict[str, Any] = {}
    self_onset: dict[str, Any] | None = None
    for field, node in raw.items():
        if not isinstance(node, dict):
            continue
        dong, value = node.get("dong"), node.get("value")
        if field in SINGLE:
            # Chữ lạ giữ nguyên để validator loại và ghi cảnh báo
            value = None if value == NOT_MENTIONED else SINGLE[field].get(value, value)
        elif field in MULTI and isinstance(value, list):
            value = [MULTI[field].get(v, v) for v in value]
        elif field in BINS:
            value = _to_bin(field, value)
        elif value == NOT_MENTIONED:
            value = None  # ô chữ tự do: AI đôi khi viết "không nhắc tới" thay vì null
        if field in PERSONAL_HISTORY_KEYS:
            note = node.get("ghiRo") if value is not None else None
            out.setdefault("tienSuBanThan", {})[field] = {
                "trangThai": {"dong": dong, "value": value},
                "ghiRo": {"dong": dong, "value": note},
            }
        elif field == "tuNoi":
            self_onset = {"dong": dong, "value": value}
        elif field in _GROUP:
            out.setdefault(_GROUP[field], {})[field] = {"dong": dong, "value": value}
    if self_onset is not None:
        group = out.setdefault("hoanCanh", {})
        group["mode"] = _mode_of(group.get("triggers", {}), self_onset)
    return out

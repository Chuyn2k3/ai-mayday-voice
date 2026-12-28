"""Định nghĩa schema JSON 6 nhóm cho bệnh án mày đay mạn tính (Da liễu).

Với LLM (Qwen3-4B): mỗi ô lá có thứ tự khóa {"dong": [số dòng], "value": ...}
("dong" BẮT BUỘC đứng TRƯỚC "value" để GBNF ép model tìm bằng chứng trước khi chọn giá trị).
Sau khi qua validator, mỗi ô được gắn thêm "quote" (trích thẳng từ số dòng, AI không phải chép lại)
và cờ "needs_review" (nếu dùng chung dòng cho >= 3 ô tiền sử).
"""

from __future__ import annotations

from typing import Any

# Các tập giá trị enum hợp lệ (khớp 100% đặc tả)
MODE_VALUES: tuple[str, ...] = ("tunhien", "kichthich", "cahai", "khongro")
TRIGGER_VALUES: tuple[str, ...] = (
    "coxat",
    "lanh",
    "vandong",
    "tide",
    "nang",
    "rung",
    "nuoc",
    "tiepxuc",
)
SITE_VALUES: tuple[str, ...] = (
    "dau",
    "than",
    "chitren",
    "chiduoi",
    "sinhduc",
    "toanthan",
)
PREG_VALUES: tuple[str, ...] = ("khong", "thai", "bu")

SIZE_VALUES: tuple[str, ...] = ("le5", "gt5")
DUR_VALUES: tuple[str, ...] = ("<1h", "1-2h", "2-6h", "6-12h", "12-24h", ">24h")
TIME_VALUES: tuple[str, ...] = ("sang", "chieu", "dem", "batky")
COUNT_VALUES: tuple[str, ...] = ("<20", "20-50", ">50")

YES_NO_VALUES: tuple[str, ...] = ("co", "khong")
COURSE_VALUES: tuple[str, ...] = ("lientuc", "tungdot")
HISTORY_STATUS_VALUES: tuple[str, ...] = ("co", "khong", "kr")

PERSONAL_HISTORY_KEYS: tuple[str, ...] = (
    "coDia",
    "giap",
    "tuMien",
    "diUng",
    "phanVe",
    "viemNhiem",
    "khac",
)

GROUP_ORDER: tuple[str, ...] = (
    "hoanCanh",
    "sanPhu",
    "phuMach",
    "dotTruocVaThuoc",
    "tienSuBanThan",
    "tienSuGiaDinh",
)


def empty_field() -> dict[str, Any]:
    """Tạo một ô bệnh án rỗng đúng chuẩn {dong, value, quote}."""
    return {"dong": [], "value": None, "quote": None}


def create_empty_record() -> dict[str, Any]:
    """Tạo khung JSON 6 nhóm bệnh án mày đay mạn tính hoàn toàn rỗng."""
    return {
        "hoanCanh": {
            "mode": empty_field(),
            "triggers": empty_field(),
            "sites": empty_field(),
            "preg": empty_field(),
        },
        "sanPhu": {
            "size": empty_field(),
            "dur": empty_field(),
            "time": empty_field(),
            "count": empty_field(),
            "loc": empty_field(),
            "worse": empty_field(),
        },
        "phuMach": {
            "angioN": empty_field(),
            "angioHosp": empty_field(),
            "throatNow": empty_field(),
            "angioLoc": empty_field(),
        },
        "dotTruocVaThuoc": {
            "prevEp": empty_field(),
            "course": empty_field(),
            "prevMeds": empty_field(),
        },
        "tienSuBanThan": {
            key: {
                "trangThai": empty_field(),
                "ghiRo": empty_field(),
            }
            for key in PERSONAL_HISTORY_KEYS
        },
        "tienSuGiaDinh": {
            "fam": empty_field(),
            "famList": empty_field(),
        },
    }


def _dong_schema(max_items: int = 6) -> dict[str, Any]:
    return {
        "type": "array",
        "maxItems": max_items,
        "items": {"type": "integer", "minimum": 1},
    }


def _single_enum_field_schema(values: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(),
            "value": {"enum": [*values, None]},
        },
    }


def _multi_enum_field_schema(values: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(),
            "value": {
                "anyOf": [
                    {
                        "type": "array",
                        "maxItems": len(values),
                        "items": {"type": "string", "enum": list(values)},
                    },
                    {"type": "null"},
                ]
            },
        },
    }


def _nonneg_int_field_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(),
            "value": {"type": ["integer", "null"], "minimum": 0},
        },
    }


def _free_text_field_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(),
            "value": {"type": ["string", "null"]},
        },
    }


def _prev_meds_field_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(max_items=10),
            "value": {
                "anyOf": [
                    {
                        "type": "array",
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "tenThuoc",
                                "lieu",
                                "dungBaoLau",
                                "dapUng",
                            ],
                            "properties": {
                                "tenThuoc": {"type": ["string", "null"]},
                                "lieu": {"type": ["string", "null"]},
                                "dungBaoLau": {"type": ["string", "null"]},
                                "dapUng": {"type": ["string", "null"]},
                            },
                        },
                    },
                    {"type": "null"},
                ]
            },
        },
    }


def _fam_list_field_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dong", "value"],
        "properties": {
            "dong": _dong_schema(max_items=6),
            "value": {
                "anyOf": [
                    {
                        "type": "array",
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["ai", "benhGi"],
                            "properties": {
                                "ai": {"type": ["string", "null"]},
                                "benhGi": {"type": ["string", "null"]},
                            },
                        },
                    },
                    {"type": "null"},
                ]
            },
        },
    }


def _history_entry_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["trangThai", "ghiRo"],
        "properties": {
            "trangThai": _single_enum_field_schema(HISTORY_STATUS_VALUES),
            "ghiRo": _free_text_field_schema(),
        },
    }


# JSON Schema draft-07 chuẩn cho llama-cpp-python (GBNF constrained decoding)
URTICARIA_RECORD_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "BenhAnMayDayManTinh",
    "type": "object",
    "additionalProperties": False,
    "required": list(GROUP_ORDER),
    "properties": {
        "hoanCanh": {
            "type": "object",
            "additionalProperties": False,
            "required": ["mode", "triggers", "sites", "preg"],
            "properties": {
                "mode": _single_enum_field_schema(MODE_VALUES),
                "triggers": _multi_enum_field_schema(TRIGGER_VALUES),
                "sites": _multi_enum_field_schema(SITE_VALUES),
                "preg": _single_enum_field_schema(PREG_VALUES),
            },
        },
        "sanPhu": {
            "type": "object",
            "additionalProperties": False,
            "required": ["size", "dur", "time", "count", "loc", "worse"],
            "properties": {
                "size": _single_enum_field_schema(SIZE_VALUES),
                "dur": _single_enum_field_schema(DUR_VALUES),
                "time": _single_enum_field_schema(TIME_VALUES),
                "count": _single_enum_field_schema(COUNT_VALUES),
                "loc": _free_text_field_schema(),
                "worse": _free_text_field_schema(),
            },
        },
        "phuMach": {
            "type": "object",
            "additionalProperties": False,
            "required": ["angioN", "angioHosp", "throatNow", "angioLoc"],
            "properties": {
                "angioN": _nonneg_int_field_schema(),
                "angioHosp": _nonneg_int_field_schema(),
                "throatNow": _single_enum_field_schema(YES_NO_VALUES),
                "angioLoc": _free_text_field_schema(),
            },
        },
        "dotTruocVaThuoc": {
            "type": "object",
            "additionalProperties": False,
            "required": ["prevEp", "course", "prevMeds"],
            "properties": {
                "prevEp": _nonneg_int_field_schema(),
                "course": _single_enum_field_schema(COURSE_VALUES),
                "prevMeds": _prev_meds_field_schema(),
            },
        },
        "tienSuBanThan": {
            "type": "object",
            "additionalProperties": False,
            "required": list(PERSONAL_HISTORY_KEYS),
            "properties": {
                key: _history_entry_schema() for key in PERSONAL_HISTORY_KEYS
            },
        },
        "tienSuGiaDinh": {
            "type": "object",
            "additionalProperties": False,
            "required": ["fam", "famList"],
            "properties": {
                "fam": _single_enum_field_schema(HISTORY_STATUS_VALUES),
                "famList": _fam_list_field_schema(),
            },
        },
    },
}


def _sub_schema(title: str, group_keys: tuple[str, ...]) -> dict[str, Any]:
    all_props = URTICARIA_RECORD_JSON_SCHEMA["properties"]
    return {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": title,
        "type": "object",
        "additionalProperties": False,
        "required": list(group_keys),
        "properties": {k: all_props[k] for k in group_keys},
    }


PASS1_JSON_SCHEMA: dict[str, Any] = _sub_schema(
    "BenhAnMayDay_Pass1_HoanCanhSanPhu",
    ("hoanCanh", "sanPhu"),
)
PASS2_JSON_SCHEMA: dict[str, Any] = _sub_schema(
    "BenhAnMayDay_Pass2_PhuMachDotThuoc",
    ("phuMach", "dotTruocVaThuoc"),
)
PASS3_JSON_SCHEMA: dict[str, Any] = _sub_schema(
    "BenhAnMayDay_Pass3_TienSu",
    ("tienSuBanThan", "tienSuGiaDinh"),
)
MULTI_PASS_SCHEMAS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("pass1_hoan_canh_san_phu", PASS1_JSON_SCHEMA),
    ("pass2_phu_mach_dot_thuoc", PASS2_JSON_SCHEMA),
    ("pass3_tien_su", PASS3_JSON_SCHEMA),
)

SPEAKER_ROLES_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "SpeakerRoles",
    "type": "object",
    "additionalProperties": False,
    "required": ["roles"],
    "properties": {
        "roles": {
            "type": "object",
            "additionalProperties": {
                "type": "string",
                "enum": ["Bác sĩ", "Bệnh nhân", "Không rõ"],
            },
        }
    },
}

FIELD_LABELS_VI: dict[str, Any] = {
    "groups": {
        "hoanCanh": "HOÀN CẢNH",
        "sanPhu": "SẨN PHÙ",
        "phuMach": "PHÙ MẠCH",
        "dotTruocVaThuoc": "ĐỢT TRƯỚC VÀ THUỐC",
        "tienSuBanThan": "TIỀN SỬ BẢN THÂN",
        "tienSuGiaDinh": "TIỀN SỬ GIA ĐÌNH",
    },
    "fields": {
        "mode": "Hoàn cảnh khởi phát",
        "triggers": "Yếu tố kích thích",
        "sites": "Vùng cơ thể bị",
        "preg": "Thai kỳ / cho con bú",
        "size": "Kích thước sẩn phù",
        "dur": "Thời gian tồn tại 1 nốt",
        "time": "Thời điểm hay nổi",
        "count": "Số lượng nốt",
        "loc": "Vị trí cụ thể",
        "worse": "Yếu tố làm nặng thêm",
        "angioN": "Số lần từng bị phù mạch",
        "angioHosp": "Số lần phù mạch phải đến viện",
        "throatNow": "Đang khó thở / khó nuốt",
        "angioLoc": "Vị trí phù mạch",
        "prevEp": "Số đợt trước",
        "course": "Diễn tiến",
        "prevMeds": "Thuốc đã dùng",
        "coDia": "Cơ địa (hen, viêm mũi DƯ, viêm da cơ địa)",
        "giap": "Bệnh tuyến giáp",
        "tuMien": "Bệnh tự miễn",
        "diUng": "Dị ứng",
        "phanVe": "Phản vệ",
        "viemNhiem": "Viêm nhiễm",
        "khac": "Tiền sử khác",
        "trangThai": "Trạng thái",
        "ghiRo": "Ghi rõ",
        "fam": "Tiền sử gia đình",
        "famList": "Chi tiết gia đình",
    },
    "values": {
        "tunhien": "Tự nhiên",
        "kichthich": "Sau kích thích",
        "cahai": "Cả hai",
        "khongro": "Không rõ",
        "coxat": "Cọ xát",
        "lanh": "Lạnh",
        "vandong": "Vận động",
        "tide": "Tì đè",
        "nang": "Nắng",
        "rung": "Rung",
        "nuoc": "Nước",
        "tiepxuc": "Tiếp xúc",
        "dau": "Đầu / mặt / cổ",
        "than": "Thân mình",
        "chitren": "Chi trên",
        "chiduoi": "Chi dưới",
        "sinhduc": "Sinh dục",
        "toanthan": "Toàn thân",
        "khong": "Không",
        "thai": "Đang mang thai",
        "bu": "Đang cho con bú",
        "le5": "Từ 5 mm trở xuống",
        "gt5": "Trên 5 mm",
        "sang": "Sáng",
        "chieu": "Chiều",
        "dem": "Đêm",
        "batky": "Bất kỳ",
        "co": "Có",
        "kr": "Không rõ (có nhắc nhưng không chắc)",
        "lientuc": "Liên tục",
        "tungdot": "Từng đợt",
    },
}

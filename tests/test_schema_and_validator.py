"""Kiểm thử schema dong-first, validator theo số dòng, gợi ý tên thuốc & scorer."""

from __future__ import annotations

import copy
import unittest

from core.drug_suggestions import find_drug_suggestions, suggest_drug_names
from core.formatting import record_to_markdown_table
from core.schema import (
    GROUP_ORDER,
    PASS1_JSON_SCHEMA,
    PASS2_JSON_SCHEMA,
    PASS3_JSON_SCHEMA,
    PERSONAL_HISTORY_KEYS,
    URTICARIA_RECORD_JSON_SCHEMA,
    create_empty_record,
    empty_field,
)
from core.validator import extract_json_from_text, validate_and_ground_record
from eval.scorer import (
    STATUS_BO_SOT,
    STATUS_DIEN_SAI,
    STATUS_DUNG,
    STATUS_LAN,
    score_case,
)

SAMPLE_DIALOGUE = "\n".join(
    [
        "1 BS: Các nốt này tự nổi hay sau khi gặp lạnh, nắng, cọ xát?",
        "2 BN: Vừa tự nổi vừa sau khi vận động ra mồ hôi.",
        "3 BS: Em có từng bị sưng môi hay mí mắt không?",
        "4 BN: Có hai lần bị sưng môi và mí mắt.",
        "5 BS: Em đã dùng thuốc gì rồi?",
        "6 BN: Em uống cetirizin 10 mg trong 10 ngày.",
        "7 BS: Em có bị bệnh tuyến giáp không?",
        "8 BN: Dạ không.",
        "9 BS: Em có bệnh tự miễn, phản vệ, viêm nhiễm mạn tính hay bệnh khác không?",
        "10 BN: Dạ không ạ.",
        "11 BS: Em có bị viêm mũi dị ứng không?",
        "12 BN: Em bị viêm mũi dị ứng từ nhỏ, còn dị ứng thuốc thì nghi ngờ giảm đau.",
    ]
)


class TestSchemaAndValidator(unittest.TestCase):
    def test_dong_comes_before_value_in_schemas(self) -> None:
        hc = URTICARIA_RECORD_JSON_SCHEMA["properties"]["hoanCanh"]["properties"]
        self.assertEqual(list(hc["mode"]["properties"].keys()), ["dong", "value"])
        self.assertEqual(list(hc["triggers"]["properties"].keys()), ["dong", "value"])
        self.assertEqual(hc["mode"]["required"], ["dong", "value"])

        # 3 sub-schema phủ đủ 6 nhóm không trùng/thiếu
        combined = (
            tuple(PASS1_JSON_SCHEMA["required"])
            + tuple(PASS2_JSON_SCHEMA["required"])
            + tuple(PASS3_JSON_SCHEMA["required"])
        )
        self.assertEqual(combined, GROUP_ORDER)
        self.assertEqual(len(set(combined)), len(GROUP_ORDER))

    def test_extract_json_handles_markdown_fence(self) -> None:
        self.assertEqual(
            extract_json_from_text('```json\n{"hoanCanh": {}}\n```'),
            {"hoanCanh": {}},
        )

    def test_no_keyword_autofill_when_empty(self) -> None:
        clean, warnings = validate_and_ground_record({}, SAMPLE_DIALOGUE)
        self.assertEqual(clean, create_empty_record())
        self.assertEqual(warnings, [])

    def test_invalid_line_and_empty_dong_are_cleared(self) -> None:
        raw = create_empty_record()
        raw["hoanCanh"]["mode"] = {"dong": [], "value": "cahai"}
        raw["sanPhu"]["size"] = {"dong": [999], "value": "gt5"}
        raw["sanPhu"]["time"] = {"dong": [True], "value": "dem"}
        clean, warnings = validate_and_ground_record(raw, SAMPLE_DIALOGUE)
        self.assertEqual(clean["hoanCanh"]["mode"], empty_field())
        self.assertEqual(clean["sanPhu"]["size"], empty_field())
        self.assertEqual(clean["sanPhu"]["time"], empty_field())
        self.assertGreaterEqual(len(warnings), 3)

    def test_doctor_only_line_is_cleared(self) -> None:
        raw = create_empty_record()
        raw["hoanCanh"]["triggers"] = {"dong": [1], "value": ["lanh", "nang"]}
        clean, warnings = validate_and_ground_record(raw, SAMPLE_DIALOGUE)
        self.assertEqual(clean["hoanCanh"]["triggers"], empty_field())
        self.assertTrue(any("Chỉ có dòng BS" in w for w in warnings))

    def test_short_patient_reply_includes_previous_doctor_line(self) -> None:
        raw = create_empty_record()
        raw["tienSuBanThan"]["giap"]["trangThai"] = {"dong": [8], "value": "khong"}
        clean, warnings = validate_and_ground_record(raw, SAMPLE_DIALOGUE)
        self.assertEqual(warnings, [])
        node = clean["tienSuBanThan"]["giap"]["trangThai"]
        self.assertEqual(node["dong"], [8])
        self.assertEqual(node["value"], "khong")
        self.assertIn("[7 BS]", node["quote"])
        self.assertIn("[8 BN]", node["quote"])

    def test_shared_line_for_3_plus_history_fields_flagged_not_deleted(self) -> None:
        raw = create_empty_record()
        for key in ("tuMien", "phanVe", "viemNhiem"):
            raw["tienSuBanThan"][key]["trangThai"] = {"dong": [10], "value": "khong"}
        clean, warnings = validate_and_ground_record(raw, SAMPLE_DIALOGUE)
        for key in ("tuMien", "phanVe", "viemNhiem"):
            node = clean["tienSuBanThan"][key]["trangThai"]
            self.assertEqual(node["value"], "khong")
            self.assertTrue(node.get("needs_review"))
        self.assertTrue(any("Cần xem lại" in w for w in warnings))

    def test_rejects_extra_keys_and_bool_ints(self) -> None:
        raw = copy.deepcopy(create_empty_record())
        raw["chanDoan"] = "Mày đay tự phát"
        raw["phuMach"]["angioN"] = {"dong": [4], "value": True}
        clean, warnings = validate_and_ground_record(raw, SAMPLE_DIALOGUE)
        self.assertNotIn("chanDoan", clean)
        self.assertEqual(clean["phuMach"]["angioN"], empty_field())
        self.assertGreaterEqual(len(warnings), 2)

    def test_drug_suggestions_never_overwrite_heard_name(self) -> None:
        self.assertIn("Cetirizine", suggest_drug_names("cetirizin"))
        self.assertIn("Fexofenadine", suggest_drug_names("fexofenadin"))
        self.assertEqual(suggest_drug_names("Cetirizine"), [])
        self.assertEqual(suggest_drug_names("không rõ tên"), [])

        rec = create_empty_record()
        rec["dotTruocVaThuoc"]["prevMeds"] = {
            "dong": [6],
            "value": [
                {
                    "tenThuoc": "cetirizin",
                    "lieu": "10 mg",
                    "dungBaoLau": "10 ngày",
                    "dapUng": None,
                }
            ],
            "quote": "[6 BN] Em uống cetirizin 10 mg trong 10 ngày.",
        }
        hints = find_drug_suggestions(rec)
        self.assertIn("cetirizin", hints)
        self.assertEqual(
            rec["dotTruocVaThuoc"]["prevMeds"]["value"][0]["tenThuoc"], "cetirizin"
        )

    def test_formatting_free_text_and_drug_hints_and_review_flag(self) -> None:
        rec = create_empty_record()
        rec["sanPhu"]["loc"] = {"dong": [2], "value": "than", "quote": "[2 BN] ..."}
        rec["dotTruocVaThuoc"]["prevMeds"] = {
            "dong": [6],
            "value": [
                {"tenThuoc": "cetirizin", "lieu": "10 mg", "dungBaoLau": "10 ngày", "dapUng": None}
            ],
            "quote": "[6 BN] ...",
        }
        rec["tienSuBanThan"]["giap"]["trangThai"] = {
            "dong": [8],
            "value": "khong",
            "quote": "[7 BS] ... | [8 BN] Dạ không.",
            "needs_review": True,
        }
        md = record_to_markdown_table(rec)
        self.assertIn("| SẨN PHÙ | Vị trí cụ thể | than |", md)
        self.assertNotIn("Thân mình (`than`)", md)
        self.assertIn("cần xem lại", md)
        self.assertIn("Gợi ý tên thuốc gần giống", md)
        self.assertIn("Cetirizine", md)

    def test_eval_scorer_separates_error_types(self) -> None:
        rec = create_empty_record()
        rec["hoanCanh"]["mode"] = {"dong": [2], "value": "cahai"}  # DUNG
        rec["sanPhu"]["size"] = {"dong": [], "value": None}  # BO_SOT
        rec["tienSuBanThan"]["giap"]["trangThai"] = {"dong": [8], "value": "khong"}  # LAN (case_03: kr)
        rec["hoanCanh"]["triggers"] = {"dong": [2], "value": ["lanh"]}  # DIEN_SAI
        res = score_case("case_03", rec)
        by_field = {r["field"]: r["status"] for r in res["rows"]}
        self.assertEqual(by_field["mode"], STATUS_DUNG)
        self.assertEqual(by_field["size"], STATUS_BO_SOT)
        self.assertEqual(by_field["giap"], STATUS_LAN)
        self.assertEqual(by_field["triggers"], STATUS_DIEN_SAI)
        self.assertEqual(res["penalty"], res["counts"][STATUS_DIEN_SAI] * 2 + res["counts"][STATUS_BO_SOT] + res["counts"][STATUS_LAN])


if __name__ == "__main__":
    unittest.main()

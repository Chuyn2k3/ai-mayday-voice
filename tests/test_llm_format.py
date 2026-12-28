"""Kiểm thử khung trả lời của AI (core/llm_format.py) và bước nhận vai người nói."""

from __future__ import annotations

import json
import unittest

from core.asr_cleanup import drop_hallucinations, split_sentences
from core.diarization_merge import assign_roles, format_numbered_dialogue, guess_doctor_by_questions, speaker_sample
from core.llm_format import BINS, MULTI, PASS_FIELDS, SINGLE, pass_schema, to_record
from eval.scenarios import SCENARIOS
from core.prompts import build_multipass_extraction_messages
from core.validator import validate_and_ground_record

def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


class TestLlmFormat(unittest.TestCase):
    def test_moi_danh_sach_va_chuoi_deu_co_gioi_han(self) -> None:
        for name in PASS_FIELDS:
            for node in _walk(pass_schema(name)):
                if node.get("type") == "array":
                    self.assertIn("maxItems", node)
                if node.get("type") == "string" and "enum" not in node:
                    self.assertIn("maxLength", node)
                # llama.cpp bỏ qua maxLength khi khai kiểu dạng danh sách
                self.assertNotEqual(node.get("type"), ["string", "null"])

    def test_loi_ra_lenh_liet_ke_du_lua_chon(self) -> None:
        for name, schema, messages in build_multipass_extraction_messages("1 BN: a"):
            text = messages[1]["content"]
            for field in schema["properties"]:
                for option in {**SINGLE, **MULTI}.get(field, {}):
                    self.assertIn(f'"{option}"', text)

    def test_ba_luot_chung_tien_to(self) -> None:
        texts = [m[1]["content"] for _, _, m in build_multipass_extraction_messages("1 BN: a")]
        head = texts[0][: texts[0].index("Điền phần")]
        self.assertTrue(all(t.startswith(head) for t in texts))

    def test_xep_so_vao_khoang(self) -> None:
        def got(field, value):
            return next(iter(next(iter(to_record({field: {"dong": [1], "value": value}}).values())).values()))["value"]
        for value, code in ((0.5, "<1h"), (1, "1-2h"), (1.5, "1-2h"), (3, "2-6h"), (8, "6-12h"), (24, "12-24h"), (30, ">24h"), (None, None), (0, None)):
            self.assertEqual(got("dur", value), code)
        self.assertEqual([got("size", 5), got("size", 20)], ["le5", "gt5"])
        self.assertEqual([got("count", 10), got("count", 30), got("count", 60)], ["<20", "20-50", ">50"])
        self.assertEqual(set(BINS), {"size", "dur", "count"})

    def test_suy_hoan_canh_tu_hai_cau_tra_loi(self) -> None:
        def mode(triggers, own):
            r = to_record({"triggers": {"dong": [1], "value": triggers}, "tuNoi": {"dong": [2], "value": own}})
            return r["hoanCanh"]["mode"]["value"]
        self.assertEqual(mode(["lạnh"], "có"), "cahai")
        self.assertEqual(mode(["lạnh"], "không"), "kichthich")
        self.assertEqual(mode([], "có"), "tunhien")
        self.assertIsNone(mode(["lạnh"], "không nhắc tới"))

    def test_o_chu_ghi_khong_nhac_toi_thanh_trong(self) -> None:
        r = to_record({"angioLoc": {"dong": [1], "value": "không nhắc tới"}})
        self.assertIsNone(r["phuMach"]["angioLoc"]["value"])

    def test_phu_dinh_giu_nguyen_nghia(self) -> None:
        raw = to_record({"coDia": {"dong": [2], "ghiRo": None, "value": "không"}, "giap": {"dong": [], "ghiRo": None, "value": "không nhắc tới"}})
        record, _ = validate_and_ground_record(json.loads(json.dumps(raw)), "1 BS: Có hen không?\n2 BN: Không, tôi không có.")
        self.assertEqual(record["tienSuBanThan"]["coDia"]["trangThai"]["value"], "khong")
        self.assertIsNone(record["tienSuBanThan"]["giap"]["trangThai"]["value"])


def _segs(*texts):
    return [{"start": i * 3.0, "end": i * 3.0 + 2.5, "text": t} for i, t in enumerate(texts)]


def _turns(labels):
    return [{"start": i * 3.0, "end": i * 3.0 + 2.5, "speaker": f"SPEAKER_0{x}"} for i, x in enumerate(labels)]


class TestAssignRoles(unittest.TestCase):
    SEGS = _segs("chào chị chị bị sao", "em bị nổi mẩn", "chị có hen không", "không ạ", "chị uống thuốc gì chưa", "dạ chưa") * 2

    def setUp(self) -> None:
        self.segs = [{**s, "start": i * 3.0, "end": i * 3.0 + 2.5} for i, s in enumerate(self.SEGS)]

    def test_bac_si_khong_mac_dinh_la_nhan_00(self) -> None:
        out, warns = assign_roles(self.segs, _turns("10" * 6), "SPEAKER_01")
        self.assertEqual(warns, [])
        self.assertTrue(format_numbered_dialogue(out).startswith("1 BS: chào chị chị bị sao\n2 BN: em bị nổi mẩn"))

    def test_mau_hoi_vai_con_phan_biet_hai_nguoi(self) -> None:
        sample = speaker_sample(self.segs, _turns("10" * 6))
        self.assertTrue(sample.startswith("SPEAKER_01: chào chị chị bị sao\nSPEAKER_00: em bị nổi mẩn"))

    def test_moi_cho_khong_chac_deu_canh_bao(self) -> None:
        self.assertTrue(assign_roles(self.segs, _turns("0" * 12), "SPEAKER_00")[1])
        out, warns = assign_roles(self.segs, _turns("10" * 6), None)
        self.assertEqual(out[0]["speaker"], "Bác sĩ")
        self.assertTrue(warns)
        self.assertTrue(assign_roles(self.segs[:4], _turns("1010"), "SPEAKER_01")[1])

    def test_ghep_cau_cung_nguoi_nhung_khong_qua_dai(self) -> None:
        segs = _segs(*["em bị nổi mẩn ở tay với chân ngứa lắm"] * 6)
        out, _ = assign_roles(segs, _turns("0" * 6), None)
        self.assertEqual(len(out), 3)


class TestGuessDoctor(unittest.TestCase):
    def test_moi_vung_mien_va_doi_nhan_deu_ra_dung_bac_si(self) -> None:
        for name, case in SCENARIOS.items():
            segs = _segs(*[t["text"] for t in case["transcript"]])
            for doctor, patient in (("0", "1"), ("1", "0")):
                labels = "".join(doctor if t["role"] == "doctor" else patient for t in case["transcript"])
                got = guess_doctor_by_questions(segs, _turns(labels))
                # Bệnh nhân đáp cụt "Không", "Chưa" trùng với từ để hỏi: phải nhường AI chứ không đoán bừa
                self.assertIn(got, (f"SPEAKER_0{doctor}", None) if name == "tra_loi_cut" else (f"SPEAKER_0{doctor}",), name)


class TestAsrCleanup(unittest.TestCase):
    def test_bo_cau_whisper_bia(self) -> None:
        segs = _segs("Em bị ngứa.", "Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn")
        kept, warns = drop_hallucinations(segs)
        self.assertEqual([s["text"] for s in kept], ["Em bị ngứa."])
        self.assertEqual(len(warns), 1)

    def test_cat_cau_hoi_va_cau_tra_loi(self) -> None:
        words = [("Có", 0.0, 0.3), (" hen", 0.3, 0.6), (" không?", 0.6, 1.0), (" Không", 1.2, 1.5), (" ạ", 1.5, 1.8), (" em", 2.6, 2.8)]
        segs = [{"start": 0, "end": 2.8, "text": "x", "words": [{"word": w, "start": a, "end": b} for w, a, b in words]}]
        self.assertEqual([s["text"] for s in split_sentences(segs)], ["Có hen không?", "Không ạ", "em"])


if __name__ == "__main__":
    unittest.main()

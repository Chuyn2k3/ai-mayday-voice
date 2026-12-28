"""Kiểm thử thuật toán ghép mốc thời gian ASR, đánh số dòng BS/BN và gán vai."""

from __future__ import annotations

import unittest

from core.diarization_merge import (
    apply_speaker_roles,
    format_dialogue,
    format_numbered_dialogue,
    merge_asr_and_diarization,
    parse_numbered_dialogue,
)


class TestDiarizationMerge(unittest.TestCase):
    def test_overlap_assignment_and_consecutive_merge(self) -> None:
        asr = [
            {"start": 0.0, "end": 2.0, "text": "Chào chị,"},
            {"start": 2.1, "end": 4.0, "text": "hôm nay chị khám gì?"},
            {"start": 4.5, "end": 8.0, "text": "Em bị nổi mẩn đỏ."},
        ]
        turns = [
            {"start": 0.0, "end": 4.2, "speaker": "SPEAKER_00"},
            {"start": 4.3, "end": 8.5, "speaker": "SPEAKER_01"},
        ]

        merged = merge_asr_and_diarization(asr, turns)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["speaker"], "SPEAKER_00")
        self.assertEqual(merged[0]["text"], "Chào chị, hôm nay chị khám gì?")
        self.assertEqual(merged[1]["speaker"], "SPEAKER_01")
        self.assertEqual(merged[1]["text"], "Em bị nổi mẩn đỏ.")

    def test_empty_turns_defaults_to_speaker_00(self) -> None:
        asr = [{"start": 1.0, "end": 3.0, "text": "Xin chào."}]
        merged = merge_asr_and_diarization(asr, [])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["speaker"], "SPEAKER_00")

    def test_nearest_turn_when_no_overlap(self) -> None:
        asr = [{"start": 10.0, "end": 11.0, "text": "Dạ đúng rồi."}]
        turns = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
            {"start": 8.0, "end": 9.5, "speaker": "SPEAKER_01"},
        ]
        merged = merge_asr_and_diarization(asr, turns)
        self.assertEqual(merged[0]["speaker"], "SPEAKER_01")

    def test_apply_roles_and_format_dialogue(self) -> None:
        segs = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text": "Chào chị"},
            {"start": 3.5, "end": 6.0, "speaker": "SPEAKER_01", "text": "Dạ chào bác sĩ"},
        ]
        labeled = apply_speaker_roles(
            segs, {"SPEAKER_00": "Bác sĩ", "SPEAKER_01": "Bệnh nhân"}
        )
        text = format_dialogue(labeled)
        self.assertIn("[00:00 - 00:03] Bác sĩ: Chào chị", text)
        self.assertIn("[00:04 - 00:06] Bệnh nhân: Dạ chào bác sĩ", text)

    def test_numbered_dialogue_round_trip(self) -> None:
        segs = [
            {"role": "doctor", "text": "Chào chị"},
            {"role": "patient", "text": "Dạ chào bác sĩ"},
        ]
        numbered = format_numbered_dialogue(segs)
        self.assertEqual(numbered, "1 BS: Chào chị\n2 BN: Dạ chào bác sĩ")
        parsed = parse_numbered_dialogue(numbered)
        self.assertEqual(parsed[1], {"role": "BS", "text": "Chào chị"})
        self.assertEqual(parsed[2], {"role": "BN", "text": "Dạ chào bác sĩ"})


if __name__ == "__main__":
    unittest.main()

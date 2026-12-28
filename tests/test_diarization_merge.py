"""Kiểm thử thuật toán ghép mốc thời gian ASR, đánh số dòng BS/BN và gán vai."""

from __future__ import annotations

import unittest

from core.diarization_merge import (
    format_numbered_dialogue,
    parse_numbered_dialogue,
)


class TestDiarizationMerge(unittest.TestCase):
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

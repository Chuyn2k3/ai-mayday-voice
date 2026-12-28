"""Kiểm thử cấu trúc và cú pháp của notebook Kaggle và cpu_app."""

from __future__ import annotations

import ast
import json
import textwrap
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "kaggle_may_day_ai.ipynb"


def _strip_magics(source: str) -> str:
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


class TestNotebookAndCpuApp(unittest.TestCase):
    def test_notebook_structure_synced_with_qwen3_cpu_review(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Không tìm thấy {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 10)

        full_md = "\n".join(
            "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"
        )
        full_code = "\n".join(
            "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"
        )

        self.assertIn("giọng người thật", full_md.lower())
        self.assertIn("large-v3-turbo", full_code)
        self.assertIn("hotwords=DERMATOLOGY_ASR_HOTWORDS", full_code)
        self.assertIn("PhoWhisper", full_md)
        self.assertIn("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", full_code)
        self.assertNotIn("Qwen/Qwen2.5-7B-Instruct", full_code)
        self.assertIn("LlamaRAMCache", full_code)
        self.assertIn("find_drug_suggestions", full_code)
        self.assertIn("gradio", full_code.lower())

    def test_all_notebook_code_cells_parse_cleanly(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            raw_source = "".join(cell.get("source", []))
            py_source = _strip_magics(raw_source)
            try:
                ast.parse(py_source)
            except SyntaxError as exc:
                if "await" in str(exc):
                    wrapped = "async def _notebook_cell():\n" + textwrap.indent(
                        py_source, "    "
                    )
                    ast.parse(wrapped)
                else:
                    self.fail(f"Lỗi cú pháp tại code cell #{idx}: {exc}")

    def test_cpu_app_config_default_qwen3_turbo(self) -> None:
        from cpu_app.config import get_profile

        prof = get_profile()
        self.assertEqual(prof.asr_model, "large-v3-turbo")
        self.assertEqual(prof.llm_repo_id, "unsloth/Qwen3-4B-Instruct-2507-GGUF")
        self.assertEqual(prof.llm_filename, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
        self.assertEqual(prof.n_ctx, 9000)


if __name__ == "__main__":
    unittest.main()

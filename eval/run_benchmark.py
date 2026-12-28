"""Chạy bài chấm điểm đọc hiểu trên case_03 & case_04 (tách khỏi phần nghe).

Ví dụ:
    .venv/bin/python -m eval.run_benchmark --tag step1_baseline_qwen25_3b --mode legacy
    .venv/bin/python -m eval.run_benchmark --tag step2_3_qwen3_4b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.scorer import format_score_table, score_case

SEED_DIR = ROOT_DIR / "eval" / "seed_cases"
RESULTS_DIR = ROOT_DIR / "eval" / "results"


def _legacy_format_dialogue(transcript: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for seg in transcript:
        role = str(seg.get("role", "")).lower()
        label = "Bác sĩ" if role == "doctor" else "Bệnh nhân"
        text = str(seg.get("text", "")).strip()
        if text:
            lines.append(f"{label}: {text}")
    return "\n".join(lines)


def _run_legacy_qwen25_3b(cases: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Chạy mốc baseline Qwen2.5-3B đang có sẵn trong cache."""
    from llama_cpp import Llama
    from core.prompts import build_multipass_extraction_messages
    from core.validator import extract_json_from_text, validate_and_ground_record

    t_load = time.time()
    llm = Llama.from_pretrained(
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        n_gpu_layers=0,
        n_ctx=9000,
        n_threads=max(2, (__import__("os").cpu_count() or 4) - 1),
        verbose=False,
    )
    load_sec = round(time.time() - t_load, 2)

    case_outputs: dict[str, Any] = {}
    meta: dict[str, Any] = {"model": "Qwen2.5-3B-Instruct Q4_K_M (baseline)", "load_sec": load_sec, "cases": {}}

    for case_id in cases:
        data = json.loads((SEED_DIR / f"{case_id}.json").read_text(encoding="utf-8"))
        dialogue = _legacy_format_dialogue(data["transcript"])
        t0 = time.time()
        merged: dict[str, Any] = {}
        parse_warns: list[str] = []
        pass_secs: dict[str, float] = {}
        for pass_name, pass_schema, messages in build_multipass_extraction_messages(dialogue):
            tp = time.time()
            resp = llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=1024,
                response_format={"type": "json_object", "schema": pass_schema},
            )
            pass_secs[pass_name] = round(time.time() - tp, 2)
            content = resp["choices"][0]["message"]["content"]
            try:
                merged.update(extract_json_from_text(content))
            except Exception as exc:
                parse_warns.append(f"[{pass_name}] JSON lỗi: {exc}")
        record, warns = validate_and_ground_record(
            merged, transcript=dialogue, strict_quote_check=True, reject_doctor_only_quote=True
        )
        elapsed = round(time.time() - t0, 2)
        case_outputs[case_id] = record
        meta["cases"][case_id] = {
            "elapsed_sec": elapsed,
            "pass_secs": pass_secs,
            "warnings": parse_warns + warns,
        }
        print(f"[Baseline {case_id}] xong sau {elapsed}s ({pass_secs})")

    return case_outputs, meta


def _run_qwen3_4b(cases: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Chạy pipeline mới: Qwen3-4B-Instruct-2507 + đánh số dòng BS/BN + prefix cache + validator dòng."""
    from core.diarization_merge import format_numbered_dialogue
    from cpu_app.pipeline_cpu import extract_record_cpu, load_qwen_gguf

    t_load = time.time()
    llm = load_qwen_gguf(n_gpu_layers=0)
    load_sec = round(time.time() - t_load, 2)

    case_outputs: dict[str, Any] = {}
    meta: dict[str, Any] = {
        "model": "Qwen3-4B-Instruct-2507 Q4_K_M (3 lượt + cache_prompt)",
        "load_sec": load_sec,
        "cases": {},
    }

    for case_id in cases:
        data = json.loads((SEED_DIR / f"{case_id}.json").read_text(encoding="utf-8"))
        numbered_dialogue = format_numbered_dialogue(data["transcript"])
        t0 = time.time()
        record, warnings, _raw, pass_secs = extract_record_cpu(
            llm,
            numbered_dialogue,
            strict_quote_check=True,
            multipass=True,
            return_pass_timings=True,
        )
        elapsed = round(time.time() - t0, 2)
        case_outputs[case_id] = record
        meta["cases"][case_id] = {
            "elapsed_sec": elapsed,
            "pass_secs": pass_secs,
            "warnings": warnings,
        }
        print(f"[Qwen3-4B {case_id}] xong sau {elapsed}s ({pass_secs})")

    return case_outputs, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm đọc hiểu trên case_03 & case_04.")
    parser.add_argument("--tag", type=str, required=True, help="Nhãn lưu file kết quả.")
    parser.add_argument(
        "--mode",
        choices=["legacy", "qwen3"],
        default="qwen3",
        help="legacy = mốc Qwen2.5-3B cũ; qwen3 = pipeline Qwen3-4B mới.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["case_03", "case_04"],
        help="Danh sách ca chấm điểm.",
    )
    args = parser.parse_args()

    if args.mode == "legacy":
        case_outputs, meta = _run_legacy_qwen25_3b(args.cases)
    else:
        case_outputs, meta = _run_qwen3_4b(args.cases)

    score_results = [score_case(cid, case_outputs[cid]) for cid in args.cases]
    table_text = format_score_table(score_results)
    print(table_text)

    for cid in args.cases:
        warns = meta["cases"][cid]["warnings"]
        if warns:
            print(f"\nCảnh báo validator ({cid}):")
            for w in warns:
                print(" -", w)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.tag}.json"
    out_path.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "meta": meta,
                "scores": score_results,
                "records": case_outputs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nĐã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()

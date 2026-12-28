"""Chạy trọn quy trình từ file ghi âm giả lập (nghe, chia vai, điền bệnh án) rồi chấm với đáp án của ca.

    python -m eval.run_audio --tag ten_lan_chay case_03=ghi_am_03.mp3 case_04=ghi_am_04.mp3
"""

from __future__ import annotations

import argparse
import json

from cpu_app.config import ASR_ENGINE
from cpu_app.pipeline_cpu import run_full_cpu_pipeline
from eval.run_scenarios import ROOT, load_case
from eval.scorer import format_score_table, score_case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("cases", nargs="+", metavar="ten_ca=file_ghi_am")
    args = ap.parse_args()
    out, scores = {"tag": args.tag, "asr": ASR_ENGINE, "cases": {}}, []
    for item in args.cases:
        name, path = item.split("=", 1)
        result = run_full_cpu_pipeline(path, cpu_threads=args.threads)
        score = score_case(name, result["record"], load_case(name)[1])
        scores.append(score)
        out["cases"][name] = {**{k: result[k] for k in ("asr_model", "timings", "warnings", "labeled_dialogue", "record", "drug_suggestions")}, "score": score}
        (ROOT / "results" / f"{args.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, result["timings"], result["warnings"], result["drug_suggestions"], flush=True)
    print(format_score_table(scores))


if __name__ == "__main__":
    main()

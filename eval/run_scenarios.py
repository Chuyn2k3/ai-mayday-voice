"""Chạy 10 kịch bản giả lập (từ địa phương, nói cụt, nói vòng, nguy hiểm) trên CPU và chấm điểm.

    LOCAL_GGUF_PATH=/duong/dan/model.gguf python -m eval.run_scenarios --tag ten_lan_chay --threads 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from core.diarization_merge import format_numbered_dialogue
from cpu_app.pipeline_cpu import extract_record_cpu, load_llm
from eval.ground_truth import GROUND_TRUTH
from eval.scenarios import SCENARIOS
from eval.scorer import format_score_table, score_case

ROOT = Path(__file__).resolve().parent


def load_case(name: str) -> tuple[list[dict], dict | None]:
    if name in SCENARIOS:
        return SCENARIOS[name]["transcript"], SCENARIOS[name]["gold"]
    data = json.loads((ROOT / "seed_cases" / f"{name}.json").read_text(encoding="utf-8"))
    return data["transcript"], GROUND_TRUTH[name]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    llm = load_llm(cpu_threads=args.threads)
    out_path = ROOT / "results" / f"{args.tag}.json"
    out: dict = {"tag": args.tag, "threads": args.threads, "cases": {}}
    scores = []
    for name in args.cases:
        transcript, gold = load_case(name)
        t0 = time.time()
        record, warnings, raw, secs = extract_record_cpu(
            llm, format_numbered_dialogue(transcript), return_pass_timings=True
        )
        score = score_case(name, record, gold)
        scores.append(score)
        out["cases"][name] = {
            "elapsed_sec": round(time.time() - t0, 1), "pass_secs": secs, "warnings": warnings,
            "score": score, "record": record, "raw": raw,
        }
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, out["cases"][name]["elapsed_sec"], "giây", score["counts"], flush=True)
    print(format_score_table(scores))


if __name__ == "__main__":
    main()

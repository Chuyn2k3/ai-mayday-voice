"""Giao diện Gradio cục bộ (127.0.0.1:7860, share=False) cho bản chuẩn CPU."""

from __future__ import annotations

import json
import tempfile
import time

import gradio as gr

from core.diarization_merge import format_numbered_dialogue
from core.formatting import record_to_markdown_table
from core.mock_dialogue import MOCK_DIALOGUE_TURNS
from cpu_app.config import DEFAULT_PROFILE
from cpu_app.pipeline_cpu import extract_record_cpu, load_llm, run_full_cpu_pipeline


def _save_json_temp(json_str: str) -> str:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    )
    tmp.write(json_str)
    tmp.close()
    return tmp.name


def handle_analyze_audio(audio_file: str | None):
    if not audio_file:
        return "Vui lòng tải lên file ghi âm giả lập (.wav / .mp3 / .m4a).", "", "{}", None
    res = run_full_cpu_pipeline(audio_file)
    json_str = json.dumps(res["record"], ensure_ascii=False, indent=2)
    header = (
        f"[ASR: {res['asr_model']} | Tách giọng: {res['diarization_method']} | "
        f"Thời gian: {res['timings']}]\n\n"
    )
    return (
        header + res["labeled_dialogue"],
        res["markdown_table"],
        json_str,
        _save_json_temp(json_str),
    )


def handle_demo_text():
    dialogue = format_numbered_dialogue(MOCK_DIALOGUE_TURNS)
    t0 = time.time()
    llm = load_llm()
    record, warnings, _raw, pass_secs = extract_record_cpu(
        llm, dialogue, return_pass_timings=True
    )
    elapsed = round(time.time() - t0, 2)
    json_str = json.dumps(record, ensure_ascii=False, indent=2)
    md_table = record_to_markdown_table(record, warnings)
    header = f"[Chạy thử kịch bản văn bản giả lập | {elapsed}s | {pass_secs}]\n\n"
    return header + dialogue, md_table, json_str, _save_json_temp(json_str)


def build_app() -> gr.Blocks:
    # analytics_enabled=False: Gradio mặc định gửi thống kê sử dụng ra ngoài
    with gr.Blocks(title="AI Bệnh án Mày đay (CPU — Cục bộ)", analytics_enabled=False) as demo:
        gr.Markdown(
            f"""# AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính — Bản chuẩn CPU
> **Cấu hình:** {DEFAULT_PROFILE.description}
> **CẢNH BÁO:** Chỉ dùng **ghi âm giả lập** (nên dùng **giọng người thật đóng vai** để kiểm tra nghe tên thuốc). Tuyệt đối không đưa dữ liệu bệnh nhân thật vào công cụ học tập này.
> Giao diện chạy cục bộ tại `127.0.0.1:7860` (`share=False`). Hệ thống **không** chẩn đoán, **không** phân loại thể bệnh, **không** gợi ý điều trị và **không** tự thay tên thuốc."""
        )
        audio_input = gr.Audio(
            label="Tải file ghi âm giả lập (.wav / .mp3 / .m4a)",
            type="filepath",
        )
        with gr.Row():
            run_audio_btn = gr.Button("Phân tích file ghi âm giả lập", variant="primary")
            run_demo_btn = gr.Button("Chạy thử kịch bản văn bản giả lập (không cần audio)")

        with gr.Tabs():
            with gr.Tab("1. Lời thoại đánh số dòng (BS / BN)"):
                dialogue_out = gr.Textbox(label="Lời thoại đã đánh số dòng", lines=16)
            with gr.Tab("2. Bảng gợi ý bệnh án"):
                table_out = gr.Markdown()
            with gr.Tab("3. JSON chuẩn & Tải về"):
                json_out = gr.Code(language="json", label="JSON 6 nhóm bệnh án mày đay")
                file_out = gr.File(label="Tải file JSON")

        run_audio_btn.click(
            fn=handle_analyze_audio,
            inputs=[audio_input],
            outputs=[dialogue_out, table_out, json_out, file_out],
            concurrency_id="mo_hinh",  # hai nút không chạy cùng lúc: mỗi lần chạy cần khoảng 7 GB RAM
        )
        run_demo_btn.click(
            fn=handle_demo_text,
            inputs=[],
            outputs=[dialogue_out, table_out, json_out, file_out],
            concurrency_id="mo_hinh",  # hai nút không chạy cùng lúc: mỗi lần chạy cần khoảng 7 GB RAM
        )
    return demo


def main() -> None:
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()

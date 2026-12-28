"""Script sinh file notebooks/kaggle_may_day_ai.ipynb đồng bộ 100% với core/.

Theo bản review 28/12/2026:
- Kaggle cũng chạy đúng file unsloth/gemma-4-E4B-it-GGUF (Q4_K_M, ~5 GB)
  qua llama-cpp-python (KHÔNG dùng 7B) để kết quả mang thẳng về máy chủ Linux CPU được.
- Bước 1 so sánh faster-whisper large-v3-turbo (int8 + hotwords) vs PhoWhisper-large
  trên giọng NGƯỜI THẬT đóng vai (không dùng giọng máy để chấm nghe tên thuốc).

Chạy:
    python3 notebooks/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
APP_DIR = ROOT_DIR / "cpu_app"
APP_FILES = ["__init__.py", "config.py", "asr_zipformer.py", "speaker_embed.py", "pipeline_cpu.py"]
OUTPUT_NB = ROOT_DIR / "notebooks" / "kaggle_may_day_ai.ipynb"

CORE_FILES = [
    "__init__.py",
    "schema.py",
    "llm_format.py",
    "asr_cleanup.py",
    "prompts.py",
    "validator.py",
    "diarization_merge.py",
    "drug_suggestions.py",
    "formatting.py",
    "mock_dialogue.py",
]


def _to_source_lines(text: str) -> list[str]:
    text = text.rstrip("\n")
    lines = text.splitlines(keepends=True)
    return lines if lines else [""]


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _to_source_lines(text),
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _to_source_lines(text),
    }


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        _md(
            """# AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính (Kaggle GPU T4 — Đồng bộ CPU)

> **CẢNH BÁO QUAN TRỌNG:**
> - Notebook này **CHỈ dùng ghi âm giả lập**. **TUYỆT ĐỐI KHÔNG** tải lên dữ liệu bệnh nhân thật.
> - Để chấm phần nghe tên thuốc, hãy dùng **giọng NGƯỜI THẬT đóng vai** — không dùng giọng máy (`macOS say`, `edge-tts`) vì giọng máy đọc sai tên thuốc tiếng Anh.
> - Hệ thống **KHÔNG** chẩn đoán, **KHÔNG** phân loại thể bệnh, **KHÔNG** gợi ý điều trị và **KHÔNG** tự thay tên thuốc nghe sai.
> - **Đồng bộ CPU:** Bước 3 trên Kaggle chạy **đúng cùng file model** `gemma-4-E4B-it-Q4_K_M.gguf` (không dùng 7B) để kết quả đo trên Kaggle mang thẳng về máy chủ Linux CPU được.

## Cách bật GPU T4 trên Kaggle
1. Ở cột phải (**Settings**), chọn **Accelerator → GPU T4 x2** và bật **Internet → On**.
2. Mỗi bước lưu JSON trung gian vào `/kaggle/working/` và giải phóng VRAM sau khi chạy xong."""
        )
    )

    cells.append(
        _md(
            """## Ô 0A — Cài đặt thư viện và kiểm tra GPU T4
Cài các thư viện cần thiết cho 4 bước (gồm `llama-cpp-python` để chạy đúng file GGUF `gemma-4-E4B-it-Q4_K_M.gguf`)."""
        )
    )
    cells.append(
        _code(
            """!pip install -q faster-whisper transformers accelerate llama-cpp-python sherpa-onnx huggingface_hub gradio librosa scikit-learn

import sys
import gc
import json
import os
import time
from pathlib import Path

import torch

WORKING_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
WORKING_DIR.mkdir(parents=True, exist_ok=True)
if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))

print("PyTorch:", torch.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
else:
    print("Chưa bật GPU (vẫn chạy CPU được nhưng chậm hơn).")


def free_gpu_memory(*objs):
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()"""
        )
    )

    cells.append(
        _md(
            """## Ô 0B — Khởi tạo code dùng chung `core/` và `cpu_app/`
Notebook chạy đúng code của bản CPU, không chép lại logic. Ghi module `core/` (schema `{"dong", "value"}`, prompt prefix-cache, validator theo số dòng, gợi ý tên thuốc không tự thay) vào `/kaggle/working/core/` để notebook tự chạy độc lập."""
        )
    )
    core_writer_lines = [
        "from pathlib import Path",
        "",
        "core_dir = WORKING_DIR / 'core'",
        "core_dir.mkdir(parents=True, exist_ok=True)",
        "",
    ]
    for filename in CORE_FILES:
        content = (CORE_DIR / filename).read_text(encoding="utf-8")
        core_writer_lines.append(
            f"(core_dir / {filename!r}).write_text({json.dumps(content, ensure_ascii=False)}, encoding='utf-8')"
        )
    core_writer_lines.extend(
        [
            "",
            "import core",
            "print('Đã khởi tạo core/ với các module:', sorted(p.name for p in core_dir.glob('*.py')))",
        ]
    )
    app_lines = ["app_dir = WORKING_DIR / 'cpu_app'", "app_dir.mkdir(parents=True, exist_ok=True)", ""]
    for filename in APP_FILES:
        content = (APP_DIR / filename).read_text(encoding="utf-8")
        app_lines.append(f"(app_dir / {filename!r}).write_text({json.dumps(content, ensure_ascii=False)}, encoding='utf-8')")
    app_lines.extend(["", "from cpu_app.config import DEFAULT_PROFILE", "print('Mô hình ngôn ngữ:', DEFAULT_PROFILE.llm_filename)"])
    cells.append(_code("\n".join(core_writer_lines + ["", *app_lines])))

    cells.append(
        _md(
            """## Ô 0C — Chọn file ghi âm giả lập (**giọng người thật đóng vai**)
> **Lưu ý:** Không dùng giọng máy (`macOS say`, `edge-tts`) để đánh giá phần nghe tên thuốc. Hãy tải file ghi âm giả lập đóng vai (`.wav` / `.mp3` / `.m4a`) lên Kaggle Input rồi điền đường dẫn vào biến `AUDIO_PATH`."""
        )
    )
    cells.append(
        _code(
            """from IPython.display import Audio, display

# Thay đường dẫn bên dưới bằng file ghi âm giả lập giọng NGƯỜI THẬT đóng vai của bạn
AUDIO_PATH = "/kaggle/input/your-mock-dataset/mock_human_roleplay.wav"

if Path(AUDIO_PATH).exists():
    print("File ghi âm sẵn sàng:", AUDIO_PATH)
    display(Audio(AUDIO_PATH))
else:
    print("Chưa tìm thấy file ghi âm:", AUDIO_PATH)
    print("Hãy tải file ghi âm giả lập giọng người thật lên Kaggle rồi cập nhật AUDIO_PATH.")"""
        )
    )

    cells.append(
        _md(
            """## Ô 1 — Bước 1: Nghe — so sánh 3 mô hình
- `VietASR Zipformer` (mặc định của bản CPU), `Whisper large-v3-turbo` + từ gợi ý, `PhoWhisper-large`.
- Đo ngày 28/12/2026 trên giọng người thật 10 tỉnh: VietASR sai ít nhất ở giọng miền Trung và nhanh nhất."""
        )
    )
    cells.append(
        _code(
            """import librosa
from transformers import pipeline as hf_pipeline
from cpu_app.pipeline_cpu import transcribe_audio_cpu


def run_phowhisper_large(audio_path: str):
    t0 = time.time()
    audio_arr, _ = librosa.load(audio_path, sr=16000, mono=True)
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model="vinai/PhoWhisper-large",
        torch_dtype=dtype,
        device=device,
    )
    out = asr(
        {"array": audio_arr, "sampling_rate": 16000},
        chunk_length_s=30,
        return_timestamps=True,
        generate_kwargs={"language": "vi", "task": "transcribe"},
    )
    segments = []
    for chunk in out.get("chunks", []):
        ts = chunk.get("timestamp") or (0.0, 0.0)
        start = float(ts[0]) if ts[0] is not None else 0.0
        end = float(ts[1]) if ts[1] is not None else start + 1.0
        text = str(chunk.get("text", "")).strip()
        if text:
            segments.append({"start": round(start, 2), "end": round(end, 2), "text": text})
    elapsed = round(time.time() - t0, 2)
    free_gpu_memory(asr)
    return {
        "model": "vinai/PhoWhisper-large",
        "elapsed_sec": elapsed,
        "text": out.get("text", "").strip(),
        "segments": segments,
    }


if Path(AUDIO_PATH).exists():
    results = {
        "VietASR": transcribe_audio_cpu(AUDIO_PATH, engine="zipformer"),
        "Whisper turbo": transcribe_audio_cpu(AUDIO_PATH, engine="whisper"),
        "PhoWhisper-large": run_phowhisper_large(AUDIO_PATH),
    }
    (WORKING_DIR / "step1_nghe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, res in results.items():
        print(f"\\n[{name}] {res['elapsed_sec']}s\\n{res['text']}")
else:
    print("Bỏ qua Bước 1 vì chưa có file ghi âm AUDIO_PATH.")"""
        )
    )

    cells.append(
        _md(
            """## Ô 2 — Bước 2: Cắt câu và tách giọng
Lấy bản chép của VietASR, cắt từng câu, so "vân giọng" CAM++ để chia thành hai người."""
        )
    )
    cells.append(
        _code(
            """from core.asr_cleanup import drop_hallucinations, split_sentences
from core.diarization_merge import speaker_sample
from cpu_app.pipeline_cpu import diarize_audio_cpu

if Path(AUDIO_PATH).exists():
    segments, warns = drop_hallucinations(split_sentences(results["VietASR"]["segments"]))
    method, turns = diarize_audio_cpu(AUDIO_PATH, segments)
    print("Cách tách giọng:", method, warns)
    print(speaker_sample(segments, turns))"""
        )
    )

    cells.append(
        _md(
            """## Ô 3 — Bước 3: Chia vai và điền bệnh án (cùng mô hình với bản CPU)
- Nhận ra bác sĩ theo cách đặt câu hỏi, rồi hỏi AI 3 lượt để điền bệnh án.
- AI trả **`{"dong": [số dòng], "value": ...}`**, code tự lấy câu gốc và kiểm lại từng ô."""
        )
    )
    cells.append(
        _code(
            """from core.diarization_merge import format_numbered_dialogue
from core.drug_suggestions import find_drug_suggestions
from cpu_app.pipeline_cpu import decide_roles, extract_record_cpu, load_llm

if Path(AUDIO_PATH).exists():
    # n_gpu_layers=-1 cần bản llama-cpp-python có CUDA; bản cài mặc định chạy CPU
    llm = load_llm(n_gpu_layers=0)
    labeled, role_warns = decide_roles(llm, segments, turns)
    dialogue = format_numbered_dialogue(labeled)
    record, warns, _raw, secs = extract_record_cpu(llm, dialogue, return_pass_timings=True)
    (WORKING_DIR / "step3_benh_an.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dialogue)
    print("\\nThời gian từng lượt:", secs)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print("\\nCảnh báo:", role_warns + warns)
    print("Gợi ý tên thuốc gần giống (không tự thay):", find_drug_suggestions(record))
    free_gpu_memory(llm)"""
        )
    )

    cells.append(
        _md(
            """## Ô 4 — Bước 4: Giao diện Gradio thử nghiệm
Tải file ghi âm giả lập lên và xem kết quả. Ai có link cũng tải file lên được, đừng gửi link rộng rãi."""
        )
    )
    cells.append(
        _code(
            """import tempfile
import gradio as gr
from cpu_app.pipeline_cpu import run_full_cpu_pipeline


def analyze(audio_file):
    if not audio_file:
        return "Vui lòng tải lên file ghi âm giả lập.", "", "{}", None
    res = run_full_cpu_pipeline(audio_file)
    json_str = json.dumps(res["record"], ensure_ascii=False, indent=2)
    out = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    out.write(json_str)
    out.close()
    return f"[{res['asr_model']} | {res['timings']['total_sec']} giây]\\n\\n{res['labeled_dialogue']}", res["markdown_table"], json_str, out.name


with gr.Blocks(title="AI gợi ý bệnh án mày đay") as demo:
    gr.Markdown("Chỉ dùng **ghi âm giả lập**. Không chẩn đoán, không tự thay tên thuốc.")
    audio_input = gr.Audio(label="File ghi âm giả lập (.wav / .mp3 / .m4a)", type="filepath")
    run_btn = gr.Button("Phân tích", variant="primary")
    with gr.Tab("1. Lời thoại (BS / BN)"):
        dialogue_out = gr.Textbox(lines=16, label="Lời thoại")
    with gr.Tab("2. Bảng gợi ý bệnh án"):
        table_out = gr.Markdown()
    with gr.Tab("3. JSON"):
        json_out = gr.Code(language="json")
        file_out = gr.File(label="Tải file JSON")
    run_btn.click(analyze, audio_input, [dialogue_out, table_out, json_out, file_out])

demo.launch(share=True, debug=False)"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    OUTPUT_NB.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    OUTPUT_NB.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Đã tạo notebook: {OUTPUT_NB} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    main()

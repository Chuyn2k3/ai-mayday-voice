"""Script sinh file notebooks/kaggle_may_day_ai.ipynb đồng bộ 100% với core/.

Theo bản review 28/12/2026:
- Kaggle cũng chạy đúng file unsloth/Qwen3-4B-Instruct-2507-GGUF (Q4_K_M, ~2.5 GB)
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
OUTPUT_NB = ROOT_DIR / "notebooks" / "kaggle_may_day_ai.ipynb"

CORE_FILES = [
    "__init__.py",
    "schema.py",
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
> - **Đồng bộ CPU:** Bước 3 trên Kaggle chạy **đúng cùng file model** `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (không dùng 7B) để kết quả đo trên Kaggle mang thẳng về máy chủ Linux CPU được.

## Cách bật GPU T4 trên Kaggle
1. Ở cột phải (**Settings**), chọn **Accelerator → GPU T4 x2** và bật **Internet → On**.
2. *(Tùy chọn)* Thêm Kaggle Secret `HF_TOKEN` nếu muốn dùng `pyannote/speaker-diarization-3.1` ở Bước 2 (nếu không có, notebook tự dùng SpeechBrain dự phòng).
3. Mỗi bước lưu JSON trung gian vào `/kaggle/working/` và giải phóng VRAM sau khi chạy xong."""
        )
    )

    cells.append(
        _md(
            """## Ô 0A — Cài đặt thư viện và kiểm tra GPU T4
Cài các thư viện cần thiết cho 4 bước (gồm `llama-cpp-python` để chạy đúng file GGUF `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`)."""
        )
    )
    cells.append(
        _code(
            """!pip install -q faster-whisper transformers accelerate llama-cpp-python huggingface_hub gradio soundfile librosa scikit-learn speechbrain

import subprocess, sys
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyannote.audio"], check=False)
except Exception as e:
    print("Bỏ qua cài pyannote.audio (sẽ dùng phương án dự phòng SpeechBrain):", e)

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
            """## Ô 0B — Khởi tạo lõi dùng chung `core/`
Ghi toàn bộ module `core/` (schema `{"dong", "value"}`, prompt prefix-cache, validator theo số dòng, gợi ý tên thuốc không tự thay) vào `/kaggle/working/core/` để notebook tự chạy độc lập."""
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
    cells.append(_code("\n".join(core_writer_lines)))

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
            """## Ô 1 — Bước 1: Nghe — So sánh `Whisper large-v3-turbo (int8 + hotwords)` và `PhoWhisper-large`
So sánh 2 mô hình trên cùng file ghi âm giả lập giọng người thật đóng vai:
- `faster-whisper large-v3-turbo` (`int8` + `hotwords`: *mày đay, sẩn phù, phù mạch, cọ xát, tì đè, cetirizine, fexofenadine, bilastine*).
- `vinai/PhoWhisper-large` (`float16`)."""
        )
    )
    cells.append(
        _code(
            """import librosa
from faster_whisper import WhisperModel
from transformers import pipeline as hf_pipeline
from core.prompts import DERMATOLOGY_ASR_HOTWORDS, DERMATOLOGY_ASR_INITIAL_PROMPT


def run_whisper_turbo(audio_path: str):
    t0 = time.time()
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    seg_gen, _info = model.transcribe(
        audio_path,
        language="vi",
        vad_filter=True,
        beam_size=5,
        initial_prompt=DERMATOLOGY_ASR_INITIAL_PROMPT,
        hotwords=DERMATOLOGY_ASR_HOTWORDS,
    )
    segments = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in seg_gen
        if s.text.strip()
    ]
    elapsed = round(time.time() - t0, 2)
    free_gpu_memory(model)
    return {
        "model": "faster-whisper large-v3-turbo (int8 + hotwords)",
        "elapsed_sec": elapsed,
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
    }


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
    print("Đang chạy Whisper large-v3-turbo (int8 + hotwords)...")
    turbo_res = run_whisper_turbo(AUDIO_PATH)
    (WORKING_DIR / "step1_whisper_turbo.json").write_text(
        json.dumps(turbo_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Xong turbo: {turbo_res['elapsed_sec']}s")

    print("Đang chạy PhoWhisper-large...")
    pho_res = run_phowhisper_large(AUDIO_PATH)
    (WORKING_DIR / "step1_phowhisper.json").write_text(
        json.dumps(pho_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Xong PhoWhisper: {pho_res['elapsed_sec']}s")

    print("\\n[1] WHISPER LARGE-V3-TURBO:", turbo_res["text"])
    print("\\n[2] PHOWHISPER-LARGE:", pho_res["text"])

    SELECTED_ASR = "turbo"  # "turbo" hoặc "phowhisper"
    selected_res = turbo_res if SELECTED_ASR == "turbo" else pho_res
    (WORKING_DIR / "step1_asr_selected.json").write_text(
        json.dumps(selected_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
else:
    print("Bỏ qua Bước 1 vì chưa có file ghi âm AUDIO_PATH.")"""
        )
    )

    cells.append(
        _md(
            """## Ô 2 — Bước 2: Tách giọng Bác sĩ và Bệnh nhân
Ưu tiên `pyannote/speaker-diarization-3.1` nếu có `HF_TOKEN`; nếu chưa có sẽ tự chuyển sang `SpeechBrain ECAPA-TDNN` (hoặc MFCC dự phòng)."""
        )
    )
    cells.append(
        _code(
            """import numpy as np
from sklearn.cluster import AgglomerativeClustering
from core.diarization_merge import format_numbered_dialogue, merge_asr_and_diarization


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret("HF_TOKEN")
        return val.strip() if val else None
    except Exception:
        return None


def diarize_with_pyannote(audio_path: str, hf_token: str, num_speakers: int = 2):
    from pyannote.audio import Pipeline
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))
    diar = pipe(audio_path, num_speakers=num_speakers)
    turns = [
        {"start": round(float(t.start), 2), "end": round(float(t.end), 2), "speaker": str(spk)}
        for t, _, spk in diar.itertracks(yield_label=True)
    ]
    free_gpu_memory(pipe)
    return turns


def diarize_with_speechbrain(audio_path: str, segments: list[dict], num_speakers: int = 2):
    from speechbrain.inference.speaker import EncoderClassifier
    run_opts = {"device": "cuda"} if torch.cuda.is_available() else {"device": "cpu"}
    clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts=run_opts)
    wav, sr = librosa.load(audio_path, sr=16000, mono=True)
    embs, idxs = [], []
    for i, seg in enumerate(segments):
        clip = wav[max(0, int(seg["start"] * sr)):min(len(wav), int(seg["end"] * sr))]
        if len(clip) < int(0.3 * sr):
            continue
        with torch.no_grad():
            emb = clf.encode_batch(torch.tensor(clip, dtype=torch.float32).unsqueeze(0)).squeeze().cpu().numpy()
        embs.append(emb)
        idxs.append(i)
    free_gpu_memory(clf)
    if len(embs) < 2:
        return [{"start": s["start"], "end": s["end"], "speaker": "SPEAKER_00"} for s in segments]
    X = np.vstack(embs)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    labels = AgglomerativeClustering(n_clusters=min(num_speakers, len(X)), metric="cosine", linkage="average").fit_predict(X)
    return [{"start": segments[i]["start"], "end": segments[i]["end"], "speaker": f"SPEAKER_{int(lb):02d}"} for i, lb in zip(idxs, labels)]


def run_diarization(audio_path: str, segments: list[dict]):
    hf_token = get_hf_token()
    if hf_token:
        try:
            return "pyannote-3.1", diarize_with_pyannote(audio_path, hf_token)
        except Exception as exc:
            print(f"pyannote lỗi ({exc}) -> chuyển sang SpeechBrain.")
    return "speechbrain-ecapa", diarize_with_speechbrain(audio_path, segments)


asr_selected_path = WORKING_DIR / "step1_asr_selected.json"
if asr_selected_path.exists() and Path(AUDIO_PATH).exists():
    asr_data = json.loads(asr_selected_path.read_text(encoding="utf-8"))
    method, turns = run_diarization(AUDIO_PATH, asr_data["segments"])
    diarized_segments = merge_asr_and_diarization(asr_data["segments"], turns)
    (WORKING_DIR / "step2_diarized.json").write_text(
        json.dumps({"method": method, "diarized_segments": diarized_segments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Tách giọng ({method}):")
    print(format_numbered_dialogue(diarized_segments))
else:
    print("Bỏ qua Bước 2 vì chưa có step1_asr_selected.json hoặc AUDIO_PATH.")"""
        )
    )

    cells.append(
        _md(
            """## Ô 3 — Bước 3: `Qwen3-4B-Instruct-2507` GGUF Q4_K_M (đồng bộ 100% với CPU)
- Dùng đúng file **`unsloth/Qwen3-4B-Instruct-2507-GGUF` / `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`** (~2.5 GB, `n_ctx=9000`) — **không dùng 7B**.
- Lời thoại đánh số dòng `BS` / `BN` đặt ở **đầu** prompt, bật **`LlamaRAMCache` (`cache_prompt`)** để lượt 2, 3 không đọc lại lời thoại.
- AI trả **`{"dong": [số dòng], "value": ...}`** (`"dong"` đứng trước `"value"`), code tự tra câu gốc và kiểm tra theo 6 luật validator."""
        )
    )
    cells.append(
        _code(
            """from llama_cpp import Llama, LlamaRAMCache
from core.diarization_merge import apply_speaker_roles, format_numbered_dialogue
from core.drug_suggestions import find_drug_suggestions
from core.formatting import record_to_markdown_table
from core.prompts import build_multipass_extraction_messages, build_speaker_role_messages
from core.schema import SPEAKER_ROLES_JSON_SCHEMA
from core.validator import extract_json_from_text, validate_and_ground_record

GGUF_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
GGUF_FILE = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"


def load_qwen3_gguf():
    llm = Llama.from_pretrained(
        repo_id=GGUF_REPO,
        filename=GGUF_FILE,
        n_gpu_layers=0,
        n_ctx=9000,
        n_threads=max(2, (os.cpu_count() or 4) - 1),
        verbose=False,
    )
    llm.set_cache(LlamaRAMCache(capacity_bytes=512 * 1024 * 1024))
    return llm


def run_qwen3_extraction(llm, numbered_dialogue: str):
    merged = {}
    extra_warnings = []
    pass_secs = {}
    for pass_name, pass_schema, messages in build_multipass_extraction_messages(numbered_dialogue):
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
            extra_warnings.append(f"[{pass_name}] JSON lỗi: {exc}")
    record, warnings = validate_and_ground_record(merged, numbered_dialogue)
    return record, extra_warnings + warnings, pass_secs


step2_path = WORKING_DIR / "step2_diarized.json"
if step2_path.exists():
    step2_data = json.loads(step2_path.read_text(encoding="utf-8"))
    diar_segs = step2_data["diarized_segments"]
    raw_numbered = format_numbered_dialogue(diar_segs)

    llm = load_qwen3_gguf()
    role_resp = llm.create_chat_completion(
        messages=build_speaker_role_messages(raw_numbered),
        temperature=0.0,
        max_tokens=256,
        response_format={"type": "json_object", "schema": SPEAKER_ROLES_JSON_SCHEMA},
    )
    role_map = extract_json_from_text(role_resp["choices"][0]["message"]["content"]).get("roles", {})
    labeled_segs = apply_speaker_roles(diar_segs, role_map)
    numbered_dialogue = format_numbered_dialogue(labeled_segs)

    record, warnings, pass_secs = run_qwen3_extraction(llm, numbered_dialogue)
    hints = find_drug_suggestions(record)
    (WORKING_DIR / "step3_benh_an.json").write_text(
        json.dumps(
            {
                "role_map": role_map,
                "numbered_dialogue": numbered_dialogue,
                "pass_secs": pass_secs,
                "record": record,
                "drug_suggestions": hints,
                "warnings": warnings,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Thời gian 3 lượt:", pass_secs)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if hints:
        print("\\nGợi ý tên thuốc gần giống (không tự thay):", hints)
    if warnings:
        print("\\nCảnh báo validator:", warnings)
else:
    print("Chưa có step2_diarized.json — chạy Ô 1 và Ô 2 trước.")"""
        )
    )

    cells.append(
        _md(
            """## Ô 4 — Bước 4: Giao diện Gradio thử nghiệm
Tải lên file ghi âm giả lập (**giọng người thật đóng vai**), chọn mô hình nghe (`Whisper large-v3-turbo int8 + hotwords` hoặc `PhoWhisper-large`), và xem kết quả gồm số dòng `BS`/`BN`, câu trích gốc kèm ngữ cảnh, gợi ý tên thuốc (không tự thay) và JSON tải về."""
        )
    )
    cells.append(
        _code(
            """import tempfile
import gradio as gr


def process_audio_for_gradio(audio_file: str | None, asr_choice: str):
    if not audio_file:
        return "Vui lòng tải lên file ghi âm giả lập giọng người thật.", "", "{}", None
    asr_out = run_phowhisper_large(audio_file) if asr_choice == "PhoWhisper-large" else run_whisper_turbo(audio_file)
    segments = asr_out["segments"]
    if not segments:
        return "Không nghe thấy lời thoại trong file âm thanh.", "", "{}", None
    method, turns = run_diarization(audio_file, segments)
    diar_segs = merge_asr_and_diarization(segments, turns)
    raw_numbered = format_numbered_dialogue(diar_segs)

    llm_g = load_qwen3_gguf()
    role_resp = llm_g.create_chat_completion(
        messages=build_speaker_role_messages(raw_numbered),
        temperature=0.0,
        max_tokens=256,
        response_format={"type": "json_object", "schema": SPEAKER_ROLES_JSON_SCHEMA},
    )
    role_map_g = extract_json_from_text(role_resp["choices"][0]["message"]["content"]).get("roles", {})
    labeled_segs = apply_speaker_roles(diar_segs, role_map_g)
    numbered_text = format_numbered_dialogue(labeled_segs)
    record_g, warns_g, pass_secs_g = run_qwen3_extraction(llm_g, numbered_text)

    md_table = record_to_markdown_table(record_g, warns_g)
    json_str = json.dumps(record_g, ensure_ascii=False, indent=2)
    out_file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    out_file.write(json_str)
    out_file.close()

    header = f"[ASR: {asr_choice} ({asr_out['elapsed_sec']}s) | Tách giọng: {method} | Passes: {pass_secs_g}]\\n\\n"
    return header + numbered_text, md_table, json_str, out_file.name


with gr.Blocks(title="AI Gợi ý Bệnh án Mày đay Mạn tính (Qwen3-4B)") as demo:
    gr.Markdown(
        \"\"\"# AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính (Qwen3-4B-Instruct-2507)
> Chỉ dùng **ghi âm giả lập giọng người thật đóng vai**. Không dùng dữ liệu bệnh nhân thật. Không chẩn đoán, không tự thay tên thuốc.\"\"\"
    )
    with gr.Row():
        audio_input = gr.Audio(label="File ghi âm giả lập (.wav / .mp3 / .m4a)", type="filepath")
        asr_radio = gr.Radio(
            choices=["Whisper large-v3-turbo", "PhoWhisper-large"],
            value="Whisper large-v3-turbo",
            label="Chọn mô hình nghe (ASR)",
        )
    run_btn = gr.Button("Phân tích", variant="primary")
    with gr.Tabs():
        with gr.Tab("1. Lời thoại đánh số dòng (BS / BN)"):
            dialogue_out = gr.Textbox(lines=16, label="Lời thoại")
        with gr.Tab("2. Bảng gợi ý bệnh án"):
            table_out = gr.Markdown()
        with gr.Tab("3. JSON chuẩn & Tải về"):
            json_out = gr.Code(language="json")
            file_out = gr.File(label="Tải file JSON")
    run_btn.click(
        fn=process_audio_for_gradio,
        inputs=[audio_input, asr_radio],
        outputs=[dialogue_out, table_out, json_out, file_out],
    )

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

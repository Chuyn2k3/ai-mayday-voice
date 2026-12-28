"""Pipeline nén nhẹ chạy hoàn toàn trên CPU (chuẩn Linux CPU, đồng bộ với Kaggle).

Sử dụng:
- ASR: faster-whisper large-v3-turbo (CTranslate2 INT8) + hotwords chuyên khoa Da liễu
- Tách giọng: SpeechBrain ECAPA-TDNN trên CPU (nếu đã cài), tự động fallback sang MFCC
- LLM: Qwen3-4B-Instruct-2507 GGUF Q4_K_M qua llama-cpp-python (n_ctx=9000, cache_prompt)
       + đánh số dòng BS / BN + {"dong": [...], "value": ...} ("dong" trước "value")
       + 3 lượt ngắn + ép JSON Schema (GBNF)
- Hậu kiểm: core/validator.py (theo số dòng, không dùng luật dò từ khóa điền giá trị)
- Tên thuốc: giữ nguyên chữ nghe được + gợi ý tên gần giống (không tự thay)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from core.diarization_merge import (
    apply_speaker_roles,
    format_numbered_dialogue,
    merge_asr_and_diarization,
)
from core.drug_suggestions import find_drug_suggestions
from core.formatting import record_to_markdown_table
from core.mock_dialogue import MOCK_DIALOGUE_TURNS
from core.prompts import (
    DERMATOLOGY_ASR_HOTWORDS,
    DERMATOLOGY_ASR_INITIAL_PROMPT,
    build_extraction_messages,
    build_multipass_extraction_messages,
    build_speaker_role_messages,
)
from core.schema import SPEAKER_ROLES_JSON_SCHEMA, URTICARIA_RECORD_JSON_SCHEMA
from core.validator import extract_json_from_text, validate_and_ground_record
from cpu_app.config import (
    CPU_THREADS,
    LOCAL_ASR_MODEL_PATH,
    LOCAL_GGUF_PATH,
    get_profile,
)


def _load_audio_16k_mono(audio_path: str) -> tuple[Any, int]:
    """Đọc audio về 16 kHz mono float32 bằng PyAV (tránh lỗi metadata_errors ở av>=19)."""
    import av
    import numpy as np

    chunks: list[np.ndarray] = []
    with av.open(audio_path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32), 16000
    return np.concatenate(chunks).astype(np.float32), 16000


def _extract_mfcc_features(
    clip: Any,
    sr: int = 16000,
    n_mfcc: int = 20,
    n_mels: int = 40,
) -> Any:
    """Tính vector đặc trưng MFCC (mean + std) thuần numpy/scipy, không cần librosa."""
    import numpy as np
    from scipy.fftpack import dct

    n_fft = 512
    hop = 160
    win = 400
    if len(clip) < win:
        clip = np.pad(clip, (0, win - len(clip)))

    emphasized = np.append(clip[0], clip[1:] - 0.97 * clip[:-1])
    num_frames = 1 + (len(emphasized) - win) // hop
    idx = np.arange(win)[None, :] + np.arange(num_frames)[:, None] * hop
    frames = emphasized[idx] * np.hamming(win)[None, :]

    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    power = (mag ** 2) / n_fft

    low_mel = 2595.0 * np.log10(1.0 + 80.0 / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, fbank.shape[1])):
            fbank[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, fbank.shape[1])):
            fbank[m - 1, k] = (right - k) / max(1, right - center)

    mel_spec = np.dot(power, fbank.T)
    log_mel = np.log(np.maximum(mel_spec, 1e-10))
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, 1 : n_mfcc + 1]
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])


def transcribe_audio_cpu(
    audio_path: str,
    asr_model: str | None = None,
    cpu_threads: int = CPU_THREADS,
) -> dict[str, Any]:
    """Chép lời tiếng Việt bằng faster-whisper large-v3-turbo INT8 + hotwords."""
    from faster_whisper import WhisperModel

    profile = get_profile()
    model_source = LOCAL_ASR_MODEL_PATH or asr_model or profile.asr_model
    t0 = time.time()
    audio_arr, _ = _load_audio_16k_mono(audio_path)
    model = WhisperModel(
        model_source,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )
    seg_gen, _ = model.transcribe(
        audio_arr,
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
    return {
        "model": f"faster-whisper ({model_source}, int8)",
        "elapsed_sec": round(time.time() - t0, 2),
        "segments": segments,
        "text": " ".join(s["text"] for s in segments),
    }


def _diarize_with_speechbrain_cpu(
    audio_path: str,
    asr_segments: list[dict[str, Any]],
    num_speakers: int = 2,
) -> list[dict[str, Any]]:
    import numpy as np
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
    )
    wav, sr = _load_audio_16k_mono(audio_path)
    embeddings = []
    valid_indices = []
    for idx, seg in enumerate(asr_segments):
        s_idx = max(0, int(seg["start"] * sr))
        e_idx = min(len(wav), int(seg["end"] * sr))
        clip = wav[s_idx:e_idx]
        if len(clip) < int(0.3 * sr):
            continue
        tensor = torch.tensor(clip, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            emb = classifier.encode_batch(tensor).squeeze().cpu().numpy()
        embeddings.append(emb)
        valid_indices.append(idx)

    if len(embeddings) < 2:
        return [
            {"start": s["start"], "end": s["end"], "speaker": "SPEAKER_00"}
            for s in asr_segments
        ]

    matrix = np.vstack(embeddings)
    matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    labels = AgglomerativeClustering(
        n_clusters=min(num_speakers, len(matrix)),
        metric="cosine",
        linkage="average",
    ).fit_predict(matrix)
    return [
        {
            "start": asr_segments[i]["start"],
            "end": asr_segments[i]["end"],
            "speaker": f"SPEAKER_{int(label):02d}",
        }
        for i, label in zip(valid_indices, labels)
    ]


def _diarize_with_mfcc_cpu(
    audio_path: str,
    asr_segments: list[dict[str, Any]],
    num_speakers: int = 2,
) -> list[dict[str, Any]]:
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    wav, sr = _load_audio_16k_mono(audio_path)
    features = []
    valid_indices = []
    for idx, seg in enumerate(asr_segments):
        s_idx = max(0, int(seg["start"] * sr))
        e_idx = min(len(wav), int(seg["end"] * sr))
        clip = wav[s_idx:e_idx]
        if len(clip) < int(0.3 * sr):
            continue
        features.append(_extract_mfcc_features(clip, sr=sr, n_mfcc=20))
        valid_indices.append(idx)

    if len(features) < 2:
        return [
            {"start": s["start"], "end": s["end"], "speaker": "SPEAKER_00"}
            for s in asr_segments
        ]

    matrix = np.vstack(features)
    labels = AgglomerativeClustering(n_clusters=min(num_speakers, len(matrix))).fit_predict(
        matrix
    )
    return [
        {
            "start": asr_segments[i]["start"],
            "end": asr_segments[i]["end"],
            "speaker": f"SPEAKER_{int(label):02d}",
        }
        for i, label in zip(valid_indices, labels)
    ]


def diarize_audio_cpu(
    audio_path: str,
    asr_segments: list[dict[str, Any]],
    num_speakers: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Tách giọng 2 người nói trên CPU (không cần HF_TOKEN)."""
    if not asr_segments:
        return "none", []
    try:
        turns = _diarize_with_speechbrain_cpu(audio_path, asr_segments, num_speakers)
        return "speechbrain-ecapa-cpu", turns
    except Exception:
        turns = _diarize_with_mfcc_cpu(audio_path, asr_segments, num_speakers)
        return "mfcc-clustering-cpu", turns


def load_qwen_gguf(
    profile_name: str | None = None,
    local_gguf_path: str | None = None,
    cpu_threads: int = CPU_THREADS,
    n_gpu_layers: int = 0,
    enable_cache: bool = True,
) -> Any:
    """Nạp Qwen3-4B-Instruct-2507 GGUF Q4_K_M trên CPU kèm LlamaRAMCache (prefix caching)."""
    from llama_cpp import Llama, LlamaRAMCache

    profile = get_profile(profile_name)
    gguf_path = local_gguf_path or LOCAL_GGUF_PATH

    if gguf_path:
        path_obj = Path(gguf_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Không tìm thấy file GGUF cục bộ: {gguf_path}")
        llm = Llama(
            model_path=str(path_obj),
            n_gpu_layers=n_gpu_layers,
            n_ctx=profile.n_ctx,
            n_threads=cpu_threads,
            verbose=False,
        )
    else:
        llm = Llama.from_pretrained(
            repo_id=profile.llm_repo_id,
            filename=profile.llm_filename,
            n_gpu_layers=n_gpu_layers,
            n_ctx=profile.n_ctx,
            n_threads=cpu_threads,
            verbose=False,
        )

    if enable_cache:
        llm.set_cache(LlamaRAMCache(capacity_bytes=profile.cache_bytes))
    return llm


def identify_speakers_cpu(llm: Any, diarized_text: str) -> dict[str, str]:
    """Dùng Qwen3-4B + JSON Schema nhận diện vai Bác sĩ / Bệnh nhân."""
    messages = build_speaker_role_messages(diarized_text)
    resp = llm.create_chat_completion(
        messages=messages,
        temperature=0.0,
        max_tokens=256,
        response_format={
            "type": "json_object",
            "schema": SPEAKER_ROLES_JSON_SCHEMA,
        },
    )
    content = resp["choices"][0]["message"]["content"]
    try:
        parsed = extract_json_from_text(content)
        roles = parsed.get("roles", {})
        if isinstance(roles, dict):
            return {str(k): str(v) for k, v in roles.items()}
    except Exception:
        pass
    return {}


def extract_record_cpu(
    llm: Any,
    numbered_dialogue: str,
    strict_quote_check: bool = True,
    multipass: bool = True,
    return_pass_timings: bool = False,
) -> Any:
    """Trích xuất bệnh án mày đay 3 lượt (lời thoại ở đầu + KV cache + validator theo số dòng)."""
    del strict_quote_check  # Giữ tham số tương thích; validator mới luôn kiểm tra theo số dòng
    extra_warnings: list[str] = []
    pass_secs: dict[str, float] = {}

    if multipass:
        merged: dict[str, Any] = {}
        raw_parts: dict[str, str] = {}
        for pass_name, pass_schema, messages in build_multipass_extraction_messages(
            numbered_dialogue
        ):
            tp = time.time()
            resp = llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=1024,
                response_format={
                    "type": "json_object",
                    "schema": pass_schema,
                },
            )
            pass_secs[pass_name] = round(time.time() - tp, 2)
            content = resp["choices"][0]["message"]["content"]
            raw_parts[pass_name] = content
            try:
                merged.update(extract_json_from_text(content))
            except Exception as exc:
                extra_warnings.append(
                    f"[{pass_name}] Đầu ra LLM không đúng cú pháp JSON: {exc}"
                )
        raw_content = json.dumps(raw_parts, ensure_ascii=False)
        parsed = merged
    else:
        tp = time.time()
        messages = build_extraction_messages(numbered_dialogue)
        resp = llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=2048,
            response_format={
                "type": "json_object",
                "schema": URTICARIA_RECORD_JSON_SCHEMA,
            },
        )
        pass_secs["single_pass"] = round(time.time() - tp, 2)
        raw_content = resp["choices"][0]["message"]["content"]
        try:
            parsed = extract_json_from_text(raw_content)
        except Exception as exc:
            parsed = {}
            extra_warnings.append(f"Đầu ra LLM không đúng cú pháp JSON: {exc}")

    clean_record, warnings = validate_and_ground_record(parsed, numbered_dialogue)
    all_warnings = extra_warnings + warnings
    if return_pass_timings:
        return clean_record, all_warnings, raw_content, pass_secs
    return clean_record, all_warnings, raw_content


def run_full_cpu_pipeline(
    audio_path: str,
    profile_name: str | None = None,
    local_gguf_path: str | None = None,
    cpu_threads: int = CPU_THREADS,
    multipass: bool = True,
) -> dict[str, Any]:
    """Chạy đầy đủ 3 bước (ASR turbo int8 → Diarization → Qwen3-4B) trên CPU."""
    profile = get_profile(profile_name)
    timings: dict[str, Any] = {}

    # 1. ASR
    asr_res = transcribe_audio_cpu(audio_path, profile.asr_model, cpu_threads=cpu_threads)
    timings["asr_sec"] = asr_res["elapsed_sec"]
    segments = asr_res["segments"]
    if not segments:
        return {
            "profile": profile.name,
            "asr_model": asr_res["model"],
            "diarization_method": "none",
            "role_map": {},
            "labeled_dialogue": "",
            "record": {},
            "drug_suggestions": {},
            "warnings": ["Không nhận diện được lời thoại trong file âm thanh."],
            "markdown_table": "Không có lời thoại để phân tích.",
            "timings": timings,
        }

    # 2. Tách giọng
    t_diar = time.time()
    diar_method, turns = diarize_audio_cpu(audio_path, segments)
    diarized_segments = merge_asr_and_diarization(segments, turns)
    raw_numbered = format_numbered_dialogue(diarized_segments)
    timings["diarization_sec"] = round(time.time() - t_diar, 2)

    # 3. Qwen3-4B GGUF + prefix cache
    t_load = time.time()
    llm = load_qwen_gguf(
        profile.name,
        local_gguf_path=local_gguf_path,
        cpu_threads=cpu_threads,
        n_gpu_layers=0,
        enable_cache=True,
    )
    timings["llm_load_sec"] = round(time.time() - t_load, 2)

    t_infer = time.time()
    role_map = identify_speakers_cpu(llm, raw_numbered)
    labeled_segments = apply_speaker_roles(diarized_segments, role_map)
    numbered_dialogue = format_numbered_dialogue(labeled_segments)
    clean_record, warnings, _raw, pass_secs = extract_record_cpu(
        llm,
        numbered_dialogue,
        multipass=multipass,
        return_pass_timings=True,
    )
    timings["pass_secs"] = pass_secs
    timings["llm_infer_sec"] = round(time.time() - t_infer, 2)
    timings["llm_sec"] = round(timings["llm_load_sec"] + timings["llm_infer_sec"], 2)
    timings["total_sec"] = round(
        timings["asr_sec"] + timings["diarization_sec"] + timings["llm_sec"], 2
    )

    drug_hints = find_drug_suggestions(clean_record)

    return {
        "profile": profile.name,
        "asr_model": asr_res["model"],
        "diarization_method": diar_method,
        "role_map": role_map,
        "labeled_dialogue": numbered_dialogue,
        "record": clean_record,
        "drug_suggestions": drug_hints,
        "warnings": warnings,
        "markdown_table": record_to_markdown_table(clean_record, warnings),
        "timings": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline AI gợi ý bệnh án mày đay trên CPU (Qwen3-4B + large-v3-turbo int8)."
    )
    parser.add_argument("--audio", type=str, default=None, help="Đường dẫn file ghi âm giả lập.")
    parser.add_argument(
        "--demo-text",
        action="store_true",
        help="Chạy thử riêng Qwen3-4B trên kịch bản văn bản giả lập (không cần audio).",
    )
    parser.add_argument(
        "--gguf",
        type=str,
        default=None,
        help="Đường dẫn file GGUF cục bộ (chạy offline).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=CPU_THREADS,
        help="Số luồng CPU sử dụng.",
    )
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn lưu JSON kết quả.")
    args = parser.parse_args()

    if not args.audio and not args.demo_text:
        parser.error("Cần truyền --audio <file> hoặc --demo-text.")

    if args.demo_text:
        dialogue = format_numbered_dialogue(MOCK_DIALOGUE_TURNS)
        t0 = time.time()
        llm = load_qwen_gguf(local_gguf_path=args.gguf, cpu_threads=args.threads)
        record, warnings, _raw, pass_secs = extract_record_cpu(
            llm, dialogue, multipass=True, return_pass_timings=True
        )
        result: dict[str, Any] = {
            "labeled_dialogue": dialogue,
            "record": record,
            "drug_suggestions": find_drug_suggestions(record),
            "warnings": warnings,
            "pass_secs": pass_secs,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    else:
        result = run_full_cpu_pipeline(
            args.audio,
            local_gguf_path=args.gguf,
            cpu_threads=args.threads,
        )

    output_json = json.dumps(result["record"], ensure_ascii=False, indent=2)
    print(output_json)
    if result.get("drug_suggestions"):
        print("\nGợi ý tên thuốc gần giống (không tự thay):")
        for k, v in result["drug_suggestions"].items():
            print(f" - {k} -> {v}")
    if result.get("warnings"):
        print("\nCảnh báo hậu kiểm:")
        for w in result["warnings"]:
            print(" -", w)
    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        print(f"\nĐã lưu kết quả vào: {args.output}")


if __name__ == "__main__":
    main()

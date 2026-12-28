"""Cấu hình chuẩn cho bản nén nhẹ chạy máy chủ Linux CPU (và đồng bộ với Kaggle)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class CpuProfile:
    name: str
    description: str
    asr_model: str
    llm_repo_id: str
    llm_filename: str
    n_ctx: int = 16384


# Chọn Gemma-4-E4B sau khi chấm cùng lời ra lệnh trên case_03/04 (28/12/2026, 4 nhân CPU):
# Qwen3-4B 20/32 ô, Qwen3.5-4B 24/32, Gemma-4-E4B 28/32 và nhanh nhất. Dùng thống nhất
# và Whisper large-v3-turbo int8 trên cả Kaggle lẫn máy chủ Linux CPU.
# Chưa cần profile 16gb, Qwen 7B hay Metal/MPS.
DEFAULT_PROFILE = CpuProfile(
    name="cpu",
    description=(
        "Chuẩn Linux CPU: faster-whisper large-v3-turbo INT8 + "
        "Gemma-4-E4B-it GGUF Q4_K_M (~5 GB, RAM đỉnh khoảng 7 GB)"
    ),
    asr_model="large-v3-turbo",
    llm_repo_id="unsloth/gemma-4-E4B-it-GGUF",
    llm_filename="gemma-4-E4B-it-Q4_K_M.gguf",
)

CPU_PROFILES: dict[str, CpuProfile] = {
    "cpu": DEFAULT_PROFILE,
}

DEFAULT_CPU_PROFILE: str = "cpu"
LOCAL_GGUF_PATH: str | None = os.getenv("LOCAL_GGUF_PATH") or None
LOCAL_ASR_MODEL_PATH: str | None = os.getenv("LOCAL_ASR_MODEL_PATH") or None
# "zipformer" (mặc định) hoặc "whisper"
ASR_ENGINE: str = os.getenv("ASR_ENGINE", "zipformer").strip().lower()
if ASR_ENGINE not in ("zipformer", "whisper"):
    raise ValueError(f"ASR_ENGINE phải là zipformer hoặc whisper, đang là {ASR_ENGINE!r}")
ASR_BEAM: int = 5
CPU_THREADS: int = max(2, (os.cpu_count() or 4) - 1)


def get_profile(profile_name: str | None = None) -> CpuProfile:
    """Trả về cấu hình chuẩn CPU (mặc định 'cpu')."""
    if profile_name is None or not str(profile_name).strip():
        return DEFAULT_PROFILE
    key = str(profile_name).strip().lower()
    if key not in CPU_PROFILES:
        raise ValueError(
            f"Cấu hình không được hỗ trợ: {profile_name!r}. Chỉ hỗ trợ: {sorted(CPU_PROFILES)}"
        )
    return CPU_PROFILES[key]

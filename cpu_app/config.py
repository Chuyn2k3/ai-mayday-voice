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
    n_ctx: int = 9000
    cache_bytes: int = 512 * 1024 * 1024


# Theo bản review 28/12/2026: dùng thống nhất Qwen3-4B-Instruct-2507 Q4_K_M
# và Whisper large-v3-turbo int8 trên cả Kaggle lẫn máy chủ Linux CPU.
# Chưa cần profile 16gb, Qwen 7B hay Metal/MPS.
DEFAULT_PROFILE = CpuProfile(
    name="cpu",
    description=(
        "Chuẩn Linux CPU: faster-whisper large-v3-turbo INT8 + "
        "Qwen3-4B-Instruct-2507 GGUF Q4_K_M (~2.5 GB, n_ctx=9000, cache_prompt)"
    ),
    asr_model="large-v3-turbo",
    llm_repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
    llm_filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    n_ctx=9000,
    cache_bytes=512 * 1024 * 1024,
)

CPU_PROFILES: dict[str, CpuProfile] = {
    "cpu": DEFAULT_PROFILE,
}

DEFAULT_CPU_PROFILE: str = "cpu"
LOCAL_GGUF_PATH: str | None = os.getenv("LOCAL_GGUF_PATH") or None
LOCAL_ASR_MODEL_PATH: str | None = os.getenv("LOCAL_ASR_MODEL_PATH") or None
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

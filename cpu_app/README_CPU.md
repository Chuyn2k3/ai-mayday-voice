# Hướng dẫn chạy Bản nén nhẹ trên CPU (Không cần GPU)

> **Lưu ý bảo mật & học tập:** Chỉ dùng **file ghi âm giả lập**. Không dùng dữ liệu bệnh nhân thật.
> Giao diện chạy hoàn toàn cục bộ tại `http://127.0.0.1:7860` (`share=False`), dữ liệu không rời khỏi máy của bạn.

## 1. Chọn cấu hình phù hợp với RAM máy

| Cấu hình | RAM khuyến nghị | ASR (INT8) | LLM (GGUF Q4_K_M) | Độ chính xác |
| :--- | :--- | :--- | :--- | :--- |
| `8gb` | 8 GB | `faster-whisper small` (~250 MB) | `Qwen2.5-3B-Instruct` (~2.0 GB) | Nhanh hơn, phù hợp máy yếu; dễ nhầm tinh tế giữa `"kr"` và `null` hơn bản 7B |
| `16gb` | 16 GB trở lên | `faster-whisper medium` (~800 MB) | `Qwen2.5-7B-Instruct` (~4.7 GB) | Gần tương đương bản GPU T4, khoảng 30–90 giây/bệnh án tùy CPU |

> Nhờ `llama-cpp-python` hỗ trợ **JSON Schema Grammar (GBNF)**, cả 2 bản nén 4-bit đều đảm bảo trả về JSON đúng cấu trúc 6 nhóm mà **không cần luật dò từ khóa**.

## 2. Cài đặt (Windows / macOS / Linux)

Mở terminal tại thư mục gốc `ai-benh-an-may-day`:

```bash
python3 -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r cpu_app/requirements-cpu.txt
```

*(Tùy chọn cho tách giọng chính xác hơn: cài thêm `pip install torch speechbrain` — nếu không cài, hệ thống tự fallback sang MFCC + Agglomerative Clustering rất nhẹ.)*

## 3. Chạy thử

### Cách A: Giao diện Gradio cục bộ (khuyên dùng)
```bash
# Mặc định cấu hình 16gb (hoặc đổi trong giao diện):
python3 -m cpu_app.app_gradio

# Hoặc đặt mặc định 8gb:
CPU_PROFILE=8gb python3 -m cpu_app.app_gradio
```
Mở trình duyệt tại `http://127.0.0.1:7860`. Bạn có thể bấm **"Chạy thử kịch bản văn bản giả lập"** để kiểm tra Qwen GGUF trước, sau đó tải file ghi âm giả lập `.wav`/`.mp3` để chạy toàn bộ 3 bước.

### Cách B: Dòng lệnh (CLI)
```bash
# Chạy thử riêng Qwen GGUF trên văn bản giả lập (không cần audio)
python3 -m cpu_app.pipeline_cpu --profile 8gb --demo-text

# Chạy đầy đủ từ file ghi âm giả lập
python3 -m cpu_app.pipeline_cpu --profile 16gb --audio duong_dan_ghi_am_gia_lap.wav --output ket_qua.json
```

### Cách C: Chạy hoàn toàn Offline (không tải lại từ Internet)
Đặt 2 biến môi trường trỏ tới model đã tải sẵn trên ổ cứng:
```bash
LOCAL_GGUF_PATH=/duong/dan/qwen2.5-7b-instruct-q4_k_m.gguf \
LOCAL_ASR_MODEL_PATH=/duong/dan/faster-whisper-medium \
python3 -m cpu_app.app_gradio
```

## 4. Muốn dùng PhoWhisper trên CPU?
Bạn có thể chuyển đổi `vinai/PhoWhisper-small` hoặc `vinai/PhoWhisper-medium` sang định dạng CTranslate2 INT8 rồi trỏ `LOCAL_ASR_MODEL_PATH` vào thư mục đầu ra:

```bash
pip install ctranslate2 transformers
ct2-transformers-converter --model vinai/PhoWhisper-medium \
    --output_dir phowhisper-medium-ct2 \
    --quantization int8 \
    --copy_files tokenizer.json preprocessor_config.json
```

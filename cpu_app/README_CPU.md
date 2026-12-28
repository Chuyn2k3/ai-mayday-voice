# Chạy trên CPU, không cần GPU

> Chỉ dùng **ghi âm giả lập**, không dùng dữ liệu bệnh nhân thật.
> Giao diện chạy tại `http://127.0.0.1:7860` (`share=False`), âm thanh không rời khỏi máy.

## 1. Cần máy thế nào

| | Yêu cầu |
|---|---|
| RAM trống | 8 GB (đỉnh đo được khoảng 7 GB) |
| CPU | 4 nhân trở lên |
| Ổ cứng | khoảng 8 GB cho mô hình |
| Python | 3.10 trở lên, có `gcc` và `cmake` để cài `llama-cpp-python` |

Các bước: `faster-whisper large-v3-turbo` (nghe) → tách giọng → `Gemma-4-E4B-it` Q4_K_M (điền bệnh án, hỏi 3 lượt).
Tên mô hình nằm ở `cpu_app/config.py`. Số đo và lý do chọn: `docs/kiem-thu-cpu-2026-12-28.md`.

## 2. Cài

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r cpu_app/requirements-cpu.txt
```

## 3. Chạy

```bash
# Giao diện
python3 -m cpu_app.app_gradio

# Dòng lệnh, từ file ghi âm giả lập
python3 -m cpu_app.pipeline_cpu --audio ghi_am.wav --output ket_qua.json --threads 4

# Chỉ thử phần điền bệnh án trên lời thoại có sẵn, không cần ghi âm
python3 -m cpu_app.pipeline_cpu --demo-text
```

Chạy offline: tải mô hình trước rồi trỏ `LOCAL_GGUF_PATH`, `LOCAL_ASR_MODEL_PATH`.

## 4. Kiểm thử

```bash
python3 -m unittest discover -s tests                 # nhanh, không cần mô hình
python3 -m eval.run_scenarios --tag ten_lan_chay      # 10 kịch bản vùng miền, khoảng 20 phút
```

Sửa lời ra lệnh thì chỉnh theo `case_03`, `case_04`, rồi chấm lại 10 kịch bản để biết có tốt lên thật không.

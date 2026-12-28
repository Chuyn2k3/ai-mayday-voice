# AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính (Da liễu)

> **CẢNH BÁO:** Dự án chỉ phục vụ học tập và nghiên cứu trên **ghi âm giả lập**. Tuyệt đối **không** dùng dữ liệu bệnh nhân thật.
> Hệ thống **không** chẩn đoán, **không** phân loại thể bệnh, **không** gợi ý hướng điều trị và **không** dùng luật dò từ khóa để điền trường bệnh án.

## Cấu trúc dự án

```text
ai-benh-an-may-day/
├── core/                         # Lõi dùng chung (thuần Python, tương thích 3.9–3.13)
│   ├── schema.py                 # Schema JSON 6 nhóm, enum chuẩn & JSON Schema (GBNF)
│   ├── prompts.py                # Prompt tiếng Việt cho nhận diện vai & trích xuất JSON
│   ├── validator.py              # Hậu kiểm trung thực (schema, enum, xác minh quote)
│   ├── diarization_merge.py      # Ghép mốc thời gian ASR + nhãn người nói
│   ├── formatting.py             # Hiển thị bảng Markdown tiếng Việt kèm trích dẫn gốc
│   └── mock_dialogue.py          # Kịch bản hội thoại giả lập 100% hư cấu
├── notebooks/
│   ├── build_notebook.py         # Script sinh notebook đồng bộ với core/
│   └── kaggle_may_day_ai.ipynb   # Notebook 4 bước tự chứa cho Kaggle GPU T4
├── cpu_app/                      # Bản nén nhẹ chạy thuần CPU (8GB / 16GB RAM)
│   ├── config.py                 # Cấu hình 2 profile 8gb & 16gb
│   ├── pipeline_cpu.py           # Pipeline INT8 + GGUF Q4_K_M + JSON Schema Grammar
│   ├── app_gradio.py             # Giao diện Gradio cục bộ (127.0.0.1:7860)
│   ├── requirements-cpu.txt
│   └── README_CPU.md
├── docs/
│   └── design-spec.md            # Tài liệu thiết kế hệ thống
└── tests/                        # Bộ kiểm thử tự động (unittest)
```

## Cách chạy nhanh

### 1. Học & so sánh trên Kaggle GPU T4 (16 GB VRAM)
1. Tải duy nhất file `notebooks/kaggle_may_day_ai.ipynb` lên Kaggle.
2. Chọn **Accelerator → GPU T4 x2** và bật **Internet → On**.
3. Chạy lần lượt các ô từ **0A → 0B → 0C → 1 → 2 → 3 → 4**.

### 2. Chạy bản nén nhẹ trên máy cá nhân (CPU, không cần GPU)
Xem hướng dẫn chi tiết tại [cpu_app/README_CPU.md](cpu_app/README_CPU.md).

### 3. Chạy bộ kiểm thử tự động
```bash
python3 -m unittest discover -s tests -v
```

# AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính (Da liễu)

> **CẢNH BÁO:** Dự án chỉ phục vụ học tập và nghiên cứu trên **ghi âm giả lập**. Tuyệt đối **không** dùng dữ liệu bệnh nhân thật.
> Hệ thống **không** chẩn đoán, **không** phân loại thể bệnh, **không** gợi ý hướng điều trị và **không** dùng luật dò từ khóa để điền trường bệnh án.

## Cấu trúc dự án

```text
core/        Lõi thuần Python: khung dữ liệu, lời ra lệnh, chia vai, hậu kiểm
cpu_app/     Chạy trên CPU: nghe (asr_zipformer), tách giọng (speaker_embed), quy trình (pipeline_cpu), giao diện
eval/        10 kịch bản vùng miền, đáp án và bộ chấm điểm
notebooks/   Notebook Kaggle, sinh từ core/ và cpu_app/ bằng build_notebook.py
tests/       Kiểm thử nhanh, không cần mô hình
docs/        Thiết kế, ghi chú, kết quả kiểm thử (docs/kiem-thu-cpu-2026-12-28.md)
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

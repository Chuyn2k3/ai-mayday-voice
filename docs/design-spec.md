# Thiết kế Hệ thống AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính

> **Cảnh báo quan trọng:** Hệ thống này chỉ phục vụ mục đích học tập và nghiên cứu trên **dữ liệu ghi âm giả lập**. Tuyệt đối **không** sử dụng dữ liệu hoặc bản ghi âm bệnh nhân thật. Hệ thống **không** đưa ra chẩn đoán, **không** phân loại thể bệnh và **không** gợi ý hướng điều trị.

## 1. Kiến trúc tổng thể (2 chế độ dùng chung lõi `core/`)

```text
File ghi âm giả lập (.wav/.mp3)
        │
        ▼
[Bước 1: Nghe - ASR]
  • Kaggle GPU T4: so sánh Whisper large-v3 (FP16) vs PhoWhisper-large (FP16)
  • CPU nhẹ:       faster-whisper CTranslate2 INT8 (small cho 8GB / medium cho 16GB)
        │  (segments: start, end, text)
        ▼
[Bước 2: Tách giọng - Diarization]
  • Kaggle GPU T4: pyannote/speaker-diarization-3.1 (cần HF_TOKEN)
                   hoặc dự phòng SpeechBrain ECAPA-TDNN + gom cụm 2 giọng
  • CPU nhẹ:       SpeechBrain ECAPA-TDNN (nếu cài) hoặc MFCC + gom cụm 2 giọng
        │  (lời thoại gắn nhãn SPEAKER_00 / SPEAKER_01)
        ▼
[Bước 3: Đọc hiểu & Xuất JSON - LLM]
  • Kaggle GPU T4: Qwen2.5-7B-Instruct nén 4-bit NF4 (compute_dtype=float16)
  • CPU nhẹ:       Qwen2.5-3B-Instruct GGUF Q4_K_M (8GB) / Qwen2.5-7B-Instruct GGUF Q4_K_M (16GB)
                   + JSON Schema Grammar (llama.cpp)
        ├── Lượt 3A: Qwen nhận diện vai SPEAKER_xx -> "Bác sĩ" / "Bệnh nhân"
        ├── Lượt 3B: Qwen trích xuất JSON 6 nhóm bệnh án mày đay
        └── Hậu kiểm (core/validator.py): kiểm tra schema, enum & câu trích dẫn gốc (quote)
        │
        ▼
[Bước 4: Giao diện Gradio]
  • Hiển thị lời thoại đã tách vai + bảng tiếng Việt kèm trích dẫn gốc + JSON tải về
```

## 2. Cấu trúc 6 nhóm JSON bệnh án mày đay mạn tính

Mỗi ô lá đều có cấu trúc: `{"value": <giá trị hoặc null>, "quote": <câu nói gốc hoặc null>}`.

| Nhóm | Trường | Kiểu / Tập giá trị hợp lệ | Ghi chú |
| :--- | :--- | :--- | :--- |
| `hoanCanh` | `mode` | `"tunhien" \| "kichthich" \| "cahai" \| "khongro" \| null` | Hoàn cảnh khởi phát |
| `hoanCanh` | `triggers` | mảng con của `["coxat", "lanh", "vandong", "tide", "nang", "rung", "nuoc", "tiepxuc"]` | Yếu tố kích thích |
| `hoanCanh` | `sites` | mảng con của `["dau", "than", "chitren", "chiduoi", "sinhduc", "toanthan"]` | Vùng cơ thể bị |
| `hoanCanh` | `preg` | `"khong" \| "thai" \| "bu" \| null` | Thai kỳ / cho con bú |
| `sanPhu` | `size` | `"le5" \| "gt5" \| null` | ≤ 5 mm hoặc > 5 mm |
| `sanPhu` | `dur` | `"<1h" \| "1-2h" \| "2-6h" \| "6-12h" \| "12-24h" \| ">24h" \| null` | Thời gian tồn tại 1 nốt |
| `sanPhu` | `time` | `"sang" \| "chieu" \| "dem" \| "batky" \| null` | Thời điểm hay nổi |
| `sanPhu` | `count` | `"<20" \| "20-50" \| ">50" \| null` | Số lượng nốt |
| `sanPhu` | `loc` | `string \| null` | Vị trí chi tiết (chữ tự do) |
| `sanPhu` | `worse` | `string \| null` | Yếu tố làm nặng thêm |
| `phuMach` | `angioN` | `int >= 0 \| null` | Số lần từng bị phù mạch |
| `phuMach` | `angioHosp` | `int >= 0 \| null` | Số lần phải đến viện |
| `phuMach` | `throatNow` | `"co" \| "khong" \| null` | Đang khó thở / khó nuốt |
| `phuMach` | `angioLoc` | `string \| null` | Vị trí phù mạch |
| `dotTruocVaThuoc` | `prevEp` | `int >= 0 \| null` | Số đợt trước |
| `dotTruocVaThuoc` | `course` | `"lientuc" \| "tungdot" \| null` | Diễn tiến bệnh |
| `dotTruocVaThuoc` | `prevMeds` | mảng `{"tenThuoc", "lieu", "dungBaoLau", "dapUng"}` | Thuốc đã dùng |
| `tienSuBanThan` | `coDia`, `giap`, `tuMien`, `diUng`, `phanVe`, `viemNhiem`, `khac` | mỗi mục gồm `trangThai` (`"co" \| "khong" \| "kr" \| null`) và `ghiRo` (`string \| null`) | Tiền sử bản thân |
| `tienSuGiaDinh` | `fam` | `"co" \| "khong" \| "kr" \| null` | Tiền sử gia đình |
| `tienSuGiaDinh` | `famList` | mảng `{"ai", "benhGi"}` | Chi tiết người thân & bệnh |

## 3. Các quy tắc bất biến

1. **Bắt buộc có câu gốc (`quote`)**: Nếu không có câu gốc trong lời thoại thì `value = null`, `quote = null`.
2. **Phân biệt `null` và `"kr"`**:
   - `null`: hoàn toàn không được nhắc tới trong hội thoại.
   - `"kr"`: có nhắc tới nhưng bệnh nhân không chắc.
3. **"Chưa được chẩn đoán" / "nghi ngờ"**: luôn ghi `"kr"`, tuyệt đối không ghi `"co"`.
4. **Không chẩn đoán / không phân loại thể bệnh / không gợi ý điều trị**: các khóa ngoài schema bị loại bỏ hoàn toàn.
5. **Không dùng luật dò từ khóa**: `core/validator.py` chỉ kiểm tra schema/enum và xác minh `quote` có thực sự xuất hiện trong lời thoại gốc. Validator chỉ có quyền xóa giá trị sai/thiếu căn cứ về `null`, không bao giờ tự điền giá trị.

## 4. Quản lý tài nguyên phần cứng

- **Kaggle GPU T4 (16 GB VRAM)**: mỗi bước nạp duy nhất 1 model, lưu kết quả trung gian ra `/kaggle/working/*.json`, rồi gọi `del model; gc.collect(); torch.cuda.empty_cache()`. Riêng Qwen 4-bit NF4 trên T4 bắt buộc dùng `bnb_4bit_compute_dtype=torch.float16` (không dùng `bfloat16`).
- **CPU cục bộ (không cần GPU)**:
  - Cấu hình `8gb`: `faster-whisper small` INT8 (~250 MB RAM) + `Qwen2.5-3B-Instruct` GGUF `Q4_K_M` (~2.0 GB RAM).
  - Cấu hình `16gb`: `faster-whisper medium` INT8 (~800 MB RAM) + `Qwen2.5-7B-Instruct` GGUF `Q4_K_M` (~4.7 GB RAM).
  - Giao diện Gradio chạy trên `127.0.0.1:7860` (`share=False`) để dữ liệu nằm hoàn toàn trên máy cá nhân.

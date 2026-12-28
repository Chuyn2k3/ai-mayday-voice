# Ghi chú Dự án & Hồ sơ Review: AI Hỗ trợ Ghi nhận Bệnh án Mày đay Mạn tính

> **Tài liệu này được viết tự đầy đủ ngữ cảnh** để gửi cho một AI khác, kỹ sư hoặc bác sĩ cùng review kiến trúc, prompt, chất lượng trích xuất và hướng cải tiến tiếp theo.
>
> **Ngày cập nhật:** 2026-12-28
> **Thư mục dự án:** `/Users/onenet/Documents/ai-benh-an-may-day`

>
> **Đã thay đổi (28/12/2026, vòng 3):** mô hình, bộ nghe, tách giọng và nhận vai đều đã đổi. Xem [kiem-thu-cpu-2026-12-28.md](kiem-thu-cpu-2026-12-28.md); các mục dưới là lịch sử.

---

## 1. Bối cảnh & Mục tiêu dự án

- **Chuyên khoa:** Da liễu — bệnh án **mày đay mạn tính**.
- **Người thực hiện:** Mới học AI, cần làm từng bước rõ ràng, mỗi bước chạy độc lập được và có giải thích tiếng Việt ngắn gọn.
- **Hướng kỹ thuật đã chọn:** Dùng model mã nguồn mở sẵn (**chưa fine-tune**).
- **Hai mục tiêu triển khai song song (dùng chung lõi `core/`):**
  1. **Bản học & so sánh trên Kaggle GPU T4 (16 GB VRAM):** notebook 4 bước tự chứa (`notebooks/kaggle_may_day_ai.ipynb`).
  2. **Bản nén nhẹ chạy cục bộ trên CPU (không cần GPU NVIDIA):** hỗ trợ 2 cấu hình `8gb` (Qwen2.5-3B + Whisper small INT8) và `16gb` (Qwen2.5-7B + Whisper medium INT8).
- **Nguyên tắc an toàn dữ liệu:** **CHỈ dùng ghi âm giả lập**, tuyệt đối **không** dùng dữ liệu bệnh nhân thật. Giao diện bản CPU chạy cục bộ `127.0.0.1:7860` (`share=False`).

---

## 2. Đặc tả Schema JSON 6 nhóm & 5 Quy tắc bất biến

### 2.1. Năm quy tắc bất biến
1. **Mọi ô lá** phải có dạng `{"value": <giá trị hoặc null>, "quote": <câu nói gốc hoặc null>}`. Không có câu gốc → `value = null`, `quote = null`.
2. **Phân biệt tuyệt đối `null` và `"kr"`:**
   - `null` = **không được nhắc tới** trong hội thoại.
   - `"kr"` = **có nhắc tới** nhưng bệnh nhân không chắc / không biết rõ.
3. **`"Chưa được chẩn đoán"` hoặc `"nghi ngờ"`** → bắt buộc ghi `"kr"`, tuyệt đối **không** ghi `"co"`.
4. **Không chẩn đoán**, không phân loại thể bệnh, không gợi ý hướng điều trị.
5. **Không dùng luật dò từ khóa** (keyword/regex) để điền bất kỳ trường nào. Lớp hậu kiểm `core/validator.py` chỉ kiểm tra kiểu/enum, loại bỏ khóa ngoài schema và xác minh `quote` khớp lời thoại gốc; chỉ có quyền **xóa về `null`**, không bao giờ tự điền giá trị.

### 2.2. Cấu trúc 6 nhóm JSON

| Nhóm | Khóa | Tập giá trị hợp lệ | Ghi chú |
| :--- | :--- | :--- | :--- |
| `hoanCanh` | `mode` | `"tunhien" \| "kichthich" \| "cahai" \| "khongro" \| null` | Hoàn cảnh khởi phát |
| `hoanCanh` | `triggers` | mảng con của `coxat, lanh, vandong, tide, nang, rung, nuoc, tiepxuc` | Chọn nhiều |
| `hoanCanh` | `sites` | mảng con của `dau, than, chitren, chiduoi, sinhduc, toanthan` | Chọn nhiều |
| `hoanCanh` | `preg` | `"khong" \| "thai" \| "bu" \| null` | Thai kỳ / cho con bú |
| `sanPhu` | `size` | `"le5" \| "gt5" \| null` | ≤ 5 mm / > 5 mm |
| `sanPhu` | `dur` | `"<1h" \| "1-2h" \| "2-6h" \| "6-12h" \| "12-24h" \| ">24h" \| null` | Thời gian 1 nốt tồn tại |
| `sanPhu` | `time` | `"sang" \| "chieu" \| "dem" \| "batky" \| null` | Thời điểm hay nổi |
| `sanPhu` | `count` | `"<20" \| "20-50" \| ">50" \| null` | Số lượng nốt |
| `sanPhu` | `loc`, `worse` | `string \| null` | Chữ tự do |
| `phuMach` | `angioN`, `angioHosp` | `int >= 0 \| null` | Số lần phù mạch / nhập viện |
| `phuMach` | `throatNow` | `"co" \| "khong" \| null` | Đang khó thở / khó nuốt |
| `phuMach` | `angioLoc` | `string \| null` | Chữ tự do |
| `dotTruocVaThuoc` | `prevEp` | `int >= 0 \| null` | Số đợt trước |
| `dotTruocVaThuoc` | `course` | `"lientuc" \| "tungdot" \| null` | Diễn tiến bệnh |
| `dotTruocVaThuoc` | `prevMeds` | mảng `{tenThuoc, lieu, dungBaoLau, dapUng}` | Thuốc đã dùng |
| `tienSuBanThan` | `coDia, giap, tuMien, diUng, phanVe, viemNhiem, khac` | mỗi mục gồm `trangThai` (`"co" \| "khong" \| "kr" \| null`) và `ghiRo` (`string \| null`) | Tiền sử bản thân |
| `tienSuGiaDinh` | `fam` | `"co" \| "khong" \| "kr" \| null` | Tiền sử gia đình |
| `tienSuGiaDinh` | `famList` | mảng `{ai, benhGi}` | Chi tiết gia đình |

---

## 3. Kiến trúc & Vai trò từng file trong dự án

```text
ai-benh-an-may-day/
├── core/                         # Lõi dùng chung (thuần Python 3.9–3.13)
│   ├── schema.py                 # Khung 6 nhóm, enum, JSON Schema draft-07 (cho GBNF) & nhãn tiếng Việt
│   ├── prompts.py                # Prompt tiếng Việt cho 2 lượt LLM (nhận diện vai & trích xuất JSON)
│   ├── validator.py              # Hậu kiểm schema/enum/khóa lạ & xác minh quote khớp lời thoại gốc
│   ├── diarization_merge.py      # Ghép mốc thời gian ASR + nhãn speaker theo overlap lớn nhất
│   ├── formatting.py             # Render JSON thành bảng Markdown tiếng Việt kèm quote & cảnh báo
│   └── mock_dialogue.py          # Kịch bản hội thoại giả lập 100% hư cấu (20 lượt hỏi đáp)
├── notebooks/
│   ├── build_notebook.py         # Script tự động sinh notebook đồng bộ 100% với core/
│   └── kaggle_may_day_ai.ipynb   # Notebook 4 bước tự chứa cho Kaggle GPU T4 (15 cells)
├── cpu_app/                      # Bản nén nhẹ chạy máy cá nhân không cần GPU
│   ├── config.py                 # Hai profile phần cứng: 8gb và 16gb
│   ├── pipeline_cpu.py           # Pipeline: faster-whisper INT8 → MFCC/SpeechBrain → Qwen GGUF Q4_K_M
│   ├── app_gradio.py             # Giao diện Gradio cục bộ (127.0.0.1:7860, share=False)
│   ├── requirements-cpu.txt
│   └── README_CPU.md
├── docs/
│   ├── design-spec.md            # Tài liệu thiết kế ban đầu
│   └── project-notes-and-review.md  # File ghi chú & review này
├── tests/                        # 17 unit test (unittest chuẩn, không cần thư viện ngoài)
│   ├── test_schema_and_validator.py
│   ├── test_diarization_merge.py
│   └── test_notebook_structure.py
├── mock_may_day.wav              # File ghi âm giả lập 143.5s (tạo offline bằng macOS say -v Linh)
└── ket_qua_test_cpu.json         # Output đầy đủ của lần chạy thử thực tế profile 8gb
```

---

## 4. Những việc đã làm & đã kiểm chứng

### 4.1. Kiểm thử tự động
- **17/17 unit test PASS** trên cả Python `3.13.0` (`.venv`) và Python `3.9.6` (`/usr/bin/python3`).
- Xác nhận: đúng schema/enum, không có luật từ khóa tự điền trường khi LLM trả `{}` trên transcript đầy đủ, ép về `null` khi thiếu hoặc bịa `quote`, chặn `bool` vào ô số nguyên, loại bỏ khóa ngoài schema (`chanDoan`, `dieuTri`), và toàn bộ 15 cells trong `kaggle_may_day_ai.ipynb` qua `ast.parse`.

### 4.2. Notebook Kaggle GPU T4 (`notebooks/kaggle_may_day_ai.ipynb`)
- Tự chứa toàn bộ `core/` (Ô 0B ghi vào `/kaggle/working/core/`).
- Ô 1: so sánh song song `faster-whisper large-v3` (FP16) vs `vinai/PhoWhisper-large` (FP16), đo thời gian/VRAM.
- Ô 2: ưu tiên `pyannote/speaker-diarization-3.1` nếu có `HF_TOKEN`; tự fallback sang `SpeechBrain ECAPA-TDNN` (không cần token), rồi fallback cuối sang MFCC + AgglomerativeClustering.
- Ô 3: `Qwen/Qwen2.5-7B-Instruct` nén 4-bit NF4 (`bnb_4bit_compute_dtype=torch.float16` cho T4), 2 lượt (nhận diện vai → trích xuất JSON) + `validator.py`.
- Ô 4: giao diện Gradio (`share=True`), giải phóng VRAM (`free_gpu_memory()`) giữa mỗi model.
- **Trạng thái:** Đã kiểm tra cú pháp & cấu trúc tĩnh; **chưa chạy thực tế trên GPU Kaggle T4**.

### 4.3. Kết quả chạy thử thực tế trên máy Mac cá nhân (profile `8gb`)
- **Môi trường:** Apple Silicon `arm64`, 16 GB RAM, Python 3.13.0, ổ cứng trước khi chạy còn 12 GB trống (sau khi cài gói + tải model còn **8.3 GB trống**).
- **Lý do chọn `8gb`:** Bảo vệ dung lượng ổ cứng (bỏ qua `torch`/`speechbrain` và model 7B 4.7 GB).
- **Pipeline thực tế đã chạy:** `faster-whisper (small, int8)` → `mfcc-clustering-cpu` → `Qwen2.5-3B-Instruct GGUF Q4_K_M` (qua `llama-cpp-python` wheel `arm64` Metal với `n_gpu_layers=0`, ép JSON Schema GBNF).
- **Thời gian chạy** (file audio 2 phút 23 giây = 143.5s):
  - `asr_sec`: **45.89 s**
  - `diarization_sec`: **35.56 s**
  - `llm_sec`: **418.67 s** *(lần chạy đầu, bao gồm cả thời gian tải file GGUF 2.10 GB ở ~8.9 MB/s)*
  - `total_sec`: **500.12 s**
- **Khởi tạo Gradio:** thành công (`GRADIO_OK: <class 'gradio.blocks.Blocks'>`).

### 4.4. Các lỗi tương thích thực tế đã phát hiện & đã sửa
1. **`faster-whisper 1.2.1` + `av 19.1.0`:** lỗi `TypeError: open() got an unexpected keyword argument 'metadata_errors'`.
   - **Đã sửa:** tự giải mã audio bằng `_load_audio_16k_mono()` dùng `av.open()` chuẩn rồi truyền mảng `numpy` vào `model.transcribe(audio_arr, ...)` trong `cpu_app/pipeline_cpu.py`.
2. **Thiếu `ffmpeg` hệ thống & tránh kéo `librosa`/`numba` trên Python 3.13:**
   - **Đã sửa:** cài đặt hàm `_extract_mfcc_features()` thuần `numpy`/`scipy` trong `cpu_app/pipeline_cpu.py` và cập nhật `cpu_app/requirements-cpu.txt`.
3. **`edge-tts` lỗi WebSocket (`ConnectionClosedBeforeAudio`, close code 1006):**
   - **Đã xử lý tạm khi test cục bộ:** tạo `mock_may_day.wav` offline bằng macOS `say -v Linh` với 2 mức tốc độ/cao độ khác nhau để giả lập 2 người nói.

---

## 5. Các vấn đề thực tế đã ghi nhận (từ `ket_qua_test_cpu.json`)

> Những điểm **đã làm đúng** trong lần chạy thử `8gb`:
> - **Tách giọng & nhận diện vai đúng 20/20 lượt:** `SPEAKER_00 → Bác sĩ`, `SPEAKER_01 → Bệnh nhân`.
> - **JSON hợp lệ 100%**, không thêm chẩn đoán/điều trị.
> - **Trích đúng:** `size="gt5"`, `dur="2-6h"`, `time="dem"`, `count="20-50"`, `throatNow="khong"`, `preg=null`, `fam="co"`.
> - **Lớp hậu kiểm `validator.py` hoạt động tốt:** tự động chặn và đưa về `null` 2 ô `dotTruocVaThuoc.prevMeds` và `tienSuGiaDinh.famList` do Qwen 3B điền giá trị mà thiếu `quote`.

Dưới đây là **các vấn đề cần review & cải thiện**:

### Vấn đề 1 — ASR `faster-whisper (small, int8)` nghe sai thuật ngữ y khoa & tên thuốc tiếng Việt
Một số lỗi tiêu biểu trên `mock_may_day.wav`:
| Câu gốc giả lập | `whisper-small` nghe thành |
| :--- | :--- |
| `sẩn phù` | `sẩn phú` |
| `cọ xát` / `tì đè` | `cỏ sát` / `tỷ đè` |
| `rõ rệt` | `do dẹp` |
| `chẩn đoán` | `trần đoán` |
| `không rõ` | `không gió` |
| `viêm dạ dày` | `viêm giả dài` |
| `Cetirizine` | `kê tí riêng y nê` |
| `Fexofenadine` | `phê khóng ena y nê` |
| `một đợt` / `đợt này` | `một đột` / `đột này` |
| `ít đỡ` / `đỡ khoảng một nửa` | `ít đó` / `đợi khoảng một nữa` |

### Vấn đề 2 — `Qwen2.5-3B-Instruct` (Q4_K_M) trích xuất sai/lặp trên hội thoại dài
1. **Lấy câu hỏi của `Bác sĩ:` làm dữ kiện thay vì câu trả lời của `Bệnh nhân:`:**
   - `hoanCanh.triggers`: trả `["lanh", "nang", "nuoc", "tiepxuc"]` trích từ câu hỏi bác sĩ (*"như lạnh, nắng, nước hai cỏ sát"*), trong khi bệnh nhân chỉ nói *"cỏ sát và tỷ đè"* (`coxat`, `tide`).
   - `hoanCanh.sites`: trích nhầm câu hỏi *"mỗi nốt sẩn phú kích thước khoảng bao nhiêu..."* thay vì câu trả lời *"ở lưng, bụng và hai càng tay"*.
   - `dotTruocVaThuoc.course`: trích câu hỏi bác sĩ *"đột này diễn tiến liên tục hai từng đột"* thay vì câu trả lời *"nổi liên tục ngày nào cũng có"*.
2. **Nhầm `hoanCanh.mode`:** gán `"tunhien"` từ câu mở đầu thay vì `"cahai"` (*"vừa tự nhiên nổi lên, vừa hai nổi do hơn ở chỗ bị cỏ sát và tỷ đè"*).
3. **Suy giảm lặp (degeneration) ở `tienSuBanThan`:**
   - Gán `coDia.trangThai = "kr"` dù câu trích đúng là `"em bị viêm mũi gì ứng từ nhỏ"` (phải là `"co"` + `ghiRo`).
   - Lặp `"kr"` kèm cùng một câu trích `"em chưa từng nội soi"` cho cả 6 ô còn lại (`giap`, `tuMien`, `diUng`, `phanVe`, `viemNhiem`, `khac`) — làm lẫn hoàn toàn giữa `null` (`giap`, `khac`), `"kr"` (`tuMien`, `viemNhiem`) và `"khong"` (`diUng`, `phanVe`).
4. **Bỏ sót trường số nguyên & vị trí phù mạch:**
   - `phuMach.angioN = null` (trong thoại có *"Em từng bị sưng môi trên hai lần trước đây"*).
   - `phuMach.angioLoc = null` (thiếu `"môi trên"`).
   - `dotTruocVaThuoc.prevEp = null` (trong thoại có *"Trước đây em có bị một đột rồi"*).
5. **Thiếu `quote` ở danh sách:** `prevMeds` và `famList` bị validator đưa về `null` vì model sinh `value` nhưng bỏ trống `quote`.
6. **Lỗi nhỏ ở trường chữ tự do:** `sanPhu.loc` gán mã `"than"` thay vì chữ tự do (*"lưng, bụng, hai cẳng tay"*); `sanPhu.worse` lấy mỗi chữ `"dẹp"` (từ lỗi ASR `"do dẹp"`).

### Vấn đề 3 — Lỗi hiển thị nhỏ trong `core/formatting.py`
- Khi `sanPhu.loc` (trường chữ tự do) có giá trị `"than"`, hàm `_format_value()` đối chiếu nhầm sang bảng `FIELD_LABELS_VI["values"]` và hiển thị thành **`Thân mình (than)`**. Nên phân biệt format cho trường enum vs trường chữ tự do.

### Vấn đề 4 — Vấn đề kiến trúc validator & quote grounding
- Hiện `validator.py` kiểm tra `quote` có tồn tại ở *bất kỳ đâu* trong `labeled_dialogue`, nên nếu LLM trích nhầm câu **hỏi của `Bác sĩ:`** thì validator vẫn cho qua! (Cần cân nhắc kiểm tra nguồn người nói của `quote` — ngoại trừ trường hợp bệnh nhân chỉ trả lời *"có/không/đúng rồi"* cho câu hỏi đóng của bác sĩ.)

### Vấn đề 5 — Hạ tầng & Vận hành
- **Ổ cứng máy Mac thử nghiệm còn 8.3 GB trống**, chưa test được profile `16gb` (`Qwen2.5-7B` + `whisper-medium`).
- **`edge-tts` không ổn định** (có thể bị đóng kết nối 1006 trên một số IP/mạng) → cần kiểm tra lại trên Kaggle hoặc chuẩn bị fallback audio giả lập trong notebook.
- **Tăng tốc trên Apple Silicon:** hiện `cpu_app/pipeline_cpu.py` ép `n_gpu_layers=0` và `device="cpu"` (chỉ chạy CPU thuần). Có thể cân nhắc tùy chọn bật Metal/MPS cho Mac nếu muốn chạy nhanh hơn nhiều.
- **Thời gian đo `llm_sec`** ở lần test đầu đang gộp cả thời gian tải model 2.10 GB → cần đo tách riêng `download_sec` và `inference_sec` khi benchmark.

---

## 6. Danh sách công việc tiếp theo (Backlog)

- [ ] **Chạy thực nghiệm trên Kaggle GPU T4:** chạy Ô 0–4 của `notebooks/kaggle_may_day_ai.ipynb`, so sánh chất lượng thực tế giữa `PhoWhisper-large` vs `Whisper large-v3` (đặc biệt tên thuốc & thuật ngữ da liễu) và đo độ chính xác của `Qwen2.5-7B-Instruct` 4-bit trên cùng kịch bản giả lập.
- [ ] **Cải tiến `core/prompts.py`:**
  - Nhấn mạnh ưu tiên dữ kiện từ lời `Bệnh nhân:`, cấm lấy ví dụ trong câu hỏi liệt kê của `Bác sĩ:` làm giá trị.
  - Cấm sao chép một câu `quote` cho nhiều ô tiền sử không liên quan.
  - Phân biệt rõ ô mã enum vs ô chữ tự do (`loc`, `worse`, `angioLoc`).
  - Thêm 1 ví dụ ngắn (few-shot) cho `tienSuBanThan` minh họa đủ 4 trạng thái `co` / `khong` / `kr` / `null`, và nhắc rõ `prevMeds`/`famList` bắt buộc có `quote`.
- [ ] **Đánh giá chia nhỏ lượt trích xuất (multi-pass extraction):** thử tách 1 prompt lớn thành 2–3 lượt nhỏ (Lượt A: `hoanCanh + sanPhu + phuMach`, Lượt B: `dotTruocVaThuoc`, Lượt C: `tienSuBanThan + tienSuGiaDinh`) để giảm lỗi lặp trên model 3B/7B.
- [ ] **Sửa lỗi hiển thị ở `core/formatting.py`:** không map `FIELD_LABELS_VI["values"]` cho các trường chữ tự do (`loc`, `worse`, `angioLoc`, `ghiRo`).
- [ ] **Thử `PhoWhisper-small/medium` dạng CTranslate2 INT8** trên CPU thay cho `whisper-small` đa ngôn ngữ để cải thiện nhận dạng từ y khoa tiếng Việt.
- [ ] **Tạo bộ benchmark giả lập (5–10 kịch bản)** có ground-truth JSON đi kèm để chấm điểm tự động (`exact match`, `null` vs `kr` confusion matrix, tỉ lệ bị validator chặn) mỗi khi sửa prompt hoặc đổi model.
- [ ] **Đồng bộ lại notebook:** sau mỗi lần sửa `core/`, chạy `python3 notebooks/build_notebook.py` để cập nhật `kaggle_may_day_ai.ipynb`.

---

## 7. Kết quả Vòng tối ưu #1 (0 MB ổ cứng — Trước vs Sau trên CPU `8gb`)

### 7.1. Các thay đổi đã áp dụng (đồng bộ cả `core/`, `cpu_app/` và `notebooks/kaggle_may_day_ai.ipynb`)
1. Thêm `DERMATOLOGY_ASR_INITIAL_PROMPT` vào `faster-whisper` (`core/prompts.py`).
2. Chia trích xuất thành **3 lượt ngắn (Multi-Pass)** bằng 3 sub-schema riêng (`PASS1/2/3_JSON_SCHEMA` trong `core/schema.py`, `build_multipass_extraction_messages()` trong `core/prompts.py`) kèm 1 ví dụ ngắn ở Lượt 3.
3. Nâng cấp `core/validator.py`: thêm `is_quote_only_in_doctor_turn()` và `reject_doctor_only_quote=True` để chặn `quote` chỉ nằm trong lượt hỏi của `Bác sĩ:`.
4. Sửa `core/formatting.py` không map nhãn enum cho trường chữ tự do (`loc`, `worse`, `angioLoc`, `ghiRo`).
5. Thêm tùy chọn `--metal` / `LLAMA_N_GPU_LAYERS` và tách riêng `llm_load_sec` / `llm_infer_sec` trong `cpu_app/pipeline_cpu.py`.
6. Kiểm thử tự động tăng lên **20/20 PASS** trên cả Python 3.13 và Python 3.9.

### 7.2. So sánh thực tế trên đúng `mock_may_day.wav` (`profile="8gb"`, thuần CPU `n_gpu_layers=0`)
- **Tổng điểm exact-value trên 22 trường có cấu trúc:** **`11/22` → `13/22`** *(+2; nếu tính thêm 2 trường chữ tự do `sanPhu.loc` và `sanPhu.worse` đều chuyển từ SAI → ĐÚNG thì là **`11/24` → `15/24`**)*.
- **Cải thiện rõ:**
  - `hoanCanh.mode`: `tunhien` → **`cahai`** (đúng)
  - `sanPhu.loc`: `"than"` → **`"lưng, bụng, hai càng tay"`** (đúng chữ tự do)
  - `sanPhu.worse`: `"dẹp"` → **`"trời nóng hoặc mặc đồ chật"`** (đúng)
  - `phuMach.angioN`: `null` → **`2`** (đúng giá trị; nhưng `quote` lệch câu)
  - `dotTruocVaThuoc.prevEp`: `null` → **`1`** (đúng giá trị; nhưng `quote` lệch câu)
  - `tienSuBanThan.coDia.trangThai`: `"kr"` → **`"co"`** (hết lặp `"kr"` + `"chưa từng nội soi"` cho cả 6 ô tiền sử; `khac` về đúng `null`)
  - `tienSuGiaDinh.famList`: `null` → **`[{"ai": "mẹ", "benhGi": "hen phế quản"}]`** (đúng + có `quote` chuẩn)
  - `validator.py` chặn đúng **`dotTruocVaThuoc.course`** do `quote` chỉ nằm trong lời hỏi của `Bác sĩ:`.
- **Thời gian thực tế:**
  - Trước: `asr=45.89s`, `diar=35.56s`, `llm=418.67s` (gồm tải model 2.1 GB), `total=500.12s`.
  - Sau: `asr=54.7s`, `diar=2.61s`, `llm_load=43.63s`, `llm_infer=162.33s` (cả 4 lượt Qwen 3B trên CPU thuần), `total=263.27s`.

### 7.3. Ba vấn đề MỚI phát hiện sau Vòng tối ưu #1 (rất giá trị để AI khác review)
1. **Few-shot leakage + ngưỡng fuzzy `0.72` hơi lỏng:**
   - Ở Lượt 3, Qwen 3B **chép nguyên câu ví dụ 1-shot** `"bác sĩ nghi ngờ bệnh tuyến giáp nhưng chưa chẩn đoán rõ."` vào ô `tienSuBanThan.giap`.
   - `validator.py` **vẫn cho lọt** vì độ tương đồng `SequenceMatcher` giữa câu ví dụ này và câu thật `"bác sĩ nghi ngờ bệnh tự miễn nhưng chưa được trần đoán chắc chắn"` đạt **`0.723`** (vượt ngưỡng `0.72` đúng `0.003`!).
   - **Hướng sửa tiếp theo:** tăng `min_similarity` lên `0.85–0.88` (hoặc kiểm tra chặt các từ nội dung/tên bệnh), và không dùng câu ví dụ mẫu có cấu trúc giống hội thoại thật trong prompt.
2. **Copy câu gợi ý trong prompt & lệch `quote` ở model 3B:**
   - Ở Lượt 1, `hoanCanh.mode` chép lại đúng chuỗi hướng dẫn `"vừa tự nhiên nổi lên, vừa nổi do cọ xát/tì đè..."`, còn `triggers` liệt kê 7/8 mã enum.
   - `angioN=2`, `prevEp=1`, `coDia="co"` đúng giá trị nhưng `quote` bị model 3B lấy sang câu khác trong transcript.
   - `throatNow` và `viemNhiem` lần trước bắt được nhưng lần sau lại thành `null` (độ dao động cao của model 3B).
3. **`initial_prompt` chưa đủ sửa ASR `whisper-small`:**
   - `tì đè` nghe tốt hơn (`tỷ đè` → `tì đè`), nhưng `sẩn phú`, `cỏ xác`, `kê tí riêng y nê`, `fe khof ena y nê` vẫn sai. Muốn sửa mạnh cần **`PhoWhisper-small/medium` INT8** (hoặc `Whisper large-v3` trên GPU).

---

## 8. Kết quả Vòng #2 (Triển khai theo bản review 28/12/2026)

### 8.1. Đã hoàn thành theo đúng thứ tự 5 việc
1. **Việc 1 — Bộ chấm điểm (`eval/`):**
   - Tải `case_03` (124 đoạn) và `case_04` (104 đoạn) từ `haovu05/ai-benh-an-may-day` vào `eval/seed_cases/`.
   - Tạo `eval/ground_truth.py` (16 ô chuẩn/ca), `eval/scorer.py` (tách 4 nhãn: `DUNG`, `BO_SOT` ×1, `LAN_NULL_KR_KHONG` ×1, `DIEN_SAI` ×2), `eval/run_benchmark.py` (chấm đọc hiểu tách khỏi phần nghe).
2. **Việc 2 — Đọc hiểu (`Qwen3-4B-Instruct-2507`):**
   - Đổi sang `unsloth/Qwen3-4B-Instruct-2507-GGUF` / `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`n_ctx=9000`, `LlamaRAMCache` bật `cache_prompt`) trên cả `cpu_app/` lẫn `notebooks/kaggle_may_day_ai.ipynb` (bỏ 7B).
   - Đánh số dòng `BS` / `BN`, chuyển schema sang **`{"dong": [...], "value": ...}`** (`"dong"` đứng TRƯỚC `"value"`), 3 lượt ngắn với lời thoại ở ĐẦU user message để tái sử dụng KV cache, `temperature=0`, ép GBNF JSON Schema.
3. **Việc 3 — Validator theo số dòng (`core/validator.py`):**
   - Số dòng không tồn tại → xóa; `value != null` mà `dong` rỗng → xóa; chỉ có dòng `BS` → xóa; câu `BN` ngắn (≤ 5 từ) → giữ dòng `BN` + ghép dòng `BS` ngay trước vào `quote`; cùng 1 dòng dùng cho ≥ 3 ô tiền sử → KHÔNG xóa, gắn `needs_review=True` (`cần xem lại`); không dùng luật dò từ khóa điền giá trị.
4. **Việc 4 — Phần nghe (`large-v3-turbo` int8 + `hotwords` + gợi ý thuốc):**
   - Đổi ASR mặc định sang `faster-whisper large-v3-turbo` (`int8`) + `hotwords`: *mày đay, sẩn phù, phù mạch, cọ xát, tì đè, cetirizine, fexofenadine, bilastine*.
   - Ghi rõ trên Kaggle/README/UI chỉ so sánh với PhoWhisper trên **giọng người thật đóng vai** (không dùng giọng máy để chấm nghe tên thuốc).
   - Thêm `core/drug_suggestions.py`: giữ nguyên chữ thuốc nghe được, chỉ hiện gợi ý tên chuẩn gần giống cho bác sĩ chọn (không tự thay).
5. **Việc 5 — Hiển thị & Kiểm thử:**
   - `core/formatting.py`: ô chữ tự do (`loc`, `worse`, `angioLoc`, `ghiRo`) không tra bảng nhãn; hiển thị cột `Dòng`, cờ `cần xem lại`, và mục gợi ý tên thuốc.
   - Đồng bộ lại `notebooks/kaggle_may_day_ai.ipynb` (15 cells).
   - **19/19 unit test PASS** trên cả Python 3.13 và Python 3.9, `py_compile` sạch, Gradio OK.

### 8.2. So sánh điểm trên `case_03` & `case_04` (tách khỏi phần nghe)

| Chỉ số | Mốc Baseline (`Qwen2.5-3B` cũ) | `Qwen3-4B-Instruct-2507` + số dòng + Validator mới |
| :--- | :--- | :--- |
| **`case_03`** | `5/16` (`DIEN_SAI=0`, `BO_SOT=9`, `LAN=2`, phạt=`11`) | `5/16` (`DIEN_SAI=3`, `BO_SOT=6`*, `LAN=2`, phạt=`14`) |
| **`case_04`** | `5/16` (`DIEN_SAI=2`, `BO_SOT=7`, `LAN=2`, phạt=`13`) | **`10/16`** (`DIEN_SAI=2`, `BO_SOT=1`, `LAN=3`, phạt=`8`) |
| **Tổng 2 ca** | `10/32` (`DIEN_SAI=2`, `BO_SOT=16`, `LAN=4`, **phạt=`24`**) | **`15/32`** (`DIEN_SAI=5`, `BO_SOT=7`, `LAN=5`, **phạt=`22`**) |
| **Thời gian `case_04`** | `182.83s` (`pass1=53.8s`, `pass2=55.3s`, `pass3=73.2s`) | `202.40s` (`pass1=91.0s`, **`pass2=43.6s`**, `pass3=67.8s` — KV cache giảm rõ!) |

*\*Lưu ý `case_03`: `pass1_hoan_canh_san_phu` bị lỗi cú pháp JSON ở ký tự 358 (`Expecting ',' delimiter`), làm cả 6 ô Pass 1 bị `BO_SOT` oan. Cần chạy lại `case_03` riêng (hoặc kiểm tra `max_tokens` / `llama-cpp-python` JSON grammar) để có điểm đầy đủ của `Qwen3-4B` trên `case_03`.*
- `core/drug_suggestions.py` đã hoạt động đúng trên output thật `case_03`: giữ nguyên `'cetirin'` và gợi ý `['Cetirizine', 'Levocetirizine', 'Chlorpheniramine']`.
- `case_04.prevMeds` trích chuẩn: `tenThuoc="không rõ tên"`, `dungBaoLau="3 ngày"`.

### 8.3. Sửa dứt điểm lỗi JSON Pass 1 `case_03` & kết quả `step3_qwen3_4b_clean`
- **Nguyên nhân gốc đã tìm ra:** `core/schema.py` chưa đặt `maxItems` cho mảng `"dong"` và mảng enum (`triggers`, `sites`), khiến `Qwen3-4B` bị lặp dãy số dòng `[59..124]` và lặp `"tide", "tide", ...` cho tới khi chạm trần `1024 tokens` (`finish_reason: length`).
- **Cách sửa:** thêm `maxItems` nguyên bản trong JSON Schema (`maxItems: 6` cho `dong`, `10` cho `prevMeds.dong`, `len(values)` cho `triggers`/`sites`) — xác minh `llama-cpp-python` biên dịch đúng sang GBNF — và nhắc ngắn trong `core/prompts.py` chỉ ghi tối đa 3–4 dòng BN chính.
- **Kết quả chạy lại (`eval/results/step3_qwen3_4b_clean.json`):**

| Chỉ số | Baseline `Qwen2.5-3B` | `Qwen3-4B` chưa `maxItems` | **`Qwen3-4B` + `maxItems` (Mới nhất)** |
| :--- | :--- | :--- | :--- |
| **`case_03`** | `5/16` (phạt `11`) | `5/16` (lỗi JSON Pass 1, phạt `14`) | **`11/16`** (`DIEN_SAI=3`, **`BO_SOT=0`**, `LAN=2`, **phạt=`8`** — Pass 1 đúng **`6/6`**!) |
| **`case_04`** | `5/16` (phạt `13`) | `10/16` (phạt `8`) | **`9/16`** (`DIEN_SAI=3`, `BO_SOT=1`, `LAN=3`, phạt=`10`) |
| **Tổng 2 ca** | `10/32` (phạt `24`) | `15/32` (phạt `22`) | **`20/32`** (`DIEN_SAI=6`, **`BO_SOT=1`**, `LAN=5`, **phạt=`18`**) |
| **Thời gian** | `case_03`: `215s`, `case_04`: `183s` | `case_03`: `548s`, `case_04`: `202s` | `case_03`: **`206.6s`** (`pass1=91.9s`, `pass2=50.4s`, `pass3=64.3s`), `case_04`: **`186.8s`** (`pass1=88.0s`, `pass2=34.1s`, `pass3=64.7s`) |

*(Khi ổ cứng thoáng 20 GB trống, `load_qwen_gguf()` chỉ mất **~9.8 giây**.)*

### 8.4. Kiểm thử thực tế `faster-whisper large-v3-turbo (int8 + hotwords)` trên CPU
- Đã chạy thực tế `transcribe_audio_cpu("mock_may_day.wav", asr_model="large-v3-turbo")` — chạy sạch không lỗi trên `faster-whisper 1.2.1` + `av 19.1.0`, thời gian **311.3s** (gồm cả tải model lần đầu ~4 phút; phần suy luận trên CPU chỉ ~1 phút).
- So với `whisper-small` trên cùng `mock_may_day.wav`:
  - `sẩn phù`, `cọ xát`, `tì đè`, `thắt lưng`, `hai cẳng tay`, `khó thở hay khó nuốt`, `chẩn đoán`, `không rõ`, `viêm mũi dị ứng`, `viêm da cơ địa`, `bệnh tự miễn`: **đều nghe đúng!**
  - Tên thuốc: **`cetirizine 10mg`** (trước: `kê tí riêng y nê`), **`fexofenaine 180mg`** (trước: `phê khóng ena y nê` — gợi ý thuốc bắt chuẩn `Fexofenadine`!).
- **Lưu ý:** `mock_may_day.wav` là giọng máy macOS `say`, chỉ dùng kiểm tra luồng kỹ thuật và tốc độ; để chấm chính thức nghe tên thuốc tiếng Anh cần **giọng người thật đóng vai** (và so sánh thêm với `PhoWhisper`).

### 8.5. Điểm cần theo dõi tiếp
- **`case_03.prevMeds`**: lần này model bám nhầm sang dòng `[72–81]` (thuốc giảm đau nghi dị ứng) thay vì `[84–93]` (`cetirizine`). Cần thêm hướng dẫn phân biệt thuốc *dùng cho đợt mày đay này* vs thuốc *nghi gây dị ứng* trên tập dev.
- **Thêm 5–10 ca giả lập mới** để làm tập chấm cuối cùng (không sửa prompt dựa trên tập chấm cuối).
- **So sánh `large-v3-turbo int8 + hotwords` vs `PhoWhisper`** trên file ghi âm giả lập **giọng người thật đóng vai**.

---

## 9. Câu hỏi gợi ý nhờ AI khác review

Khi gửi file này kèm `core/prompts.py`, `core/validator.py`, `core/schema.py` và `ket_qua_test_cpu.json`, bạn có thể nhờ AI khác tập trung góp ý 5 điểm sau:

1. **Prompt & Schema cho model nhỏ (3B–7B):** Nên giữ 1 lượt trích xuất toàn bộ 6 nhóm hay chia thành 2–3 lượt nhỏ theo nhóm? Thứ tự trường và cấu trúc `{"value", "quote"}` có cách nào giúp model ít quên `quote` và ít bị lặp `"kr"` hơn không?
2. **Ngăn LLM lấy câu hỏi gợi ý của bác sĩ làm dữ kiện:** Ngoài việc dặn trong prompt, có nên thêm cơ chế kiểm tra ở `validator.py` (cảnh báo khi `quote` chỉ nằm trong lượt của `Bác sĩ:`) không? Xử lý thế nào với câu trả lời ngắn như *"Dạ đúng rồi"* / *"Không có ạ"*?
3. **Xử lý lỗi ASR sai tên thuốc (`Cetirizine` → `kê tí riêng y nê`):** Trong giới hạn **chưa fine-tune** và **không dùng luật từ khóa để tự điền trường**, cách nào cải thiện tốt nhất trên CPU/GPU (PhoWhisper, `initial_prompt` từ vựng y khoa cho Whisper, hay dùng LLM hiệu chỉnh có trích dẫn)?
4. **Chiến lược `null` vs `"kr"` vs `"khong"`:** Thiết kế hiện tại đã đủ chặt về mặt lâm sàng mày đay mạn tính chưa? Có trường hợp biên nào (ví dụ *"hình như có"* vs *"chưa đi khám bao giờ"* vs *"không nhớ"*) dễ gây nhầm cần quy định rõ hơn trong prompt không?
5. **Thử nghiệm trên CPU yếu (8 GB RAM):** Có nên cân nhắc model LLM 3B–4B khác mạnh tiếng Việt hơn `Qwen2.5-3B-Instruct` (hoặc quantization `Q5_K_M` / `Qwen3` nhỏ / `Llama-3.2-3B`) không, và cách đo đánh giá khách quan trước khi chọn?

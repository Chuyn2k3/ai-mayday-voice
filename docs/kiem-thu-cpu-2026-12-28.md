# Kiểm thử trên CPU, 28/12/2026

Máy đo: 4 nhân CPU 2,1 GHz, 16 GB RAM, không GPU. Đáp án do Claude soạn, **bác sĩ chưa duyệt**.

## Kết quả

| Bài thử | Code trước | Code sau |
|---|---|---|
| Đọc hiểu, 10 kịch bản mới | 115/170 ô, điền sai 30 | **155/170 ô, điền sai 10** |
| Trọn quy trình từ ghi âm, case_03 + case_04 | không chạy đúng (xem lỗi 1, 2) | **29/32 ô** |
| Cùng bài đó, dùng Whisper turbo để nghe | | 27/32 ô, 5 phút/ca |
| Thời gian mỗi ca (ghi âm 8 phút) | | khoảng 3 phút 20 giây |
| RAM đỉnh | | khoảng 7 GB |

Đáp án 10 kịch bản viết trước khi chạy và lời ra lệnh chỉnh trên case_03/04, nhưng lỗi ở lần chạy đầu đã được xem
trước khi sửa, nên điểm có thể hơi cao hơn thực tế. Cần ca mới để đo lại.

### Nghe giọng vùng miền

Giọng người thật nói tự nhiên trên truyền hình, bộ ViMD, 6 đoạn mỗi tỉnh. Số là % từ nghe sai.

| | Whisper turbo | VietASR Zipformer (mặc định mới) |
|---|---|---|
| Hà Nội | **8,6** | 11,5 |
| Miền Trung (Thanh Hoá, Nghệ An, Hà Tĩnh, Huế, Quảng Nam, Bình Định) | 22,4 | **12,5** |
| Miền Nam (TP.HCM, Cần Thơ, Cà Mau) | 13,2 | **10,5** |
| Tất cả | 18,2 | **11,9** |
| Giây xử lý cho 1 giây ghi âm | 0,30 | **0,02** |

- PhoWhisper-large (2 đoạn mỗi tỉnh): 12,1%, VietASR trên cùng các đoạn đó 11,7%, nhưng PhoWhisper chậm hơn khoảng 50 lần.
- Zipformer-30M của `hynt` nghe tốt nhất (8,5%) nhưng giấy phép CC BY-NC-ND, không dùng cho bệnh viện khi chưa xin phép.
- Bộ ViMD giấy phép CC BY-NC-ND: chỉ dùng để đo, không đưa âm thanh hay lời thoại vào repo.

### Chọn mô hình đọc hiểu (case_03 + case_04, cùng lời ra lệnh)

| Mô hình (Q4_K_M) | Đúng | Điền sai | Giây/ca |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 20/32 | 6 | 245 |
| Qwen3.5-4B | 24/32 | 3 | 269 |
| **Gemma-4-E4B-it** | **28/32** | **1** | **166** |

## Lỗi nặng đã sửa

1. **Bước nhận vai không phân biệt được hai người.** Lời thoại gửi đi bị đổi hết nhãn thành `BS`. Nay nhận bác sĩ theo tỉ lệ câu kết bằng từ để hỏi, chỉ hỏi AI khi hai người sát nhau và luôn kèm cảnh báo.
2. **Từ bệnh nhân thứ hai trở đi AI trả lời bậy, không báo lỗi.** Chạy bộ nghe lần hai trong cùng tiến trình với llama.cpp là hỏng. Nay bộ nghe chạy ở tiến trình riêng. Ngoài ra AI bị xoá từ 6 ô trở lên vì thiếu dẫn chứng thì có cảnh báo "không dùng kết quả này". **Khi đưa vào web Mayday phải giữ cách tách này.**
3. **Mất cả nhóm ô vì JSON đứt giữa chừng.** Mọi danh sách, chuỗi nay có giới hạn độ dài.
4. **Trả lời ngược nghĩa** ("Không, tôi không có" thành "có"). Mã không dấu `co` / `khong` làm AI hiểu nhầm. Nay AI chọn chữ có dấu, code đổi sang mã.
5. **Xếp sai khoảng** ("2–3 tiếng" thành "dưới 1 giờ"). Nay AI chỉ đọc ra số, code xếp khoảng.
6. **Whisper bịa câu** ("Hãy subscribe cho kênh…", "Cảm ơn các bạn đã theo dõi"). Đã tắt `condition_on_previous_text` và lọc các câu này kèm cảnh báo.
7. **Tách giọng kém khi hai người cùng giới.** Đổi MFCC sang vân giọng CAM++ từng câu.
8. **RAM đỉnh 10,6 GB**, xuống khoảng 7 GB nhờ bỏ `LlamaRAMCache` và `use_mmap`.

## Còn yếu

- **Tên thuốc tiếng Anh vẫn nghe sai**: "cetirizine" thành "cturine". Có gợi ý tên gần giống cho bác sĩ chọn, không tự thay. Whisper có từ gợi ý nên nghe đúng tên này; đổi bằng `ASR_ENGINE=whisper`.
- **Tiếng quá khó nghe thì AI vẫn điền như thường**, chưa có báo "không nghe rõ". Trên một đoạn giọng máy đọc sai dấu, nó
  điền cả yếu tố kích thích không ai nói. Bác sĩ phải nhìn câu dẫn chứng, câu vô nghĩa thì bỏ ô đó.
- Hiện AI còn điền sai khoảng 6% số ô. **Bác sĩ phải duyệt từng ô**, không lưu thẳng.
- Kịch bản sai nhiều nhất là "Sài Gòn" (13/17): AI lấy "hổng thấy liên quan gì" thành yếu tố kích thích, và tính dầu xức là thuốc uống.

## Chưa thử được

- **Hội thoại khám bệnh thật của người thật nói giọng vùng miền.** Giọng vùng miền ở trên là lời nói tự nhiên về chủ đề khác. Kịch bản tiếng Nghệ, Huế, Quảng, miền Tây chỉ thử ở dạng chữ. Giọng máy đọc sai dấu nên không dùng để chấm.
- Tiếng ồn phòng khám thật, hai người nói chồng lên nhau, có người thứ ba.
- Chạy notebook trên Kaggle. Mới kiểm cú pháp và nạp được code.

Việc tiếp theo nên làm: nhờ 4–6 người giọng Nghệ, Huế, Quảng, Sài Gòn, miền Tây đóng vai theo `eval/scenarios.py`, ghi bằng điện thoại ở phòng có người qua lại, rồi chấm bằng `eval/run_audio.py`.

## Chạy lại

```bash
python -m unittest discover -s tests
python -m eval.run_scenarios --tag ten_lan_chay
python -m eval.run_audio --tag ten_lan_chay bac_bo=ghi_am.m4a
```

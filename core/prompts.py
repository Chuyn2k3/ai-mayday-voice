"""Prompt tiếng Việt cho mô hình ngôn ngữ nhỏ chạy CPU.

Cấu trúc bắt buộc cho 3 lượt:
- System prompt ngắn gọn.
- User message: LỜI THOẠI ĐÁNH SỐ DÒNG (BS/BN) ở ĐẦU + PHẦN CHUNG (giống hệt 100% giữa 3 lượt
  để tái sử dụng KV cache) + câu hỏi từng phần ở CUỐI.
- Mỗi ô JSON trả {"dong": [số dòng], "value": ...}, "dong" đứng TRƯỚC "value".
  Code tự tra câu nói gốc từ số dòng; AI không phải chép lại câu.
"""

from __future__ import annotations

from typing import Any

from core.llm_format import MULTI, PASS_FIELDS, SINGLE, options_text, pass_schema

# Từ gợi ý (hotwords) cho Whisper theo bản review 28/12/2026
DERMATOLOGY_ASR_HOTWORDS = (
    "mày đay, sẩn phù, phù mạch, cọ xát, tì đè, cetirizine, fexofenadine, bilastine"
)

# Từ vựng chuyên khoa ngắn cho initial_prompt (chỉ hỗ trợ chính tả ASR, không phải luật điền)
DERMATOLOGY_ASR_INITIAL_PROMPT = (
    "Hội thoại khám bệnh da liễu mày đay mạn tính bằng tiếng Việt: "
    "sẩn phù, phù mạch, cọ xát, tì đè, chẩn đoán, không rõ, rõ rệt, "
    "cetirizine, fexofenadine, bilastine, loratadine, levocetirizine, desloratadine."
)

SPEAKER_ROLE_SYSTEM_PROMPT = "Bạn đọc bản chép lời phần đầu một buổi khám bệnh và cho biết người nói nào là bác sĩ."


def build_speaker_role_messages(sample: str) -> list[dict[str, str]]:
    """Hỏi AI nhãn SPEAKER nào là bác sĩ. `sample` lấy từ speaker_sample()."""
    return [
        {"role": "system", "content": SPEAKER_ROLE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{sample}\n\nBác sĩ là người đặt câu hỏi về bệnh. Bệnh nhân hoặc người nhà là người trả lời, "
            "kể triệu chứng. Nhãn có thể sai ở vài dòng, hãy xét chung cả đoạn. Người nói nào là bác sĩ?",
        },
    ]


EXTRACTION_SYSTEM_PROMPT = (
    "Bạn đọc lời thoại khám bệnh đã đánh số dòng và trích thông tin vào JSON. "
    "Chỉ dùng điều có trong lời thoại, không đoán, không chẩn đoán, "
    "không phân loại thể bệnh, không gợi ý điều trị."
)

# Phần chung đặt ngay sau lời thoại — giữ GIỐNG HỆT NHAU trên cả 3 lượt để KV cache ăn trọn tiền tố!
_SHARED_INSTRUCTIONS = """Với mỗi ô: tìm trước các dòng BN (bệnh nhân) trả lời đúng ý đó, ghi tối đa 4 số dòng vào "dong", tóm tắt lời BN thật ngắn vào "y" hoặc "ghiRo" (nếu ô có), rồi mới chọn "value" khớp với tóm tắt đó.
- Dòng BS (bác sĩ) là câu hỏi. Thứ bác sĩ liệt kê trong câu hỏi KHÔNG phải là dữ kiện, chỉ tính khi bệnh nhân xác nhận.
- BN trả lời ngắn ("Không", "Chưa", "Dạ có", "Dạ đúng") là trả lời cho câu BS ngay trước: ghi số dòng BN đó.
- BN nói "không", "không có", "chưa" thì giá trị là "không". BN nói không biết, không chắc, chưa đi khám thì là "không rõ".
- BN tự sửa lời thì lấy lời sau cùng. Chuyện của người khác không phải của bệnh nhân.
- Không dòng BN nào nói về ý đó: "dong": [] và "value": "không nhắc tới" (ô số hoặc chữ thì null, danh sách thì []). Không suy đoán.
- Từ địa phương: nỏ, hổng, hông = không; mô = đâu, nào; chi = gì; răng = sao; rứa = vậy; ni = này; chừ = giờ; hấn, hắn = nó; chộ = thấy; mần = làm; tui = tôi; bữa = ngày; mệ = bà, mẹ; xức = bôi.
- Ô chữ viết tiếng Việt có dấu, thật ngắn."""

_PASS1_INSTRUCTION = """Điền phần HOÀN CẢNH VÀ SẨN PHÙ:
- triggers: yếu tố BN nói là làm nổi nốt. BN nói không phải, không chắc hoặc không liên quan thì không ghi.
- tuNoi: có khi nào nốt tự nổi mà không có yếu tố nào không? "có" = có lúc tự nhiên nổi, ngồi không cũng nổi; "không" = không có yếu tố đó thì không nổi.
- sites: mọi vùng BN nói bị nổi nốt.
- size: kích thước nốt lớn nhất, đổi ra số mm (1 cm = 10, hạt đậu = 7, đồng xu = 20, đầu tăm = 2). Không nói to nhỏ thì null.
- dur: một nốt từ lúc nổi tới lúc lặn, đổi ra số GIỜ, lấy số lớn (30 phút = 0.5; 2 hoặc 3 tiếng = 3). Không nói thì null.
- time: buổi hay nổi hoặc ngứa nhất. Không nói buổi nào thì "không nhắc tới".
- count: con số nốt trong một lần nổi (không phải số lần nổi mỗi tuần). Không nói số nốt thì null. loc: vị trí theo lời BN. worse: điều làm nốt nặng thêm.
- preg: chỉ điền khi có hỏi về thai kỳ, cho con bú.
Ví dụ: "3 BS: Có nổi khi gặp nắng hay rung không? / 4 BN: Không, chỉ khi đeo ba lô nặng, còn lại không nổi." → triggers {"dong":[4],"value":["tì đè, đồ chật"]}, tuNoi {"dong":[4],"y":"còn lại không nổi","value":"không"}, dur {"dong":[],"y":null,"value":null}, time {"dong":[],"value":"không nhắc tới"}"""

_PASS2_INSTRUCTION = """Điền phần PHÙ MẠCH VÀ THUỐC:
- angioN: tổng số lần BN từng sưng môi, mí mắt, lưỡi, mặt (cộng các lần, tính cả lần này). BN nói chưa bị thì 0. Không ai nhắc tới sưng thì null.
- angioLoc: chỉ ghi chỗ đã sưng, ví dụ "môi, mí mắt". Chưa sưng thì null.
- angioHosp: số lần sưng phải đến viện.
- throatNow: NGAY LÚC NÀY có khó thở, nghẹn cổ, khó nuốt không.
- prevEp: số đợt tương tự trước đây. course: diễn tiến.
- prevMeds: thuốc BN đã uống để trị mày đay lần này, mỗi thuốc một phần tử: tenThuoc, lieu, dungBaoLau, dapUng. Không nhớ tên thì tenThuoc = "không rõ tên". Thuốc gây dị ứng ngày trước KHÔNG ghi ở đây. Chưa uống gì thì []."""

_PASS3_INSTRUCTION = """Điền phần TIỀN SỬ. value: "có" = BN chắc là có hoặc bác sĩ từng chẩn đoán; "không" = BN nói không có, chưa bị; "không rõ" = BN không biết, không chắc, mới nghi ngờ, chưa được chẩn đoán; "không nhắc tới" = không ai hỏi, BN cũng không kể. ghiRo: chi tiết thật ngắn, không có thì null.
- coDia: hen (suyễn), viêm mũi dị ứng, viêm da cơ địa (chàm). Có một bệnh là "có". Mày đay KHÔNG phải bệnh cơ địa.
- giap: bệnh tuyến giáp. tuMien: bệnh tự miễn.
- diUng: dị ứng thuốc hoặc thức ăn. Uống thuốc trị mày đay không phải là dị ứng.
- phanVe: từng bị sốc phản vệ. Chỉ sưng môi thì không phải.
- viemNhiem: viêm nhiễm MẠN TÍNH như viêm xoang mạn, không tính cảm cúm. khac: bệnh khác của BN.
- fam: người nhà bị mày đay, tự miễn hoặc cơ địa. famList: ai, bệnh gì.
Ví dụ: "7 BN: Em bị chàm từ bé. / 8 BS: Có bệnh tuyến giáp không? / 9 BN: Em chưa đi khám nên không rõ. / 10 BS: Từng phản vệ chưa? / 11 BN: Dạ chưa." → coDia {"dong":[7],"ghiRo":"chàm từ bé","value":"có"}, giap {"dong":[9],"ghiRo":"chưa đi khám","value":"không rõ"}, phanVe {"dong":[11],"ghiRo":"chưa bị","value":"không"}, tuMien {"dong":[],"ghiRo":null,"value":"không nhắc tới"}"""


def _with_options(pass_name: str, instruction: str) -> str:
    """Gắn danh sách lựa chọn lấy thẳng từ khung JSON, để lời ra lệnh không bao giờ lệch với khung."""
    fields = [f for f in PASS_FIELDS[pass_name] if f in SINGLE or f in MULTI]
    groups: dict[str, list[str]] = {}
    for f in fields:
        groups.setdefault(options_text(f), []).append(f)
    lines = [f"- {', '.join(names)}{' (chọn nhiều)' if names[0] in MULTI else ''}: {opts}" for opts, names in groups.items()]
    return f"{instruction}\nChỉ được chọn đúng các chữ sau:\n" + "\n".join(lines)


_PASS_INSTRUCTIONS = {
    name: _with_options(name, text)
    for name, text in zip(PASS_FIELDS, (_PASS1_INSTRUCTION, _PASS2_INSTRUCTION, _PASS3_INSTRUCTION))
}


def build_shared_dialogue_prefix(numbered_dialogue: str) -> str:
    """Tiền tố giống hệt nhau giữa 3 lượt để cache_prompt tái sử dụng KV cache."""
    return f"LỜI THOẠI:\n{numbered_dialogue}\n\n{_SHARED_INSTRUCTIONS}"


def build_multipass_extraction_messages(
    numbered_dialogue: str,
) -> list[tuple[str, dict[str, Any], list[dict[str, str]]]]:
    """Tạo 3 lượt prompt ngắn với lời thoại đặt ở ĐẦU để tận dụng cache_prompt."""
    prefix = build_shared_dialogue_prefix(numbered_dialogue)
    return [
        (
            name,
            pass_schema(name),
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"{prefix}\n\n{instruction}"},
            ],
        )
        for name, instruction in _PASS_INSTRUCTIONS.items()
    ]

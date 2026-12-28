"""Prompt tiếng Việt tối ưu cho Qwen3-4B-Instruct-2507 + prefix caching (cache_prompt).

Cấu trúc bắt buộc cho 3 lượt:
- System prompt ngắn gọn.
- User message: LỜI THOẠI ĐÁNH SỐ DÒNG (BS/BN) ở ĐẦU + PHẦN CHUNG (giống hệt 100% giữa 3 lượt
  để tái sử dụng KV cache) + câu hỏi từng phần ở CUỐI.
- Mỗi ô JSON trả {"dong": [số dòng], "value": ...}, "dong" đứng TRƯỚC "value".
  Code tự tra câu nói gốc từ số dòng; AI không phải chép lại câu.
"""

from __future__ import annotations

from typing import Any

from core.schema import PASS1_JSON_SCHEMA, PASS2_JSON_SCHEMA, PASS3_JSON_SCHEMA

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

SPEAKER_ROLE_SYSTEM_PROMPT = """Bạn là trợ lý phân tích hội thoại y khoa giả lập bằng tiếng Việt.
Nhiệm vụ: xác định nhãn người nói nào (SPEAKER_00, SPEAKER_01...) là "Bác sĩ" và nhãn nào là "Bệnh nhân" dựa vào ngữ cảnh giao tiếp.
Nếu không đủ cơ sở, ghi "Không rõ". Chỉ trả về JSON: {"roles": {"SPEAKER_00": "Bác sĩ", "SPEAKER_01": "Bệnh nhân"}}."""


def build_speaker_role_messages(diarized_text: str) -> list[dict[str, str]]:
    """Tạo messages để LLM nhận diện vai người nói."""
    return [
        {"role": "system", "content": SPEAKER_ROLE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Xác định vai trò của từng nhãn SPEAKER_xx trong đoạn hội thoại sau:\n\n"
                f"{diarized_text}"
            ),
        },
    ]


EXTRACTION_SYSTEM_PROMPT = (
    "Bạn đọc lời thoại khám bệnh đã đánh số dòng và trích thông tin vào JSON. "
    "Chỉ dùng điều có trong lời thoại, không đoán, không chẩn đoán, "
    "không phân loại thể bệnh, không gợi ý điều trị."
)

# Phần chung đặt ngay sau lời thoại — giữ GIỐNG HỆT NHAU trên cả 3 lượt để KV cache ăn trọn tiền tố!
_SHARED_INSTRUCTIONS = """Với mỗi ô: tìm trước các dòng BN (bệnh nhân) trả lời đúng ý đó, ghi tối đa 3–4 số dòng chính vào "dong", rồi mới ghi "value".
Dòng BS (bác sĩ) là câu hỏi. Thứ bác sĩ liệt kê trong câu hỏi KHÔNG phải là dữ kiện, chỉ tính khi bệnh nhân xác nhận.
Không dòng nào nói về ý đó: "dong": [], "value": null (danh sách thì []).
Viết tiếng Việt CÓ DẤU đầy đủ cho các ô chữ tự do."""

_PASS1_INSTRUCTION = """Điền phần HOÀN CẢNH VÀ SẨN PHÙ (nhóm "hoanCanh" và "sanPhu"):
- triggers: yếu tố bệnh nhân nói làm nổi nốt. coxat = cọ xát, gãi; lanh = lạnh; vandong = vận động, ra mồ hôi, tắm nóng; tide = tì đè; nang = nắng; rung = rung; nuoc = chạm nước thường; tiepxuc = chạm một chất. Bệnh nhân nói không chắc hoặc không liên quan thì không ghi.
- mode: tunhien = chỉ tự nổi; kichthich = chỉ nổi khi có yếu tố kích thích; cahai = có lúc do kích thích, có lúc tự nổi; khongro = có nhắc nhưng không rõ.
- sites: dau = đầu, mặt, cổ; than = ngực, bụng, lưng; chitren = tay; chiduoi = đùi, chân; sinhduc = sinh dục; toanthan = toàn thân.
- preg: khong | thai | bu | null (không nhắc thai kỳ/cho con bú thì null).
- size: sẩn lớn nhất. le5 = từ 5 mm trở xuống; gt5 = trên 5 mm.
- dur: một nốt tồn tại bao lâu rồi lặn (<1h | 1-2h | 2-6h | 6-12h | 12-24h | >24h | null).
- time: buổi hay nổi hoặc ngứa nhất (sang | chieu | dem | batky | null). Bệnh nhân không nói buổi nào thì null.
- count: số lượng nốt mỗi đợt (<20 | 20-50 | >50 | null).
- loc, worse: chữ tự do tiếng Việt có dấu (không ghi mã enum).
Ví dụ: "3 BS: Có nổi khi gặp nắng hay rung không? / 4 BN: Không, chỉ khi đeo ba lô nặng, còn lại tự nhiên không nổi." → mode {"dong":[4],"value":"kichthich"}, triggers {"dong":[4],"value":["tide"]}"""

_PASS2_INSTRUCTION = """Điền phần PHÙ MẠCH VÀ THUỐC (nhóm "phuMach" và "dotTruocVaThuoc"):
- angioN: tổng số lần sưng phù ở môi, mí mắt, lưỡi, mặt (cộng các lần lại). Bệnh nhân nói không bị thì 0.
- angioHosp: số lần phù mạch phải đến viện/nhập viện. Không nhắc thì null.
- throatNow: hiện ĐANG khó thở / khó nuốt ("co" | "khong" | null).
- angioLoc: mọi vị trí từng sưng, viết ngắn gọn bằng tiếng Việt có dấu. Không bị hoặc không nhắc thì null.
- prevEp: số đợt tương tự trước đây. Không nhắc thì null.
- course: "lientuc" | "tungdot" | null.
- prevMeds: thuốc đã dùng cho bệnh này: [{"tenThuoc", "lieu", "dungBaoLau", "dapUng"}]. Không nhớ tên thì ghi "không rõ tên" kèm thời gian dùng. Không nhắc thì null."""

_PASS3_INSTRUCTION = """Điền phần TIỀN SỬ (nhóm "tienSuBanThan" và "tienSuGiaDinh"). Giá trị trangThai / fam:
- "co": bệnh nhân nói chắc là có, hoặc bác sĩ từng chẩn đoán.
- "khong": bệnh nhân nói không có.
- "kr": có nhắc nhưng không chắc, không biết, nghi ngờ, chưa được chẩn đoán.
- null: không ai nhắc.
Các ô trong tienSuBanThan (mỗi ô gồm trangThai và ghiRo):
- coDia: hen, viêm mũi dị ứng, viêm da cơ địa. Có một bệnh chắc chắn là "co".
- giap: bệnh tuyến giáp.
- tuMien: bệnh tự miễn của chính bệnh nhân.
- diUng: dị ứng thuốc hoặc thức ăn (ghi rõ tên thuốc/thức ăn nghi ngờ ở ghiRo).
- phanVe: từng bị phản vệ / sốc phản vệ.
- viemNhiem: viêm nhiễm MẠN TÍNH, không tính cảm cúm.
- khac: tiền sử bản thân khác.
Các ô trong tienSuGiaDinh:
- fam: người nhà bị mày đay, tự miễn hoặc cơ địa ("co" | "khong" | "kr" | null).
- famList: [{"ai", "benhGi"}] hoặc null.
Mỗi ô dùng dòng của riêng nó, không dùng chung một dòng cho các bệnh khác nhau trừ khi dòng đó nói về cả các bệnh ấy.
Ví dụ: "7 BN: Em bị chàm từ bé. / 8 BS: Có bệnh tuyến giáp không? / 9 BN: Em chưa đi khám nên không rõ. / 10 BS: Từng phản vệ chưa? / 11 BN: Dạ không." → coDia.trangThai {"dong":[7],"value":"co"}, giap.trangThai {"dong":[9],"value":"kr"}, phanVe.trangThai {"dong":[11],"value":"khong"}, tuMien.trangThai {"dong":[],"value":null}"""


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
            "pass1_hoan_canh_san_phu",
            PASS1_JSON_SCHEMA,
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"{prefix}\n\n{_PASS1_INSTRUCTION}"},
            ],
        ),
        (
            "pass2_phu_mach_dot_thuoc",
            PASS2_JSON_SCHEMA,
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"{prefix}\n\n{_PASS2_INSTRUCTION}"},
            ],
        ),
        (
            "pass3_tien_su",
            PASS3_JSON_SCHEMA,
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"{prefix}\n\n{_PASS3_INSTRUCTION}"},
            ],
        ),
    ]


def build_extraction_messages(numbered_dialogue: str) -> list[dict[str, str]]:
    """Tạo prompt 1 lượt (giữ tương thích ngược nếu cần so sánh với 3 lượt)."""
    prefix = build_shared_dialogue_prefix(numbered_dialogue)
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{prefix}\n\n{_PASS1_INSTRUCTION}\n\n{_PASS2_INSTRUCTION}\n\n{_PASS3_INSTRUCTION}",
        },
    ]

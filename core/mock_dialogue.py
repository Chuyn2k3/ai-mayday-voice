"""Kịch bản hội thoại giả lập 100% hư cấu phục vụ học tập và kiểm thử.

TUYỆT ĐỐI KHÔNG sử dụng dữ liệu bệnh nhân thật.
"""

from __future__ import annotations

MOCK_DIALOGUE_TURNS: list[dict[str, str]] = [
    {
        "speaker": "Bác sĩ",
        "text": "Chào chị, hôm nay chị đi khám vì lý do gì ạ?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Dạ em bị nổi mẩn đỏ ngứa kiểu sẩn phù khoảng hai tháng nay rồi bác sĩ.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Các nốt này tự nhiên nổi lên hay sau khi gặp yếu tố kích thích nào như lạnh, nắng, nước hay cọ xát?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Dạ vừa tự nhiên nổi lên, vừa hay nổi rõ hơn ở chỗ bị cọ xát và tì đè dây áo với thắt lưng ạ.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Mỗi nốt sẩn phù kích thước khoảng bao nhiêu, và một nốt thường tồn tại bao lâu thì lặn?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Nốt thường to trên năm mi li mét, nổi lên khoảng hai đến sáu tiếng là lặn hết không để lại vết.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Nốt hay nổi vào buổi nào trong ngày, mỗi đợt khoảng bao nhiêu nốt và mọc ở đâu?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Hay nổi nhất vào ban đêm, mỗi lần tầm hai mươi đến năm mươi nốt. Chủ yếu ở lưng, bụng và hai cẳng tay ạ.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Có yếu tố nào làm tình trạng ngứa và nổi nốt nặng hơn không chị?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Dạ mỗi khi trời nóng hoặc mặc đồ chật là thấy nặng hơn rõ rệt.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Chị đã từng bị sưng môi, sưng mí mắt hay phù mạch bao giờ chưa? Hiện tại có thấy khó thở hay khó nuốt không?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Em từng bị sưng môi trên hai lần trước đây. Hiện tại thì em không khó thở và không khó nuốt ạ.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Trước đợt này chị từng bị tương tự mấy đợt rồi, và đợt này diễn tiến liên tục hay từng đợt?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Trước đây em có bị một đợt rồi ạ. Đợt này thì nổi liên tục ngày nào cũng có.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Chị đã dùng thuốc gì cho đợt này, liều ra sao và thấy đỡ không?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Em có uống Cetirizine mười mi li gam trong hai tuần nhưng ít đỡ. Sau đó đổi sang Fexofenadine một trăm tám mươi mi li gam được một tuần thì thấy đỡ khoảng một nửa.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Về tiền sử bản thân, chị có bị hen, viêm mũi dị ứng, viêm da cơ địa, bệnh tự miễn, dị ứng thuốc hay sốc phản vệ không?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Em bị viêm mũi dị ứng từ nhỏ. Trước đi khám có nghe bác sĩ nghi ngờ bệnh tự miễn nhưng chưa được chẩn đoán chắc chắn. Em không có tiền sử dị ứng thuốc hay phản vệ. Còn viêm dạ dày thì em không rõ vì chưa từng nội soi.",
    },
    {
        "speaker": "Bác sĩ",
        "text": "Trong gia đình có ai mắc bệnh tương tự hoặc bệnh cơ địa dị ứng không chị?",
    },
    {
        "speaker": "Bệnh nhân",
        "text": "Dạ có mẹ em bị hen phế quản ạ.",
    },
]


def get_mock_dialogue_text() -> str:
    """Trả về đoạn hội thoại giả lập dạng văn bản để kiểm thử nhanh không cần audio."""
    return "\n".join(f"{turn['speaker']}: {turn['text']}" for turn in MOCK_DIALOGUE_TURNS)

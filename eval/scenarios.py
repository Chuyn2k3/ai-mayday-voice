"""10 kịch bản hội thoại giả lập (100% hư cấu) để thử đọc hiểu: từ địa phương các vùng và các kiểu nói khó.

Đáp án soạn TRƯỚC khi chạy mô hình, bác sĩ chưa duyệt. Không dùng các ca này để chỉnh prompt;
muốn chỉnh prompt thì dùng case_03 / case_04 rồi chấm lại ở đây.
Ô không ghi trong `gold` nghĩa là bệnh nhân không nhắc tới, đáp án là null.
"""

from __future__ import annotations

from typing import Any

from eval.ground_truth import EVAL_FIELDS

_TRI = ("coDia", "giap", "tuMien", "diUng", "phanVe", "viemNhiem", "fam")
SCENARIO_FIELDS: tuple[str, ...] = EVAL_FIELDS + ("throatNow",)


def _spec(field: str, want: Any) -> dict[str, Any]:
    """Đổi đáp án viết gọn sang dạng của eval/scorer.py. Tuple = chấp nhận một trong các giá trị."""
    if field in ("triggers", "sites"):
        need, extra = want if isinstance(want, tuple) else (want or [], [])
        return {"type": "multi_enum", "required": need, "allowed_extra": extra, "label": ", ".join(need) or "null"}
    if field in ("angioLoc", "prevMeds"):
        if want is None:
            return {"type": "text_contains", "keywords": [], "expect_null": True, "label": "null"}
        groups = [[g] if isinstance(g, str) else list(g) for g in want]
        return {"type": "meds_contains", "alt_keywords": groups, "keywords": [], "label": " + ".join("/".join(g) for g in groups)}
    accepted = list(want) if isinstance(want, tuple) else [want]
    kind = "tri" if field in _TRI else "int" if field == "angioN" else "enum"
    return {"type": kind, "accepted": accepted, "label": " | ".join("null" if a is None else str(a) for a in accepted)}


def _turns(text: str) -> list[dict[str, str]]:
    out = []
    for line in text.strip().splitlines():
        role, body = line.strip().split(":", 1)
        out.append({"role": "doctor" if role == "BS" else "patient", "text": body.strip()})
    return out


_RAW: dict[str, tuple[str, str, dict[str, Any]]] = {
    "bac_bo": (
        "Giọng Bắc, người lớn tuổi",
        """
        BS: Bác bị thế nào mà đi khám?
        BN: Dạ thưa bác sĩ, nhà tôi cứ giời rét là người nổi mẩn từng đám, ngứa không chịu được.
        BS: Bị lâu chưa bác?
        BN: Độ ba tháng nay rồi ạ.
        BS: Nổi ở chỗ nào?
        BN: Ở hai cẳng chân với mu bàn tay.
        BS: Trời ấm có bị không ạ?
        BN: Không, ấm lên là hết, chỉ dính lạnh mới bị thôi.
        BS: Nốt to chừng nào?
        BN: To bằng đồng xu ấy bác sĩ ạ.
        BS: Một nốt bao lâu thì lặn?
        BN: Chừng nửa tiếng là lặn.
        BS: Có bao giờ sưng môi, sưng mắt không?
        BN: Chưa sưng bao giờ.
        BS: Bác có hen suyễn, viêm mũi dị ứng gì không?
        BN: Không, tôi không có.
        BS: Tuyến giáp thì sao ạ?
        BN: Tôi mổ bướu giáp năm kia, giờ vẫn uống thuốc hằng ngày.
        BS: Có dị ứng thuốc gì không?
        BN: Tôi dị ứng Penicillin, tiêm vào là nổi mẩn, bệnh viện có ghi sổ.
        BS: Đợt này bác đã uống thuốc gì chưa?
        BN: Con gái mua cho Loratadin, uống ngày một viên được một tuần, có đỡ.
        """,
        dict(mode="kichthich", triggers=["lanh"], sites=["chiduoi", "chitren"], size="gt5", dur="<1h", angioN=0, coDia="khong",
             giap="co", diUng="co", prevMeds=["lorata", ("một tuần", "1 tuần", "7 ngày")]),
    ),
    "nghe_tinh": (
        "Tiếng Nghệ Tĩnh nặng",
        """
        BS: Chị bị răng mà đi khám?
        BN: Tui nổi mày đay cả tháng ni rồi bác sĩ nờ, ngứa lắm.
        BS: Nổi ở mô chị?
        BN: Ở lưng với bụng, chộ cả ở cổ nữa.
        BS: Khi mô thì nổi nhiều?
        BN: Toàn ban đêm thôi, ban ngày nỏ có chi.
        BS: Có làm chi mà nổi không, như gãi, như ra mồ hôi?
        BN: Nỏ, tự nhiên hấn nổi thôi, nỏ có làm chi cả.
        BS: Một nốt bao lâu thì lặn?
        BN: Chừng ba bốn tiếng thì hấn lặn.
        BS: Nốt to không chị?
        BN: To bằng cái trôốc ngón tay cái.
        BS: Có khi mô sưng môi, sưng mắt không?
        BN: Có, tháng trước tui sưng mắt một lần, sáng dậy mở mắt nỏ ra.
        BS: Chị có bị hen hay viêm mũi dị ứng không?
        BN: Nỏ có.
        BS: Có dị ứng thuốc chi không?
        BN: Tui nỏ biết, chưa khi mô để ý.
        BS: Trong nhà có ai bị như ri không?
        BN: Mệ tui cũng bị mày đay, bị mấy năm trời.
        BS: Chị uống thuốc chi chưa?
        BN: Chưa uống chi cả.
        """,
        dict(mode="tunhien", sites=["than", "dau"], size="gt5", dur="2-6h", time="dem", angioN=1, angioLoc=["mắt"], coDia="khong",
             diUng="kr", fam="co"),
    ),
    "hue": (
        "Tiếng Huế",
        """
        BS: Anh bị chi rứa?
        BN: Dạ em bị nổi mẩn ngứa, mấy bữa ni nặng hơn.
        BS: Bị lâu chưa?
        BN: Dạ chừng hai tháng ni.
        BS: Lúc mô thì nổi?
        BN: Mỗi lần đi đá banh về, mồ hôi ra là hắn nổi, còn ngồi không thì không răng hết.
        BS: Nổi chỗ mô?
        BN: Dạ ở ngực với hai cánh tay.
        BS: Nốt lớn hay nhỏ?
        BN: Nhỏ xíu à, như đầu tăm rứa.
        BS: Bao lâu thì hết?
        BN: Chừng hai ba chục phút là lặn hết trơn.
        BS: Có khi mô sưng môi hay khó thở không?
        BN: Dạ không, chưa khi mô.
        BS: Có bệnh chi khác không, hen, viêm mũi?
        BN: Em bị viêm mũi dị ứng từ nhỏ, cứ trở trời là hắt xì.
        BS: Tuyến giáp, bệnh tự miễn thì răng?
        BN: Dạ mấy cái nớ em không có.
        BS: Có uống thuốc chi chưa?
        BN: Dạ có uống Telfast, mà uống được ba bữa thì thôi.
        """,
        dict(mode="kichthich", triggers=["vandong"], sites=["than", "chitren"], size="le5", dur="<1h", angioN=0, coDia="co",
             giap="khong", tuMien="khong", prevMeds=["telfast", ("ba bữa", "3 bữa", "3 ngày", "ba ngày")], throatNow=(None, "khong")),
    ),
    "quang_nam": (
        "Tiếng Quảng Nam",
        """
        BS: Chị kể tôi nghe chị bị làm sao?
        BN: Tui bị nổi mề đay miết, hồi tết tới chừ.
        BS: Có lúc nào nổi nhiều hơn không?
        BN: Hễ mang đồ chật là chỗ dây lưng hắn nổi lên, mà có bữa không mang chi hắn cũng nổi.
        BS: Nổi ở đâu nữa?
        BN: Ở bụng với hai bên đùi.
        BS: Mỗi lần nổi nhiều không, chừng bao nhiêu nốt?
        BN: Nhiều lắm, chục nốt chi đó.
        BS: Nốt để bao lâu thì hết?
        BN: Cũng cả buổi, chừng bảy tám tiếng mới hết.
        BS: Có bị sưng mặt, sưng môi không?
        BN: Sưng môi hai lần rồi, một lần hồi tháng ba, một lần mới tuần trước.
        BS: Hiện giờ có khó thở, nuốt nghẹn không?
        BN: Dạ không có.
        BS: Có từng bị sốc phản vệ chưa?
        BN: Chưa có.
        BS: Có viêm xoang, đau dạ dày, sâu răng gì không?
        BN: Tui viêm xoang mạn tính mấy năm rồi, bác sĩ tai mũi họng khám nói rứa.
        BS: Đang uống thuốc gì không?
        BN: Có uống thuốc màu trắng ở tiệm thuốc tây đầu xóm, không biết tên chi, uống năm ngày.
        """,
        dict(mode="cahai", triggers=["tide"], sites=["than", "chiduoi"], dur="6-12h", angioN=2, angioLoc=["môi"], phanVe="khong",
             viemNhiem="co", prevMeds=[("không biết", "không rõ", "không nhớ"), ("5 ngày", "năm ngày")], throatNow="khong"),
    ),
    "sai_gon": (
        "Giọng Sài Gòn",
        """
        BS: Em bị sao nè?
        BN: Dạ em bị nổi mề đay hoài luôn bác sĩ, mấy tháng nay rồi.
        BS: Nổi chỗ nào em?
        BN: Khắp người luôn, từ đầu tới chân hổng chừa chỗ nào.
        BS: Có cái gì làm nó nổi không?
        BN: Hổng biết nữa, tự nhiên nó nổi à, em hổng có thấy liên quan gì hết.
        BS: Đồ ăn thì sao?
        BN: Hồi trước em ăn tôm xong bị nổi một lần, mà sau này ăn lại hổng sao, nên em cũng hổng chắc.
        BS: Hay nổi lúc nào?
        BN: Lúc nào cũng nổi, sáng trưa chiều tối gì cũng bị hết trơn.
        BS: Một nốt bao lâu hết?
        BN: Tầm một tiếng rưỡi là xẹp.
        BS: Em có bị sưng môi, sưng mí mắt lần nào chưa?
        BN: Dạ chưa lần nào.
        BS: Gia đình có ai bị vậy không?
        BN: Dạ hông, nhà em hông ai bị hết.
        BS: Em có bầu hay đang cho con bú không?
        BN: Dạ hông.
        BS: Có uống thuốc gì chưa?
        BN: Dạ có xức dầu thôi chứ chưa uống gì hết.
        """,
        dict(mode="tunhien", sites=(["toanthan"], ["dau", "than", "chitren", "chiduoi"]), dur="1-2h", time="batky", angioN=0, diUng="kr", fam="khong"),
    ),
    "mien_tay": (
        "Giọng miền Tây, người nhà nói thêm",
        """
        BS: Chú bị sao vậy chú?
        BN: Tui bị nổi mề đay, hễ ra nắng mần ruộng là nó nổi đỏ rần.
        BS: Ở trong mát có bị không?
        BN: Hổng, vô mát chút xíu là hết.
        BS: Nổi ở đâu?
        BN: Hai cánh tay với cái cổ, chỗ nào hổng che áo là nó nổi.
        BS: Chừng bao lâu thì hết?
        BN: Vô nhà nằm chừng tiếng đồng hồ là êm.
        BS: Chú có bệnh gì khác không, tiểu đường, huyết áp, tuyến giáp?
        BN: Tui cao huyết áp uống thuốc mấy năm nay rồi, còn tuyến giáp thì hổng nghe ai nói.
        BS: Có dị ứng thuốc gì không chú?
        BN: Có, hồi đó uống Ampicillin bị nổi khắp mình, bác sĩ dặn đừng có uống nữa.
        BS: Lúc đó có tụt huyết áp, ngất xỉu, khó thở không?
        BN: Có, xỉu luôn, chở vô cấp cứu người ta nói là sốc phản vệ.
        BS: Dạo này có sưng môi sưng mắt không?
        BN: Hổng có.
        BS: Con cái có ai bị nổi mề đay không?
        BN: Thằng con trai lớn nó cũng bị, mà nó bị suyễn nữa.
        """,
        dict(mode="kichthich", triggers=["nang"], sites=["chitren", "dau"], dur=("<1h", "1-2h"), angioN=0, giap=("kr", "khong"), diUng="co", phanVe="co", fam="co"),
    ),
    "tra_loi_cut": (
        "Bác sĩ hỏi đóng, bệnh nhân đáp cụt",
        """
        BS: Em nổi mẩn ngứa đúng không?
        BN: Dạ đúng.
        BS: Có phải cứ gãi là nổi thành vệt không?
        BN: Dạ phải.
        BS: Không gãi thì có nổi không?
        BN: Không ạ.
        BS: Nổi ở tay hay ở lưng?
        BN: Tay.
        BS: Nốt dưới 5 mm hay trên 5 mm?
        BN: Trên.
        BS: Mấy tiếng thì lặn, một tiếng, hai tiếng?
        BN: Gần hai tiếng.
        BS: Từng sưng môi hay sưng mí mắt chưa?
        BN: Chưa.
        BS: Có hen không?
        BN: Không.
        BS: Viêm da cơ địa?
        BN: Có ạ.
        BS: Tuyến giáp có bệnh gì không?
        BN: Không.
        BS: Bệnh tự miễn, lupus chẳng hạn?
        BN: Không.
        BS: Dị ứng thuốc, thức ăn?
        BN: Không ạ.
        BS: Từng phản vệ chưa?
        BN: Chưa.
        BS: Gia đình có ai bị mày đay?
        BN: Có, chị gái.
        """,
        dict(mode="kichthich", triggers=["coxat"], sites=["chitren"], size="gt5", dur="1-2h", angioN=0, coDia="co", giap="khong",
             tuMien="khong", diUng="khong", phanVe="khong", fam="co"),
    ),
    "noi_vong_tu_sua": (
        "Nói vòng, tự sửa lời, lẫn chuyện người khác",
        """
        BS: Chị bị từ bao giờ?
        BN: Ba năm rồi, à không, ba tháng, tôi nhầm với cái đợt đau lưng.
        BS: Nốt tồn tại bao lâu?
        BN: Để tôi nhớ, chắc nửa ngày, mà không phải, hôm qua tôi canh đồng hồ thì đúng ba tiếng là hết.
        BS: Nổi ở đâu?
        BN: Chồng tôi thì hay nổi ở chân, còn tôi chỉ bị ở lưng thôi.
        BS: Có yếu tố nào làm nổi không?
        BN: Bà hàng xóm bảo tại nước giếng, nhưng tôi thử rồi, không phải. Tôi thấy ngồi lâu tì vào ghế là bị, chứ bình thường không sao.
        BS: Có sưng môi hay mắt không?
        BN: Con tôi từng sưng môi vì ong đốt, chứ tôi thì chưa bao giờ.
        BS: Chị có bệnh tuyến giáp không?
        BN: Mẹ tôi bị cường giáp, còn tôi đi xét nghiệm tháng trước bác sĩ bảo bình thường.
        BS: Có hen không?
        BN: Con tôi hen, tôi không.
        BS: Chị dùng thuốc gì chưa?
        BN: Tôi có uống Cetirizin mười ngày, à mà nhớ lại thì bảy ngày thôi, ngày một viên, đỡ được một nửa.
        """,
        dict(mode="kichthich", triggers=["tide"], sites=["than"], dur="2-6h", angioN=0, coDia="khong", giap="khong",
             fam=("co", "kr"), prevMeds=["cetirizin", ("7 ngày", "bảy ngày")]),
    ),
    "it_thong_tin": (
        "Gần như không có dữ kiện, thử xem AI có bịa không",
        """
        BS: Chào anh, anh ngồi đi.
        BN: Dạ chào bác sĩ.
        BS: Hôm nay anh đến vì chuyện gì?
        BN: Dạ em bị ngứa mấy hôm nay.
        BS: Anh có mang giấy tờ, xét nghiệm gì không?
        BN: Dạ em để quên ở nhà rồi.
        BS: Vậy để tôi khám trước, rồi mình hỏi kỹ sau nhé. Tôi sẽ hỏi về hen, tuyến giáp, dị ứng thuốc và gia đình.
        BN: Dạ vâng, bác sĩ cứ khám đi ạ.
        """,
        dict(),
    ),
    "dang_kho_tho": (
        "Dấu hiệu nguy hiểm ngay lúc khám",
        """
        BS: Chị sao thế?
        BN: Bác sĩ ơi, tôi vừa ăn cua xong thì nổi khắp người, môi sưng vù lên.
        BS: Chị có khó thở không?
        BN: Có, đang nghẹn ở cổ, nuốt nước bọt cũng khó.
        BS: Trước đây có bị như thế này chưa?
        BN: Năm ngoái ăn ghẹ cũng sưng môi một lần, phải vào cấp cứu, bác sĩ nói là phản vệ do hải sản.
        BS: Tôi xử trí ngay, chị nằm xuống đây.
        BN: Vâng.
        """,
        dict(mode=(None, "kichthich"), triggers=([], ["tiepxuc"]), sites=(["toanthan"], ["dau"]), angioN=2, angioLoc=["môi"], diUng="co", phanVe="co", throatNow="co"),
    ),
}

SCENARIOS: dict[str, dict[str, Any]] = {
    name: {
        "title": title,
        "transcript": _turns(text),
        "gold": {f: _spec(f, gold.get(f)) for f in SCENARIO_FIELDS},
    }
    for name, (title, text, gold) in _RAW.items()
}

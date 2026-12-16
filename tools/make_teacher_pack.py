#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gom tài liệu báo cáo thầy vào thư mục bao_cao_thay/:
  1_TOM_TAT.pdf          2 trang, đưa thầy xem
  du_phong/              báo cáo chi tiết + giải thích loss (chép từ docs/)
Chạy: python tools/make_teacher_pack.py   (cần reportlab; dựng lại docs/*.pdf trước nếu vừa sửa)."""
import os
import shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_HERE, "make_overview_pdf.py"), encoding="utf-8").read().split("\nstory = []")[0])
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String

ROOT = os.path.dirname(_HERE)
DIR = os.path.join(ROOT, "bao_cao_thay")
os.makedirs(os.path.join(DIR, "du_phong"), exist_ok=True)

# Chữ to hơn bản chi tiết để dễ đọc khi đưa thầy xem
for k, fs, ld in (("p", 11.5, 16.5), ("bul", 11.5, 16.5), ("box", 11.5, 16.5), ("cell", 10.5, 14), ("cellb", 10.5, 14),
                  ("small", 9.5, 13), ("h1", 15, 20), ("h2", 12.5, 17)):
    S[k].fontSize, S[k].leading = fs, ld
S["bul"].spaceAfter = 5
MINE = colors.HexColor("#d6e4f7")


def build(name, title, story):
    def foot(canvas, doc):
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · 16/12/2026")
        canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
        canvas.restoreState()
    path = os.path.join(DIR, name)
    SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                      title=title, author="S2ST").build(story, onFirstPage=foot, onLaterPages=foot)
    print("✓", path)


def pipeline():
    """Sơ đồ 5 khối nối tiếp; khối tự train tô xanh."""
    W, H, w, h, gap = 174 * mm, 34 * mm, 29 * mm, 17 * mm, 7.2 * mm
    d = Drawing(W, H)
    blocks = [("PhoWhisper", "nghe, ra chữ Việt", False), ("NLLB / VinAI", "dịch sang chữ Anh", False),
              ("Bridge", "chữ → âm, nhịp", True), ("CFM", "tạo phổ âm thanh", True), ("Vocos", "phổ → tiếng Anh", False)]
    y = 11 * mm
    for i, (a, b, mine) in enumerate(blocks):
        x = i * (w + gap)
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=MINE if mine else SOFT, strokeColor=ACC if mine else LINE,
                   strokeWidth=1.4 if mine else 0.7))
        d.add(String(x + w / 2, y + 10 * mm, a, fontName="BodyB", fontSize=10.5, textAnchor="middle", fillColor=INK))
        d.add(String(x + w / 2, y + 4.5 * mm, b, fontName="Body", fontSize=8, textAnchor="middle", fillColor=INK))
        if i < 4:
            x1, ym = x + w + 1, y + h / 2
            d.add(Line(x1, ym, x1 + gap - 6, ym, strokeColor=INK, strokeWidth=1))
            d.add(Polygon([x1 + gap - 6, ym + 2.5, x1 + gap - 6, ym - 2.5, x1 + gap - 2, ym], fillColor=INK, strokeColor=INK))
    x0 = 2 * (w + gap)
    d.add(String(x0 + w + gap / 2, 5 * mm, "Phần em tự train: khoảng 41 triệu tham số", fontName="BodyB", fontSize=10,
                 textAnchor="middle", fillColor=ACC))
    d.add(String(0, 5 * mm, "Ô xám: mô hình có sẵn, đóng băng", fontName="Body", fontSize=9, fillColor=MUTED))
    return d


# ============================================================ 1. TÓM TẮT
st = [P("Dịch nói Việt → Anh bằng flow matching", "title"),
      P("Nghe một câu tiếng Việt, nói lại bằng tiếng Anh, cố giữ giọng người nói.", "sub"),
      boxed(P("<b>Kết quả chính:</b> hệ chạy được từ đầu đến cuối. Với khối dịch mạnh, điểm ASR-BLEU là <b>26.8</b>, gần bằng "
              "SeamlessM4T-v2 của Meta (26.9). Điểm yếu lớn nhất là <b>giọng chưa tự nhiên</b>.", "box"), GOOD),
      P("1. Hệ hoạt động thế nào", "h1"), pipeline(),
      P("Flow matching nằm ở khối <b>CFM</b>: bắt đầu từ nhiễu, khử dần qua 32 bước để ra phổ âm thanh tiếng Anh."),
      P("2. Kết quả trên 350 câu FLEURS test", "h1"),
      table([["", "Đúng nội dung (ASR-BLEU)", "Giống giọng (SECS)", "Tự nhiên (UTMOS)", "Thời gian xử lý (RTF)"],
             ["<b>Cùng khối dịch nhẹ</b>", "", "", "", ""],
             ["XTTS-v2", "<b>24.1</b>", "0.85", "<b>3.43</b>", "0.21"],
             ["<b>Hệ của em</b>", "22.3", "0.69", "1.28", "<b>0.06</b>"],
             ["F5-TTS *", "20.7", "<b>0.88</b>", "3.05", "0.32"],
             ["<b>Hệ mạnh</b>", "", "", "", ""],
             ["Ghép nối mạnh + XTTS", "<b>29.5</b>", "<b>0.86</b>", "3.42", "0.25"],
             ["SeamlessM4T-v2", "26.9", "0.73", "<b>3.92</b>", "0.11"],
             ["<b>Hệ của em, dịch mạnh</b>", "26.8", "0.69", "1.28", "<b>0.10</b>"]],
            [50, 36, 29, 29, 30], shade=[(1, SOFT), (3, MINE), (5, SOFT), (8, MINE)]),
      Spacer(1, 4),
      P("Ba cột đầu càng cao càng tốt; RTF càng thấp càng nhanh. Hệ của em chạy 3 lần lấy trung bình. "
        "* F5-TTS tạo audio hỏng ở 47/350 câu, các câu này tính 0 điểm.", "small"),
      PageBreak(),
      P("3. Em rút ra được gì", "h1")]
st += B(["<b>Flow matching nhỏ vẫn nói rõ chữ.</b> CFM khoảng 20 triệu tham số. Chỉ giảm nhiễu lúc tạo giọng "
         "(nhiệt độ 1.0 → 0.667), điểm toàn hệ tăng từ 10.95 lên 17.08, không train lại (đo trên 50 câu).",
         "<b>Đổi khối dịch không cần train lại khối giọng.</b> Từ khối nhẹ sang khối mạnh: 22.3 → 26.8.",
         "<b>Dịch trực tiếp với ít dữ liệu không học được.</b> Khoảng 3 nghìn cặp câu cho ASR-BLEU bằng 0, "
         "nên em dùng khối dịch có sẵn."])
st += [P("4. Hạn chế", "h1")]
st += B(["<b>Giọng chưa tự nhiên:</b> UTMOS 1.28, trong khi audio thật 2.52. Em chưa xác định được lỗi ở khối nào.",
         "<b>Giữ giọng kém hơn XTTS:</b> 0.69 so với 0.85.",
         "<b>Nhỏ là nói phần tự train.</b> Cả hệ vẫn dùng các mô hình có sẵn, tổng từ khoảng 0.9 tỷ tham số.",
         "<b>Chưa nhận phương pháp mới.</b> Flow matching để tạo giọng trong S2ST đã có (Dub-S2ST, 2025)."])
st += [P("5. Đang thử: để flow matching làm luôn phần dịch", "h1"),
       P("Audio Việt → <b>flow matching</b> → vector nghĩa tiếng Anh → chữ Anh → khối giọng hiện có."),
       P("Công trình gần nhất em tìm được là ELF-S2T (2026), chỉ ra chữ. Code đã xong, <b>chưa có kết quả</b>. "
         "Mốc phải vượt là 18.3 BLEU văn bản (bộ chuyển đổi hiện tại); dùng chữ Việt ở giữa đạt 24.2."),
       P("6. Em xin ý kiến thầy", "h1"),
       boxed(P("<b>1.</b> Hệ có bước chữ ở giữa có được chấp nhận không, hay bắt buộc dịch trực tiếp?<br/>"
               "<b>2.</b> Luận văn theo hướng <b>phân tích vai trò của flow matching khi ít dữ liệu</b>, không nhận phương pháp "
               "mới, có đạt yêu cầu không?<br/>"
               "<b>3.</b> Nên ưu tiên sửa <b>độ tự nhiên của giọng</b>, hay thử tiếp <b>dịch bằng flow matching</b>?", "box"), WARN)]
build("1_TOM_TAT.pdf", "Tóm tắt S2ST Việt–Anh", st)

# ============================================================ 2. DỰ PHÒNG
for a, b in (("BAO_CAO_THAY.pdf", "BAO_CAO_CHI_TIET.pdf"), ("GIAI_THICH_LOSS.pdf", "GIAI_THICH_LOSS.pdf")):
    shutil.copyfile(os.path.join(ROOT, "docs", a), os.path.join(DIR, "du_phong", b))
    print("✓", os.path.join(DIR, "du_phong", b))

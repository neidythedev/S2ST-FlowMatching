#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh docs/BAO_CAO_THAY.pdf — bản báo cáo NGẮN cho thầy: hệ hiện tại, cơ chế đang tốt nhất, kết quả, câu hỏi.
Chỉ trạng thái mới nhất (không kể quá trình). Dùng chung font/kiểu với make_overview_pdf.py.
Chạy: python tools/make_report_pdf.py   (cần reportlab)."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
# Lấy phần khai báo font / kiểu / hàm tiện ích của make_overview_pdf.py (trước khi nó dựng nội dung)
exec(open(os.path.join(_HERE, "make_overview_pdf.py"), encoding="utf-8").read().split("\nstory = []")[0])

OUT = os.path.join(os.path.dirname(_HERE), "docs", "BAO_CAO_THAY.pdf")


def footer(canvas, doc):   # noqa: F811 — chân trang riêng cho bản báo cáo
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Báo cáo tiến độ · số liệu đến 07/12/2026")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


story = [P("Báo cáo tiến độ: S2ST Việt → Anh", "title"),
         P("Hệ hiện tại, cơ chế đang tốt nhất, kết quả so với các hệ khác, và các câu hỏi cần thầy định hướng. "
           "Mọi số liệu: 50 câu FLEURS test, cùng cách đo cho mọi hệ.", "sub")]

# ---------------------------------------------------------------- 1
story.append(P("1. Tóm tắt", "h1"))
story.append(boxed(P(
    "<b>Hệ đề xuất:</b> dịch nói Việt → Anh, giữ giọng người nói. Phần nhận dạng và dịch dùng mô hình pretrain đóng băng; "
    "phần <b>tự thiết kế và tự train</b> là khối sinh tiếng nói <b>S2A (Semantic-to-Acoustic)</b> ~41M tham số: "
    "Bridge biến biểu diễn ngữ nghĩa câu Anh thành điều kiện âm học theo thời gian, CFM (flow matching) sinh phổ Mel.<br/><br/>"
    "<b>Kết quả:</b> với khối dịch mạnh, hệ đạt <b>ASR-BLEU 22.41</b> (Seamless 25.28, cascade mạnh nhất 26.77), "
    "<b>nhanh nhất</b> (RTF 0.10 so với 0.13–0.22), khối sinh tiếng nói nhỏ hơn XTTS ~10 lần. "
    "Đổi khối dịch <b>không cần train lại</b> S2A.", "box"), GOOD))

# ---------------------------------------------------------------- 2
story.append(P("2. Kiến trúc hiện tại", "h1"))
story.append(code(
    "audio Việt 16 kHz\n"
    "   │\n"
    "   ├─► [ASR Việt]  PhoWhisper-small / -large ──► lời chép Việt                          (đóng băng)\n"
    "   │                                              │\n"
    "   │                         [Dịch máy]  NLLB-600M hoặc VinAI-Translate ──► câu Anh    (đóng băng)\n"
    "   │                                              │\n"
    "   │          [Mã hóa ngữ nghĩa]  NLLB decoder chạy ép trên câu Anh ──► vector 1024 chiều / token\n"
    "   │                                              │  tách theo KÝ TỰ (+ đơn vị lặng đầu/cuối)\n"
    "   │                                              ▼\n"
    "   │     ┌──────────── S2A (tự train, ~41M) ──────────────────────────────────────────┐\n"
    "   │     │ BRIDGE: Transformer trên ký tự → μ → đoán thời lượng mỗi ký tự (theo giọng) │\n"
    "   │     │         → kéo dài theo frame → làm mượt → điều kiện c [512 × T]              │\n"
    "   │     │ CFM:    nhiễu (σ = 0.667) ──ODE 32 bước──► phổ Mel 100 kênh                  │\n"
    "   └─► vector giọng 192 chiều (từ audio Việt) ───────────────────────────────────────┘\n"
    "                                                  │\n"
    "                                    [Vocoder] Vocos ──► audio Anh 24 kHz              (đóng băng)"))
story.append(table([
    ["Khối", "Mô hình", "Tham số", "Trạng thái", "Vai trò"],
    ["ASR Việt", "PhoWhisper-small (hoặc -large)", "240M (1.5B)", "đóng băng", "Chép lời tiếng Việt; encoder còn tạo vector giọng"],
    ["Dịch máy", "NLLB-200-600M (hoặc VinAI-Translate)", "600M", "đóng băng", "Dịch lời chép sang câu Anh"],
    ["Mã hóa ngữ nghĩa", "NLLB decoder, chạy ép trên câu Anh", "(dùng chung)", "đóng băng", "Nghĩa theo ngữ cảnh của từng token câu Anh"],
    ["<b>Bridge</b>", "MASBridge (tự thiết kế)", "<b>20.4M</b>", "<b>train Stage 2</b>", "Nói gì, lúc nào, kéo dài bao lâu → điều kiện c"],
    ["<b>CFM</b>", "Flow matching decoder (tự thiết kế)", "<b>20.5M</b>", "<b>train Stage 1</b>", "Từ c và giọng sinh phổ Mel tiếng Anh"],
    ["Căn chỉnh (chỉ lúc train)", "wav2vec2-base-960h", "95M", "đóng băng", "Thời lượng thật từng ký tự trong audio Anh → nhãn cho Bridge"],
    ["Vocoder", "Vocos", "13M", "đóng băng", "Mel → sóng âm"],
], [27, 45, 18, 22, 62], shade=[(4, GOOD), (5, GOOD)]))

# ---------------------------------------------------------------- 3
story.append(P("3. Cơ chế hoạt động", "h1"))
story.append(P("Huấn luyện hai giai đoạn", "h2"))
story.append(table([
    ["Giai đoạn", "Train gì", "Học thế nào", "Dữ liệu"],
    ["<b>Stage 1</b>", "CFM",
     "Điều kiện c* lấy từ chính audio Anh (encoder PhoWhisper → cond_proj). CFM học đi từ nhiễu tới Mel thật: "
     "L = MSE(v<sub>θ</sub>(x<sub>t</sub>, t, c*, giọng), x<sub>1</sub> − x<sub>0</sub>)", "FLEURS tiếng Anh (~7.5 giờ)"],
    ["<b>Stage 2</b>", "Bridge (CFM đóng băng)",
     "Bridge phải tạo ra c giống c* chỉ từ văn bản: L = L<sub>CFM</sub> (qua CFM đóng băng) + L1(c, c*) + 2 loss prior "
     "+ 0.1·L<sub>dur</sub> (thời lượng từ forced alignment wav2vec2)", "FLEURS Việt–Anh (~2.9k cặp)"],
], [20, 28, 92, 34]))
story.append(P("Ba lựa chọn then chốt làm hệ chạy tốt", "h2"))
story += B([
    "<b>Đọc ngữ nghĩa từ mô hình dịch, không học dịch từ đầu.</b> Bridge nhận trạng thái ẩn của NLLB thay vì tự học dịch "
    "từ ~3 nghìn cặp câu. Bản dịch trực tiếp (audio Việt → Bridge) với lượng dữ liệu này không học được (ASR-BLEU 0).",
    "<b>Đơn vị ký tự + thời lượng từ forced alignment.</b> Mỗi ký tự biết chính xác chiếm bao nhiêu frame trong audio Anh thật "
    "(wav2vec2, chỉ lúc train). Lúc dùng, Bridge tự đoán thời lượng theo giọng người nói. Thay thế cho MAS tự học (thất bại "
    "trên dữ liệu nhiều giọng).",
    "<b>Lấy mẫu CFM với nhiệt độ 0.667.</b> Lúc sinh, nhiễu khởi tạo được thu nhỏ (σ = 0.667 thay vì 1, như Grad-TTS / "
    "Matcha-TTS) → CFM sinh cách đọc điển hình, rõ chữ. Không cần train lại; tăng hệ từ <b>10.95 lên 17.08</b> "
    "(cùng khối dịch). Đo trần khâu tiếng nói (điều kiện lấy từ audio thật): CFM giữ được <b>90%</b> độ rõ chữ của audio gốc "
    "(trước đó 61%).",
])

# ---------------------------------------------------------------- 4
story.append(P("4. Kết quả (50 câu FLEURS test)", "h1"))
story.append(table([
    ["Hệ", "ASR + dịch", "S2TT", "ASR-BLEU", "Giữ lại", "SECS", "RTF"],
    ["Cascade mạnh: XTTS-v2", "PhoWhisper-large + VinAI", "27.61", "<b>26.77</b>", "97%", "0.85", "~0.22"],
    ["SeamlessM4T-v2 (2.3B)", "một mô hình", "25.2", "25.28", "100%", "0.74", "0.13"],
    ["<b>Hệ đề xuất, khối dịch mạnh</b>", "PhoWhisper-large + VinAI", "27.61", "<b>22.41</b>", "81%", "0.68", "<b>0.10</b>"],
    ["XTTS-v2, cùng khối dịch nhẹ", "PhoWhisper-small + NLLB", "19.73", "19.69", "~100%", "0.86", "0.21"],
    ["F5-TTS, cùng khối dịch nhẹ", "PhoWhisper-small + NLLB", "19.73", "18.41", "93%", "0.88", "0.26"],
    ["<b>Hệ đề xuất, khối dịch nhẹ</b>", "PhoWhisper-small + NLLB", "19.73", "<b>17.08</b>", "87%", "0.67", "<b>0.066</b>"],
], [46, 44, 15, 19, 16, 17, 17], shade=[(3, GOOD), (6, GOOD)]))
story.append(P("S2TT = BLEU câu dịch (văn bản). ASR-BLEU = Whisper nghe lại audio sinh ra rồi chấm. Giữ lại = ASR-BLEU / S2TT. "
               "SECS = độ giống giọng nguồn. RTF = thời gian xử lý / độ dài audio.", "small"))
story += B([
    "<b>Cùng câu dịch</b> với cascade mạnh (S2TT 27.61): hệ kém 4.4 BLEU, nhanh hơn ~2 lần. Theo từng khâu (khối dịch nhẹ): "
    "Bridge làm mất ~3%, CFM ~10% → khoảng cách với XTTS nằm chủ yếu ở CFM.",
    "<b>Điểm yếu</b>: chất lượng tiếng nói chưa vượt XTTS; độ giống giọng thấp hơn (SECS 0.68 so với 0.85–0.88). "
    "Định vị hợp lý: <i>gần ngang chất lượng, nhanh hơn, nhỏ hơn nhiều</i>.",
])

# ---------------------------------------------------------------- 5
story.append(P("5. Đóng góp và cách định vị", "h1"))
story += B([
    "<b>Khối S2A nhẹ, đọc ngữ nghĩa của mô hình dịch:</b> ~41M tham số (XTTS ~470M, F5-TTS ~336M), sinh một lượt bằng flow matching, "
    "không tự hồi quy → nhanh nhất trong các hệ so sánh.",
    "<b>Tách rời khối dịch:</b> NLLB đóng vai bộ mã hóa ngữ nghĩa cố định, câu Anh lấy từ đâu cũng được. Đã kiểm chứng: thay "
    "PhoWhisper-small + NLLB bằng PhoWhisper-large + VinAI <b>không train lại</b>, hệ tăng 17.08 → 22.41.",
    "<b>Phân tích có số liệu:</b> vì sao bản trực tiếp thất bại với dữ liệu Việt–Anh ít; sàn của điều kiện âm học (phần văn bản "
    "không đoán được); tách lỗi theo từng khâu bằng thí nghiệm oracle; ảnh hưởng của cách lấy mẫu CFM.",
])

# ---------------------------------------------------------------- 6
story.append(P("6. Đang làm và câu hỏi cho thầy", "h1"))
story.append(table([
    ["Hướng", "Mục tiêu", "Trạng thái"],
    ["Fine-tune chung Bridge + CFM", "CFM quen với điều kiện do Bridge tạo → giảm phần mất ở khâu tiếng nói", "đang train"],
    ["Adapter: encoder âm thanh Việt → embedding đầu vào NLLB",
     "Bỏ văn bản Việt trung gian (two-pass như SeamlessM4T); sau đó fine-tune đầu–cuối adapter + S2A", "code xong, chờ GPU"],
], [56, 92, 26]))
story.append(boxed(P(
    "<b>Câu hỏi 1:</b> Hệ sinh văn bản tiếng Anh ở bên trong (two-pass, như SeamlessM4T / UnitY) có được tính là "
    "<b>direct S2ST</b> cho đề tài không, hay bắt buộc không qua văn bản? → quyết định có đầu tư vào adapter.<br/>"
    "<b>Câu hỏi 2:</b> Đóng góp chính nên nhấn vào <b>khối S2A nhẹ + nhanh</b> (định vị chất lượng–tốc độ–kích thước), "
    "hay vào <b>biểu diễn ngữ nghĩa / adapter</b>?", "box")))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Báo cáo tiến độ S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

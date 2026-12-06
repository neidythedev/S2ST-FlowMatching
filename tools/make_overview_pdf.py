#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh docs/TONG_QUAN_DU_AN.pdf — tài liệu đọc lại nhanh: đang làm gì, các loss, adapter, brainstorm, kế hoạch.
Chạy: python tools/make_overview_pdf.py   (cần reportlab; font Arial/Consolas của Windows hoặc DejaVu)."""
import os
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "TONG_QUAN_DU_AN.pdf")


def _font(name, cands):
    for c in cands:
        if os.path.exists(c):
            pdfmetrics.registerFont(TTFont(name, c))
            return True
    return False


WIN = r"C:\Windows\Fonts"
ok = (_font("Body", [os.path.join(WIN, "arial.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
      and _font("BodyB", [os.path.join(WIN, "arialbd.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
      and _font("BodyI", [os.path.join(WIN, "ariali.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"])
      and _font("Mono", [os.path.join(WIN, "consola.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]))
if not ok:
    sys.exit("Không tìm thấy font Unicode (Arial/DejaVu) để hiển thị tiếng Việt.")
pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyB", italic="BodyI", boldItalic="BodyB")

INK = colors.HexColor("#1b2230")
MUTED = colors.HexColor("#5a6478")
ACC = colors.HexColor("#2f5fa8")
LINE = colors.HexColor("#d5dbe5")
SOFT = colors.HexColor("#eef2f8")
GOOD = colors.HexColor("#e6f3ea")
BAD = colors.HexColor("#f8e6e6")
WARN = colors.HexColor("#fbf1de")

S = {
    "title": ParagraphStyle("title", fontName="BodyB", fontSize=20, leading=25, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("sub", fontName="Body", fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName="BodyB", fontSize=14.5, leading=19, textColor=ACC, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="BodyB", fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="Body", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.3, leading=11, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.4, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="BodyB", fontSize=8.4, leading=11, textColor=INK),
    "bul": ParagraphStyle("bul", fontName="Body", fontSize=9.6, leading=13.4, textColor=INK, leftIndent=12,
                          bulletIndent=2, spaceAfter=2),
    "box": ParagraphStyle("box", fontName="Body", fontSize=9.4, leading=13.2, textColor=INK),
}


def P(t, st="p"):
    return Paragraph(t, S[st])


def B(items):
    return [Paragraph(x, S["bul"], bulletText="•") for x in items]


def code(t):
    return Preformatted(t, ParagraphStyle("code", fontName="Mono", fontSize=7.9, leading=10.2, textColor=INK,
                                          backColor=SOFT, borderPadding=5, leftIndent=4, spaceBefore=3, spaceAfter=7))


def table(rows, widths, head=True, shade=None):
    data = [[Paragraph(str(c), S["cellb"] if (head and i == 0) else S["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    for (r, col) in (shade or []):
        st.append(("BACKGROUND", (0, r), (-1, r), col))
    t.setStyle(TableStyle(st))
    return t


def boxed(flow, bg=WARN):
    t = Table([[flow]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.4, LINE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Tổng quan dự án · cập nhật 06/12/2026 · chi tiết: docs/worklog/")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


story = []
story += [P("Tổng quan dự án S2ST Việt → Anh", "title"),
          P("Đọc lại khi rảnh: đang làm gì, vì sao, các loss làm gì, đã thử gì, đang ở đâu so với các hệ khác, "
            "adapter là gì, và nên làm gì tiếp. Số liệu: 50 câu FLEURS test, đo công bằng ngày 06/12/2026.", "sub")]

# ---------------------------------------------------------------- 1
story.append(P("1. Một trang: mình đang ở đâu", "h1"))
story.append(boxed(P(
    "<b>Bài toán:</b> nghe tiếng Việt, nói lại bằng tiếng Anh, giữ giọng người nói. "
    "<b>Hệ hiện tại:</b> PhoWhisper chép lời Việt → NLLB dịch sang Anh → <b>module của mình</b> (Bridge) biến "
    "ngữ nghĩa câu Anh thành điều kiện âm học → CFM (flow matching) sinh phổ Mel → Vocos ra âm thanh. "
    "<b>Phần mình tự train:</b> Bridge (~20 triệu tham số) và CFM (Stage 1). Mọi khối khác dùng sẵn, đóng băng.<br/><br/>"
    "<b>Kết quả hiện tại:</b> dịch ngang cascade cùng khối (S2TT 19.7) nhưng <b>khâu tạo giọng nói mất ~9 BLEU</b> "
    "(XTTS mất ~0), giữ giọng kém hơn (SECS 0.70 so với 0.86), <b>nhanh nhất</b> (RTF 0.066). "
    "<b>Đang làm:</b> thêm dữ liệu lớn (Common Voice 27, ~100–200 giờ) cho cả Stage 1 và Stage 2.", "box"), GOOD))
story.append(Spacer(1, 6))
story.append(table([
    ["Hệ (50 câu FLEURS test)", "ASR + dịch", "S2TT-BLEU", "ASR-BLEU", "Mất ở khâu tiếng nói", "SECS", "RTF"],
    ["XTTS-v2 — cascade mạnh nhất", "PhoWhisper-large + VinAI", "27.6", "<b>26.8</b>", "−0.8", "0.85", "~0.22"],
    ["SeamlessM4T-v2 (SOTA)", "một mô hình", "25.2", "25.3", "0", "0.74", "0.13"],
    ["XTTS-v2 — cùng khối dịch với mình", "PhoWhisper-small + NLLB", "19.7", "19.7", "0", "0.86", "0.21"],
    ["F5-TTS — cùng khối dịch", "PhoWhisper-small + NLLB", "19.7", "18.4", "−1.3", "0.88", "0.26"],
    ["<b>Hệ mình (bridge_vien_mas_fix)</b>", "PhoWhisper-small + NLLB", "19.7", "<b>10.95</b>", "<b>−8.8</b>", "0.70", "<b>0.066</b>"],
], [47, 37, 19, 19, 22, 14, 16], shade=[(5, BAD)]))
story.append(P("S2TT-BLEU = chất lượng bản dịch (văn bản). ASR-BLEU = Whisper nghe lại âm thanh sinh ra rồi chấm. "
               "Hiệu hai số = điểm mất khi biến văn bản thành giọng nói. SECS = độ giống giọng người nói nguồn. "
               "RTF = thời gian xử lý / độ dài âm thanh (càng nhỏ càng nhanh).", "small"))

# ---------------------------------------------------------------- 2
story.append(P("2. Kiến trúc và vai trò từng module", "h1"))
story.append(code(
    "LÚC DÙNG THẬT\n"
    "audio Việt ─► PhoWhisper-small ─► chữ Việt ─► NLLB-600M dịch ─► câu Anh + trạng thái ẩn decoder (1024 chiều/token)\n"
    "                                                                   │ tách thành KÝ TỰ (+ đơn vị LẶNG đầu/cuối)\n"
    "                                                                   ▼\n"
    "                    BRIDGE: encoder ký tự → μ → đoán thời lượng mỗi ký tự (theo giọng) → kéo dài → làm mượt → c\n"
    "                                                                   ▼\n"
    "giọng nguồn (vector 192 chiều) ──────────────────────► CFM (Stage 1, đóng băng): nhiễu → Mel ─► Vocos ─► audio Anh"))
story.append(table([
    ["Module", "Trạng thái", "Làm gì"],
    ["PhoWhisper-small", "đóng băng", "Chép lời tiếng Việt; encoder của nó cũng tạo nhãn c* và vector giọng"],
    ["NLLB-200 600M", "đóng băng", "Kiến thức dịch. Cho trạng thái ẩn (nghĩa theo ngữ cảnh) của từng token câu Anh"],
    ["Bridge (MASBridge)", "<b>train ở Stage 2</b>", "Biến ngữ nghĩa câu Anh thành điều kiện âm học theo thời gian: nói gì, "
     "lúc nào, kéo dài bao lâu. Thực chất là <b>nửa đầu của một TTS</b> (encoder + dự đoán thời lượng)"],
    ["wav2vec2-base-960h", "đóng băng, chỉ lúc train", "Forced alignment: mỗi ký tự Anh nằm ở frame nào trong audio Anh → nhãn thời lượng"],
    ["CFM decoder", "<b>train ở Stage 1</b>, đóng băng ở Stage 2", "“Phát âm”: từ điều kiện c sinh phổ Mel. Ở Stage 2 làm “giám khảo âm học” khả vi"],
    ["cond_proj, spk_encoder", "train Stage 1, rồi đóng băng", "Tạo nhãn c* từ audio Anh thật; vector giọng"],
    ["Vocos", "đóng băng", "Mel → sóng âm 24 kHz"],
], [36, 34, 104]))
story.append(P("<b>Tên “Bridge”</b> có từ thiết kế trực tiếp ban đầu (bắc cầu từ âm thanh Việt sang điều kiện Anh). Bây giờ nó "
               "không dịch nữa; trong khóa luận nên gọi là <b>Semantic-to-Acoustic (S2A)</b> hoặc T2C (text-to-condition, "
               "tương ứng T2U của UnitY).", "small"))

# ---------------------------------------------------------------- 3
story.append(PageBreak())
story.append(P("3. Các loss — để giải thích với thầy", "h1"))
story.append(P("Huấn luyện 2 giai đoạn. Ý tưởng chung: <b>Stage 1 dạy CFM “nói tiếng Anh” khi được cho điều kiện c</b>; "
               "<b>Stage 2 dạy Bridge tạo ra đúng điều kiện c đó</b> từ văn bản, vì lúc dùng thật không có audio Anh."))
story.append(P("Stage 1 — dạy CFM phát âm (chỉ dùng audio tiếng Anh)", "h2"))
story.append(code("c = interp( cond_proj( PhoWhisper_encoder(audio Anh) ) )        ← điều kiện lấy từ chính audio đó\n"
                  "x_t = (1−t)·x0 + t·x1   (x0 ~ N(0,I) nhiễu, x1 = Mel thật, t ~ U(0,1))\n"
                  "L_CFM = MSE( v_θ(x_t, t, c, giọng),  x1 − x0 )                ← học “vận tốc” đi từ nhiễu tới Mel"))
story.append(P("Ý nghĩa: CFM học quy tắc khử nhiễu để biến nhiễu thành phổ Mel tiếng Anh, <i>điều khiển bởi</i> c. "
               "Thước đo: <b>WER tái tạo</b> — Whisper nghe audio CFM tạo từ c thật; bản hiện tại 29.2% (audio gốc 9.2%)."))
story.append(P("Stage 2 — dạy Bridge (CFM, NLLB, PhoWhisper đóng băng)", "h2"))
story.append(code("L_total = 1.0·L_CFM + 1.0·L_cond + 1.0·L_prior + 1.0·L_prior_mel + 0.1·L_dur"))
story.append(table([
    ["Loss", "Công thức (ý)", "Dạy phần nào", "Vì sao cần"],
    ["<b>L_CFM</b>", "MSE vận tốc của CFM khi điều kiện là c do Bridge tạo", "Cả Bridge (gradient đi xuyên CFM đóng băng)",
     "Mục tiêu cuối: c của Bridge phải giúp CFM tái tạo đúng Mel tiếng Anh. CFM là “giám khảo âm học”"],
    ["<b>L_cond</b>", "L1(c, c*), c* = cond_proj(PhoWhisper_enc(audio Anh thật))", "Đầu ra cuối của Bridge",
     "Nhãn trực tiếp theo từng frame, đúng thứ CFM đã quen ở Stage 1 (chưng cất). Ổn định hơn L_CFM vốn nhiễu"],
    ["<b>L_prior</b>", "L1(μ kéo dài theo thời lượng, c*)", "Encoder ký tự (trước bộ làm mượt)",
     "Mỗi ký tự đã mang sẵn thông tin âm học; bộ làm mượt chỉ còn nối các ký tự"],
    ["<b>L_prior_mel</b>", "L1(mel_head(μ) kéo dài, Mel chuẩn hóa)", "Encoder ký tự + mel_head",
     "Ép μ phản ánh âm thanh của ký tự (như Matcha-TTS). Nay chỉ còn vai trò phụ"],
    ["<b>L_dur</b>", "MSE(log thời lượng đoán, log thời lượng wav2vec2)", "Bộ dự đoán thời lượng (nhận vector giọng)",
     "Lúc dùng thật phải tự đoán mỗi ký tự dài bao lâu; tốc độ đọc khác nhau theo người → nhận giọng"],
    ["Forced alignment (không phải loss)", "Viterbi trên CTC của wav2vec2 với câu Anh đã biết", "— (tạo nhãn)",
     "Không có căn chỉnh thì Bridge không biết ký tự nào ở frame nào → L1 sụp về trung bình mờ"],
], [24, 46, 38, 66]))
story.append(P("Những con số giúp giải thích", "h2"))
story += B([
    "<b>Căn chỉnh thời gian là nút thắt</b>: lấy c* của người đọc khác cùng câu, kéo giãn đều → L1 0.570; căn theo ký tự → 0.425. "
    "Riêng căn chỉnh đã giảm 0.145.",
    "<b>Vì sao L_cond trông như “kẹt”</b>: c* chứa nhiều thông tin riêng của bản ghi (giọng, micro, ngữ điệu) mà văn bản không "
    "đoán được. Đo trên 40 câu × 3 người đọc: mốc trung bình 0.434, <b>sàn ≈ 0.301</b> (kiểm chứng mô hình nhiễu: tỉ lệ 1.151 vs lý "
    "thuyết 1.155). Bridge đạt ~0.395 = lấy được ~29% phần giảm được. → chỉ số quyết định là ASR-BLEU, không phải L_cond.",
    "<b>Thời lượng</b>: MAS tự học (Glow-TTS) thất bại trên FLEURS nhiều giọng (55–70% ký tự chỉ 1 frame); forced alignment wav2vec2: "
    "1-frame 3%, Dur loss 1.6 → 0.23.",
])
story.append(P("Ba chỗ lệch giữa lúc train và lúc dùng thật", "h2"))
story.append(table([
    ["", "Lúc train", "Lúc dùng thật", "Hướng xử lý"],
    ["Văn bản Anh", "Câu tham chiếu (teacher forcing — audio đọc đúng câu này)", "Câu NLLB tự dịch", "Fine-tune với audio khớp bản dịch (tổng hợp)"],
    ["Thời lượng", "Thật, từ wav2vec2", "Bridge tự đoán", "Fine-tune trên thời lượng dự đoán"],
    ["Giọng", "Vector giọng của audio Anh đích", "Vector giọng của audio Việt nguồn", "Fine-tune bằng audio Việt tổng hợp nhái giọng của cv27"],
], [24, 54, 40, 56]))

# ---------------------------------------------------------------- 4
story.append(PageBreak())
story.append(P("4. Đã thử những gì (và vì sao bỏ)", "h1"))
story.append(table([
    ["Phiên bản", "Kết quả", "Kết luận"],
    ["Trực tiếp: PhoWhisper(audio Việt) → Bridge → CFM", "val L1 0.44, ASR-BLEU 0", "Thất bại. Sửa trước đó: trọng số bf16 làm mất cập nhật; post-norm sụp về hằng số"],
    ["+ CTC trên ký tự Anh", "CTC kẹt 2.9 nats, BLEU 0", "~7.5 giờ không đủ để Bridge tự học dịch"],
    ["Ngữ nghĩa NLLB, kéo giãn đều", "BLEU 0", "Nút thắt chuyển sang căn chỉnh thời gian"],
    ["MAS theo token → theo ký tự → căn theo Mel", "overfit được, dữ liệu đầy đủ không hội tụ", "MAS cần nhiều dữ liệu một giọng"],
    ["<b>Ký tự + forced alignment wav2vec2</b>", "lần đầu ra tiếng nói có nghĩa", "Giữ — kiến trúc hiện tại"],
    ["Sửa lỗi cắt audio 12 s (_fix)", "test 9.63 → 10.95", "Có ích nhưng ít; lỗi cắt không phải nút thắt chính"],
], [58, 40, 76], shade=[(5, GOOD)]))
story.append(P("Lỗi đo đạc đã sửa (đáng nhớ)", "h2"))
story += B([
    "Benchmark cắt audio Việt ở 15 s → mọi hệ dịch thiếu câu dài (Seamless 23.75 → 25.28 khi bỏ cắt).",
    "Cascade gọi PhoWhisper không có <i>language=\"vi\"</i> → tự đoán ngôn ngữ, S2TT 15.9 → 19.7 sau khi sửa.",
    "ASR-BLEU trên 16 câu + nhiễu không cố định dao động ±3–4 điểm → nay 64 câu, seed cố định, khoảng tin cậy 95%.",
    "PhoWhisper viết số thành chữ (“một ngàn tám trăm…”) → thêm chuẩn hóa ngược số (ITN) cho mọi hệ.",
])

# ---------------------------------------------------------------- 5
story.append(P("5. “Direct” hay không? Two-pass, composite và adapter", "h1"))
story.append(table([
    ["Loại", "Lúc dùng thật có sinh văn bản?", "Ví dụ"],
    ["Trực tiếp không văn bản (textless)", "Không", "Translatotron, speech-to-unit"],
    ["<b>Two-pass</b> — vẫn được gọi là direct", "Có văn bản <b>đích</b> ở lượt 1, nhưng là một mô hình train chung", "UnitY, Translatotron 2, <b>SeamlessM4T</b>"],
    ["Composite / cascade ghép", "Có, qua các mô hình riêng", "ComSpeech, PhoWhisper + MT + TTS"],
], [52, 72, 50]))
story.append(P("Hệ mình hiện <b>giống two-pass ở lượt 2</b> (đọc trạng thái ẩn của mô hình dịch, như UnitY) nhưng <b>thừa một lượt văn "
               "bản Việt</b> và các khối train riêng (như ComSpeech). Bản trực tiếp thật đã thử và thất bại với ~7.5 giờ — kết quả "
               "âm tính có giá trị, khớp với tài liệu."))
story.append(P("Adapter là gì", "h2"))
story.append(code("Hiện tại : audio Việt → PhoWhisper (encoder+decoder) → CHỮ Việt → NLLB encoder → NLLB decoder → câu Anh → Bridge → CFM\n"
                  "Adapter  : audio Việt → PhoWhisper encoder → [ADAPTER] ───────► NLLB encoder → NLLB decoder → câu Anh → Bridge → CFM\n"
                  "                                            (giả làm embedding chữ Việt)"))
story += B([
    "<b>Cùng ngôn ngữ (Việt → Việt), không dịch.</b> Adapter chỉ đổi <i>dạng</i> dữ liệu: embedding âm thanh Việt → thứ trông "
    "giống embedding văn bản Việt mà NLLB quen đọc. NLLB vẫn làm phần dịch. (ComSpeech cũng có adapter cùng ngôn ngữ: BPE Anh → âm vị Anh.)",
    "<b>Train thế nào</b>: chỉ cần dữ liệu ASR tiếng Việt (audio + lời chép — có rất nhiều: VIVOS, Common Voice, VLSP). "
    "Loss chính: cho NLLB decoder đọc đầu ra adapter và sinh đúng câu Anh (nhãn = NLLB dịch lời chép đúng) — không cần căn chỉnh độ dài. "
    "Loss phụ: kéo đầu ra adapter về gần embedding của lời chép Việt đúng (MSE) để adapter không “đi tắt”.",
    "<b>Đặt ở đâu</b>: (A) thay lớp embedding token, giữ NLLB encoder — dễ, hợp dữ liệu ít; (B) thay cả NLLB encoder như SeamlessM4T — "
    "gọn hơn nhưng khó. Làm A trước, B làm ablation.",
    "<b>Ý nghĩa</b>: hệ thành two-pass như SeamlessM4T (bên trong chỉ sinh văn bản Anh), không bị khóa vào lỗi chép lời rời rạc, "
    "và <b>cho phép fine-tune chung</b> adapter + Bridge (lỗi âm thanh truyền ngược về). <b>Không đảm bảo tăng điểm</b>: văn bản do "
    "PhoWhisper-large chép đã rất tốt; với dữ liệu vừa phải, adapter lúc đầu thường kém hơn một chút.",
])
story.append(boxed(P("<b>Câu cần hỏi thầy:</b> “Hệ sinh văn bản tiếng Anh ở bên trong như SeamlessM4T/UnitY (two-pass) có được tính "
                     "là direct cho đề tài không, hay bắt buộc textless?” → Được: làm adapter. Bắt buộc textless: định vị lại đề "
                     "tài, dùng thí nghiệm thất bại làm bằng chứng.", "box")))

# ---------------------------------------------------------------- 6
story.append(PageBreak())
story.append(P("6. Kế hoạch", "h1"))
story.append(P("Ngắn hạn (đang chạy / ngay sau)", "h2"))
story.append(table([
    ["Việc", "Trả lời câu hỏi", "Trạng thái"],
    ["Stage 2 + cv27 (Stage 1 cũ)", "Thêm dữ liệu cho Bridge giúp bao nhiêu?", "đang chạy"],
    ["Stage 1 + cv27 (~216 giờ, nhiều giọng)", "CFM rõ hơn, giữ giọng tốt hơn? (WER tái tạo < 29.2%?)", "đang chạy"],
    ["Case 8 — oracle c* (bỏ Bridge, điều kiện từ audio thật)", "9 điểm mất là do CFM hay do Bridge?", "code xong, chưa chạy"],
    ["Stage 2 trên Stage 1 mới", "Bản cuối của khâu tiếng nói", "chờ Stage 1"],
    ["Gộp bảng: bash run.sh bench-all", "Bảng kết quả chung", "code xong"],
], [62, 82, 30]))
story.append(P("Trung hạn (theo kết quả)", "h2"))
story += B([
    "Khâu tiếng nói hết mất nhiều → <b>nâng khối dịch</b>: PhoWhisper-large (miễn phí) + Bridge đọc trạng thái ẩn <b>VinAI-Translate</b> "
    "(mBART, ẩn 1024 như NLLB) — có thể đuổi kịp cascade mạnh nhất (26.8).",
    "<b>Fine-tune</b> thời lượng và giọng (dùng audio Việt nhái giọng của cv27) → nhắm SECS.",
    "Nếu thầy đồng ý two-pass → <b>adapter</b>, rồi fine-tune chung adapter + Bridge.",
    "Đánh giá cuối: toàn bộ ~350 câu FLEURS test + khoảng tin cậy; paired bootstrap khi so hệ; tập ngoài miền (VIVOS/CV + bản dịch người).",
])

# ---------------------------------------------------------------- 7
story.append(P("7. Brainstorm ý tưởng", "h1"))
story.append(P("Xếp theo nhóm. “Công” = công sức ước tính; “Đáng?” = khả năng thành đóng góp cho khóa luận.", "small"))
story.append(table([
    ["Ý tưởng", "Vì sao có thể hay", "Công", "Đáng?"],
    ["<b>Khâu tiếng nói</b>", "", "", ""],
    ["Điều kiện “sạch nội dung” thay c* (VD: posteriorgram âm vị, HuBERT units, đặc trưng PPG)",
     "c* hiện chứa thông tin riêng bản ghi (sàn L1 0.30) → Bridge phải đoán thứ không đoán được. Điều kiện chỉ chứa nội dung "
     "sẽ dễ học hơn; giọng đi riêng qua speaker embedding", "lớn (train lại Stage 1)", "cao"],
    ["CFM lớn hơn / Libriheavy (9.5k giờ)", "WER tái tạo 29% là trần hiện tại; dữ liệu/mô hình lớn nâng trần", "vừa–lớn", "trung bình"],
    ["Speaker embedding pretrain (ECAPA/WavLM-SV) thay spk_encoder tự học", "SECS đang kém XTTS/F5", "nhỏ–vừa", "trung bình"],
    ["Cắt khoảng lặng cv27 trước khi train", "Common Voice lặng 25–40% (có khi ~6 s) làm khó dự đoán thời lượng", "nhỏ", "phụ"],
    ["Classifier-free guidance cho CFM", "Thường làm giọng rõ hơn trong flow matching TTS (F5, Matcha)", "nhỏ", "trung bình"],
    ["<b>Khối dịch</b>", "", "", ""],
    ["Bridge đọc trạng thái ẩn VinAI-Translate + PhoWhisper-large", "S2TT 19.7 → ~27.6", "vừa", "cao"],
    ["N-best / lattice từ ASR đưa vào MT", "Giảm lỗi tên riêng mà không cần adapter", "vừa", "phụ"],
    ["<b>Tính “direct” / kiến trúc</b>", "", "", ""],
    ["Adapter âm thanh → NLLB/VinAI (A rồi B)", "Two-pass như SeamlessM4T", "vừa", "cao (nếu thầy cần direct)"],
    ["Fine-tune chung adapter + Bridge qua CFM khả vi", "Điểm khác biệt so với cascade: lỗi âm thanh truyền ngược về ngữ nghĩa", "lớn", "cao"],
    ["Thử lại direct với ~685 giờ audio Việt tổng hợp (cv27)", "Câu hỏi mới: direct học được từ giọng máy không? Đánh giá trên giọng thật", "lớn", "trung bình (rủi ro)"],
    ["<b>Dữ liệu & lệch train/suy luận</b>", "", "", ""],
    ["Chưng cất từ XTTS: tổng hợp audio cho đúng câu NLLB dịch", "Giải quyết lệch văn bản; tăng dữ liệu cặp", "vừa", "trung bình"],
    ["Scheduled sampling thời lượng", "Giảm lỗi khi tự đoán thời lượng", "nhỏ", "phụ"],
    ["<b>Đánh giá & trình bày</b>", "", "", ""],
    ["Trade-off chất lượng–tốc độ–kích thước (đồ thị RTF vs ASR-BLEU)", "Hệ mình nhanh nhất → câu chuyện “nhẹ, nhanh” nếu chất lượng chưa thắng", "nhỏ", "cao"],
    ["MOS nhỏ (10–20 người nghe) + đo ngữ điệu/khoảng nghỉ", "BLEU không đo tự nhiên/ngữ điệu", "vừa", "trung bình"],
    ["Hướng mở rộng: dịch đồng thời (như Hibiki-Zero)", "Dataset cv27 được làm cho việc này", "rất lớn", "chỉ nêu"],
], [62, 74, 18, 20], shade=[(1, SOFT), (7, SOFT), (10, SOFT), (14, SOFT), (17, SOFT)]))

# ---------------------------------------------------------------- 8
story.append(P("8. Cách định vị khóa luận (tùy kết quả)", "h1"))
story += B([
    "<b>Nếu khâu tiếng nói đuổi kịp</b>: “S2ST hai lượt dạng ghép cho tiếng Việt ít dữ liệu: bộ sinh âm thanh flow matching điều kiện "
    "bởi biểu diễn ngữ nghĩa của mô hình dịch, nhẹ và nhanh”.",
    "<b>Nếu vẫn thua về chất lượng</b>: “đổi chất lượng lấy tốc độ/kích thước” + chuỗi phân tích (vì sao direct thất bại, căn chỉnh là "
    "nút thắt, sàn của c*, lỗi đo đạc) — phần phân tích hiện là phần chắc nhất.",
    "Luôn trung thực: hệ hiện tại sinh văn bản trung gian; bảng so sánh có 2 dòng cascade (cùng khối dịch và mạnh nhất) + Seamless.",
])
story.append(Spacer(1, 6))
story.append(P("Tài liệu chi tiết: docs/worklog/2026-12-06.md (lệnh từng bước), docs/worklog/2026-11-26.md (lịch sử thí nghiệm), "
               "trang giải thích kiến trúc trên claude.ai. Tham khảo: UnitY (Inaguma 2023), SeamlessM4T (2023), ComSpeech (Fang 2024), "
               "Matcha-TTS (Mehta 2024), Glow-TTS/VITS (Kim 2020/2021), FastSpeech 2 (Ren 2021), RAD-TTS alignment (Badlani 2022), "
               "wav2vec 2.0 (Baevski 2020), Flow Matching (Lipman 2023).", "small"))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Tổng quan dự án S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

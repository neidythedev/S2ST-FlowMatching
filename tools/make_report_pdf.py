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
story.append(P("Ba ý chính khi trình bày (1 phút)", "h2"))
story += B([
    "<b>Mình làm gì:</b> khối sinh tiếng nói S2A ~41M tham số, đọc trực tiếp “nghĩa” từ mô hình dịch và nói ra tiếng Anh bằng giọng người nói Việt.",
    "<b>Tốt tới đâu:</b> cùng khối dịch, S2A + Vocos (~54M) đạt 17.08 so với XTTS (~467M) 19.69 và F5-TTS (~336M) 18.41 — "
    "nhỏ hơn 6–9 lần, nhanh nhất, chỉ kém 1.3–2.6 BLEU.",
    "<b>Còn yếu ở đâu:</b> khâu tiếng nói làm mất ~5 BLEU (XTTS mất ~1) và giọng giống nguồn kém hơn (SECS 0.68 so với 0.85). "
    "Đã thử các núm chỉ-suy-luận (tốc độ nói, đọc số thành chữ): chỉ giúp trong mức dao động → phần chênh nằm ở chất lượng CFM / điều kiện c.",
])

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
story.append(PageBreak())
story.append(P("3. Luồng suy luận, luồng train và các loss", "h1"))
story.append(P("3.1 Suy luận (lúc dùng thật — không có audio tiếng Anh)", "h2"))
story.append(code(
    "1. audio Việt ──PhoWhisper──► lời chép Việt ──NLLB / VinAI──► câu Anh\n"
    "2. NLLB decoder chạy ép trên câu Anh ──► vector ngữ nghĩa h (1024 chiều/token) ──► tách thành chuỗi KÝ TỰ\n"
    "3. giọng s = spk_encoder( encoder PhoWhisper(audio Việt) )                         (vector 192 chiều)\n"
    "4. BRIDGE: ký tự ──Transformer──► μ (mỗi ký tự 1 vector) ──DurationPredictor(μ, s)──► d̂ (số frame mỗi ký tự)\n"
    "           ──kéo dài μ theo d̂──► refiner (conv) ──► điều kiện c [512 × T]\n"
    "5. CFM: x0 ~ N(0, 0.667²) ──giải ODE 32 bước theo v_θ(x_t, t, c, s)──► Mel [100 × T]\n"
    "6. Vocos: Mel ──► audio Anh 24 kHz"))
story.append(P("3.2 Train Stage 1 — dạy CFM “phát âm” (chỉ dùng audio tiếng Anh)", "h2"))
story.append(code(
    "audio Anh ──PhoWhisper encoder (đóng băng)──► cond_proj ──► c*  (điều kiện “hoàn hảo”, lấy từ chính audio)\n"
    "audio Anh ──► Mel thật x1 ;  x0 ~ N(0, I) ;  t ~ U(0, 1) ;  x_t = (1 − t)·x0 + t·x1\n"
    "CFM dự đoán vận tốc v_θ(x_t, t, c*, s)  ──so với──►  x1 − x0         (train: CFM, cond_proj, spk_encoder)"))
story.append(P("3.3 Train Stage 2 — dạy Bridge tạo ra đúng điều kiện đó từ văn bản (CFM, NLLB, PhoWhisper đóng băng)", "h2"))
story.append(code(
    "câu Việt + câu Anh THAM CHIẾU ──NLLB──► h ──BRIDGE──► μ, d̂, c\n"
    "audio Anh đích ──Stage 1 (đóng băng)──► nhãn c*, giọng s, Mel thật x1\n"
    "audio Anh đích ──wav2vec2 forced alignment──► d (số frame THẬT của từng ký tự) → Bridge kéo dài μ theo d\n"
    "c ──CFM đóng băng──► L_CFM   ;   c vs c* ──► L_cond\n"
    "μ vs c*, Mel ──► L_prior, L_prior_mel   ;   d̂ vs d ──► L_dur"))
story.append(table([
    ["Loss", "Công thức (ý)", "Dạy phần nào", "Vai trò"],
    ["<b>L_CFM</b> (Stage 1)", "MSE( v_θ(x_t, t, c*, s), x1 − x0 )", "CFM",
     "CFM học biến nhiễu thành Mel tiếng Anh, được điều khiển bởi c và giọng s"],
    ["<b>L_CFM</b> (Stage 2), ×1", "như trên nhưng điều kiện là c do Bridge tạo", "Bridge (gradient đi xuyên CFM đóng băng)",
     "Mục tiêu cuối: c của Bridge phải giúp CFM tái tạo đúng Mel. CFM đóng vai “giám khảo âm học”"],
    ["<b>L_cond</b>, ×1", "L1(c, c*)", "Đầu ra cuối của Bridge",
     "Nhãn trực tiếp từng frame, đúng thứ CFM đã quen ở Stage 1 (chưng cất). Ổn định hơn L_CFM vốn nhiễu"],
    ["<b>L_prior</b>, ×1", "L1(μ kéo dài theo d, c*)", "Encoder ký tự (trước refiner)",
     "Mỗi ký tự tự mang thông tin âm học của nó; refiner chỉ còn nối các ký tự cho mượt"],
    ["<b>L_prior_mel</b>, ×1", "L1(mel_head(μ) kéo dài, Mel chuẩn hóa)", "Encoder ký tự + mel_head",
     "Ép μ phản ánh âm thanh thật của ký tự (như Matcha-TTS); vai trò phụ"],
    ["<b>L_dur</b>, ×0.1", "MSE(log d̂, log d)", "Bộ dự đoán thời lượng (nhận giọng s)",
     "Lúc dùng phải tự đoán mỗi ký tự dài bao lâu; tốc độ đọc khác nhau theo người nên nhận giọng"],
], [27, 42, 37, 68]))
story.append(P("Vì sao không lấy L_cond làm thước đo chính: c* chứa cả thông tin riêng của bản ghi (giọng, micro, ngữ điệu) mà văn bản "
               "không đoán được — đo trên 40 câu × 3 người đọc, sàn của L_cond ≈ 0.30 (Bridge đang ở ~0.40). Vì vậy chọn mô hình theo "
               "ASR-BLEU (nghe lại audio sinh ra).", "small"))
story.append(P("Lệch giữa lúc train và lúc dùng (đã biết, đang xử lý)", "h2"))
story.append(table([
    ["", "Lúc train Stage 2", "Lúc dùng thật"],
    ["Câu Anh", "Câu tham chiếu (audio đọc đúng câu này)", "Câu do máy dịch"],
    ["Thời lượng", "Thật, từ forced alignment", "Bridge tự đoán (d̂)"],
    ["Giọng", "Giọng của audio Anh đích", "Giọng của audio Việt nguồn"],
    ["Lấy mẫu CFM", "— (loss không lấy mẫu)", "Nhiệt độ 0.667"],
], [30, 72, 72]))

story.append(P("3.4 Văn bản tiếng Anh được chuẩn hóa thế nào trước khi vào Bridge", "h2"))
story.append(table([
    ["Thành phần", "NLLB (vector ngữ nghĩa)", "Id ký tự cho Bridge", "Ảnh hưởng"],
    ["Chữ hoa (NASA, Paris)", "Giữ nguyên — NLLB đọc câu có chữ hoa", "Đưa về chữ thường (bảng chỉ có a–z ' 0–9 và dấu cách)",
     "Không mất thông tin: nghĩa tên riêng nằm trong vector NLLB; train và dùng xử lý giống nhau"],
    ["Dấu câu (, . ? !)", "Giữ nguyên", "Bị bỏ (không có trong bảng)",
     "Không có đơn vị ngắt nghỉ → dễ đọc liền mạch. Ý tưởng: coi dấu câu giữa câu là đơn vị lặng"],
    ["Chữ số, ký hiệu (2019, 45%, $1)", "Mặc định giữ nguyên", "Mặc định là ký tự số (ít gặp lúc train → đọc kém)",
     "<b>Mới:</b> tùy chọn đọc thành chữ (“twenty nineteen”, “forty five percent”); chữ hoa và phần chữ không đổi"],
], [30, 40, 46, 58]))
story.append(P("Câu dịch dùng để tính S2TT và câu tham chiếu không bao giờ bị sửa; ASR-BLEU chuẩn hóa cả hai phía (chữ thường, bỏ dấu "
               "câu) trước khi chấm, nên chuẩn hóa chỉ tác động qua việc audio có rõ hơn hay không.", "small"))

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
story.append(P("Lưu ý độ tin cậy: chạy lại đúng cùng cấu hình cho 17.08 và 16.43 (CFM lấy mẫu ngẫu nhiên) → chênh dưới ~1 BLEU "
               "giữa các hệ coi như ngang nhau; số cuối sẽ lấy trung bình nhiều lần chạy.", "small"))
story.append(P("S2TT = BLEU câu dịch (văn bản). ASR-BLEU = Whisper nghe lại audio sinh ra rồi chấm. Giữ lại = ASR-BLEU / S2TT. "
               "SECS = độ giống giọng nguồn. RTF = thời gian xử lý / độ dài audio.", "small"))
story.append(P("So sánh công bằng nhất: chỉ khác khối tạo tiếng nói (cùng PhoWhisper-small + NLLB, cùng câu dịch S2TT 19.73)", "h2"))
story.append(table([
    ["Khối tạo tiếng nói", "Tham số", "ASR-BLEU", "Giữ lại", "SECS", "RTF cả hệ"],
    ["XTTS-v2 (tự hồi quy)", "~467M", "19.69", "~100%", "0.86", "0.21"],
    ["F5-TTS (flow matching)", "~336M", "18.41", "93%", "0.88", "0.26"],
    ["<b>S2A đề xuất + Vocos</b>", "<b>~54M</b>", "<b>17.08</b>", "87%", "0.67", "<b>0.066</b>"],
], [48, 22, 22, 22, 20, 26], shade=[(3, GOOD)]))
story.append(P("Lưu ý khi trình bày: “nhẹ” là nói về <b>khối tạo tiếng nói</b>. Cả hệ vẫn kéo theo ASR + mô hình dịch (và NLLB làm bộ mã hóa "
               "ngữ nghĩa), nên tổng tham số không nhỏ hơn cascade; lợi thế cả hệ là <b>tốc độ</b>.", "small"))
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
    ["Fine-tune chung khối S2A (mở khóa CFM)", "CFM quen với điều kiện do Bridge tạo. Kết quả: val ASR-BLEU tốt nhất 23.55 < 24.61 "
     "(bản gốc) → CFM sinh Mel “trung bình” hơn, kém rõ chữ. Giữ bản gốc", "đã thử, không giúp"],
    ["Núm tốc độ nói (length_scale 1.1 / 1.2)", "Nói chậm cho rõ chữ. Kết quả: 15.9–16.6, không hơn mốc → thời lượng dự đoán đã sát; giữ 1.0",
     "đã thử, không giúp"],
    ["Đọc số thành chữ trước khi vào Bridge", "+0.3 đến +0.7 BLEU, cùng chiều ở mọi tốc độ nhưng nằm trong dao động giữa các lần chạy; "
     "vô hại → bật cho bản cuối", "đã thử, giúp nhẹ"],
    ["Dấu câu giữa câu → khoảng lặng", "Có chỗ ngắt nghỉ tự nhiên, nghe rõ hơn với câu dài", "ý tưởng, chưa làm"],
    ["Adapter: encoder âm thanh Việt → embedding đầu vào NLLB (bản 1: học thẳng dịch)",
     "Bỏ văn bản Việt trung gian. Kết quả S2TT test: <b>13.21</b> so với đường chữ <b>20.01</b> (−6.8). Overfit vì chỉ ~3k câu Việt "
     "thật có cặp dịch; lỗi ở khâu nghe từ hiếm, nhưng giữ được tên riêng mà đường chữ làm mất", "đã thử: ablation"],
    ["Adapter bản 2: chưng cất biểu diễn",
     "Adapter học khớp trạng thái NLLB của lời chép Việt đúng → train bằng dữ liệu ASR Việt (~500 giờ, không cần tiếng Anh); "
     "mục tiêu ngang đường chữ rồi fine-tune đầu–cuối adapter + S2A", "đề xuất"],
], [56, 92, 26]))
story.append(boxed(P(
    "<b>Câu hỏi 1:</b> Hệ sinh văn bản tiếng Anh ở bên trong (two-pass, như SeamlessM4T / UnitY) có được tính là "
    "<b>direct S2ST</b> cho đề tài không, hay bắt buộc không qua văn bản? → quyết định có đầu tư vào adapter "
    "(bản 1 thua đường chữ 6.8 BLEU; bản 2 cần thêm dữ liệu ASR Việt).<br/>"
    "<b>Câu hỏi 2:</b> Đóng góp chính nên nhấn vào <b>khối S2A nhẹ + nhanh</b> (định vị chất lượng–tốc độ–kích thước), "
    "hay vào <b>biểu diễn ngữ nghĩa / adapter</b>?", "box")))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Báo cáo tiến độ S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

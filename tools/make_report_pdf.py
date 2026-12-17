#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh docs/BAO_CAO_THAY.pdf — bản báo cáo NGẮN cho thầy: hệ hiện tại, cơ chế đang tốt nhất, kết quả, câu hỏi.
Chỉ trạng thái mới nhất (không kể quá trình). Dùng chung font/kiểu với make_overview_pdf.py.
Chạy: python tools/make_report_pdf.py   (cần reportlab)."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
# Lấy phần khai báo font / kiểu / hàm tiện ích của make_overview_pdf.py (trước khi nó dựng nội dung)
exec(open(os.path.join(_HERE, "make_overview_pdf.py"), encoding="utf-8").read().split("\nstory = []")[0])

import sys  # noqa: E402
sys.path.insert(0, _HERE)
from so_do import so_do_ben_trong, so_do_tong_the, so_do_train  # noqa: E402

OUT = os.path.join(os.path.dirname(_HERE), "docs", "BAO_CAO_THAY.pdf")


def footer(canvas, doc):   # noqa: F811 — chân trang riêng cho bản báo cáo
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Báo cáo tiến độ · cập nhật 17/12/2026")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


story = [P("Báo cáo tiến độ: S2ST Việt → Anh", "title"),
         P("Hệ hiện tại, kết quả, vị trí so với các công trình đã công bố (tổng quan tài liệu 13/12), việc còn lại và câu hỏi cho thầy. "
           "Số liệu: <b>đánh giá đầy đủ 350 câu FLEURS test</b> (hệ mình 3 seed), Whisper-large-v3, paired bootstrap, cùng cách đo "
           "cho mọi hệ. Không so trực tiếp với bảng 50 câu cũ (khác ASR chấm và tập câu).", "sub")]

# ---------------------------------------------------------------- 1
story.append(P("1. Tóm tắt", "h1"))
story.append(boxed(P(
    "<b>Hệ đề xuất:</b> dịch nói Việt → Anh, giữ giọng người nói. Phần nhận dạng và dịch dùng mô hình pretrain đóng băng; "
    "phần <b>tự thiết kế và tự train</b> là một <b>khối sinh tiếng nói kiểu TTS</b> ~41M tham số: "
    "Bridge biến biểu diễn ngữ nghĩa câu Anh thành điều kiện âm học theo thời gian, CFM (flow matching) sinh phổ Mel.<br/><br/>"
    "<b>Kết quả (350 câu):</b> với khối dịch mạnh, hệ đạt <b>ASR-BLEU 26.78 ± 0.17</b>, <b>gần bằng SeamlessM4T-v2</b> (26.94) và "
    "kém cascade mạnh nhất (29.46) 2.7 BLEU; nhanh hơn cascade đó ~2.6 lần (RTF 0.095 so với 0.248). Khối sinh tiếng nói nhỏ hơn "
    "XTTS ~8 lần. Đổi khối dịch <b>không cần train lại</b> khối sinh tiếng nói (22.27 → 26.78).<br/><br/>"
    "<b>Điểm yếu đo được:</b> độ tự nhiên thấp (UTMOS 1.28 so với XTTS 3.43, audio thật 2.52) và giọng giống nguồn kém hơn "
    "(SECS 0.69 so với 0.85).<br/><br/>"
    "<b>Định vị sau tổng quan tài liệu:</b> hệ thuộc họ <b>S2ST hai lượt (two-pass / composite)</b> như UnitY, SeamlessM4T, ComSpeech — "
    "không gọi là “direct”. Giữ giọng và flow matching trong S2ST <b>đã có người làm</b> (StyleS2ST, Dub-S2ST) nên không nhận là mới; "
    "điểm còn trống là <b>khối sinh nhỏ gắn được vào nhiều front-end dịch mà không train lại, có số đo</b>, cho cặp Việt → Anh.", "box"), GOOD))
story.append(P("Ba ý chính khi trình bày (1 phút)", "h2"))
story += B([
    "<b>Mình làm gì:</b> khối sinh tiếng nói kiểu TTS ~41M tham số, nhận câu Anh kèm trạng thái ngữ nghĩa của mô hình dịch và nói ra "
    "tiếng Anh bằng giọng người nói Việt.",
    "<b>Tốt tới đâu:</b> cùng khối dịch, khối sinh tiếng nói + Vocos (~54M) đạt <b>22.27</b>, kém XTTS (~467M) 24.13 "
    "(−1.86, có ý nghĩa thống kê), <b>hơn F5-TTS</b> (~336M) 20.72, nhanh hơn XTTS ~3.4 lần. Dịch mạnh: gần bằng SeamlessM4T-v2.",
    "<b>Còn yếu ở đâu:</b> khâu tiếng nói làm mất ~2–3 BLEU (XTTS mất ~0.2); <b>độ tự nhiên thấp</b> (UTMOS 1.28) và SECS 0.69 "
    "so với 0.85. Với câu Anh đúng 100% (chữ vàng) hệ đạt 79.6, audio thật 92.7 → khâu tiếng nói còn mất ~13 BLEU dù câu đúng; "
    "các núm chỉ-suy-luận (tốc độ nói, đọc số) chỉ giúp trong mức dao động.",
])

# ---------------------------------------------------------------- 2
story.append(P("2. Kiến trúc hiện tại", "h1"))
story.append(P("Sơ đồ đầy đủ kèm kích thước vào/ra và bảng ký hiệu: Phụ lục, trang 8–10.", "small"))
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
    "   │     ┌──────── KHỐI SINH TIẾNG NÓI (tự train, ~41M) ──────────────────────────────┐\n"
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
story.append(boxed(P(
    "<b>Gọi tên khối tự train thế nào cho đúng.</b> Bridge + CFM đóng vai trò <b>TTS</b> trong một hệ hai lượt: "
    "ASR → dịch → <i>khối sinh tiếng nói</i>. Khác TTS thông thường ở hai điểm: (1) đầu vào ngoài ký tự còn có trạng thái ẩn "
    "của mô hình dịch NLLB (mượn bộ mã hóa văn bản đóng băng thay vì tự train trên hàng nghìn giờ); (2) giữ giọng người nói "
    "nguồn. Theo cách chia của SPEAR-TTS (2023), Bridge tương ứng khâu <i>văn bản → biểu diễn ngữ nghĩa của tiếng nói</i> (T2S), "
    "CFM tương ứng khâu <i>ngữ nghĩa → âm học</i> (S2A). Trong các bảng dưới, “khối sinh tiếng nói” = Bridge + CFM. "
    "Việc trạng thái NLLB có thật sự giúp hơn một TTS chỉ nhận chữ hay không sẽ do ablation (mục 6, thí nghiệm #2) trả lời.",
    "box"), SOFT))

# ---------------------------------------------------------------- 3
story.append(PageBreak())
story.append(P("3. Luồng suy luận, luồng train và các loss", "h1"))
story.append(P("3.1 Suy luận (lúc dùng thật — không có audio tiếng Anh)", "h2"))
story.append(code(
    "1. audio Việt ──PhoWhisper──► lời chép Việt ──NLLB / VinAI──► câu Anh\n"
    "2. NLLB decoder chạy ép trên câu Anh ──► vector ngữ nghĩa h (1024 chiều/token) ──► tách thành chuỗi KÝ TỰ\n"
    "3. giọng s = spk_encoder( encoder PhoWhisper(audio Việt) )                         (vector 192 chiều)\n"
    "4. BRIDGE: ký tự ──Transformer──► z ──Linear──► μ (mỗi ký tự 1 vector);  DurationPredictor(z, s) ──► d̂ (số frame)\n"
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
    "(cùng khối dịch, đo trên 50 câu lúc dò tham số). Đo trần khâu tiếng nói (điều kiện lấy từ audio thật): CFM giữ được <b>90%</b> độ rõ chữ của audio gốc "
    "(trước đó 61%).",
])

# ---------------------------------------------------------------- 4
story.append(PageBreak())
story.append(P("4. Kết quả (350 câu FLEURS test, đánh giá đầy đủ)", "h1"))
story.append(P("Cách đo: 350 câu FLEURS vi→en test; hệ mình 3 seed (TB ± độ lệch), hệ khác 1 lần. Whisper-large-v3 nghe lại audio, "
               "chuẩn hóa văn bản của Whisper (như Seamless). 95% CI và Δ theo <b>paired bootstrap</b> 1000 lần (Koehn 2004), mốc = XTTS-v2 "
               "cùng khối dịch nhẹ. BLASER 2.0-ref đo theo nghĩa (thang ~1–5). SECS: WavLM-base-plus-sv (độc lập với hệ). "
               "UTMOS: độ tự nhiên dự đoán (thang 1–5).", "small"))
story.append(P("4.1 So sánh công bằng nhất: cùng PhoWhisper-small + NLLB, chỉ khác khối sinh tiếng nói", "h2"))
story.append(table([
    ["Khối sinh tiếng nói", "Tham số", "S2TT", "ASR-BLEU", "Δ so XTTS [95% CI]", "BLASER", "SECS", "UTMOS", "RTF"],
    ["XTTS-v2 (tự hồi quy) — mốc", "~467M", "24.31", "<b>24.13</b>", "—", "<b>3.83</b>", "0.85", "<b>3.43</b>", "0.21"],
    ["<b>Đề xuất + Vocos</b> (3 seed)", "<b>~54M</b>", "24.24", "22.27 ± 0.06", "−1.86 [−2.5, −1.2]", "3.67", "0.69", "1.28", "<b>0.061</b>"],
    ["F5-TTS (flow matching) ¹", "~336M", "24.31", "20.72", "−3.41 [−4.9, −2.0]", "3.25", "<b>0.88</b>", "3.05", "0.32"],
], [37, 15, 13, 22, 30, 17, 13, 15, 14], shade=[(2, GOOD)]))
story.append(P("¹ F5-TTS sinh audio hỏng (NaN/câm, cả khi chạy lại fp32) ở 47/350 câu với giọng tham chiếu tiếng Việt; các câu này "
               "tính 0 điểm và kéo UTMOS xuống. S2TT bằng nhau (~24.3) → mọi chênh lệch đến từ khâu tiếng nói.", "small"))
story.append(P("4.2 Với khối dịch mạnh và các hệ hoàn chỉnh", "h2"))
story.append(table([
    ["Hệ", "ASR + dịch", "S2TT", "ASR-BLEU", "95% CI", "BLASER", "chrF", "SECS", "UTMOS", "RTF"],
    ["Cascade mạnh: XTTS-v2", "PhoWhisper-large + VinAI", "29.72", "<b>29.46</b>", "27.5–31.6", "4.04", "<b>57.6</b>", "<b>0.86</b>", "3.42", "0.25"],
    ["SeamlessM4T-v2 (2.3B)", "một mô hình", "27.12", "26.94", "25.2–28.8", "<b>4.05</b>", "54.1", "0.73", "<b>3.92</b>", "0.11"],
    ["<b>Đề xuất, khối dịch mạnh</b> (3 seed)", "PhoWhisper-large + VinAI", "29.78", "26.78 ± 0.17", "25.2–28.6", "3.84", "55.6", "0.69", "1.28", "<b>0.095</b>"],
    ["<b>Đề xuất, khối dịch nhẹ</b> (3 seed)", "PhoWhisper-small + NLLB", "24.24", "22.27 ± 0.06", "20.5–24.1", "3.67", "50.8", "0.69", "1.28", "<b>0.061</b>"],
    ["Đề xuất + adapter (không chữ Việt)", "PhoWhisper-small enc. + NLLB", "18.28", "16.79 ± 0.11", "15.2–18.4", "3.45", "44.0", "0.69", "1.27", "<b>0.030</b>"],
], [37, 31, 12, 21, 18, 16, 11, 12, 16, 12], shade=[(3, GOOD), (4, GOOD)]))
story.append(P("4.3 Hai mức trần (chẩn đoán)", "h2"))
story.append(table([
    ["Dòng", "ASR-BLEU", "BLASER", "UTMOS", "Ý nghĩa"],
    ["Audio tiếng Anh thật (FLEURS)", "92.70", "4.42", "2.52", "Trần của chính thước đo Whisper-large-v3"],
    ["Đề xuất + câu Anh đúng 100% (chữ vàng)", "79.58", "4.03", "1.28", "Trần riêng khâu tiếng nói của mình: còn mất ~13 BLEU dù câu đúng"],
], [50, 21, 17, 17, 69]))
story.append(P("S2TT = BLEU câu dịch (văn bản). ASR-BLEU = Whisper nghe lại audio sinh ra rồi chấm. SECS = độ giống giọng nguồn. "
               "RTF = thời gian xử lý / độ dài audio. Lưu ý: “nhẹ” là nói về <b>khối sinh tiếng nói</b>; cả hệ vẫn kéo theo ASR + mô hình "
               "dịch nên tổng tham số không nhỏ hơn cascade, lợi thế cả hệ là <b>tốc độ</b>.", "small"))
story.append(P("Đọc kết quả", "h2"))
story += B([
    "<b>Khâu tiếng nói kém XTTS 1.86 BLEU, có ý nghĩa thống kê</b> (CI không chứa 0). Cùng câu dịch, XTTS mất ~0.2 BLEU, mình mất "
    "~2.0 (dịch nhẹ) và ~3.0 (dịch mạnh). Bù lại: nhỏ hơn ~8 lần, nhanh hơn ~3.4 lần, và <b>hơn F5-TTS</b>.",
    "<b>Khối dịch mạnh: ASR-BLEU gần bằng SeamlessM4T-v2</b> (26.78 so với 26.94, CI gần như trùng; chưa kiểm định trực tiếp từng cặp), nhưng thấp hơn về nghĩa "
    "(BLASER 3.84 so với 4.05) và độ tự nhiên. Kém cascade mạnh 2.7 BLEU dù câu dịch tốt ngang (S2TT 29.8 so với 29.7) → toàn bộ "
    "khoảng cách nằm ở khâu tiếng nói.",
    "<b>Plug-and-play có số:</b> đổi khối dịch nhẹ → mạnh, không train lại, ASR-BLEU tăng 22.27 → 26.78 (+4.5), bám theo S2TT (+5.5).",
    "<b>Điểm yếu lớn nhất là độ tự nhiên</b> (UTMOS 1.28; audio thật 2.52, XTTS 3.43) — trước đây chưa đo nên chưa thấy. Hướng cải "
    "thiện tiếp theo nên nhắm vào chất lượng âm thanh (CFM, dữ liệu Stage 1, vocoder) hơn là khâu dịch.",
    "<b>Độ ổn định:</b> 3 seed lệch nhau ≤ 0.2 BLEU; chênh ≥ ~1 BLEU giữa các hệ trên 350 câu là phân biệt được.",
])

# ---------------------------------------------------------------- 5
story.append(PageBreak())
story.append(P("5. Vị trí so với các công trình đã công bố (tổng quan tài liệu 13/12)", "h1"))
story.append(P("S2ST chia thành 5 họ theo thứ được dự đoán ở giữa. Bằng chứng chung: <b>mọi hệ mạnh đều có một lượt ngôn ngữ</b> "
               "(văn bản/âm vị/ký tự); hồi quy thẳng ra phổ không có giám sát ngôn ngữ gần như không học được (Translatotron không loss "
               "phụ: 0.4–0.6 BLEU). Bản trực tiếp cũ của mình (ASR-BLEU 0 với ~10 giờ) <b>khớp dự báo</b> của Popuri 2022 "
               "(10 giờ → 0.3–1.2 BLEU), không phải lỗi cài đặt.", "p"))
story.append(table([
    ["Họ", "Đại diện", "Dữ liệu / quy mô", "Mình có làm được?"],
    ["1. Phổ Mel liên tục", "Translatotron 1/2, DASpeech", "Fisher, CVSS (hàng trăm giờ)", "Chỉ khi có lượt ngôn ngữ"],
    ["2. Đơn vị rời rạc (HuBERT units)", "S2UT, UnitY, SeamlessM4T", "100 giờ – 145K giờ", "Không (cần dữ liệu song song lớn)"],
    ["<b>3. Hai lượt qua văn bản / composite</b>", "UnitY2 T2U, ComSpeech, S2ST-Omni", "đóng băng front-end, train khối sinh",
     "<b>Hệ mình nằm ở đây</b>"],
    ["4. Token codec + LLM", "AudioPaLM, PolyVoice, TransVIP, Hibiki", "tỷ tham số, chục nghìn giờ", "Không"],
    ["5. Token ngữ nghĩa + flow matching", "CosyVoice, Dub-S2ST, MAVFlow", "300M+ (khởi tạo CosyVoice)", "Gần: CFM của mình thuộc dòng này"],
], [44, 50, 42, 38], shade=[(3, GOOD)]))
story.append(P("Đã có người làm và khoảng trống còn lại", "h2"))
story.append(table([
    ["Tuyên bố", "Đã có", "Còn trống", "Kết luận"],
    ["Giữ giọng nguồn", "Translatotron 2, StyleS2ST (ECAPA), SeamlessExpressive, Dub-S2ST", "trong một khối ~40M, cho Việt → Anh",
     "<b>Không mới</b> — nêu như tính năng"],
    ["Flow matching trong S2ST", "Dub-S2ST (OT-CFM), MAVFlow", "CFM ~20M không khởi tạo từ mô hình lớn", "<b>Không mới</b>"],
    ["Đóng băng phần dịch, train khối sinh đọc trạng thái decoder MT", "SeamlessM4T v1/v2 (T2U 170–287M); UnitY2 nâng mẫu "
     "subword → ký tự + thời lượng", "khối nhỏ hơn 5–7 lần, sinh Mel + giữ giọng", "<b>Phải trích UnitY2</b> là tiền lệ gần nhất"],
    ["Plug-and-play", "ComSpeech (phải train lại adaptor), S2ST-Omni (đổi TTS)", "<b>đổi front-end ASR+MT không train lại, có số</b> "
     "(22.27 → 26.78 trên 350 câu)", "<b>Còn đứng được</b> nếu phát biểu hẹp + có ablation"],
    ["Nhẹ, nhanh", "T2U Seamless 170–287M; TransVIP 1.1B", "khối sinh ~41M, RTF 0.061–0.095", "<b>Đứng được</b>, phải báo cả tổng tham số ~0.9B"],
    ["S2ST Việt → Anh", "Hibiki-Zero-vi (cộng đồng, chưa bình duyệt); VinAI Translate (cascade)", "chưa thấy bài có bình duyệt so với "
     "Seamless và cascade nhân bản giọng", "<b>Đứng được</b> kèm “theo hiểu biết của chúng tôi”"],
    ["Adapter tiếng nói → NLLB đóng băng", "ZeroSwot, BLSP-KD (En→X, 1.5–3k giờ)", "Việt → Anh, KD từ đường chữ, 130 giờ ASR",
     "Mới về bối cảnh, không mới về phương pháp"],
], [32, 52, 50, 40]))
story.append(boxed(P(
    "<b>Câu định vị đề xuất:</b> “Một khối sinh tiếng nói nhẹ (~40M tham số huấn luyện), giữ giọng nguồn, điều kiện trên trạng thái "
    "ẩn của mô hình dịch NLLB đóng băng, gắn được vào bất kỳ front-end nào sinh ra văn bản tiếng Anh mà không cần huấn luyện lại. "
    "Hệ thuộc họ S2ST hai lượt như UnitY/ComSpeech; nâng mẫu ký tự + thời lượng kế thừa UnitY2; flow matching theo Matcha-TTS / "
    "Dub-S2ST.”<br/><br/>"
    "<b>Tránh nói:</b> “direct S2ST”; “đầu tiên giữ giọng / dùng flow matching”; “nhanh gấp 5–10 lần” (số đo: ~1.2 lần so với "
    "Seamless, ~2.6–3.4 lần so với cascade XTTS); “chất lượng ngang TTS lớn” (UTMOS 1.28 so với 3.4).<br/>"
    "<b>Rủi ro lớn nhất:</b> bị xếp là “cascade + TTS nhỏ”. Ablation <i>trạng thái NLLB so với chỉ đưa ký tự</i> là phép trả lời.", "box")))

story.append(P("So khâu tiếng nói với các hệ hai lượt đã công bố", "h2"))
story.append(table([
    ["Hệ", "Tập", "S2TT → ASR-BLEU", "Mất ở khâu tiếng nói"],
    ["UnitY", "Es→En đa miền", "38.3 → 33.2", "−5.1"],
    ["Translatotron 2", "CVSS-C Fr/De/Es", "28.8→26.1 / 18.7→16.9 / 25.8→23.0", "−1.7 đến −2.8"],
    ["ComSpeech", "CVSS-C Fr/De/Es", "30.7→28.2 / 19.4→18.2 / 26.5→24.8", "−1.3 đến −2.6"],
    ["XTTS-v2 (cùng đo của mình)", "FLEURS vi→en, 350 câu", "24.31 → 24.13 / 29.72 → 29.46", "−0.2 / −0.3"],
    ["<b>Mình, khối dịch nhẹ</b>", "FLEURS vi→en, 350 câu", "24.24 → 22.27", "<b>−2.0</b> (trong dải công bố)"],
    ["<b>Mình, khối dịch mạnh</b>", "như trên", "29.78 → 26.78", "<b>−3.0</b> (cận trên của dải)"],
], [38, 38, 62, 36], shade=[(5, GOOD), (6, GOOD)]))
story.append(P("Các số khác nhau về ASR chấm và tập test, chỉ đọc như dải tham chiếu.", "small"))

# ---------------------------------------------------------------- 6
story.append(P("6. Việc đã thử, việc tiếp theo và câu hỏi cho thầy", "h1"))
story.append(table([
    ["Hướng", "Kết quả / mục tiêu", "Trạng thái"],
    ["Fine-tune chung Bridge + CFM (mở khóa CFM)", "val ASR-BLEU 23.55 < 24.61 bản gốc → giữ bản gốc", "đã thử, không giúp"],
    ["Tốc độ nói (length_scale 1.1 / 1.2)", "15.9–16.6, không hơn mốc", "đã thử, không giúp"],
    ["Đọc số thành chữ", "+0.3 đến +0.7, trong mức dao động; vô hại → bật cho bản cuối", "đã thử, giúp nhẹ"],
    ["Adapter bản 1 (học thẳng dịch, 600 cặp FLEURS + cv27)", "S2TT test 13.21 so với đường chữ 20.01 → overfit", "ablation"],
    ["Adapter bản 2 (chưng cất từ đường chữ, 130 giờ ASR Việt)", "S2TT test <b>16.85</b> [11.7–21.5] so với đường chữ 20.01 (−3.2; bản 1 −6.8). Trên 350 câu: S2TT 18.28 so với 24.24, ASR-BLEU 16.79 so với 22.27. Ngang mức tài liệu: "
     "BLSP-KD với ~3k giờ vẫn kém cascade 1.6–2.8; mình chỉ 130 giờ. Giữ được tên riêng (Springboks) mà đường chữ làm mất. <b>Lưu ý:</b> lỗi nạp dữ liệu khiến cả hai bản chỉ dùng 600 cặp FLEURS; đã sửa, chưa train lại",
     "xong: nhánh phụ"],
    ["<b>Dịch bằng flow matching</b> trong không gian vector nghĩa (audio Việt → vector nghĩa Anh)", "Ý tưởng gần nhất: ELF-S2T (2026, chỉ ra chữ). Mốc phải vượt: 18.28 (adapter, 350 câu)",
     "code xong, chưa có kết quả"],
], [52, 92, 30]))
story.append(P("Thí nghiệm tiếp theo, xếp theo sức nặng bằng chứng", "h2"))
story.append(table([
    ["#", "Thí nghiệm", "Bảo vệ điều gì", "Chi phí"],
    ["1", "Đánh giá đầy đủ: 350 câu, 3 seed, Whisper-large-v3, paired bootstrap, BLASER, UTMOS, trần audio thật",
     "Mọi so sánh", "<b>XONG</b> (mục 4)"],
    ["2", "Ablation: Bridge nhận trạng thái NLLB so với chỉ nhận ký tự (= TTS thường; cùng dữ liệu, cùng số bước)",
     "“Không chỉ là TTS nhận chữ” (UnitY: bỏ khối này −2.5)", "1 lần train Stage 2"],
    ["3", "Ma trận đổi front-end: chữ vàng, small+VinAI, large+NLLB, Seamless S2TT → vẽ ASR-BLEU theo S2TT",
     "Plug-and-play có số", "chỉ suy luận"],
    ["4", "Mở rộng dữ liệu Stage 2 bằng corpus tiếng Anh có chữ (Stage 2 không cần audio Việt)",
     "Giảm mất mát −2 đến −3 ở khâu tiếng nói", "train vài ngày"],
    ["5", "Encoder giọng pretrain (ECAPA / CAM++)", "Nâng SECS (StyleS2ST: 0.688 → 0.820)", "train lại Stage 1+2"],
    ["6", "Nâng độ tự nhiên: thêm dữ liệu Stage 1, nhiều bước ODE hơn, xem lại vocoder", "UTMOS 1.28 → gần XTTS", "train lại Stage 1"],
], [6, 84, 54, 30], shade=[(2, GOOD), (3, GOOD)]))
story.append(P("Mục 1 đã xong; mục 2–3 là phần tối thiểu để chốt luận văn (ablation #2 đang chờ train; ma trận #3 đã có 3 điểm: nhẹ, mạnh, chữ vàng); mục 4–6 là cải thiện nếu còn thời gian.", "small"))
story.append(boxed(P(
    "<b>Câu hỏi 1:</b> Hệ hai lượt (sinh văn bản Anh bên trong, như SeamlessM4T/UnitY) có được chấp nhận cho đề tài không, "
    "hay bắt buộc không qua văn bản? Nếu bắt buộc → dùng adapter bản 2 (350 câu: ASR-BLEU 16.79, kém đường chữ 5.5 BLEU; cần thêm dữ liệu ASR Việt để thu hẹp).<br/>"
    "<b>Câu hỏi 2:</b> Đóng góp chính nhấn vào <b>khối sinh tiếng nói nhẹ, gắn được nhiều front-end</b> (cần ablation #2 và ma trận #3), "
    "hay vào <b>adapter</b> (bối cảnh Việt → Anh mới, phương pháp không mới)?<br/>"
    "<b>Câu hỏi 3:</b> Đánh giá chủ quan (MOS nhỏ 10–15 người nghe) có cần cho luận văn không, hay UTMOS là đủ?", "box")))

# ---------------------------------------------------------------- Phụ lục: sơ đồ
RONG = 174 * mm
CHU_THICH = "Tím = phần tự train. Xám = mô hình có sẵn (đóng băng) hoặc dữ liệu vào/ra. N = số đơn vị ký tự, T = số frame Mel (~94 frame/giây)."
story.append(PageBreak())
story.append(P("Phụ lục A. Toàn hệ lúc chạy thật", "h1"))
story.append(P("Nhánh trái quyết định <b>nói gì</b>, nhánh phải quyết định <b>giọng ai</b>. " + CHU_THICH, "small"))
story.append(so_do_tong_the(RONG))
story.append(PageBreak())
story.append(P("Phụ lục B. Bên trong Bridge và CFM", "h1"))
story.append(P("Bridge biến h (theo ký tự) thành c (theo thời gian); CFM biến c thành phổ Mel. Riêng trong hình này, tím = khối xử lý, "
               "xám = dữ liệu vào/ra. Hình vẽ lúc chạy thật; lúc train, μ được kéo dài theo thời lượng thật d thay cho thời lượng dự đoán.", "small"))
story.append(so_do_ben_trong(RONG))
story.append(PageBreak())
story.append(P("Phụ lục C. Train Stage 2: đáp án và các loss", "h1"))
story.append(P("Hàng trên là <b>đáp án</b> lấy từ audio Anh thật, hàng dưới là <b>dự đoán</b>, ô vàng là loss so hai bên. Lúc train, d còn được "
               "dùng để kéo dài μ. Stage 1 không cần Bridge: đưa thẳng c* và s vào CFM, chỉ có L_CFM.", "small"))
story.append(so_do_train(RONG))
story.append(Spacer(1, 6))
story.append(table([
    ["Ký hiệu", "Là gì", "Kích thước", "Có lúc nào"],
    ["H", "Đặc trưng âm thanh: PhoWhisper encoder nghe audio", "~50 vector/giây × 768", "luôn có"],
    ["h", "Vector nghĩa: NLLB đọc câu, đã chia theo ký tự", "N × 1024", "luôn có"],
    ["z, μ", "Đầu ra Transformer của Bridge; âm trung bình của từng ký tự", "N × 512", "luôn có"],
    ["d  /  d (có mũ)", "Số frame thật của mỗi ký tự  /  số frame Bridge tự đoán", "N", "chỉ lúc train  /  luôn có"],
    ["s", "Vector giọng: lúc train từ audio Anh đích, lúc chạy từ audio Việt", "192", "luôn có"],
    ["c  /  c*", "Điều kiện âm học Bridge đoán từ chữ  /  đáp án lấy từ audio Anh thật", "512 × T", "luôn có  /  chỉ lúc train"],
    ["x0, x1, v", "Nhiễu ban đầu, phổ Mel, vận tốc CFM đoán (đáp án x1 − x0)", "100 × T", "luôn có"],
], [30, 80, 32, 32]))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Báo cáo tiến độ S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

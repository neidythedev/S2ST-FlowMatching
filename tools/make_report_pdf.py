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
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Báo cáo tiến độ · cập nhật 13/12/2026")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


story = [P("Báo cáo tiến độ: S2ST Việt → Anh", "title"),
         P("Hệ hiện tại, kết quả, vị trí so với các công trình đã công bố (tổng quan tài liệu 13/12), việc còn lại và câu hỏi cho thầy. "
           "Số liệu hiện tại: 50 câu FLEURS test, cùng cách đo cho mọi hệ; bản đánh giá đầy đủ (~350 câu, 3 seed) đang chạy.", "sub")]

# ---------------------------------------------------------------- 1
story.append(P("1. Tóm tắt", "h1"))
story.append(boxed(P(
    "<b>Hệ đề xuất:</b> dịch nói Việt → Anh, giữ giọng người nói. Phần nhận dạng và dịch dùng mô hình pretrain đóng băng; "
    "phần <b>tự thiết kế và tự train</b> là một <b>khối sinh tiếng nói kiểu TTS</b> ~41M tham số: "
    "Bridge biến biểu diễn ngữ nghĩa câu Anh thành điều kiện âm học theo thời gian, CFM (flow matching) sinh phổ Mel.<br/><br/>"
    "<b>Kết quả:</b> với khối dịch mạnh, hệ đạt <b>ASR-BLEU 22.41</b> (Seamless 25.28, cascade mạnh nhất 26.77), "
    "<b>nhanh nhất</b> (RTF 0.10 so với 0.13–0.22, tức nhanh ~1.3–2 lần), khối sinh tiếng nói nhỏ hơn XTTS ~8 lần. "
    "Đổi khối dịch <b>không cần train lại</b> khối sinh tiếng nói.<br/><br/>"
    "<b>Định vị sau tổng quan tài liệu:</b> hệ thuộc họ <b>S2ST hai lượt (two-pass / composite)</b> như UnitY, SeamlessM4T, ComSpeech — "
    "không gọi là “direct”. Giữ giọng và flow matching trong S2ST <b>đã có người làm</b> (StyleS2ST, Dub-S2ST) nên không nhận là mới; "
    "điểm còn trống là <b>khối sinh nhỏ gắn được vào nhiều front-end dịch mà không train lại, có số đo</b>, cho cặp Việt → Anh.", "box"), GOOD))
story.append(P("Ba ý chính khi trình bày (1 phút)", "h2"))
story += B([
    "<b>Mình làm gì:</b> khối sinh tiếng nói kiểu TTS ~41M tham số, nhận câu Anh kèm trạng thái ngữ nghĩa của mô hình dịch và nói ra "
    "tiếng Anh bằng giọng người nói Việt.",
    "<b>Tốt tới đâu:</b> cùng khối dịch, khối sinh tiếng nói + Vocos (~54M) đạt 17.08 so với XTTS (~467M) 19.69 và F5-TTS (~336M) 18.41 — "
    "nhỏ hơn 6–9 lần, nhanh nhất, chỉ kém 1.3–2.6 BLEU.",
    "<b>Còn yếu ở đâu:</b> khâu tiếng nói làm mất ~5 BLEU khi khối dịch mạnh (XTTS mất ~1) và giọng giống nguồn kém hơn (SECS 0.68 so với 0.85). "
    "Đã thử các núm chỉ-suy-luận (tốc độ nói, đọc số thành chữ): chỉ giúp trong mức dao động. Thí nghiệm oracle cho thấy CFM đủ sức "
    "nói rõ (79.1 khi nhận điều kiện thật) → nút thắt nằm ở <b>Bridge</b> (train trên ~10 giờ).",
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
story.append(P("<b>Lưu ý độ tin cậy:</b> chạy lại đúng cùng cấu hình cho 17.08 và 16.43 (CFM lấy mẫu ngẫu nhiên). Theo Koehn (2004), "
               "trên 50 câu các chênh 2–3 BLEU (thua XTTS 2.6, thua Seamless 2.9) <b>chưa đủ để kết luận</b>. Đang chạy lại: toàn bộ ~350 câu "
               "FLEURS test, hệ mình 3 seed (trung bình ± độ lệch), chấm bằng Whisper-large-v3 + bộ chuẩn hóa của Whisper (như Seamless), "
               "paired bootstrap, UTMOS. SECS đo bằng mô hình độc lập (WavLM-base-plus-sv), không phải encoder giọng của hệ.", "small"))
story.append(P("S2TT = BLEU câu dịch (văn bản). ASR-BLEU = Whisper nghe lại audio sinh ra rồi chấm. Giữ lại = ASR-BLEU / S2TT. "
               "SECS = độ giống giọng nguồn. RTF = thời gian xử lý / độ dài audio.", "small"))
story.append(P("So sánh công bằng nhất: chỉ khác khối tạo tiếng nói (cùng PhoWhisper-small + NLLB, cùng câu dịch S2TT 19.73)", "h2"))
story.append(table([
    ["Khối tạo tiếng nói", "Tham số", "ASR-BLEU", "Giữ lại", "SECS", "RTF cả hệ"],
    ["XTTS-v2 (tự hồi quy)", "~467M", "19.69", "~100%", "0.86", "0.21"],
    ["F5-TTS (flow matching)", "~336M", "18.41", "93%", "0.88", "0.26"],
    ["<b>Khối sinh tiếng nói đề xuất + Vocos</b>", "<b>~54M</b>", "<b>17.08</b>", "87%", "0.67", "<b>0.066</b>"],
], [48, 22, 22, 22, 20, 26], shade=[(3, GOOD)]))
story.append(P("Lưu ý khi trình bày: “nhẹ” là nói về <b>khối tạo tiếng nói</b>. Cả hệ vẫn kéo theo ASR + mô hình dịch (và NLLB làm bộ mã hóa "
               "ngữ nghĩa), nên tổng tham số không nhỏ hơn cascade; lợi thế cả hệ là <b>tốc độ</b>.", "small"))
story += B([
    "<b>Cùng câu dịch</b> với cascade mạnh (S2TT 27.61): hệ kém 4.4 BLEU, nhanh hơn ~2 lần. Tỉ lệ giữ lại giảm từ 87% (khối dịch nhẹ) "
    "xuống 81% (khối dịch mạnh), trong khi XTTS giữ ~97% → khối sinh tiếng nói có một “trần độ rõ” riêng; oracle (CFM nhận điều kiện thật đạt 79.1) "
    "cho thấy trần này nằm ở Bridge, không ở CFM.",
    "<b>Điểm yếu</b>: chất lượng tiếng nói chưa vượt XTTS; độ giống giọng thấp hơn (SECS 0.68 so với 0.85–0.88). "
    "Định vị hợp lý: <i>gần ngang chất lượng, nhanh hơn, nhỏ hơn nhiều</i>.",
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
     "(17.08 → 22.41)", "<b>Còn đứng được</b> nếu phát biểu hẹp + có ablation"],
    ["Nhẹ, nhanh", "T2U Seamless 170–287M; TransVIP 1.1B", "khối sinh ~41M, RTF 0.066–0.10", "<b>Đứng được</b>, phải báo cả tổng tham số ~0.9B"],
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
    "<b>Tránh nói:</b> “direct S2ST”; “đầu tiên giữ giọng / dùng flow matching”; “nhanh gấp 5–10 lần” (số đo chỉ ~2 lần so với "
    "Seamless, 2–3 lần so với cascade XTTS).<br/>"
    "<b>Rủi ro lớn nhất:</b> bị xếp là “cascade + TTS nhỏ”. Ablation <i>trạng thái NLLB so với chỉ đưa ký tự</i> là phép trả lời.", "box")))

story.append(P("So khâu tiếng nói với các hệ hai lượt đã công bố", "h2"))
story.append(table([
    ["Hệ", "Tập", "S2TT → ASR-BLEU", "Mất ở khâu tiếng nói"],
    ["UnitY", "Es→En đa miền", "38.3 → 33.2", "−5.1"],
    ["Translatotron 2", "CVSS-C Fr/De/Es", "28.8→26.1 / 18.7→16.9 / 25.8→23.0", "−1.7 đến −2.8"],
    ["ComSpeech", "CVSS-C Fr/De/Es", "30.7→28.2 / 19.4→18.2 / 26.5→24.8", "−1.3 đến −2.6"],
    ["<b>Mình, khối dịch nhẹ</b>", "FLEURS vi→en, 50 câu", "19.73 → 17.08", "<b>−2.65</b> (trong dải công bố)"],
    ["<b>Mình, khối dịch mạnh</b>", "như trên", "27.61 → 22.41", "<b>−5.2</b> (ngang UnitY, cần giảm)"],
], [38, 38, 62, 36], shade=[(4, GOOD), (5, GOOD)]))
story.append(P("Các số khác nhau về ASR chấm và tập test, chỉ đọc như dải tham chiếu.", "small"))

# ---------------------------------------------------------------- 6
story.append(P("6. Việc đã thử, việc tiếp theo và câu hỏi cho thầy", "h1"))
story.append(table([
    ["Hướng", "Kết quả / mục tiêu", "Trạng thái"],
    ["Fine-tune chung Bridge + CFM (mở khóa CFM)", "val ASR-BLEU 23.55 < 24.61 bản gốc → giữ bản gốc", "đã thử, không giúp"],
    ["Tốc độ nói (length_scale 1.1 / 1.2)", "15.9–16.6, không hơn mốc", "đã thử, không giúp"],
    ["Đọc số thành chữ", "+0.3 đến +0.7, trong mức dao động; vô hại → bật cho bản cuối", "đã thử, giúp nhẹ"],
    ["Adapter bản 1 (học thẳng dịch, ~3k câu)", "S2TT test 13.21 so với đường chữ 20.01 → overfit", "ablation"],
    ["Adapter bản 2 (chưng cất từ đường chữ, 130 giờ ASR Việt)", "S2TT test <b>16.85</b> [11.7–21.5] so với đường chữ 20.01 (−3.2; bản 1 −6.8). Ngang mức tài liệu: "
     "BLSP-KD với ~3k giờ vẫn kém cascade 1.6–2.8; mình chỉ 130 giờ. Giữ được tên riêng (Springboks) mà đường chữ làm mất",
     "xong: nhánh phụ"],
], [52, 92, 30]))
story.append(P("Thí nghiệm tiếp theo, xếp theo sức nặng bằng chứng", "h2"))
story.append(table([
    ["#", "Thí nghiệm", "Bảo vệ điều gì", "Chi phí"],
    ["1", "Đánh giá đầy đủ: ~350 câu, 3 seed, Whisper-large-v3, paired bootstrap, UTMOS, trần audio thật (code xong)",
     "Mọi so sánh", "chỉ suy luận"],
    ["2", "Ablation: Bridge nhận trạng thái NLLB so với chỉ nhận ký tự (= TTS thường; cùng dữ liệu, cùng số bước)",
     "“Không chỉ là TTS nhận chữ” (UnitY: bỏ khối này −2.5)", "1 lần train Stage 2"],
    ["3", "Ma trận đổi front-end: chữ vàng, small+VinAI, large+NLLB, Seamless S2TT → vẽ ASR-BLEU theo S2TT",
     "Plug-and-play có số", "chỉ suy luận"],
    ["4", "Mở rộng dữ liệu Stage 2 bằng corpus tiếng Anh có chữ (Stage 2 không cần audio Việt)",
     "Giảm mất mát −5.2 (nút thắt Bridge)", "train vài ngày"],
    ["5", "Encoder giọng pretrain (ECAPA / CAM++)", "Nâng SECS (StyleS2ST: 0.688 → 0.820)", "train lại Stage 1+2"],
], [6, 84, 54, 30], shade=[(1, GOOD), (2, GOOD), (3, GOOD)]))
story.append(P("Mục 1–3 là phần tối thiểu để chốt luận văn; mục 4–5 là cải thiện nếu còn thời gian.", "small"))
story.append(boxed(P(
    "<b>Câu hỏi 1:</b> Hệ hai lượt (sinh văn bản Anh bên trong, như SeamlessM4T/UnitY) có được chấp nhận cho đề tài không, "
    "hay bắt buộc không qua văn bản? Nếu bắt buộc → dùng adapter bản 2 (test 16.85, kém đường chữ 3.2 BLEU; cần thêm dữ liệu ASR Việt để thu hẹp).<br/>"
    "<b>Câu hỏi 2:</b> Đóng góp chính nhấn vào <b>khối sinh tiếng nói nhẹ, gắn được nhiều front-end</b> (cần ablation #2 và ma trận #3), "
    "hay vào <b>adapter</b> (bối cảnh Việt → Anh mới, phương pháp không mới)?<br/>"
    "<b>Câu hỏi 3:</b> Đánh giá chủ quan (MOS nhỏ 10–15 người nghe) có cần cho luận văn không, hay UTMOS là đủ?", "box")))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Báo cáo tiến độ S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

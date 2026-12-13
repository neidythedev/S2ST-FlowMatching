#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh docs/GIAI_THICH_LOSS.pdf — giải thích TẤT CẢ các loss của hệ (Stage 1, Stage 2, adapter):
công thức, trực giác, dạy phần nào, giá trị thường gặp, vì sao cần. Dùng chung font/kiểu với make_overview_pdf.py.
Chạy: python tools/make_loss_pdf.py   (cần reportlab)."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_HERE, "make_overview_pdf.py"), encoding="utf-8").read().split("\nstory = []")[0])

OUT = os.path.join(os.path.dirname(_HERE), "docs", "GIAI_THICH_LOSS.pdf")


def footer(canvas, doc):   # noqa: F811
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Giải thích các hàm loss · 13/12/2026")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


story = [P("Giải thích các hàm loss", "title"),
         P("Mỗi loss: công thức, ý nghĩa bằng lời, dạy phần nào của mô hình, giá trị thường thấy trong log, và vì sao cần nó.", "sub")]

# ---------------------------------------------------------------- 0
story.append(P("0. Ký hiệu dùng chung", "h1"))
story.append(table([
    ["Ký hiệu", "Nghĩa"],
    ["x1", "Phổ Mel thật của audio tiếng Anh (100 kênh × T frame) — thứ cần sinh ra"],
    ["x0", "Nhiễu Gauss cùng kích thước Mel. Lúc train: N(0, I). Lúc suy luận: N(0, 0.667²) (nhiệt độ)"],
    ["t, x_t", "Thời điểm t ∈ [0, 1]; x_t = (1 − t)·x0 + t·x1 = điểm nằm giữa nhiễu và Mel thật"],
    ["v_θ(x_t, t, c, s)", "Đầu ra CFM: “vận tốc” — hướng đi từ x_t để tới Mel thật"],
    ["c*", "Điều kiện “hoàn hảo” [512 × T]: PhoWhisper encoder nghe CHÍNH audio Anh → cond_proj. Chỉ có lúc train"],
    ["c", "Điều kiện do Bridge tạo từ văn bản (không nghe audio Anh) — thứ dùng thật lúc suy luận"],
    ["μ", "Vector của từng KÝ TỰ trong Bridge (trước khi kéo dài theo thời gian)"],
    ["d, d̂", "Số frame thật của mỗi ký tự (forced alignment wav2vec2) / số frame Bridge tự đoán"],
    ["s", "Vector giọng 192 chiều (spk_encoder)"],
    ["Mask", "Mọi loss chỉ tính trên phần có dữ liệu thật, bỏ phần đệm (padding) của batch"],
], [30, 144]))

# ---------------------------------------------------------------- 1
story.append(P("1. Stage 1 — dạy CFM “phát âm” (1 loss)", "h1"))
story.append(code(
    "audio Anh ──PhoWhisper encoder──► cond_proj ──► c*        audio Anh ──► Mel thật x1\n"
    "x0 ~ N(0, I),  t ~ U(0,1),  x_t = (1 − t)·x0 + t·x1\n"
    "L_CFM = MSE( v_θ(x_t, t, c*, s),  x1 − x0 )               (train: CFM + cond_proj + spk_encoder)"))
story.append(P("L_CFM — Conditional Flow Matching (Optimal Transport)", "h2"))
story += B([
    "<b>Ý nghĩa:</b> chọn ngẫu nhiên một điểm trên đường thẳng nối nhiễu x0 với Mel thật x1; CFM phải đoán đúng "
    "<b>hướng đi</b> (x1 − x0) từ điểm đó. Học được hướng ở mọi điểm thì lúc dùng chỉ cần bắt đầu từ nhiễu và “đi theo hướng” "
    "32 bước (giải ODE) là ra Mel.",
    "<b>Vì sao không đoán thẳng Mel:</b> đoán thẳng bằng MSE cho ra Mel “trung bình” mờ. Flow matching học cả một phân bố → "
    "Mel sắc nét, có biến thể tự nhiên.",
    "<b>c* và s điều khiển:</b> c* nói “nói gì, lúc nào”, s nói “giọng ai”. Stage 1 dùng c* lấy từ chính audio nên CFM học "
    "phát âm trong điều kiện lý tưởng.",
    "<b>Giá trị:</b> loss train dao động ~0.6–1.0 (bản chất ngẫu nhiên vì t, x0 ngẫu nhiên) — không nhìn tuyệt đối, chỉ nhìn "
    "xu hướng và WER tái tạo (Whisper nghe lại Mel sinh từ c*).",
])
story.append(boxed(P(
    "<b>Nhiệt độ 0.667 không phải loss</b> mà là cách lấy mẫu lúc dùng: thu nhỏ nhiễu ban đầu → CFM sinh cách đọc điển hình, "
    "rõ chữ hơn. Không đổi gì trong train; tăng hệ 10.95 → 17.08 ASR-BLEU.", "box"), SOFT))

# ---------------------------------------------------------------- 2
story.append(PageBreak())
story.append(P("2. Stage 2 — dạy Bridge tạo điều kiện từ văn bản (5 loss)", "h1"))
story.append(code(
    "câu Việt + câu Anh ──NLLB──► vector ký tự ──BRIDGE──► μ ──kéo dài theo d──► refiner ──► c\n"
    "                                                    └─ DurationPredictor(μ, s) ──► d̂\n"
    "audio Anh đích ──Stage 1 (đóng băng)──► c*, s, x1        ──wav2vec2──► d\n\n"
    "L_total = 1·L_CFM + 1·L_cond + 1·L_prior + 1·L_prior_mel + 0.1·L_dur        (chỉ Bridge được cập nhật)"))
story.append(P("Bridge phải tạo c giống c* mà KHÔNG được nghe audio tiếng Anh — chỉ có văn bản. Năm loss nhìn cùng mục tiêu đó "
               "từ năm góc khác nhau:", "p"))

story.append(P("2.1 L_CFM (×1) — giám khảo âm học", "h2"))
story += B([
    "<b>Công thức:</b> giống Stage 1 nhưng thay c* bằng c của Bridge: MSE(v_θ(x_t, t, c, s), x1 − x0). CFM <b>đóng băng</b>, "
    "gradient đi xuyên qua CFM về Bridge.",
    "<b>Ý nghĩa:</b> hỏi thẳng câu quan trọng nhất — “với c này, CFM có tái tạo được Mel thật không?”. Không cần c giống c* "
    "từng con số, chỉ cần CFM dùng được.",
    "<b>Giá trị tham chiếu:</b> dùng c* thì ≈ <b>0.65</b> (trần), dùng c = 0 (không thông tin) ≈ <b>1.10</b> (đáy). "
    "Bridge nằm đâu giữa hai mốc này cho biết c mang được bao nhiêu thông tin.",
    "<b>Nhược điểm:</b> rất nhiễu (t, x0 ngẫu nhiên mỗi bước) → học chậm nếu chỉ dùng một mình.",
])
story.append(P("2.2 L_cond (×1) — chép bài thầy", "h2"))
story += B([
    "<b>Công thức:</b> L1(c, c*) trên từng frame, từng chiều.",
    "<b>Ý nghĩa:</b> chưng cất — c* là đáp án CFM đã quen ở Stage 1, nên bắt Bridge tạo đúng thứ đó. Tín hiệu dày, ổn định, "
    "bù cho L_CFM nhiễu.",
    "<b>Giá trị:</b> Bridge ~0.40; <b>sàn ≈ 0.30</b> (đo bằng 2 người đọc cùng câu: c* chứa cả giọng, micro, ngữ điệu riêng của "
    "bản ghi mà văn bản không thể đoán). Vì có sàn cao nên <b>không dùng L_cond để chọn mô hình</b> — chọn theo ASR-BLEU.",
])
story.append(P("2.3 L_prior (×1) — mỗi ký tự tự mang âm thanh của mình", "h2"))
story += B([
    "<b>Công thức:</b> L1(μ kéo dài theo d, c*) — so vector ký tự <b>trước</b> refiner với c*.",
    "<b>Ý nghĩa:</b> không cho Bridge “dồn hết việc” cho refiner. Mỗi ký tự phải tự biểu diễn âm của nó; refiner chỉ còn nối "
    "các ký tự cho mượt. Giống prior loss của Glow-TTS / Matcha-TTS.",
])
story.append(P("2.4 L_prior_mel (×1) — neo μ vào âm thanh thật", "h2"))
story += B([
    "<b>Công thức:</b> L1(mel_head(μ) kéo dài, Mel chuẩn hóa) — một lớp tuyến tính nhỏ biến μ thành Mel thô.",
    "<b>Ý nghĩa:</b> c* là đặc trưng trừu tượng của PhoWhisper; Mel là âm thanh thật. Ép μ đoán được cả Mel giúp μ mang thông "
    "tin phát âm cụ thể (vai trò phụ, như Matcha-TTS).",
])
story.append(P("2.5 L_dur (×0.1) — mỗi ký tự kéo dài bao lâu", "h2"))
story += B([
    "<b>Công thức:</b> MSE(log d̂, log d). d = số frame thật của từng ký tự, lấy bằng forced alignment của wav2vec2-base-960h "
    "trên audio Anh đích (chỉ lúc train).",
    "<b>Ý nghĩa:</b> lúc train Bridge kéo dài μ theo d thật; lúc dùng không có audio nên phải tự đoán d̂. Bộ đoán nhận cả giọng "
    "s vì mỗi người nói nhanh chậm khác nhau. Dùng log vì sai 2 frame ở ký tự dài 3 frame nặng hơn nhiều so với ký tự 20 frame.",
    "<b>Trọng số 0.1:</b> thời lượng chỉ cần gần đúng; để lớn thì lấn át các loss nội dung.",
    "<b>Kiểm chứng:</b> nhân thời lượng thêm 10–20% lúc dùng không tăng ASR-BLEU → d̂ đã sát.",
])
story.append(table([
    ["Loss", "So cái gì với cái gì", "Dạy phần nào", "Nếu bỏ đi"],
    ["L_CFM", "Mel CFM tái tạo từ c ↔ Mel thật", "Toàn Bridge (qua CFM)", "c giống c* về số nhưng CFM dùng kém"],
    ["L_cond", "c ↔ c*", "Đầu ra cuối Bridge", "Học chậm, không ổn định"],
    ["L_prior", "μ kéo dài ↔ c*", "Encoder ký tự", "Refiner gánh hết, ký tự kém rõ"],
    ["L_prior_mel", "mel_head(μ) ↔ Mel", "Encoder ký tự", "μ trừu tượng hơn, phụ"],
    ["L_dur", "log d̂ ↔ log d", "Bộ đoán thời lượng", "Lúc dùng không biết nói nhanh chậm"],
], [24, 52, 40, 58]))
story.append(P("CTC trên Bridge (ctc_weight) = 0 trong bản hiện tại: chỉ dùng thử ở bản trực tiếp cũ (đã bỏ).", "small"))

# ---------------------------------------------------------------- 3
story.append(PageBreak())
story.append(P("3. Adapter — nghe audio Việt thay cho chữ Việt (3 loss)", "h1"))
story.append(code(
    "audio Việt ──PhoWhisper encoder (đóng băng)──► ADAPTER ──► chuỗi vector giống embedding chữ Việt của NLLB\n"
    "                                                        ──► NLLB (đóng băng) ──► câu Anh\n\n"
    "L = L_CE + w_kd · L_KD + w_ctc · L_CTC          (bản 1: KD = 0 ; bản 2: w_kd = 1, w_ctc = 0.5)"))
story.append(P("3.1 L_CE — dịch ra đúng câu đích", "h2"))
story += B([
    "<b>Công thức:</b> cross-entropy từng token khi NLLB (đóng băng) đọc đầu ra adapter và phải sinh câu Anh đích — giống hệt "
    "cách train mô hình dịch, gradient đi xuyên NLLB về adapter.",
    "<b>Câu đích 'mt':</b> không phải câu người dịch mà là câu NLLB tự dịch từ <b>lời chép Việt đúng</b>. Đúng “giọng” của NLLB "
    "nên dễ học, và cho phép dùng dữ liệu chỉ có lời chép Việt (không cần tiếng Anh).",
    "<b>Bài học bản 1:</b> CE train xuống 0.14 mà val tụt → học thuộc ~3k câu. CE thấp không có nghĩa là tốt.",
])
story.append(P("3.2 L_KD — chưng cất từ “NLLB đọc chữ” (bản 2)", "h2"))
story += B([
    "<b>Thầy:</b> NLLB đọc <b>chữ Việt đúng</b>. <b>Trò:</b> NLLB đọc <b>đầu ra adapter</b>. Cả hai cùng được ép sinh câu đích, "
    "ở mỗi vị trí ta có phân bố xác suất trên từ điển của thầy và của trò.",
    "<b>Công thức:</b> −Σ p_thầy · log p_trò trên top-64 từ của thầy, trung bình các vị trí (word-level KD).",
    "<b>Ý nghĩa:</b> CE chỉ nói “từ đúng là X”; KD nói thêm “X 70%, Y 20%, Z 5%…” — tín hiệu dày hơn nhiều, dạy adapter làm NLLB "
    "<b>hiểu audio y như hiểu chữ</b>.",
    "<b>Giá trị:</b> không về 0 — sàn là độ bất định của chính thầy. Chỉ cần giảm dần.",
])
story.append(P("3.3 L_CTC — đúng ngôn ngữ embedding, đúng thứ tự", "h2"))
story += B([
    "<b>Công thức:</b> CTC giữa chuỗi đầu ra adapter và chuỗi token NLLB của lời chép Việt; “xác suất” mỗi token = cosine(vector, "
    "embedding token) × 10, thêm 1 token trống học được.",
    "<b>Ý nghĩa:</b> ép mỗi vector đầu ra trông giống embedding thật của một từ Việt, theo đúng thứ tự — adapter phải “nói” đúng "
    "ngôn ngữ đầu vào của NLLB, không được đi tắt bằng tín hiệu lạ mà NLLB tình cờ dịch được.",
])
story.append(boxed(P(
    "<b>Che thời gian (bản 2) không phải loss:</b> xóa ngẫu nhiên 2 đoạn ≤10% của đặc trưng audio lúc train (kiểu SpecAugment) → "
    "adapter phải dựa vào ngữ cảnh, khó học thuộc.", "box"), SOFT))

# ---------------------------------------------------------------- 4
story.append(P("4. Thước đo (không phải loss) — dùng để chọn mô hình", "h1"))
story.append(table([
    ["Thước đo", "Đo gì", "Dùng khi"],
    ["<b>ASR-BLEU</b>", "Whisper nghe lại audio sinh ra → BLEU với câu tham chiếu", "Chọn checkpoint Stage 2; so sánh các hệ"],
    ["S2TT-BLEU", "BLEU của câu dịch (văn bản) trước khi sinh tiếng", "Tách lỗi dịch khỏi lỗi sinh tiếng"],
    ["WER tái tạo", "Whisper nghe Mel CFM sinh từ c* (oracle)", "Đánh giá Stage 1"],
    ["SECS", "Cosine giữa vector giọng nguồn và giọng sinh ra", "Độ giữ giọng"],
    ["RTF", "Thời gian xử lý / độ dài audio", "Tốc độ"],
], [26, 88, 60]))
story.append(P("Loss giảm chưa chắc chất lượng tăng (ví dụ fine-tune chung: L_CFM val 1.20 → 1.05 nhưng ASR-BLEU giảm 24.6 → 23.6). "
               "Quyết định luôn dựa vào thước đo nghe được, đo trên tập cố định, chạy lại ≥3 lần (dao động ~0.65 BLEU).", "small"))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Giải thích các hàm loss — S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

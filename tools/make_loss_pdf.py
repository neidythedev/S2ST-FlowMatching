#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh docs/GIAI_THICH_LOSS.pdf — giải thích TẤT CẢ các loss của hệ (Stage 1, Stage 2, adapter) ở mức CHI TIẾT:
kích thước từng vector, công thức đầy đủ (có mask), ví dụ số tính tay, dạy phần nào, vì sao cần.
Công thức khớp code: train_utils.masked_l1 / masked_mse, train_bridge.ViEnS2STSystem.forward (Stage 2),
train_adapter.kd_topk_loss / ctc_to_embeddings. Dùng chung font/kiểu với make_overview_pdf.py.
Chạy: python tools/make_loss_pdf.py   (cần reportlab)."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_HERE, "make_overview_pdf.py"), encoding="utf-8").read().split("\nstory = []")[0])

OUT = os.path.join(os.path.dirname(_HERE), "docs", "GIAI_THICH_LOSS.pdf")


def footer(canvas, doc):   # noqa: F811
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "S2ST Việt → Anh · Giải thích các hàm loss (bản chi tiết) · 13/12/2026")
    canvas.drawRightString(192 * mm, 10 * mm, f"Trang {doc.page}")
    canvas.restoreState()


def ex(text):
    """Khối ví dụ số (nền nhạt)."""
    return boxed(P(text, "box"), SOFT)


story = [P("Giải thích các hàm loss — bản chi tiết", "title"),
         P("Mỗi loss: vector nào, kích thước bao nhiêu, công thức đầy đủ (đúng như code), một ví dụ số tính tay, "
           "dạy phần nào của mô hình và vì sao cần.", "sub")]

# ================================================================ 0
story.append(P("0. Các vector và kích thước", "h1"))
story.append(P("Một câu tiếng Anh dài 5 giây được biểu diễn như sau (B = số câu trong batch; ví dụ lấy B = 1). "
               "Phổ Mel của Vocos có 24 000 / 256 ≈ <b>94 frame mỗi giây</b>, nên 5 s ≈ <b>T = 469 frame</b>.", "p"))
story.append(table([
    ["Ký hiệu", "Kích thước", "Là gì", "Lấy từ đâu"],
    ["x1", "100 × T", "Phổ Mel thật của audio Anh: mỗi frame là 1 cột 100 số (năng lượng 100 dải tần)", "audio Anh 24 kHz"],
    ["x0", "100 × T", "Nhiễu Gauss, mỗi số ~ N(0, 1) (train) hoặc N(0, 0.667²) (suy luận)", "sinh ngẫu nhiên"],
    ["t", "1 số", "Thời điểm trên đường nối nhiễu → Mel, t ~ Uniform(0, 1), mỗi câu một t", "sinh ngẫu nhiên"],
    ["s", "192", "Vector giọng nói", "spk_encoder(PhoWhisper encoder(audio))"],
    ["c*", "512 × T", "Điều kiện “đáp án”: mỗi frame 1 vector 512 số mô tả “đang phát âm gì”", "cond_proj(PhoWhisper encoder(audio Anh)), nội suy về T frame"],
    ["c", "512 × T", "Điều kiện do Bridge tạo, cùng kích thước c* — nhưng chỉ từ văn bản", "Bridge"],
    ["h_j", "1024", "Trạng thái ẩn decoder NLLB của token thứ j của câu Anh", "NLLB chạy ép trên câu Anh"],
    ["N", "số", "Số đơn vị ký tự = số chữ cái/dấu cách của câu + 2 đơn vị lặng đầu/cuối", "tách câu Anh"],
    ["μ", "N × 512", "Mỗi ký tự 1 vector (chưa có thời gian)", "Bridge (Transformer)"],
    ["d", "N số nguyên", "Số frame thật mỗi ký tự chiếm, Σ d_n = T", "wav2vec2 forced alignment"],
    ["m_t", "T số 0/1", "Mask: 1 = frame thật, 0 = phần đệm khi các câu trong batch dài khác nhau", "độ dài từng câu"],
], [16, 20, 78, 60]))
story.append(P("Hai phép trung bình có mask dùng cho mọi loss (đúng hàm masked_l1 / masked_mse trong train_utils.py)", "h2"))
story.append(code(
    "Cho hai ma trận a, b cùng kích thước C × T (C kênh, T frame) và mask m_t:\n\n"
    "  L1_mask(a, b)  = Σ_t Σ_k  m_t · | a[k,t] − b[k,t] |      /  ( C · Σ_t m_t )\n"
    "  MSE_mask(a, b) = Σ_t Σ_k  m_t · ( a[k,t] − b[k,t] )²     /  ( C · Σ_t m_t )\n\n"
    "= trung bình sai số trên MỌI con số của các frame thật (phần đệm không tính).\n"
    "Với batch nhiều câu: cộng tử số của mọi câu, chia cho tổng số frame thật của mọi câu × C."))
story.append(P("L1 (trị tuyệt đối) ít bị kéo bởi vài sai số lớn; MSE (bình phương) phạt nặng sai số lớn. "
               "CFM dùng MSE vì đó là đúng định nghĩa flow matching; các loss “chép đáp án” dùng L1 như FastSpeech/Matcha-TTS.", "small"))

# ================================================================ 1
story.append(PageBreak())
story.append(P("1. Stage 1 — L_CFM: dạy CFM biến nhiễu thành Mel", "h1"))
story.append(P("Ý tưởng: vẽ một đường thẳng từ nhiễu x0 tới Mel thật x1. Lấy một điểm x_t trên đường đó. "
               "CFM phải đoán <b>vận tốc</b> — hướng và độ dài để đi tiếp tới x1. Trên đường thẳng, vận tốc ở mọi điểm "
               "đều bằng x1 − x0.", "p"))
story.append(code(
    "Bước 1  c* = cond_proj( PhoWhisper_enc(audio Anh) )          [512 × T]\n"
    "        s  = spk_encoder( PhoWhisper_enc(audio Anh) )        [192]\n"
    "Bước 2  x0 ~ N(0, I)                                         [100 × T]\n"
    "        t  ~ Uniform(0, 1)                                    1 số\n"
    "Bước 3  x_t = (1 − t) · x0 + t · x1                          [100 × T]   (điểm trên đường thẳng)\n"
    "        u   = x1 − x0                                        [100 × T]   (vận tốc đúng = đáp án)\n"
    "Bước 4  v   = CFM( x_t, t, c*, s )                           [100 × T]   (vận tốc dự đoán)\n"
    "Bước 5  L_CFM = MSE_mask( v, u )\n\n"
    "Train: CFM + cond_proj + spk_encoder (PhoWhisper đóng băng)."))
story.append(ex(
    "<b>Ví dụ số</b> (chỉ 1 kênh Mel, 1 frame cho dễ thấy): Mel thật x1 = 2.0; nhiễu x0 = −0.5; t = 0.3.<br/>"
    "x_t = 0.7 × (−0.5) + 0.3 × 2.0 = −0.35 + 0.60 = <b>0.25</b>. Đáp án vận tốc u = 2.0 − (−0.5) = <b>2.5</b>.<br/>"
    "Nếu CFM đoán v = 2.1 → sai số bình phương (2.1 − 2.5)² = <b>0.16</b>. Thật ra có 100 × 469 con số như vậy; "
    "L_CFM là trung bình của tất cả."))
story.append(P("Lúc dùng (suy luận): đi theo vận tốc 32 bước", "h2"))
story.append(code(
    "x ← nhiễu ~ N(0, 0.667²)            (nhiệt độ 0.667: bắt đầu gần “giữa” hơn → đọc rõ, ít lạ)\n"
    "lặp k = 0 … 31:   t_k = k / 32\n"
    "                  x_giữa = x + (1/64) · CFM( x, t_k, c, s )          (đi thử nửa bước)\n"
    "                  x ← x + (1/32) · CFM( x_giữa, t_k + 1/64, c, s )   (phương pháp trung điểm)\n"
    "Mel = x   →  Vocos  →  audio"))
story.append(ex(
    "Tiếp ví dụ: x = −0.5 (t = 0). Nếu CFM luôn đoán đúng 2.5 thì sau 32 bước: −0.5 + 32 × (2.5/32) = <b>2.0</b> = Mel thật."))
story.append(P("Vì sao loss không về 0 (~0.6–1.0)", "h2"))
story += B([
    "Cùng một điểm x_t có thể đến từ nhiều cặp (x0, x1) khác nhau — nhiều cách đọc khác nhau của cùng một câu. CFM chỉ có "
    "thể đoán <b>trung bình</b> các vận tốc đó, nên luôn còn sai số. Đây là tính chất của flow matching, không phải lỗi.",
    "Vì vậy không nhìn giá trị tuyệt đối; nhìn xu hướng và <b>WER tái tạo</b> (sinh Mel từ c* rồi cho Whisper nghe).",
])

# ================================================================ 2
story.append(PageBreak())
story.append(P("2. Stage 2 — Bridge biến câu Anh thành c (5 loss)", "h1"))
story.append(P("Bridge (Stage 2) + CFM (Stage 1) gộp lại là <b>khối sinh tiếng nói kiểu TTS</b> của hệ (cách gọi trong báo cáo): "
               "Bridge biến văn bản + ngữ nghĩa NLLB thành biểu diễn tiếng nói c, CFM biến c thành Mel.", "p"))
story.append(P("2.0 Bridge tính gì (để biết các loss so cái gì)", "h2"))
story.append(code(
    "Câu Anh \"hi\"  →  đơn vị ký tự:   [LẶNG, h, i, LẶNG]                N = 4\n"
    "Mỗi đơn vị n:   e_n = [ h_j (1024 số, token NLLB chứa ký tự đó) ; id ký tự ]\n\n"
    "a_n = W_src · h_j  +  Emb[id_n]  +  vị_trí_n                  [512]       W_src: 512 × 1024\n"
    "z   = Transformer( a_1 … a_N )   (4 lớp, mỗi ký tự nhìn cả câu) [N × 512]\n"
    "μ_n = W_mu · z_n                                              [512]       (vector của ký tự n)\n"
    "log d'_n = DurationPredictor( z, s )                           1 số / ký tự\n\n"
    "KÉO DÀI theo thời lượng d (train: d thật; suy luận: d'):\n"
    "   d = [3, 5, 7, 2]   →   T = 17 frame\n"
    "   U = [ μ1 μ1 μ1 | μ2 μ2 μ2 μ2 μ2 | μ3 × 7 | μ4 μ4 ]              [512 × 17]\n"
    "   (U = μ kéo dài theo thời gian; d' = thời lượng Bridge tự đoán)\n\n"
    "c = U + Refiner(U)    (4 khối conv dọc thời gian, làm mượt chỗ nối)  [512 × T]"))
story.append(P("Lúc train: d là thời lượng thật từ wav2vec2 nên U và c có đúng T frame như Mel thật → so được từng frame "
               "với c* và x1.", "small"))
story.append(code(
    "L_total = 1.0·L_CFM + 1.0·L_cond + 1.0·L_prior + 1.0·L_prior_mel + 0.1·L_dur\n"
    "Chỉ Bridge được cập nhật. CFM, cond_proj, spk_encoder, NLLB, PhoWhisper, wav2vec2: đóng băng."))

story.append(P("2.1 L_cond (×1) — c phải giống đáp án c*", "h2"))
story.append(code("L_cond = L1_mask( c , c* )          c, c*: [512 × T]"))
story.append(ex(
    "<b>Ví dụ</b> (giả sử vector chỉ có 2 chiều, 1 frame): c = (0.2, −0.1), c* = (0.5, 0.1).<br/>"
    "|0.2 − 0.5| + |−0.1 − 0.1| = 0.3 + 0.2 = 0.5; chia cho 2 chiều × 1 frame → L_cond = <b>0.25</b>."))
story += B([
    "<b>Ý nghĩa:</b> chưng cất — c* là thứ CFM đã quen ở Stage 1, nên Bridge chép đúng thứ đó. Tín hiệu dày: mỗi frame, "
    "mỗi chiều đều có đáp án.",
    "<b>Sàn ≈ 0.30:</b> c* được tính từ <i>một bản ghi cụ thể</i> nên chứa cả giọng, micro, ngữ điệu. Hai người đọc cùng "
    "câu cho hai c* lệch nhau ~0.30 → văn bản không thể đoán phần đó. Bridge đang ~0.40. Vì có sàn nên <b>không dùng L_cond "
    "để chọn mô hình</b>.",
])

story.append(P("2.2 L_prior (×1) — từng ký tự phải tự mang âm của nó", "h2"))
story.append(code("L_prior = L1_mask( U , c* )          U: vector ký tự đã kéo dài, TRƯỚC refiner  [512 × T]"))
story.append(ex(
    "Ví dụ trên: 3 frame đầu của c* là âm lặng, 5 frame tiếp là âm /h/. U lặp lại μ1 ba lần, μ2 năm lần → L_prior bắt μ2 "
    "phải gần <b>trung bình</b> c* của 5 frame /h/. Phần thay đổi bên trong âm (đầu âm khác cuối âm) để refiner lo."))
story += B([
    "<b>Ý nghĩa:</b> không cho Bridge dồn hết việc cho refiner. Nếu chỉ có L_cond, μ có thể vô nghĩa còn refiner (nhìn được "
    "cả vùng lân cận) tự “vẽ” c. Prior của Glow-TTS / Matcha-TTS làm đúng việc này.",
])

story.append(P("2.3 L_prior_mel (×1) — μ cũng phải đoán được Mel thật", "h2"))
story.append(code(
    "ŷ_t   = W_mel · U_t                       [100]   W_mel: 100 × 512 (một lớp tuyến tính)\n"
    "xn[k,t] = ( x1[k,t] − mean_k ) / std_k     [100 × T]   chuẩn hóa từng kênh Mel (mean/std trên frame thật của batch)\n"
    "L_prior_mel = L1_mask( ŷ , xn )"))
story.append(ex(
    "<b>Vì sao chuẩn hóa:</b> kênh tần thấp của Mel có giá trị khoảng −2, kênh tần cao khoảng −9. Không chuẩn hóa thì "
    "loss bị các kênh có biên độ lớn chi phối. Sau chuẩn hóa mọi kênh có trung bình 0, độ lệch 1."))
story += B(["<b>Ý nghĩa:</b> c* là đặc trưng trừu tượng của PhoWhisper; Mel là âm thanh thật. Ép μ đoán được thô cả Mel "
            "giúp μ chứa thông tin phát âm cụ thể. Vai trò phụ."])

story.append(P("2.4 L_dur (×0.1) — mỗi ký tự kéo dài bao nhiêu frame", "h2"))
story.append(code(
    "Đáp án:    ℓ_n = log( max(d_n, 1) )        d_n từ forced alignment wav2vec2 trên audio Anh\n"
    "Dự đoán:   log d'_n = DurationPredictor( z, s )_n\n"
    "L_dur = Σ_n k_n · ( log d'_n − ℓ_n )²  /  Σ_n k_n          k_n = 1 nếu ký tự thật, 0 nếu đệm\n\n"
    "Suy luận:  d'_n = max(1, exp(log d'_n)) × length_scale  → làm tròn → kéo dài μ"))
story.append(ex(
    "<b>Ví dụ</b>: âm /i/ thật dài d = 7 frame, đoán 5 → (log 5 − log 7)² = (1.609 − 1.946)² = <b>0.11</b>.<br/>"
    "Ký tự d = 2 đoán thành 4 → (log 4 − log 2)² = (0.693)² = <b>0.48</b>.<br/>"
    "Cả hai đều sai 2 frame nhưng ký tự ngắn bị phạt nặng gấp ~4 lần — đúng mong muốn vì gấp đôi độ dài một âm ngắn nghe "
    "sai hơn nhiều. Đó là lý do dùng log."))
story += B([
    "<b>Nhận giọng s:</b> mỗi người nói nhanh chậm khác nhau. <b>Trọng số 0.1:</b> thời lượng chỉ cần gần đúng, để lớn sẽ "
    "lấn các loss nội dung. Kiểm chứng: nhân thời lượng thêm 10–20% lúc dùng không làm ASR-BLEU tăng → d' đã sát.",
])

story.append(P("2.5 L_CFM (×1) — giám khảo âm học", "h2"))
story.append(code(
    "Giống hệt Stage 1, chỉ thay c* bằng c:\n"
    "  x_t = (1 − t)·x0 + t·x1 ;  u = x1 − x0 ;  v = CFM_đóng_băng( x_t, t, c, s )\n"
    "  L_CFM = MSE_mask( v , u )\n"
    "Gradient: dL/dc đi NGƯỢC xuyên qua CFM (không cập nhật CFM) về Bridge."))
story.append(table([
    ["Mốc tham chiếu (val)", "Giá trị L_CFM", "Ý nghĩa"],
    ["Dùng c* (đáp án)", "≈ 0.65", "Trần: CFM có điều kiện tốt nhất có thể"],
    ["Dùng c = 0 (không thông tin)", "≈ 1.10", "Đáy: CFM chỉ đoán Mel trung bình"],
    ["Bridge", "nằm giữa", "Càng gần 0.65 thì c càng mang nhiều thông tin CFM dùng được"],
], [52, 30, 92]))
story += B([
    "<b>Khác L_cond:</b> L_cond hỏi “c có giống c* từng con số không”; L_CFM hỏi “CFM có <i>dùng được</i> c để ra Mel đúng không”. "
    "Hai chiều sai khác nhau của c có thể làm hỏng Mel rất khác nhau — L_CFM biết chiều nào quan trọng.",
    "<b>Nhược điểm:</b> nhiễu (x0, t ngẫu nhiên mỗi bước) → học một mình rất chậm; cần L_cond đi kèm.",
])
story.append(table([
    ["Loss", "So cái gì ↔ cái gì", "Kích thước", "Dạy phần nào", "Nếu bỏ đi"],
    ["L_CFM", "CFM(x_t, t, c, s) ↔ x1 − x0", "100 × T", "toàn Bridge (qua CFM)", "c giống c* về số nhưng CFM dùng kém"],
    ["L_cond", "c ↔ c*", "512 × T", "đầu ra cuối", "học chậm, không ổn định"],
    ["L_prior", "U ↔ c*", "512 × T", "Transformer ký tự", "refiner gánh hết, ký tự mờ"],
    ["L_prior_mel", "W_mel·U ↔ Mel chuẩn hóa", "100 × T", "Transformer + W_mel", "μ trừu tượng hơn (phụ)"],
    ["L_dur", "log d' ↔ log d", "N", "bộ đoán thời lượng", "lúc dùng không biết nói nhanh chậm"],
], [20, 46, 18, 38, 52]))

# ================================================================ 3
story.append(PageBreak())
story.append(P("3. Adapter — nghe audio Việt thay cho chữ Việt (3 loss)", "h1"))
story.append(code(
    "audio Việt ─PhoWhisper_enc (đóng băng)─►  [768 × 50 frame/s]\n"
    "           ─2 Conv1d stride 2─►           [1024 × 12.5 frame/s]   (giảm 4 lần độ dài)\n"
    "           ─Transformer 4 lớp─►  e_1 … e_L   mỗi e_i: 1024 số = cùng “ngôn ngữ” với embedding chữ của NLLB\n"
    "           ─NLLB (đóng băng) đọc e như đọc một câu chữ Việt─►  câu Anh y_1 … y_J\n\n"
    "L = L_CE + w_kd · L_KD + w_ctc · L_CTC          (bản 1: chỉ CE ;  bản 2: w_kd = 1, w_ctc = 0.5)"))

story.append(P("3.1 L_CE — sinh đúng câu Anh đích", "h2"))
story.append(code(
    "Ở mỗi vị trí j, NLLB cho phân bố xác suất trên ~256k từ: p_trò( · | y_<j , e )\n"
    "L_CE = − (1/J) Σ_j log p_trò( y_j | y_<j , e )"))
story.append(ex(
    "Câu đích “the cat”. Ở vị trí 1, NLLB cho p(“the”) = 0.5 → −log 0.5 = 0.69; vị trí 2 p(“cat”) = 0.8 → 0.22. "
    "L_CE = (0.69 + 0.22) / 2 = <b>0.46</b>. Đoán chắc chắn đúng (p = 1) thì loss = 0."))
story += B(["<b>Câu đích</b> = câu NLLB tự dịch từ lời chép Việt đúng (không phải câu người dịch) → đúng “giọng” NLLB, và dùng "
            "được dữ liệu chỉ có lời chép Việt. <b>Bài học bản 1:</b> CE train xuống 0.14 mà val tụt → học thuộc (do lỗi nạp dữ liệu, chỉ có 600 cặp FLEURS)."])

story.append(P("3.2 L_KD — học cả phân bố của “NLLB đọc chữ” (bản 2)", "h2"))
story.append(code(
    "Thầy: NLLB đọc CHỮ Việt đúng      → logit z_thầy[j, ·]\n"
    "Trò:  NLLB đọc ĐẦU RA adapter e   → logit z_trò[j, ·]\n"
    "Ở mỗi vị trí j: lấy 64 từ có logit cao nhất của thầy (tập K_j)\n"
    "   p_thầy(w) = softmax trên 64 từ đó          log p_trò(w) = z_trò(w) − logsumexp(z_trò trên TOÀN 256k từ)\n"
    "L_KD = (1/J) Σ_j  [ − Σ_(w thuộc K_j) p_thầy(w) · log p_trò(w) ]"))
story.append(ex(
    "Một vị trí, thầy: p(“cat”) = 0.7, p(“kitten”) = 0.2, p(“dog”) = 0.1. Trò: 0.5, 0.3, 0.05.<br/>"
    "L_KD = −(0.7·log 0.5 + 0.2·log 0.3 + 0.1·log 0.05) = 0.485 + 0.241 + 0.300 = <b>1.03</b>.<br/>"
    "CE chỉ nhìn từ đúng “cat”: −log 0.5 = 0.69 — không hề biết trò đang cho “dog” quá ít hay quá nhiều. KD sửa cả "
    "“kitten” và “dog” → tín hiệu dày hơn nhiều. KD không về 0: sàn là entropy của thầy (ở đây 0.80)."))

story.append(P("3.3 L_CTC — mỗi e_i phải trông giống embedding một từ Việt, đúng thứ tự", "h2"))
story.append(code(
    "Lời chép Việt → token NLLB:  q_1 … q_M        (VD “con mèo” → [_con, _mèo], M = 2)\n"
    "Bảng khóa: K token có trong batch + 1 “trống” (blank, học được), mỗi khóa 1024 số E_k\n"
    "logit[i, k] = 10 · cos( e_i , E_k )          (cos từ −1 đến 1 → logit từ −10 đến 10)\n"
    "p[i, ·] = softmax( logit[i, ·] )\n"
    "L_CTC = − log Σ_(mọi cách căn π)  Π_i  p[i, π_i]     / M\n"
    "        π: mỗi frame i gán 1 khóa sao cho bỏ trống + gộp lặp liên tiếp thì ra đúng q_1 … q_M"))
story.append(ex(
    "L = 4 frame, đích [_con, _mèo]. Các cách căn hợp lệ gồm: (con, con, mèo, trống), (trống, con, mèo, mèo), "
    "(con, trống, trống, mèo)… CTC cộng xác suất của <b>tất cả</b> các cách → adapter không cần biết trước frame nào là "
    "từ nào, chỉ cần đúng thứ tự."))
story += B(["<b>Ý nghĩa:</b> ép đầu ra adapter nằm đúng “ngôn ngữ” đầu vào của NLLB (giống embedding chữ thật), không đi tắt "
            "bằng tín hiệu lạ. <b>Che thời gian</b> (không phải loss): xóa ngẫu nhiên 2 đoạn ≤ 10% đặc trưng audio lúc train "
            "để adapter dựa vào ngữ cảnh, khó học thuộc."])

# ================================================================ 4
story.append(P("4. Thước đo (không phải loss) — dùng để chọn mô hình", "h1"))
story.append(table([
    ["Thước đo", "Tính thế nào", "Dùng khi"],
    ["<b>ASR-BLEU</b>", "Whisper chép lời audio sinh ra → BLEU với câu tham chiếu (đếm cụm 1–4 từ trùng, phạt câu quá ngắn)",
     "Chọn checkpoint Stage 2; so các hệ"],
    ["S2TT-BLEU", "BLEU của câu dịch văn bản trước khi sinh tiếng", "Tách lỗi dịch khỏi lỗi sinh tiếng"],
    ["WER tái tạo", "Whisper nghe Mel sinh từ c* → tỉ lệ từ sai", "Đánh giá Stage 1"],
    ["SECS", "cos( x-vector(audio nguồn), x-vector(audio sinh) ), x-vector của WavLM-SV độc lập", "Độ giữ giọng"],
    ["RTF", "thời gian xử lý / độ dài audio sinh ra (< 1 = nhanh hơn thời gian thực)", "Tốc độ"],
], [24, 100, 50]))
story.append(P("Loss giảm chưa chắc chất lượng tăng (fine-tune chung: L_CFM val 1.20 → 1.05 nhưng ASR-BLEU 24.6 → 23.6). "
               "Quyết định luôn dựa vào thước đo nghe được, trên tập cố định, chạy lại ≥ 3 lần (dao động ~0.65 BLEU).", "small"))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Giải thích các hàm loss — S2ST Việt–Anh", author="S2ST")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("✓", OUT)

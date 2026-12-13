# Thực hành đánh giá trong các bài báo S2ST (Speech-to-Speech Translation)

> Ghi chú nghiên cứu (13/12/2026). Bối cảnh: hệ Vi→En đánh giá trên 50 câu FLEURS test; ASR-BLEU bằng `openai/whisper-small` + SacreBLEU (lowercase, bỏ dấu câu, bootstrap 95% CI); S2TT BLEU; SECS; Mel L1; RTF; dao động ~0.65 ASR-BLEU giữa các lần chạy (nhiễu lấy mẫu flow-matching); chưa có MOS.
> Ký hiệu: **[đã đọc]** = nội dung lấy từ nguồn mở ra đọc trong phiên này; **[chưa kiểm]** = kiến thức nền, chưa mở lại nguồn để kiểm, cần xác minh trước khi trích dẫn trong luận văn.

## 1. ASR-BLEU: chọn mô hình ASR, chuẩn hóa văn bản, bẫy; whisper-small có chấp nhận được không?

### Takeaway
Không có chuẩn duy nhất: công thức fairseq S2UT dùng `wav2vec2-large-960h-lv60-self`, họ Seamless dùng Whisper-Large(-v2)/Medium với **Whisper normalizer**, các bài TTS/S2ST gần đây dùng Whisper-large-v3. Con số tuyệt đối phụ thuộc mạnh vào mô hình ASR và cách chuẩn hóa, nên **chỉ so sánh được khi mọi hệ (kể cả baseline) cùng chấm bằng một pipeline**. whisper-small chấp nhận được cho so sánh nội bộ nếu khai báo rõ, nhưng nên chạy lại thêm bằng Whisper-large-v3 (hoặc ít nhất 1 ASR thứ hai) để chứng minh thứ hạng không đổi.

### Cited Findings
- Công thức fairseq "Direct S2ST with discrete units" tính ASR-BLEU = ASR rồi sacreBLEU; mô hình ASR tiếng Anh là "Wav2Vec 2.0 Large (LV-60) + Self Training / 960h" (`wav2vec_vox_960h_pl.pt`, trên HF là `facebook/wav2vec2-large-960h-lv60-self`); tham chiếu được làm sạch bằng text cleaner của keithito/tacotron; không nêu tokenizer/case cho sacreBLEU **[đã đọc]** — [fairseq S2UT docs](https://github.com/facebookresearch/fairseq/blob/main/examples/speech_to_speech/docs/direct_s2st_discrete_units.md)
- SeamlessExpressive/Seamless (2023): ASR-BLEU dùng Whisper-Large, temperature 0, greedy; hypothesis và reference được chuẩn hóa theo Radford et al. (2022) (Whisper normalizer), tokenizer sacreBLEU 13a (char-level cho zh/ja/th/lo/my). Bài nêu rằng SeamlessM4T (2023) bản đầu dùng Whisper-Large-v2 cho eng→X và Whisper-Medium cho X→eng **[đã đọc]** — [Seamless, arXiv 2312.05187](https://arxiv.org/html/2312.05187v1)
- README đánh giá M4T (bản fork, không phải repo chính thức) ghi: large-v2 cho đích không phải tiếng Anh, `medium.en` cho tiếng Anh; greedy, temperature 0, truyền ngôn ngữ đích cho Whisper; chạy Whisper-normalizer trên cả reference lẫn output. README này đồng thời có câu nói dùng reference/prediction "raw" → mâu thuẫn nội bộ, phạm vi chưa rõ **[đã đọc, nguồn thứ cấp]** — [M4T eval README (fork)](https://github.com/ccoreilly/seamless_communication/blob/main/docs/m4t/eval_README.md)
- Translatotron 2 (2021/ICML 2022): ASR của Park et al. (2020) train trên LibriSpeech + LibriLight; transcript **lowercase, bỏ dấu câu trừ dấu nháy đơn (apostrophe)**, so với văn bản tham chiếu; Fisher dùng 4 reference **[đã đọc]** — [Translatotron 2, arXiv 2107.08661](https://arxiv.org/html/2107.08661v5)
- F5-TTS (2024): WER tiếng Anh bằng Whisper-large-v3, tiếng Trung bằng Paraformer-zh; phụ lục thêm ASR HuBERT-large cho LibriSpeech (tức là báo cáo song song 2 ASR) **[đã đọc]** — [F5-TTS, arXiv 2410.06885](https://arxiv.org/html/2410.06885v3)
- Một bài S2ST 2026 dùng Whisper-large-v3 (en) / Paraformer-zh và chấm lại cùng audio bằng ASR thứ hai: điểm dịch chuyển nhưng kết luận chính giữ nguyên; nêu rõ ASR-BLEU thừa hưởng thiên lệch của ASR **[theo snippet tìm kiếm, chưa mở toàn văn]** — [SimulS2ST-Omni, arXiv 2607.19810](https://arxiv.org/pdf/2607.19810)
- Salesky et al. (2021): BLEU/ASR-BLEU phụ thuộc chính tả chuẩn hóa và ASR chất lượng cao; không phù hợp cho phương ngữ/không chuẩn hóa **[theo snippet]** — [Assessing Evaluation Metrics for S2ST, arXiv 2110.13877](https://arxiv.org/pdf/2110.13877)
- Besacier et al. (BLASER-hướng textless): ASR-BLEU mức câu tương quan kém với BLEU văn bản ngay cả với Whisper-large **[theo snippet]** — [A Textless Metric for Speech-to-Speech Comparison, arXiv 2210.11835](https://arxiv.org/pdf/2210.11835)
- Seamless dùng thêm chrF và BLASER 2.0 cạnh BLEU cho chất lượng dịch **[đã đọc]** — [Seamless, arXiv 2312.05187](https://arxiv.org/html/2312.05187v1)

### Inferences
- Chuẩn hóa của dự án (lowercase + bỏ dấu câu) gần với Translatotron 2 nhưng **khác Whisper EnglishTextNormalizer** (chuẩn hóa số "twenty five"↔"25", chính tả Anh–Mỹ, dạng rút gọn...). Với FLEURS (nhiều số, đơn vị), khác biệt này có thể đổi vài điểm BLEU. Khuyến nghị: chuyển sang `whisper_normalizer`/`transformers` `EnglishTextNormalizer` cho cả hyp và ref (giống Seamless), và ghi rõ trong luận văn.
- whisper-small: lỗi ASR cao hơn large-v3 → ASR-BLEU tuyệt đối thấp hơn đều cho mọi hệ, và có thể phạt mạnh hơn audio kém tự nhiên (của hệ mình) so với audio TTS sạch (XTTS/Seamless) → có thể **phóng đại khoảng cách** giữa hệ mình và baseline. Nên báo cáo thêm bảng chấm bằng Whisper-large-v3 (chi phí thấp vì chỉ 50–350 câu) và kiểm tra thứ hạng có giữ không.
- Luôn báo cáo kèm "ASR-BLEU của audio tham chiếu thật" (trần trên do ASR) và "S2TT BLEU" (văn bản trung gian) — dự án đã có S2TT; khoảng chênh S2TT − ASR-BLEU là mất mát ở khâu tiếng nói.
- Không so sánh con số tuyệt đối với bài khác trừ khi cùng ASR + normalizer + tập test; khi trích Seamless từ bài báo thì ghi rõ khác pipeline. Tốt nhất là tự chạy lại baseline (dự án đã làm vậy cho Seamless/XTTS — điểm mạnh).

### Gaps
- Chưa xác minh trực tiếp trong bài SeamlessM4T v1 (arXiv 2308.11596) dòng chính xác về Whisper-Medium vs medium.en cho X→eng (hai nguồn hơi lệch).
- Không tìm được nghiên cứu định lượng so sánh whisper-small vs large-v3 trên ASR-BLEU S2ST; WER Whisper trên LibriSpeech theo kích cỡ mô hình nằm trong bài Whisper (Radford et al. 2022, https://arxiv.org/abs/2212.04356) **[chưa kiểm]**.
- Chưa đọc lại bài SacreBLEU (Post 2018, https://arxiv.org/abs/1804.08771) trong phiên này; điểm chính cần dẫn **[chưa kiểm]**: báo cáo chữ ký (signature) SacreBLEU (tokenizer, case, smoothing, version) để tái lập được.

## 2. Kích thước tập test và kiểm định thống kê

### Takeaway
50 câu là **quá nhỏ** so với thông lệ: FLEURS có 350 câu test/ngôn ngữ (mỗi câu tới 3 bản ghi), các bài S2ST/TTS dùng hàng trăm–hàng nghìn mẫu. Koehn (2004) cho thấy ngay với 100 câu đã xuất hiện nhiều kết luận sai hơn hẳn so với 300 câu. Nên chấm toàn bộ tập test FLEURS vi→en, dùng **paired bootstrap** (hoặc approximate randomization) khi so 2 hệ, và báo cáo trung bình ± độ lệch qua nhiều seed.

### Cited Findings
- FLEURS: dùng dev+devtest của FLoRes-101 (2009 câu) chia thành train/dev/test = 1509/150/350 câu; mỗi câu 0–3 bản ghi; người nói tách biệt giữa train/dev và test; số clip test thực tế khác nhau theo ngôn ngữ và theo bản phát hành **[theo snippet + trang bài báo]** — [FLEURS, arXiv 2205.12446](https://arxiv.org/abs/2205.12446v1)
- SeamlessExpressive Bảng 20: FLEURS dev 3.784 / test 7.438 mẫu (tổng các hướng), mExpresso test 33.694, mDRAL test 2.293 **[đã đọc]** — [Seamless, arXiv 2312.05187](https://arxiv.org/html/2312.05187v1)
- F5-TTS: LibriSpeech-PC test-clean (1.127 mẫu, 4–10 s), Seed-TTS test-en 1.088 mẫu, test-zh 2.020 mẫu **[đã đọc]** — [F5-TTS](https://arxiv.org/html/2410.06885v3)
- Translatotron 2: MOS và speaker-similarity MOS trên 1.000 mẫu ngẫu nhiên, báo cáo CI 95% **[đã đọc]** — [Translatotron 2](https://arxiv.org/html/2107.08661v5)
- Koehn (2004): BLEU trên 100 khối 300 câu liên tiếp dao động 21%–37%; lấy mẫu "rải" (broad sample) khắp corpus giảm xuống 27%–31% → tập nhỏ phải lấy đại diện, không lấy câu liền nhau **[đã đọc]** — [Koehn 2004, EMNLP](https://aclanthology.org/W04-3250.pdf)
- Koehn (2004): bootstrap 1000 lần, bỏ 25 trên/25 dưới cho CI 95%; CI này đúng ~97% trường hợp. Paired bootstrap: hệ A thắng ≥95% số lần lặp → kết luận A tốt hơn ở mức 95% **[đã đọc]** — [Koehn 2004](https://aclanthology.org/W04-3250.pdf)
- Koehn (2004): với 300 câu, kết luận đáng tin nếu chênh BLEU thật ≥ khoảng 2–3 điểm; chênh thật 0,5 BLEU thì chỉ 12/100 tập cho kết luận có ý nghĩa; "với tập chỉ 100 câu, quan sát thấy nhiều kết luận sai hơn, gợi ý có thể quá nhỏ" **[đã đọc]** — [Koehn 2004](https://aclanthology.org/W04-3250.pdf)
- Paired bootstrap được dùng rộng rãi; Clark et al. (2014) so sánh với approximate randomization **[theo snippet]** — [W14-3333](https://mirror.aclweb.org/acl2014/W14-33/pdf/W14-3333.pdf)

### Inferences
- Với 50 câu, CI 95% của ASR-BLEU nhiều khả năng rộng cỡ ±3–5 điểm (ước lượng, cần đo bằng bootstrap thực tế) → chênh 26.8 vs 25.3 (cascade vs Seamless) chắc chắn không có ý nghĩa; chênh 19.7 vs 10.95 có lẽ có ý nghĩa. Phải kiểm bằng **paired** bootstrap (cùng chỉ số mẫu cho hai hệ), không phải so hai CI độc lập.
- FLEURS vi test có ~350 câu duy nhất (số clip có thể nhiều hơn do nhiều người đọc) → chấm toàn bộ là khả thi (RTF 0.066). Nếu chi phí baseline lớn (Seamless/XTTS), tối thiểu dùng toàn bộ cho hệ mình + paired bootstrap trên ≥200–350 câu cho các cặp so sánh chính.
- Nếu buộc phải giữ tập con, lấy mẫu ngẫu nhiên có seed cố định rải khắp tập (theo bài học "broad sample" của Koehn), công bố danh sách ID.

### Gaps
- Chưa xác minh số clip test FLEURS `vi_vn` chính xác của bản HF dự án đang dùng — cần đếm trực tiếp.
- Không tìm được hướng dẫn chính thức (ví dụ checklist hội nghị) về cỡ tập test tối thiểu cho S2ST.

## 3. Speaker similarity (giữ giọng), đặc biệt khi khác ngôn ngữ

### Takeaway
Thông lệ hiện nay là cosine giữa embedding của mô hình xác minh người nói **WavLM-large (+ head ECAPA-TDNN, từ UniSpeech/microsoft)** — gọi là SIM-o trong TTS (so với audio gốc) và VSim trong SeamlessExpressive (so với audio nguồn). ECAPA SpeechBrain và Resemblyzer cũng gặp nhưng kém "chuẩn" hơn. Đo khác ngôn ngữ có thêm khó khăn: embedding lẫn thông tin ngôn ngữ, và người chấm cũng khó đánh giá.

### Cited Findings
- F5-TTS: SIM-o = cosine embedding của mô hình xác minh người nói dựa trên WavLM-large, giữa giọng sinh ra và ground truth **[đã đọc]** — [F5-TTS](https://arxiv.org/html/2410.06885v3)
- SeamlessExpressive: VSim (vocal style similarity) = cosine giữa embedding của audio sinh và audio **nguồn**, dùng "bộ mã hóa dựa trên WavLM đã huấn luyện trước" (Chen et al., 2022) **[đã đọc]** — [Seamless](https://arxiv.org/html/2312.05187v1)
- Translatotron 2: speaker-similarity MOS 5 mức, so audio nguồn tiếng Tây Ban Nha với audio dịch tiếng Anh, 1.000 cặp, CI 95%; nêu đánh giá giống giọng xuyên ngôn ngữ khó hơn cho người chấm, và độ giống bị giới hạn bởi độ giống của chính dữ liệu đích khi train **[đã đọc + snippet]** — [Translatotron 2](https://arxiv.org/html/2107.08661v5)
- Các bài S2ST gần đây mô tả speaker similarity = cosine embedding nguồn vs bản dịch với WavLM-Large + ECAPA-TDNN; S2SCORE (2026) là metric học được, báo Spearman 0,857–0,870 với đánh giá người về giống giọng trên các cặp ngôn ngữ **[theo snippet]** — [S2SCORE, arXiv 2611.29557](https://arxiv.org/pdf/2611.29557); [COMPASS, arXiv 2606.03241](https://arxiv.org/pdf/2606.03241)
- VALL-E X: sinh từ văn bản oracle (thành TTS xuyên ngôn ngữ) không làm điểm ASV tăng đáng kể → khả năng chuyển giọng ít phụ thuộc chất lượng dịch **[theo snippet]** — [VALL-E X, arXiv 2303.03926](https://arxiv.org/pdf/2303.03926)
- IWSLT 2026 có track Cross-Lingual Voice Cloning **[theo snippet]** — [IWSLT 2026 CLVC](https://aclanthology.org/2026.iwslt-1.12.pdf)

### Inferences
- SECS của dự án cần ghi rõ mô hình embedding. Nếu đang dùng chính `spk_encoder`/encoder nội bộ thì có nguy cơ **tự chấm điểm cho mình** (model đã tối ưu theo cùng không gian embedding) → phải đổi sang bộ chấm độc lập: WavLM-large-SV (`microsoft/wavlm-base-plus-sv` là bản nhỏ trên HF; bản chuẩn SIM-o là WavLM-large + ECAPA từ repo UniSpeech) hoặc ECAPA SpeechBrain `spkrec-ecapa-voxceleb`.
- Thêm các mốc tham chiếu để diễn giải SECS xuyên ngôn ngữ: (a) SECS(audio Việt nguồn, audio Anh tham chiếu của **người khác** trong FLEURS) = mốc "khác người"; (b) SECS giữa hai câu Việt của cùng người = mốc trần; (c) SECS của MMS-TTS (giọng cố định) = mốc "không giữ giọng". Không có các mốc này, con số 0.70 khó diễn giải.

### Gaps
- Chưa mở repo UniSpeech để xác nhận đường dẫn checkpoint WavLM-large+ECAPA chính xác (thường dẫn: https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification) **[chưa kiểm]**.
- Không tìm được con số định lượng về mức "phạt" của khác ngôn ngữ (Vi vs En) lên cosine ECAPA/WavLM.

## 4. Độ tự nhiên: MOS, proxy tự động (UTMOS, DNSMOS, NISQA), prosody (AutoPCP)

### Takeaway
Bài báo lớn vẫn dùng MOS/CMOS/SMOS do người chấm; proxy tự động phổ biến nhất trong TTS gần đây là **UTMOS** (F5-TTS dùng ở phụ lục). SeamlessExpressive dùng AutoPCP + công cụ nhịp điệu (rate, pause) cho prosody. Với luận văn không có MOS, nên báo UTMOS (và tùy chọn DNSMOS) + một bài nghe nhỏ có CI.

### Cited Findings
- UTMOS (Saeki et al., INTERSPEECH 2022, UTokyo-SaruLab): dự đoán MOS bằng ensemble "strong learners" (mô hình SSL fine-tune) và "weak learners"; đạt điểm cao nhất ở nhiều chỉ số trong cả track chính và OOD của VoiceMOS Challenge 2022 **[đã đọc abstract]** — [UTMOS, arXiv 2204.02152](https://arxiv.org/abs/2204.02152)
- F5-TTS dùng UTMOS làm thước đo khách quan về tự nhiên (phụ lục); chủ quan: CMOS (−3..+3, so với reference) và SMOS (1–5, bước 0,5) với 20 người bản ngữ, 30 lượt **[đã đọc]** — [F5-TTS](https://arxiv.org/html/2410.06885v3)
- Translatotron 2: MOS tự nhiên 5 mức, 1.000 mẫu, CI 95% **[đã đọc]** — [Translatotron 2](https://arxiv.org/html/2107.08661v5)
- SeamlessExpressive: MOS cho chất lượng tiếng nói; Prosodic Consistency Protocol (PCP) sửa đổi do người chấm; tự động: AutoPCP (mô hình học dự đoán độ nhất quán prosody mức câu) và bộ công cụ nhịp điệu — Rate = tương quan Spearman tốc độ nói nguồn/đích, Pause = điểm căn chỉnh khoảng lặng có trọng số **[đã đọc]** — [Seamless](https://arxiv.org/html/2312.05187v1)

### Inferences
- Bộ tối thiểu: UTMOS (trên audio sinh + audio tham chiếu thật làm mốc) cho mọi hệ. Vì UTMOS train trên tiếng Anh (Blizzard/VCC), áp dụng cho đầu ra tiếng Anh là hợp lý.
- Bài nghe nhỏ khả thi cho luận văn: ~10–15 người, ~20 câu × mỗi hệ, MOS 1–5 (hoặc MUSHRA/CMOS so cặp), báo trung bình ± CI 95%. Nên nêu rõ giới hạn (người chấm không chuyên, không bản ngữ).
- Dự án đã có Rate (tốc độ nói) theo ghi chú worklog; có thể bổ sung tương quan Spearman tốc độ nguồn/đích kiểu SeamlessExpressive như một chỉ số prosody rẻ.

### Gaps
- Chưa kiểm trực tiếp mức độ chấp nhận DNSMOS (Reddy et al., Microsoft, 2021–2022) và NISQA (Mittag et al., 2021) trong bài S2ST; theo hiểu biết nền, DNSMOS/NISQA gặp nhiều hơn ở speech enhancement, UTMOS phổ biến hơn ở TTS **[chưa kiểm]**.
- Chưa có giao thức chi tiết số người chấm/mục của SeamlessExpressive (Mục 7.3 không nằm trong phần đã đọc).
- Có UTMOSv2 (VoiceMOS 2024) — chưa xác minh **[chưa kiểm]**.

## 5. Báo cáo độ trễ/hiệu năng (RTF, phần cứng, số tham số)

### Takeaway
RTF thường = thời gian suy luận / thời lượng audio sinh ra, nhưng định nghĩa và điều kiện khác nhau giữa các bài; bắt buộc nêu GPU, batch size, số bước ODE (NFE), có/không tính ASR/MT/vocoder, warm-up. Số tham số nên tách "huấn luyện được" và "tổng khi suy luận".

### Cited Findings
- F5-TTS: RTF 0,15, tính từ thời gian suy luận sinh 10 s tiếng nói trên NVIDIA RTX 3090; không nêu công thức tường minh; báo cáo NFE 16/32, solver Euler, CFG 2, sway sampling −1 **[đã đọc]** — [F5-TTS](https://arxiv.org/html/2410.06885v3)
- SeamlessStreaming/Seamless đo độ trễ streaming bằng Ending Offset và Average Lagging điều chỉnh (khác RTF offline) **[đã đọc]** — [Seamless](https://arxiv.org/html/2312.05187v1)

### Inferences
- Bảng RTF của luận văn nên có: GPU (tên + VRAM), precision (fp32/fp16), batch=1, NFE=32, có tính PhoWhisper + NLLB + CFM + Vocos (end-to-end) hay không, warm-up loại trừ, trung bình trên N câu. Nên tách RTF theo khối (ASR, MT, Bridge, CFM, vocoder) — điều này cũng làm rõ lợi thế tốc độ.
- Số tham số: hệ hai lượt có ~240M + 600M đóng băng + ~20M train — phải báo tổng khi suy luận (~900M) cạnh số tham số huấn luyện, nếu không reviewer sẽ cho là trình bày lệch khi so với Seamless (2,3B) / XTTS.

### Gaps
- Chưa thu thập định nghĩa RTF của Matcha-TTS/Voicebox/E2-TTS trong phiên này **[chưa kiểm]**.

## 6. Phương sai của bộ sinh diffusion/flow-matching

### Takeaway
Thông lệ rõ nhất: **F5-TTS báo trung bình của 3 lần sinh với 3 seed ngẫu nhiên** cho cả mô hình đề xuất lẫn baseline mã nguồn mở. Với dao động ~0,65 ASR-BLEU đã quan sát, nên làm tương tự (≥3 seed, báo mean ± std) và cố định seed để tái lập.

### Cited Findings
- F5-TTS: kết quả chính và ablation báo trung bình của ba lần sinh với seed ngẫu nhiên khác nhau, cho mô hình đề xuất và các baseline mã nguồn mở **[đã đọc]** — [F5-TTS](https://arxiv.org/html/2410.06885v3)
- Seamless: ASR dùng temperature 0 + greedy để phần chấm điểm là xác định **[đã đọc]** — [Seamless](https://arxiv.org/html/2312.05187v1)

### Inferences
- Phân biệt 2 nguồn biến thiên: (a) mẫu câu (bootstrap trên câu) và (b) nhiễu sinh (seed). Báo cả hai: mean ± std qua 3–5 seed, và CI bootstrap trên câu (có thể gộp: bootstrap trên câu với điểm trung bình theo seed).
- Kết luận ablation chỉ đáng tin khi chênh lớn hơn cả std giữa seed (~0,65) lẫn nửa độ rộng CI bootstrap; với hiệu ứng nhỏ (ví dụ quét tốc độ nói "trong sai số"), nên ghi rõ là không có ý nghĩa thay vì xếp hạng.
- Cũng áp dụng cho baseline có lấy mẫu (XTTS, F5-TTS): chạy cùng số seed, nếu không thì ghi rõ.

### Gaps
- Không tìm thấy bài S2ST (khác TTS) mô tả tường minh việc lấy trung bình nhiều seed; có thể vì đa số hệ S2ST cũ dùng decoder xác định (unit + vocoder).

## 7. Checklist đánh giá tối thiểu nhưng thuyết phục cho luận văn S2ST (tổng hợp)

### Takeaway
Danh sách dưới đây là suy luận tổng hợp từ các nguồn trên (không phải chuẩn chính thức).

### Cited Findings
- Cơ sở: pipeline ASR-BLEU + normalizer của Seamless [link](https://arxiv.org/html/2312.05187v1); trung bình 3 seed + WavLM SIM + UTMOS + RTF có phần cứng của F5-TTS [link](https://arxiv.org/html/2410.06885v3); bootstrap/paired bootstrap của Koehn [link](https://aclanthology.org/W04-3250.pdf); MOS + CI 95% của Translatotron 2 [link](https://arxiv.org/html/2107.08661v5); tập test 350 câu FLEURS [link](https://arxiv.org/abs/2205.12446v1).

### Inferences
1. **Tập test:** toàn bộ FLEURS vi→en test (~350 câu; công bố số clip thực tế và cách chọn clip khi một câu có nhiều bản ghi). Nếu thiếu tài nguyên cho baseline, tập con ≥200 câu lấy ngẫu nhiên có seed, công bố ID.
2. **ASR-BLEU:** chấm chính bằng Whisper-large-v3 (greedy, temp 0, ép ngôn ngữ en) + Whisper EnglishTextNormalizer cho cả hyp và ref; báo thêm whisper-small (hoặc wav2vec2-large-960h-lv60-self) như kiểm tra độ bền thứ hạng. Báo chữ ký SacreBLEU. Kèm chrF (và tùy chọn BLASER 2.0/COMET trên transcript).
3. **Mốc trần/sàn:** ASR-BLEU của audio tham chiếu thật; S2TT BLEU văn bản trung gian; cascade cùng khối dịch (PhoWhisper-small + NLLB + TTS) — dự án đã có.
4. **Thống kê:** CI 95% bootstrap (1000 lần) cho mỗi hệ; **paired bootstrap** p-value cho mỗi so sánh chính (hệ mình vs từng baseline, mỗi ablation vs bản đầy đủ). Hệ sinh ngẫu nhiên: 3 seed, mean ± std.
5. **Giữ giọng:** SIM bằng bộ chấm độc lập (WavLM-large+ECAPA hoặc ECAPA SpeechBrain), không dùng encoder giọng của chính mô hình; kèm mốc khác-người / cùng-người / giọng-cố-định.
6. **Tự nhiên:** UTMOS cho mọi hệ + audio thật; nếu được, bài nghe nhỏ MOS/CMOS (10–15 người, ~20 câu/hệ, CI 95%).
7. **Prosody (tùy chọn):** tương quan tốc độ nói nguồn/đích (kiểu SeamlessExpressive Rate), tỉ lệ thời lượng.
8. **Hiệu năng:** RTF end-to-end + theo khối, GPU, precision, batch, NFE; tham số tổng khi suy luận và tham số huấn luyện.
9. **Mel L1:** chỉ báo phụ (giọng/nội dung lệch thời gian làm Mel L1 kém ý nghĩa khi khác người nói), không dùng để xếp hạng chính.
10. **Tái lập:** công bố script chấm, phiên bản mô hình ASR/normalizer, seed, danh sách câu.

### Gaps
- Không có nguồn chính thức quy định checklist cho luận văn; mục này là đề xuất suy luận.
- Chưa kiểm StyleS2ST, UnitY, Translatotron 3, Voicebox, VALL-E, Matcha-TTS trực tiếp trong phiên này (giới hạn số lượt gọi công cụ) — nên bổ sung nếu cần trích dẫn cụ thể.

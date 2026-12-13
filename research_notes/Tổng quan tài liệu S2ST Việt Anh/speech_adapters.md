# Adapter tiếng nói nối encoder tiếng nói (đóng băng) với mô hình dịch văn bản / LLM (đóng băng) — chưng cất từ đường chữ

> Bối cảnh so sánh: adapter của dự án (2 Conv1d stride 50→12.5 Hz + Transformer 4 lớp, ~52M) nối PhoWhisper-small (đóng băng) vào embedding đầu vào NLLB-200-600M (đóng băng). v1 (CE dịch, ~3k cặp FLEURS + audio Việt tổng hợp): S2TT 13.21 so với đường chữ 20.01 (50 câu FLEURS test). v2 (~130h ASR Việt, KD mức chuỗi + KD mức từ top-64 + CTC về token NLLB + che thời gian): val S2TT 19.10 ở bước 3000.
> Ghi chú: số liệu đánh dấu "(từ trí nhớ, chưa kiểm)" là chưa xác minh trực tiếp trong phiên nghiên cứu này.

## 1. Không gian thiết kế đã có: length adaptor / connector giữa encoder tiếng nói và MT/LLM

### Takeaway
Thiết kế "encoder tiếng nói đóng băng + bộ nén độ dài + Transformer nhỏ → embedding của MT/LLM đóng băng" là dòng chính đã được khảo sát kỹ (SeamlessM4T, LNA, ZeroSwot, Speech-LLM connectors, STE 2024). Cái mới của dự án không nằm ở kiến trúc mà ở bối cảnh: Việt→Anh, chỉ dùng dữ liệu ASR Việt, NLLB-600M đóng băng hoàn toàn, và tổ hợp KD chuỗi + KD từ + CTC về token NLLB.

### Cited Findings
- **SeamlessM4T (Meta, 2023)**: encoder Conformer khởi tạo từ w2v-BERT 2.0 → length adaptor (M-Adaptor sửa đổi của Zhao et al. 2022) → decoder văn bản khởi tạo từ NLLB — [arXiv 2411.17666 mô tả](https://arxiv.org/pdf/2411.17666); [SeamlessM4T paper](https://arxiv.org/pdf/2308.11596). Hệ số nén được các bài thứ cấp ghi là 8× (conv thời gian / attention pooling) — [Fleurs-SLU 2501.06117](https://arxiv.org/pdf/2501.06117); [SimulSeamless 2406.14177](https://arxiv.org/pdf/2406.14177). (Con số 8× lấy từ nguồn thứ cấp.) Lưu ý: SeamlessM4T fine-tune toàn bộ với dữ liệu ST lớn, không phải adapter-only.
- **LNA — Li et al., ACL 2021, "Multilingual Speech Translation from Efficient Finetuning of Pretrained Models"**: wav2vec 2.0 + decoder mBART, chỉ fine-tune LayerNorm và attention (<10% tham số); bản ACL báo SOTA 36 hướng CoVoST 2, vượt cascade ở 26 hướng, +6.4 BLEU TB En-X, +6.7 X-En (bản arXiv v4 ghi 34 hướng, +5.1 X-En — các phiên bản lệch nhau) — [ACL Anthology](https://aclanthology.org/2021.acl-long.68); [arXiv 2010.12829](https://arxiv.org/abs/2010.12829). Có dùng dữ liệu ST có giám sát.
- **CTC compression — Gaido et al., EACL 2021**: gộp các frame liên tiếp cùng nhãn CTC (dự đoán từ lớp trung gian) để nén chuỗi theo nội dung âm vị; +1.3–1.5 BLEU so với baseline mạnh (En-It, En-De), giảm >10% bộ nhớ — [arXiv 2102.01578](https://arxiv.org/abs/2102.01578); [ACL Anthology](https://aclanthology.org/2021.eacl-main.57).
- **Connector cho Speech-LLM (ASR)** — "Connecting Speech Encoder and Large Language Model for ASR" (Yu et al., 2023, ICASSP 2024): so FC, cross-attention nhiều đầu, Q-Former; Q-Former cho WER thấp nhất chỉ với 80 token đầu ra; cross-attention kém nhất dù nhiều tham số gấp ~6 lần; đề xuất segment-level Q-Former cho audio dài — [arXiv 2309.13963](https://arxiv.org/abs/2309.13963).
- **So sánh adapter cho ASR và ST (2024)**: encoder tiếng nói ảnh hưởng lớn nhất; lựa chọn adapter ảnh hưởng vừa phải, phụ thuộc cặp encoder/LLM; Whisper encoder ra 50 frame/s, SeamlessM4T 6.25 frame/s — [arXiv 2409.17044](https://arxiv.org/pdf/2409.17044v3).
- **"Aligning Pre-trained Models for Spoken Language Translation" (2024)** — gần nhất với kiến trúc dự án: ASR đóng băng + MT đóng băng, chỉ train connector. STE = 2 lớp Conv1D nén 4× + Transformer encoder + chiếu sang chiều MT; 6 lớp ≈ 10.7–12.0M tham số (<5% mô hình). Train bằng CE trên How2 ST (300h En→Pt). Test BLEU: cascade 40.4 → ECD STE-6 44.8 (vượt cascade +4.4), E2E baseline 45.2. Độ sâu STE 6/4/2: 44.8/44.4/42.9; Q-Former 6/4/2: 43.9/42.6/40.2; Q-Former nhạy số query. Dữ liệu ít: 17h/51h/153h/300h → 25.0/38.3/43.3/44.8 — [arXiv 2411.18294](https://arxiv.org/html/2411.18294v1). Lưu ý: cascade ở đây yếu (ASR WER 12.2%) và dùng dữ liệu ST có giám sát, không phải chỉ ASR.
- **ComSL (Microsoft, NeurIPS 2023)**: ghép mô hình tiếng nói (Whisper) + mô hình ngôn ngữ (mBART) với học xuyên phương thức; 31.5 BLEU TB X→En trên 21 ngôn ngữ CoVoST2; vượt USM, Whisper, cascade Whisper+mBART lần lượt 0.8, 1.8, 1.0 BLEU — [arXiv 2305.14838](https://arxiv.org/pdf/2305.14838); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b6262f7a34e5d641cdb3d33dc9ad1a5a-Abstract.html). Có fine-tune và dùng dữ liệu ST.
- **BLSP-KD (2024)**: adapter CFormer = 4 lớp Transformer trước CIF + khối CIF + 4 lớp sau CIF; CIF cắt tiếng nói thành đúng n trạng thái = số token bản chép → khớp 1-1 token tiếng nói/văn bản. Encoder Whisper-large-v2, LLM Qwen-7B-chat, thường chỉ train adapter — [arXiv 2405.19041](https://arxiv.org/html/2405.19041v1).
- **ZeroSwot (Findings ACL 2024)**: nén CTC 2 cấp — frame→ký tự (mean-pool frame cùng nhãn, bỏ blank) rồi ký tự→subword NLLB bằng Transformer 3 lớp (~35M) với token `<cls>`; đầu ra thay lớp embedding của NLLB (encoder+decoder NLLB đóng băng) — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2).

### Inferences
- Adapter của dự án (2 Conv stride → 12.5 Hz + Transformer 4 lớp) về bản chất là STE / length adaptor kiểu SeamlessM4T với nén cố định 4×. Các công trình mạnh nhất về chỉ-ASR (ZeroSwot, BLSP-KD) đều dùng **nén theo nội dung** (CTC/CIF) để độ dài đầu ra ≈ số token văn bản, không nén cố định.
- 12.5 Hz vẫn dài hơn chuỗi token NLLB khoảng 3–4 lần (ước lượng: ~3–4 token/s cho tiếng Việt); NLLB chưa từng thấy chuỗi dài như vậy → lệch độ dài là nguồn khoảng cách hợp lý.

### Gaps
- Không xác minh được cấu hình lớp cụ thể của length adaptor SeamlessM4T từ bài gốc.
- Chưa đọc chi tiết số liệu của 2409.17044 về hệ số nén.

## 2. Chưng cất (KD) từ đường dịch chữ sang dịch tiếng nói

### Takeaway
KD mức từ (KL theo từng token với phân phối của MT đọc bản chép) là kỹ thuật cổ điển, nhiều lần được xác nhận là tốt hơn KD mức chuỗi và tốt hơn CE với nhãn cứng; khi dữ liệu chỉ có ASR, phương án "căn chỉnh biểu diễn với encoder chữ" (ZeroSwot, SONAR, T-Modules) và "KL đầu vào + KL đầu ra" (BLSP-KD, DiVA) là hai trường phái chính.

### Cited Findings
- **Liu et al., Interspeech 2019, "End-to-End Speech Translation with Knowledge Distillation"**: MT chữ làm teacher, ST làm student học phân phối đầu ra; cải thiện >3.5 BLEU (Augmented LibriSpeech En-Fr, TED En-Zh) — [arXiv 1904.08075](https://arxiv.org/pdf/1904.08075); [ISCA](https://www.isca-archive.org/interspeech_2019/liu19d_interspeech.html).
- **FBK@IWSLT2020**: word-KD chỉ giữ top-8 token của teacher để tiết kiệm (dự án đang dùng top-64) — [arXiv 2006.02965](https://arxiv.org/pdf/2006.02965).
- **Gaido et al. 2020, "On Knowledge Distillation for Direct Speech Translation"**: so sánh word-KD, seq-KD, nội suy; word-KD tốt nhất; fine-tune tiếp không có KD còn tăng thêm — [arXiv 2012.04964](https://arxiv.org/pdf/2012.04964).
- **BLSP-KD (2024)**: teacher = phân phối token kế tiếp của LLM khi đọc bản chép; student = LLM đọc đầu ra adapter. "Input KL" trên chính các token bản chép (không cần prompt → train được chỉ với dữ liệu ASR) + "Response KL" thay CE. Dữ liệu ~3k giờ ASR (LibriSpeech, GigaSpeech M, CommonVoice 13) + dữ liệu continuation-writing tổng hợp. KL tốt hơn CE cả với CNN và CFormer; CFormer tốt hơn CNN — [arXiv 2405.19041](https://arxiv.org/html/2405.19041v1).
- **BLSP (2023)**: adapter nhẹ giữa encoder đóng băng và LLM, train bằng ASR data nhưng mục tiêu là đoạn viết tiếp do LLM sinh từ bản chép (không phải bản chép); tác giả cho rằng pretrain bằng ASR (dịch ra bản chép) gây thiên lệch khó tổng quát — [arXiv 2309.00916](https://arxiv.org/abs/2309.00916).
- **DiVA (Held et al., arXiv 2024; ACL 2025)**: chỉ dùng CommonVoice (~3.5k giờ ASR, theo tác giả), mục tiêu là phân phối đầu ra của LLM chữ đọc bản chép (context distillation xuyên phương thức), không cần dữ liệu chỉ dẫn; tổng quát sang QA, phân loại, dịch; trên CoVoST2 đứng thứ hai sau Qwen 2 Audio; thắng Qwen 2 Audio 72% trong khảo sát người dùng với ít hơn >100× compute — [arXiv 2410.02678](https://arxiv.org/abs/2410.02678); [ACL 2025](https://aclanthology.org/2025.acl-long.388). (Chi tiết kiến trúc — Whisper encoder + Q-Former, Llama 3 đóng băng, thêm loss khớp embedding — là từ trí nhớ, chưa kiểm.)
- **ZeroSwot (2024)**: loss = 0.9·Wasserstein (OT, Sinkhorn + điều chuẩn vị trí, áp lên nhiều lớp trung gian của encoder NLLB) + 0.1·CTC; không dùng KD đầu ra — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2). Truy hồi tiếng nói→chữ MuST-C En-De: ConST 95.0, ZeroSwot cosine 98.1, Wasserstein 98.5 (cùng nguồn).
- **T-Modules (Duquenne et al., EMNLP 2022)**: teacher-student, encoder tiếng nói khớp embedding LASER của bản chép (đóng băng), không cần dữ liệu ST; SOTA zero-shot ST trên MuST-C lúc đó — [ACL Anthology](https://aclanthology.org/2022.emnlp-main.391). Bản tiếp 2023 dùng encoder chữ đa ngữ, vượt baseline XLSR có giám sát ở vài ngôn ngữ — [arXiv 2310.03724](https://arxiv.org/pdf/2310.03724).
- **SONAR (2023)**: encoder tiếng nói train teacher-student trên dữ liệu chép lời, encoder chữ làm teacher; zero-shot ST trên FLEURS; SeamlessM4T đổi cosine → MSE để decoder chữ SONAR chạy được trên đầu vào tiếng nói, chỉ dùng chép lời người làm — [arXiv 2308.11466](https://arxiv.org/pdf/2308.11466). Omnilingual SONAR (2026) đạt 97% hiệu năng SeamlessM4T ở S2TT, zero-shot — [arXiv 2603.16606](https://arxiv.org/pdf/2603.16606).
- **ConST (Ye et al., NAACL 2022)**: học tương phản xuyên phương thức tiếng nói–chữ cho ST (từ trí nhớ: ~28.3 BLEU TB MuST-C 8 hướng, có dùng dữ liệu ST — chưa kiểm).

### Inferences
- Tổ hợp v2 của dự án (seq-KD từ NLLB + word-KD top-k từ NLLB đọc chữ Việt + CTC về token NLLB) tương ứng gần nhất với BLSP-KD (input/response KL) + một phần ZeroSwot (CTC theo tokenizer của MT). Điểm khác biệt có thể nêu: (a) NLLB là encoder–decoder nên "input KL" của BLSP-KD không áp được trực tiếp — dự án dùng KD đầu ra decoder; (b) chưa có loss căn chỉnh biểu diễn ở **đầu ra encoder NLLB** (Wasserstein/MSE) như ZeroSwot — đây là ứng viên cải tiến rõ nhất.
- Bằng chứng "pretrain bằng ASR gây thiên lệch" (BLSP) gợi ý loss CTC về token NLLB nên giữ trọng số nhỏ (ZeroSwot dùng 0.1).

### Gaps
- Chưa có số BLEU tách riêng word-KD vs baseline trong bảng Liu 2019.
- Số liệu CoVoST2 cụ thể của DiVA không lấy được (chỉ có abstract).

## 3. Chỉ dữ liệu ASR + MT/LLM đóng băng có đạt ngang cascade không?

### Takeaway
Có, nhưng phụ thuộc vào (i) nén theo nội dung về đúng số token và (ii) quy mô ASR (hàng trăm–hàng nghìn giờ). ZeroSwot ngang cascade ASR AED mạnh (±1 BLEU) với 1.5–3.1k giờ ASR; BLSP-KD (adapter-only, 3k giờ) còn kém cascade Whisper+LLM 1.6–2.8 BLEU nhưng vượt cascade cùng kiến trúc/dữ liệu. Khoảng cách điển hình so với cascade dùng ASR tốt hơn là 1–3 BLEU; so với "đường chữ vàng" là 4–6 BLEU.

### Cited Findings
- **ZeroSwot vs cascade (MuST-C TB 8 hướng, Medium/Large)** — kịch bản A (chỉ CommonVoice 1.5k giờ): CTC-cascade 21.8/24.7, AED-cascade 25.2/26.5, ZeroSwot 26.0/27.4; B (+MuST-C ASR): 25.4/27.5, 30.0/31.1, 29.6/31.4; C (+NLLB fine-tune MT miền): 24.7/26.5, 32.2/33.2, 31.9/32.9. Vượt cascade CTC 2.7–7.2 BLEU; ngang AED cascade (−0.4 đến +0.9). Nhanh hơn (0.46s vs 0.56s Medium) — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2).
- **ZeroSwot trên FLEURS (88 ngôn ngữ đích, Medium/Large)**: 18.1/20.1 vs AED-cascade 17.8/20.2 vs SeamlessM4T 19.2/21.5 (cùng nguồn). CoVoST 2 (15 hướng): ZeroSwot-M (C) 30.2 vs SeamlessM4T-M 26.6; ZeroSwot-L 31.2 vs SeamlessM4T-L 30.6 (v2: 31.7) (cùng nguồn). Lưu ý: chỉ hướng En→X (encoder tiếng Anh).
- **BLSP-KD (CoVoST-2 / MuST-C TB BLEU)**: Text+LLM (cận trên) 27.7/26.4; Whisper+LLM cascade 24.3/23.3; CFormer+LLM cascade (cùng kiến trúc/dữ liệu) 20.9/19.6; BLSP 20.1/19.1; BLSP-KD adapter-only 22.0/20.3; + mở encoder + PLoRA LLM 22.7/20.5 → vẫn kém Whisper cascade 1.6/2.8; tác giả quy một phần cho Whisper có 680k giờ ASR — [arXiv 2405.19041](https://arxiv.org/html/2405.19041v1).
- **Mundnich et al. 2024, "Zero-resource Speech Translation and Recognition with LLMs"**: encoder đa ngữ + LLM đa ngữ + adapter nhẹ ánh xạ vào không gian embedding token của LLM; >23 BLEU CoVoST2 cho 2 ngôn ngữ chưa có cặp dữ liệu; hiệu năng bị chặn bởi khả năng LLM sinh đúng ngôn ngữ đích — [arXiv 2412.18566](https://arxiv.org/abs/2412.18566). (Công thức train chi tiết chưa kiểm.)
- **STE (How2, có dữ liệu ST)**: connector-only vượt cascade cùng khối +4.4 BLEU nhưng kém E2E 0.4 — [arXiv 2411.18294](https://arxiv.org/html/2411.18294v1).

### Inferences
- Đối chiếu dự án: đường chữ (PhoWhisper-small → NLLB) = 20.01; v2 val 19.10 → khoảng cách ~1 BLEU (nếu số val tương đương test 50 câu — cần đo cùng tập test). Khoảng cách này đã nằm trong dải "ngang cascade" của tài liệu, với chỉ ~130h ASR — nhỏ hơn 10–20 lần quy mô của ZeroSwot/BLSP-KD. Đây là điểm đáng nêu nhưng cần đo trên test (50 câu dao động ~0.65 BLEU giữa lần chạy, theo worklog dự án).
- Lưu ý so sánh: cascade trong dự án dùng chính PhoWhisper-small (cùng encoder); adapter không thể vượt trần thông tin của encoder trừ khi tránh được lỗi ASR lan truyền. ZeroSwot chỉ vượt cascade CTC, không vượt cascade AED mạnh.

### Gaps
- Không tìm thấy công trình nào làm đúng Việt→Anh với adapter vào NLLB và chỉ dữ liệu ASR Việt (khả năng là điểm mới về ngôn ngữ/thiết lập — chưa tìm kiếm có hệ thống bằng tiếng Việt / VLSP).
- Hầu hết kết quả chỉ-ASR là En→X (nguồn tiếng Anh); X→En với nguồn ít tài nguyên hiếm có bằng chứng.

## 4. Các mẹo quan trọng: tỷ lệ nén, nén CTC, khởi tạo từ ASR, SpecAugment, LoRA trên MT, trộn dữ liệu ST thật

### Takeaway
Bằng chứng mạnh nhất là cho nén theo tokenizer của MT (CTC/CIF) và cho KL thay CE; LoRA/mở MT chỉ lợi nhỏ (+0.2–0.5); trộn một ít ST thật lợi +2 BLEU khi MT chưa thích nghi miền; độ sâu connector có ý nghĩa (2→6 lớp: +1.9 BLEU).

### Cited Findings
- **Nén (ZeroSwot ablation, MuST-C Medium B)**: không nén 28.9 (lệch độ dài 267.6); length adaptor 28.9 (49.2); ký tự 29.0 (71.2); nén theo từ 27.2; subword 28.4; subword + unk (đề xuất) 29.6 (lệch 1.4). Bỏ speech embedder (token `<lang>`, `</s>`, scale, positional): 29.6 → 28.6; bỏ Wasserstein phụ ở lớp trung gian: 29.6 → 29.5 — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2).
- **CTC compression (Gaido 2021)**: +1.3–1.5 BLEU, −10% bộ nhớ — [arXiv 2102.01578](https://arxiv.org/abs/2102.01578).
- **CIF khớp 1-1 với token (BLSP-KD)**: CFormer (CIF) tốt hơn CNN cả với CE lẫn KL — [arXiv 2405.19041](https://arxiv.org/html/2405.19041v1).
- **Mở LLM bằng PLoRA**: +0.2 (CoVoST) / +0.5 (MuST-C), nhưng giảm QA; mở encoder tiếng nói: +0.5 CoVoST, −0.3 MuST-C (cùng nguồn).
- **Trộn ST thật sau zero-shot (ZeroSwot fine-tune MuST-C En-De)**: Medium B 28.5 → 30.8 (+2.3); Large B 30.1 → 32.0 (+1.9); nhưng khi NLLB đã fine-tune MT miền (C) chỉ +0.2 — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2).
- **Fine-tune tiếp không KD sau word-KD** còn tăng thêm — [arXiv 2012.04964](https://arxiv.org/pdf/2012.04964).
- **Độ sâu connector / Q-Former vs STE**: STE 6/4/2 lớp 44.8/44.4/42.9; Q-Former kém hơn và nhạy số query, kém với câu dài — [arXiv 2411.18294](https://arxiv.org/html/2411.18294v1). Q-Former tốt nhất cho ASR với 80 token trong 2309.13963 — [arXiv 2309.13963](https://arxiv.org/abs/2309.13963).
- **Khởi tạo encoder từ ASR CTC**: ZeroSwot khởi tạo wav2vec2 từ bản fine-tune CTC và khởi tạo lớp CTC từ đó — [arXiv 2402.10422](https://arxiv.org/html/2402.10422v2). BLSP cảnh báo pretrain adapter bằng mục tiêu ASR có thể gây thiên lệch — [arXiv 2309.00916](https://arxiv.org/abs/2309.00916).
- **Chất lượng encoder là yếu tố chính** (lớn hơn lựa chọn adapter) — [arXiv 2409.17044](https://arxiv.org/pdf/2409.17044v3); BLSP-KD quy khoảng cách với cascade cho Whisper 680k giờ — [arXiv 2405.19041](https://arxiv.org/html/2405.19041v1).

### Inferences (đề xuất cải tiến cho dự án, xếp theo bằng chứng)
1. **Nén theo nội dung**: thay stride cố định 50→12.5 Hz bằng nén CTC (gộp frame cùng nhãn, bỏ blank) rồi gộp về subword NLLB (kiểu ZeroSwot) hoặc CIF (kiểu BLSP-KD); dự án đã có CTC về token NLLB nên có sẵn tín hiệu để gộp. Kỳ vọng: giảm lệch độ dài, +0.5–1.5 BLEU (suy từ ablation, không đảm bảo chuyển giao).
2. **Căn chỉnh đầu ra encoder NLLB**: thêm loss MSE/Wasserstein giữa trạng thái encoder NLLB khi đọc đầu ra adapter và khi đọc chữ Việt vàng (ZeroSwot; SONAR/T-Modules dùng MSE). Rẻ, không cần thêm dữ liệu.
3. **Thêm token `<lang>`/`</s>` thật của NLLB quanh đầu ra adapter** (speech embedder: +1.0 BLEU trong ZeroSwot).
4. **Một ít ST thật (FLEURS ~3k cặp) để fine-tune cuối** — +2 BLEU trong ZeroSwot khi MT chưa thích nghi miền; nhưng v1 cho thấy dễ overfit → dùng như giai đoạn ngắn, LR thấp, giữ KD.
5. **LoRA trên NLLB**: lợi nhỏ (+0.2–0.5) theo BLSP-KD — ưu tiên thấp, và làm mất tính "NLLB đóng băng".
6. **Trần do encoder**: PhoWhisper-small là giới hạn; khoảng cách với cascade PhoWhisper-large (26.8 trong dự án) chủ yếu đến từ encoder, không phải adapter.

### Gaps
- Không tìm được ablation riêng cho SpecAugment/time masking trong bối cảnh adapter đóng băng.
- Không có số liệu so sánh trực tiếp top-k cho word-KD (top-8 FBK vs top-64 dự án).
- Không có ablation hệ số nén theo Hz cụ thể (12.5 vs 6.25 vs theo token) trong cùng một thiết lập ngoài ZeroSwot.

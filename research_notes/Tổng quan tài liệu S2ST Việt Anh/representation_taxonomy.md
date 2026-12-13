# Phân loại S2ST theo biểu diễn đích / trung gian và vị trí của hệ thống Vi→En

> Ghi chú nghiên cứu (13/12/2026). Mọi số liệu có nguồn đi kèm; số nào chưa kiểm chứng được nằm ở mục "Gaps". ASR-BLEU giữa các bài **không so sánh trực tiếp được** nếu khác bộ ASR (Whisper vs ASR riêng), khác tập (CVSS-C vs CVSS-T) hoặc khác cặp ngôn ngữ.

## Câu hỏi 1 — Các họ S2ST theo biểu diễn: dự đoán gì, encoder/decoder/vocoder, dữ liệu, tham số, ASR-BLEU

### Takeaway
Có 5 họ chính: (1) phổ/mel liên tục trực tiếp (Translatotron 1/2/3), (2) đơn vị rời rạc SSL (S2UT, UnitY, TranSpeech, DASpeech, DiffS2UT, SeamlessM4T), (3) hai lượt qua văn bản/âm vị hoặc "composite" ghép mô hình S2TT + TTS (Translatotron 2 lượt âm vị, UnitY lượt chữ, ComSpeech, cascade), (4) token codec + mô hình ngôn ngữ (AudioPaLM, PolyVoice, VALL-E X, Hibiki), (5) lai token ngữ nghĩa + flow matching âm học (CosyVoice, MAVFlow, Flow-Omni). Xu hướng: mọi hệ trực tiếp mạnh đều có **một lượt ngôn ngữ (chữ/âm vị/đơn vị)** và/hoặc **tiền huấn luyện lớn**; hồi quy thẳng ra mel không có giám sát ngôn ngữ gần như không học được.

### Cited Findings

**Họ 1 — Phổ/mel liên tục, trực tiếp**
- Translatotron (Jia et al., Interspeech 2019): seq2seq ánh xạ phổ nguồn → phổ đích, encoder LSTM; dùng decoder âm vị phụ trợ nguồn và đích chỉ khi train — [Survey 2411.14453](https://arxiv.org/html/2411.14453v1); [ar5iv 1904.06037](https://ar5iv.arxiv.org/html/1904.06037)
- Translatotron trên Fisher Es→En: BLEU 30.1 (có phụ trợ) so với cascade ST+TTS 41.0 — [Survey, Bảng 1](https://arxiv.org/html/2411.14453v1)
- Translatotron 2 (Jia et al., ICML 2022): speech encoder + linguistic decoder + acoustic synthesizer + **một** attention dùng chung; cải thiện tới +15.5 BLEU so với Translatotron; có cách giữ giọng nguồn qua lượt nói mà không cần phân đoạn người nói, đồng thời hạn chế nhân bản giọng — [arXiv 2107.08661](https://arxiv.org/abs/2107.08661)
- Translatotron 2: linguistic decoder là LSTM tự hồi quy **dự đoán chuỗi âm vị**; synthesizer **dựa trên thời lượng** (dự đoán duration → upsample → LSTM + conv dư) sinh mel; synthesizer Conformer không tự hồi quy chỉ là ablation và làm giảm độ tự nhiên — [ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)
- ASR-BLEU Translatotron → Translatotron 2 → cascade: Fisher Es-En 26.9 → 42.4 (42.9 với ConcatAug) → 43.3; Conversational 50.4 → 55.6 → 58.8; CVSS-C 4 cặp giàu tài nguyên (fr,de,es,ca→en) trung bình ≈14.6 → ≈24.0 (ST ≈24.5; trung bình do công cụ tính từ bảng của bài) — [ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)
- Translatotron 3 (Nachmani et al., ICASSP 2024): S2ST không giám sát, chỉ dùng dữ liệu đơn ngữ; CVSS Es→En 14.25 BLEU (tốt hơn cascade không giám sát 3.14) — [Survey, Bảng 1](https://arxiv.org/html/2411.14453v1); [arXiv 2305.17547](https://arxiv.org/pdf/2305.17547)
- DASpeech (Fang et al., NeurIPS 2023): lai — decoder ngôn ngữ DA-Transformer (DAG, không tự hồi quy) + decoder âm học **FastSpeech 2 sinh mel**; ngang hoặc hơn Translatotron 2 trên CVSS-C Fr→En, tăng tốc giải mã tới 18.53× — [NeurIPS 2023](https://neurips.cc/virtual/2023/poster/72039); [arXiv 2310.07403](https://arxiv.org/pdf/2310.07403.pdf)
- Số do bên thứ ba báo (SLM-S2ST, chỉ train trên CVSS): DASpeech Fr-En 25.03 / Es-En 21.37 / De-En 16.14; Translatotron 2 Fr-En 26.07; UnitY Fr-En 27.77 — [arXiv 2506.04392](https://arxiv.org/pdf/2506.04392) (qua kết quả tìm kiếm; chưa đọc được bảng gốc)

**Họ 2 — Đơn vị rời rạc SSL (HuBERT/mHuBERT k-means) + vocoder đơn vị**
- S2UT (Lee et al., ACL 2022a), Textless S2ST trên dữ liệu thật (Lee et al., NAACL 2022b), Li et al. (ICASSP 2023, Translatotron 2 dạng rời rạc), UnitY (Inaguma et al., ACL 2023) được survey xếp vào nhóm đích là đơn vị rời rạc — [Survey 2411.14453](https://arxiv.org/html/2411.14453v1)
- Lý do survey nêu cho việc dùng đơn vị: đơn vị SSL mang ngữ nghĩa; đích rời rạc cho phép **huấn luyện bằng cross-entropy**; cho phép textless cho ngôn ngữ không chữ viết — [Survey](https://arxiv.org/html/2411.14453v1)
- Fisher Es→En: S2UT (Lee 2022a) 39.9 vs cascade 43.9; Dong et al. 2022 43.6; Li et al. 2023 50.3 — [Survey, Bảng 1](https://arxiv.org/html/2411.14453v1)
- UnitY: hai lượt — lượt 1 sinh biểu diễn văn bản (subword, decoder chữ tiền huấn luyện khử nhiễu), lượt 2 sinh đơn vị; hơn S2UT một lượt 2.5–4.2 ASR-BLEU, giải mã nhanh 2.83×; lượt 2 sinh đơn vị nhanh 2.51× so với sinh phổ — [arXiv 2212.08055](https://arxiv.org/abs/2212.08055)
- DiffS2UT (Zhu et al., EMNLP 2023): khuếch tán thuận trong không gian **liên tục** (centroid k-means), khuếch tán ngược trong không gian đơn vị rời rạc; ngang AR (~500 bước) với 50 bước — [arXiv 2310.17570](https://arxiv.org/pdf/2310.17570); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.709)
- TranSpeech (Huang et al., ICLR 2023): CVSS En→Es textless 12.77 vs cascade 32.86 — [Survey, Bảng 1](https://arxiv.org/html/2411.14453v1)
- SeamlessM4T v2 (2023): kiến trúc UnitY2, **upsampling phân cấp ký tự → đơn vị** và T2U không tự hồi quy; mô hình 2.3B; ASR-BLEU đo bằng Whisper-Large; FLEURS S2ST X→eng tốt hơn SeamlessM4T-Large >15% — [arXiv 2312.05187](https://arxiv.org/pdf/2312.05187); [HF model card](https://huggingface.co/facebook/seamless-m4t-v2-large/blob/main/README.md?code=true)
- SeamlessM4T v1 chỉ thắng cascade 2 bước trên CVSS ở 7/24 ngôn ngữ — [arXiv 2308.11596](https://arxiv.org/pdf/2308.11596) (qua tóm tắt tìm kiếm)

**Họ 3 — Hai lượt qua văn bản / composite / cascade**
- Translatotron 2 (âm vị), UnitY (subword), DASpeech (chữ) đều là "hai lượt" (trên). Survey: decoder hai lượt xử lý vấn đề phân phối đa mốt tốt hơn — [Survey](https://arxiv.org/html/2411.14453v1)
- ComSpeech (Fang et al., ACL 2024): ghép S2TT tiền huấn luyện + TTS tiền huấn luyện thành một mô hình trực tiếp; vấn đề lệch từ vựng (S2TT dùng subword, TTS dùng âm vị/ký tự) được giải bằng **vocabulary adaptor dựa CTC**; ComSpeech-ZS không cần dữ liệu tiếng nói song song, chỉ kém 0.7 ASR-BLEU và hơn cascade — [ACL Anthology 2024.acl-long.392](https://aclanthology.org/2024.acl-long.392); [arXiv 2406.07289](https://arxiv.org/html/2406.07289v1)
- S2ST-Omni (2025) phê bình adaptor/embedding âm vị kiểu ComSpeech là giao diện "nông, ít ngữ cảnh" và thay bằng frontend SpeechLLM — [arXiv 2506.11160](https://arxiv.org/html/2506.11160v6)
- Survey kết luận hệ trực tiếp vẫn kém cascade nhất là thực tế; khoảng cách "gần như đã thu hẹp" chỉ trên ít cặp ngôn ngữ; textless không dữ liệu ngoài vẫn kém cascade đáng kể — [Survey](https://arxiv.org/abs/2411.14453)
- Survey chạy lại trên CVSS-C Es→En: cascade ASR+MT+TTS (97M) 32.6; ST+TTS (42M) 19.80; S2UT có MTL (88.1M) 14.60; S2UT wav2vec-L + mBART (827M) 23.47 — [Survey, Bảng 3](https://arxiv.org/html/2411.14453v1)

**Họ 4 — Token codec/đơn vị + mô hình ngôn ngữ (LLM)**
- Nhóm LLM-based được survey liệt kê: Wu et al. 2023, VALL-E X (Zhang 2023), PolyVoice (Dong et al., ICLR 2024), MSLM-S2ST (Peng 2024), SeamlessExpressiveLM (2024) — [Survey](https://arxiv.org/html/2411.14453v1)
- AudioPaLM (2023): S2ST với chuyển giọng người nói chưa thấy, hơn Translatotron 2 về chất lượng âm thanh và giữ giọng trên CVSS-T (MOS khách quan 3.41, chủ quan 3.88) — [arXiv 2306.12925](https://arxiv.org/html/2306.12925v1)
- Hibiki (Labiausse et al., ICML 2025): decoder-only, **đa luồng** (multistream), nhận tiếng nguồn và sinh tiếng dịch đồng bộ (simultaneous), chỉ Fr→En — [arXiv 2502.03382](https://arxiv.org/html/2502.03382v1); [HF model card](https://huggingface.co/kyutai/hibiki-2b-rs-bf16)
- Hibiki-Zero (02/2026): bỏ yêu cầu dữ liệu căn chỉnh, tối ưu chất lượng–độ trễ bằng RL; thích nghi ngôn ngữ nguồn mới sau finetune nhẹ — [arXiv 2602.11072](https://arxiv.org/html/2602.11072)
- NaturalFlow (2026) chỉ ra chiến lược căn chỉnh của Hibiki gây tỷ lệ im lặng cao trong tiếng sinh ra — [arXiv 2606.13121](https://arxiv.org/pdf/2606.13121)
- SLM-S2ST (Microsoft, 2025): mô hình ngôn ngữ đa phương thức cho S2ST trực tiếp, có decoder tiếng streaming, đánh giá train-chỉ-CVSS-C — [arXiv 2506.04392](https://arxiv.org/pdf/2506.04392)

**Họ 5 — Lai: token ngữ nghĩa / biểu diễn ẩn → flow matching âm học**
- CosyVoice (2024): token ngữ nghĩa **có giám sát** bằng cách lượng tử hóa encoder Whisper; LLM text→token, **conditional flow matching** token→mel, HiFiGAN; LLM lo nội dung + ngữ điệu, flow matching lo âm sắc + môi trường — [arXiv 2407.05407](https://arxiv.org/html/2407.05407v1); CosyVoice 2 thêm flow matching nhân quả theo chunk cho streaming — [arXiv 2412.10117](https://arxiv.org/pdf/2412.10117)
- MAVFlow (03/2025): dịch AV2AV zero-shot, đơn vị rời rạc + **OT-CFM** sinh mel để giữ giọng/cảm xúc — [arXiv 2503.11026](https://arxiv.org/html/2503.11026v1)
- Flow-Omni (12/2024): LLM + đầu flow matching dự đoán **frame mel liên tục**, loss CE + hồi quy flow matching (hội thoại, không phải dịch) — [arXiv 2412.04917](https://arxiv.org/html/2412.04917v1)
- Lồng tiếng textless căn thời gian (05/2025): khuếch tán rời rạc dịch sang đơn vị có kiểm soát thời lượng + synthesizer conditional flow matching — [arXiv 2505.20899](https://arxiv.org/pdf/2505.20899v1)
- Diffusion synthesizer cho S2ST đa ngữ → Anh giữ giọng zero-shot, nhanh hơn thời gian thực >5× — [arXiv 2406.10223](https://export.arxiv.org/pdf/2406.10223)
- Nền tảng OT-CFM sinh mel: Matcha-TTS — [arXiv 2309.03199](https://arxiv.org/html/2309.03199v2)

**Dữ liệu chuẩn**
- CVSS-C: 21 ngôn ngữ → Anh, 719 giờ, 1 giọng chuẩn tổng hợp; CVSS-T: 784 giờ, giọng nhân bản — [Survey, Bảng 4](https://arxiv.org/html/2411.14453v1)

### Inferences
- Bảng tổng hợp đề xuất cho Related Work (cột: đích | lượt ngôn ngữ | decoder âm học | ví dụ):
  - Mel trực tiếp, không lượt ngôn ngữ: Translatotron 1 (cần loss âm vị phụ trợ), Translatotron 3.
  - Mel + lượt ngôn ngữ (âm vị/chữ) + synthesizer theo thời lượng: Translatotron 2, DASpeech, ComSpeech → **họ gần nhất với hệ của mình**.
  - Đơn vị SSL (±lượt chữ): S2UT, UnitY, TranSpeech, DiffS2UT, SeamlessM4T (UnitY2 ký tự→đơn vị).
  - Token codec + LLM: AudioPaLM, PolyVoice, VALL-E X, Hibiki.
  - Token/ẩn ngữ nghĩa + flow matching: CosyVoice, MAVFlow, Flow-Omni.
- Họ 4 (LLM/codec) đều dựa trên mô hình nền rất lớn (2B+, PaLM-2) và dữ liệu cỡ chục–trăm nghìn giờ; không khả thi với ~3k cặp Vi–En.

### Gaps
- Chưa lấy được bảng ASR-BLEU gốc của AudioPaLM, PolyVoice, SeamlessM4T v2 trên CVSS; số tham số tổng của Translatotron 2 không được bài báo công bố.
- Chưa xác minh quy mô dữ liệu huấn luyện cụ thể (giờ) của AudioPaLM/Seamless/Hibiki từ nguồn gốc trong phiên này.
- Chưa tìm được bài S2ST "end-to-end flow matching trên mel liên tục" có benchmark dịch chuẩn (CVSS/FLEURS) — có thể chưa tồn tại tính đến 12/2026 hoặc tìm kiếm chưa đủ.

## Câu hỏi 2 — Đánh đổi: vì sao đơn vị thay mel; vì sao LLM/codec cần dữ liệu lớn; flow matching/khuếch tán nằm ở đâu

### Takeaway
Bằng chứng trực tiếp nhất: hồi quy thẳng ra phổ (không giám sát ngôn ngữ) cho BLEU ~0.4–0.6, và cả mô hình đơn vị cũng sụp (~0.86) nếu thiếu multitask — tức vấn đề cốt lõi là **thiếu tín hiệu ngôn ngữ/căn chỉnh**, không chỉ là loss hồi quy. Đơn vị rời rạc thắng nhờ CE + nhanh hơn; flow matching/khuếch tán giải quyết "trung bình hóa" ở khâu **âm học** (mô hình hóa phân phối), còn khâu **ngôn ngữ** vẫn cần lượt chữ/đơn vị.

### Cited Findings
- Translatotron 2019, Fisher Es→En, không loss phụ trợ: BLEU 0.4 (dev1) / 0.6 (dev2) / 0.6 (test); mô hình rất nhạy với siêu tham số decoder phụ trợ, dùng cả hai loss phụ trợ tốt nhất — [arXiv 1904.06037](https://arxiv.org/pdf/1904.06037); có phụ trợ: 30.1 — [Survey, Bảng 1](https://arxiv.org/html/2411.14453v1)
- Survey chạy lại CVSS-C Es→En: Transformer-Translatotron **không MTL 0.40**, có MTL 3.78; S2UT **không MTL 0.86**, có MTL 14.60 — [Survey, Bảng 3](https://arxiv.org/html/2411.14453v1); survey ghi mô hình phổ kém khi không có multitask — [Survey](https://arxiv.org/html/2411.14453v1)
- Translatotron 1 bị "over-generation" như lảm nhảm (babbling) và ngắt dài; Translatotron 2 khắc phục bằng attention đơn + synthesizer theo thời lượng — [ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)
- Đích rời rạc cho phép tối ưu bằng cross-entropy — [Survey](https://arxiv.org/html/2411.14453v1); sinh đơn vị nhanh 2.51× so với sinh phổ trong lượt 2 của UnitY, và UnitY cũng chạy được khi lượt 2 sinh phổ — [arXiv 2212.08055](https://arxiv.org/abs/2212.08055)
- Survey không quy trực tiếp việc chuyển sang đơn vị cho hiện tượng trung bình hóa phổ; họ bàn "multimodal distribution" chủ yếu ở giải mã không tự hồi quy — [Survey](https://arxiv.org/html/2411.14453v1)
- Khuếch tán rời rạc trực tiếp trên chuỗi đơn vị cho kết quả kém, nên DiffS2UT khuếch tán trong không gian liên tục — [arXiv 2310.17570](https://arxiv.org/pdf/2310.17570)
- Phân công trong CosyVoice: mô hình tự hồi quy lo nội dung/ngữ điệu, flow matching lo âm sắc — mô hình hóa phân phối liên tục ở khâu âm học — [arXiv 2407.05407](https://arxiv.org/html/2407.05407v1)
- Synthesizer Conformer không tự hồi quy trong Translatotron 2 giảm độ tự nhiên (dấu hiệu trung bình hóa khi hồi quy NAR ra mel) — [ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)

### Inferences
- Lập luận cho luận văn: thất bại của biến thể trực tiếp (PhoWhisper → cross-attention → c, val L1 kẹt 0.44, ASR-BLEU 0) **khớp với tài liệu**: Translatotron không phụ trợ ~0.5 BLEU, S2UT không MTL 0.86 dù ở 700+ giờ CVSS; với ~3k cặp thì càng không thể học ngôn ngữ + căn chỉnh từ hồi quy.
- Flow matching **có** xử lý được trung bình hóa ở mức phổ (mô hình phân phối có điều kiện thay vì hồi quy điểm), nhưng không thay được tín hiệu ngôn ngữ; vì vậy đặt flow matching sau một biểu diễn đã "quyết định nội dung và thời lượng" (ký tự + duration) là hợp lý — giống tách vai CosyVoice/Translatotron 2.
- Tuy nhiên điều kiện c của mình (512-d, thuộc không gian encoder PhoWhisper) được Bridge học bằng **L1** → bản thân c vẫn có thể bị trung bình hóa; CFM chỉ khôi phục độ chi tiết nếu c đủ thông tin. Đây là giả thuyết khả dĩ cho khoảng mất ~9 BLEU ở khâu tiếng nói (S2TT 19.7 → S2ST 10.95).

### Gaps
- Không tìm được ablation trực tiếp "L1/L2 vs flow matching/khuếch tán trên mel" trong bối cảnh S2ST có benchmark chuẩn.
- Số giờ huấn luyện của các hệ LLM/codec không được xác minh từ nguồn gốc trong phiên này (cần đọc AudioPaLM §4, Seamless §3).

## Câu hỏi 3 — Hệ "trạng thái ẩn MT đóng băng → điều kiện liên tục → flow matching mel" nằm ở đâu; láng giềng gần nhất

### Takeaway
Hệ của mình thuộc họ **hai lượt / composite (lượt văn bản + synthesizer theo thời lượng)**, với khác biệt: đích trung gian là đặc trưng liên tục kiểu encoder ASR (không phải đơn vị rời rạc hay mel trực tiếp) và decoder âm học là OT-CFM. Láng giềng gần nhất: Translatotron 2 (lượt âm vị + synthesizer theo duration ra mel), ComSpeech (ghép S2TT + TTS bằng adaptor, ký tự/âm vị phía TTS), SeamlessM4T v2/UnitY2 (upsampling ký tự → đơn vị), CosyVoice (biểu diễn ngữ nghĩa từ encoder Whisper → flow matching mel).

### Cited Findings
- Translatotron 2 = linguistic decoder âm vị + synthesizer dự đoán duration/upsample → mel, chung một attention — [ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)
- ComSpeech: S2TT (subword) và TTS (âm vị/ký tự) lệch từ vựng → adaptor CTC; ComSpeech-ZS không cần tiếng nói song song — [arXiv 2406.07289](https://arxiv.org/html/2406.07289v1)
- UnitY2/SeamlessM4T v2: upsampling phân cấp ký tự → đơn vị, T2U không tự hồi quy — [arXiv 2312.05187](https://arxiv.org/pdf/2312.05187)
- UnitY: lượt 1 văn bản dùng decoder chữ tiền huấn luyện, lượt 2 sinh đơn vị (hoặc phổ) — [arXiv 2212.08055](https://arxiv.org/abs/2212.08055)
- CosyVoice: token lượng tử hóa từ encoder Whisper (ASR có giám sát) làm biểu diễn trung gian, flow matching sinh mel — [arXiv 2407.05407](https://arxiv.org/html/2407.05407v1)
- DASpeech: decoder ngôn ngữ + FastSpeech 2 sinh mel trong một mô hình — [arXiv 2310.07403](https://arxiv.org/pdf/2310.07403.pdf)
- S2ST-Omni phê phán giao diện adaptor/âm vị là nông, ít ngữ cảnh — [arXiv 2506.11160](https://arxiv.org/html/2506.11160v6) (lý do mình dùng trạng thái ẩn NLLB theo token thay vì chỉ id ký tự)

### Inferences
- Định vị: "**Composite/two-pass S2ST với giao diện liên tục**": lượt văn bản = ASR + MT đóng băng (PhoWhisper + NLLB); giao diện = trạng thái ẩn decoder NLLB (teacher-forced) tách theo ký tự (gần ComSpeech/UnitY2 về đơn vị ký tự, gần S2ST-Omni về "giao diện có ngữ cảnh"); khâu âm học = Bridge kiểu FastSpeech/Glow-TTS (duration từ forced alignment) → điều kiện liên tục trong không gian encoder ASR (gần CosyVoice, nhưng **liên tục, không lượng tử**) → OT-CFM (Matcha-TTS) → Vocos.
- Lý do chọn so với từng họ (cho mục biện minh):
  - So với mel trực tiếp (Họ 1, bản trực tiếp của mình): tài liệu cho thấy cần giám sát ngôn ngữ; đã tái hiện thất bại.
  - So với đơn vị SSL (Họ 2): cần mHuBERT + vocoder đơn vị và dữ liệu song song lớn; không có mHuBERT tốt cho đích Anh trong pipeline giữ giọng nguồn; CFM + Vocos sẵn từ Stage 1.
  - So với LLM/codec (Họ 4): cần mô hình nền tỷ tham số và dữ liệu khổng lồ.
  - Chi phí: chỉ ~20M tham số Bridge được train; RTF 0.066 (nhanh nhất trong bảng 06/12 của dự án).
- Rủi ro định danh: theo phân loại survey, hệ có lượt văn bản tường minh (ASR + MT) có thể bị xem là **cascade/composite** chứ không "direct" — khớp câu hỏi đang chờ thầy trong worklog; nên gọi là "two-pass / composite" giống UnitY/ComSpeech và nêu rõ khác biệt với cascade cổ điển (không qua TTS rời rạc từ chuỗi chữ; điều kiện mang trạng thái ẩn MT và giọng nguồn).

### Gaps
- Không tìm thấy bài nào dùng đúng **trạng thái ẩn decoder MT (teacher-forced) làm điều kiện cho TTS flow matching** trong S2ST; có thể là điểm mới, nhưng cần tìm thêm ("MT hidden states TTS conditioning", "LLM hidden states speech decoder", ví dụ LLaMA-Omni/Freeze-Omni dùng trạng thái ẩn LLM cho decoder tiếng — chưa kiểm chứng trong phiên này).
- Chưa kiểm chứng chi tiết kiến trúc adaptor của ComSpeech ngoài cơ chế CTC.

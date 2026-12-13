# Định vị khối sinh tiếng nói nhẹ cho S2ST Việt–Anh

> Tổng quan tài liệu (13/12/2026), tổng hợp từ 6 ghi chú trong `research_notes/Tổng quan tài liệu S2ST Việt Anh/`. Số liệu của dự án là số đo nội bộ mới nhất: 50 câu FLEURS vi→en test, ASR-BLEU bằng `whisper-small`, SacreBLEU lowercase + bỏ dấu câu, CI bootstrap, CFM lấy mẫu temperature 0.667. Các con số ghi chú gốc chưa kiểm được trên bài báo được đánh dấu **[chưa kiểm]**. Ghi chú cũ dùng cặp số "19.7 → 10.95"; báo cáo này thay bằng số mới (19.73 → 17.08).

**Trả lời ngắn:** gần như mọi thành phần trong S2A của mình đều đã có tiền lệ. Giữ giọng trong S2ST đã có từ Translatotron 2 (2022) đến TransVIP và Dub-S2ST (2025). Dùng flow matching trong S2ST đã có ở Dub-S2ST và MAVFlow. Mô hình "đóng băng front-end dịch, chỉ train khối sinh tiếng đọc trạng thái decoder MT" chính là cách SeamlessM4T v1/v2 huấn luyện T2U. Kiến trúc gần nhất với MASBridge là T2U của UnitY2: nâng mẫu subword lên ký tự rồi dùng bộ dự đoán thời lượng. Cụm từ "plug-and-play" cũng đã bị S2ST-Omni (Findings ACL 2026) dùng. Điều mình chưa thấy trong tài liệu là một tổ hợp hẹp, có số đo kèm theo: một khối sinh khoảng 40M tham số, giữ giọng xuyên ngôn ngữ, điều kiện trên trạng thái ẩn NLLB đóng băng, rồi **được thay front-end khác mà không train lại và chất lượng tăng theo**. Số đo của mình là 17.08 → 22.41 ASR-BLEU khi đổi từ PhoWhisper-small + NLLB sang PhoWhisper-large + VinAI-Translate. Mình cũng chưa thấy bài S2ST Vi→En có bình duyệt nào. Hai điểm yếu reviewer sẽ nhắm tới. Thứ nhất là khâu tiếng nói làm mất 2.7 BLEU với front-end yếu và 5.2 BLEU với front-end mạnh; XTTS chỉ mất khoảng 0.8. Thứ hai là SECS 0.67–0.68, thấp hơn XTTS (0.85–0.88) và Seamless (0.74). Vì vậy luận văn nên được định vị là **S2ST hai lượt (composite)** với khối sinh nhẹ, nhanh, thay được front-end, chứ không phải S2ST "direct" và không lấy giữ giọng hay flow matching làm điểm mới. Thí nghiệm có bằng chứng ủng hộ mạnh nhất, theo thứ tự: (1) sửa quy trình đánh giá, không tốn train; (2) ablation chứng minh trạng thái NLLB có giá trị hơn chỉ dùng ký tự; (3) mở rộng dữ liệu cho Stage 2 bằng corpus tiếng Anh có chữ, vì oracle cho thấy Bridge là nút thắt; (4) thay encoder giọng bằng encoder pretrained trên nhiều người nói.

---

## 1. Năm họ biểu diễn: mọi hệ trực tiếp mạnh đều có một lượt ngôn ngữ

Khảo sát S2ST năm 2024 và các bài gốc chia S2ST thành năm họ theo thứ được dự đoán ở giữa: phổ mel liên tục, đơn vị rời rạc SSL, văn bản hai lượt hoặc composite, token codec cùng LLM, và token ngữ nghĩa hoặc trạng thái ẩn đi kèm flow matching ([Survey 2411.14453](https://arxiv.org/html/2411.14453v1)). Bằng chứng xuyên suốt cả năm họ là **hồi quy thẳng ra phổ mà không có giám sát ngôn ngữ thì gần như không học được**. Translatotron không có loss phụ trợ chỉ đạt 0.4–0.6 BLEU trên Fisher Es→En ([arXiv 1904.06037](https://arxiv.org/pdf/1904.06037)). Khi survey chạy lại trên CVSS-C, Translatotron không MTL đạt 0.40 và S2UT không MTL đạt 0.86, dù dữ liệu lên tới hơn 700 giờ ([Survey, Bảng 3](https://arxiv.org/html/2411.14453v1)). Thất bại của bản bridge trực tiếp của mình (val L1 kẹt 0.44, ASR-BLEU 0) **khớp với tài liệu, không phải lỗi cài đặt**, và luận văn nên trích nó như một kết quả đã được dự báo.

### Họ 1 — Mel liên tục (có hoặc không có lượt ngôn ngữ)

Translatotron 2 thêm một linguistic decoder dự đoán âm vị và một synthesizer theo thời lượng: dự đoán duration, nâng mẫu, rồi LSTM sinh mel. Nhờ đó điểm tăng tới +15.5 BLEU so với Translatotron, và hiện tượng "lảm nhảm" hay ngắt dài của bản gốc được khắc phục ([ar5iv 2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661)). Bài này cũng ghi nhận rằng synthesizer Conformer không tự hồi quy làm giảm độ tự nhiên. Đây là dấu hiệu trung bình hóa khi hồi quy NAR thẳng ra mel. DASpeech ghép decoder ngôn ngữ DA-Transformer với FastSpeech 2 sinh mel và giải mã nhanh hơn tới 18.53× ([arXiv 2310.07403](https://arxiv.org/pdf/2310.07403.pdf)).

| Bài | Năm / venue | Kiến trúc | Dữ liệu | Tham số | Kết quả chính | Link |
|---|---|---|---|---|---|---|
| Translatotron | 2019 / Interspeech | seq2seq phổ→phổ, decoder âm vị phụ trợ khi train | Fisher Es→En | — | BLEU 30.1 (có phụ trợ) vs cascade 41.0; không phụ trợ 0.4–0.6 | [1904.06037](https://arxiv.org/pdf/1904.06037) |
| Translatotron 2 | 2022 / ICML | encoder + decoder âm vị + synthesizer theo duration + một attention dùng chung | Fisher, CVSS-C | decoder ~25M + encoder 0.6B (cấu hình đa ngữ) | Fisher 42.4 vs cascade 43.3; CVSS-C 4 cặp TB ≈24.0 | [2107.08661](https://ar5iv.labs.arxiv.org/html/2107.08661), [2203.13339](https://arxiv.org/abs/2203.13339) |
| Translatotron 3 | 2024 / ICASSP | không giám sát, chỉ dữ liệu đơn ngữ | CVSS Es→En | — | 14.25 BLEU vs cascade không giám sát 3.14 | [2305.17547](https://arxiv.org/pdf/2305.17547) |
| DASpeech | 2023 / NeurIPS | DA-Transformer + FastSpeech 2 (mel) | CVSS-C | — | Fr 25.03 / Es 21.37 / De 16.14 **[chưa kiểm: số do bên thứ ba báo, bảng bị vỡ khi trích]** | [2310.07403](https://arxiv.org/pdf/2310.07403.pdf) |

### Họ 2 — Đơn vị rời rạc SSL và vocoder đơn vị

Lý do họ này chuyển sang đơn vị là để train được bằng cross-entropy, để có thể làm textless, và để chạy nhanh ([Survey](https://arxiv.org/html/2411.14453v1)). UnitY sinh văn bản ở lượt 1 rồi sinh đơn vị ở lượt 2. Nó hơn S2UT một lượt 2.5–4.2 ASR-BLEU và giải mã nhanh hơn 2.83× ([arXiv 2212.08055](https://arxiv.org/abs/2212.08055)). SeamlessM4T v2 dùng UnitY2: T2U không tự hồi quy, **nâng mẫu theo tầng subword → ký tự → đơn vị**, có bộ dự đoán thời lượng (MSE trên log duration). Lý do họ đưa ra là AR T2U "hay ảo giác hoặc cắt cụt" ([arXiv 2312.05187](https://arxiv.org/abs/2312.05187)).

| Bài | Năm / venue | Kiến trúc | Dữ liệu | Tham số | Kết quả chính | Link |
|---|---|---|---|---|---|---|
| S2UT | 2022 / ACL | speech → đơn vị HuBERT + vocoder đơn vị | Fisher, CVSS | 88.1M (bản survey chạy lại) | Fisher 39.9 vs cascade 43.9 | [Survey](https://arxiv.org/html/2411.14453v1) |
| UnitY | 2023 / ACL | lượt 1 subword (t-mBART) → T2U encoder → decoder đơn vị | Fisher, CVSS, đa miền | 0.79–0.89B (gồm w2v-BERT 0.6B) | CVSS-C TB 24.5; bỏ T2U encoder: 33.2 → 30.7 | [2212.08055](https://arxiv.org/abs/2212.08055) |
| TranSpeech | 2023 / ICLR | S2UT NAR, bilateral perturbation | CVSS | — | En→Es 12.77 vs cascade 32.86 | [Survey](https://arxiv.org/html/2411.14453v1) |
| DiffS2UT | 2023 / EMNLP | khuếch tán liên tục → đơn vị rời rạc | CVSS | — | ngang AR (~500 bước) với 50 bước | [2310.17570](https://arxiv.org/pdf/2310.17570) |
| SeamlessM4T v1 | 2023 / arXiv | X2T (w2v-BERT 2.0 + NLLB) + T2U 6+6 + unit HiFi-GAN | 121K giờ S2ST (T2U) | T2U 287M (Large) / 170M (Medium) | FLEURS X→eng S2ST 25.8 (Large) **[chưa kiểm: bảng bị xáo khi trích]** | [2308.11596](https://arxiv.org/abs/2308.11596) |
| SeamlessM4T v2 (UnitY2) | 2023 / arXiv | T2U NAR, subword→ký tự→đơn vị, duration, aligner RAD-TTS | 145K giờ | 2.3B tổng | FLEURS S2ST X→eng ≈29.7 **[chưa kiểm: căn cột Bảng 6 không chắc]** | [2312.05187](https://arxiv.org/abs/2312.05187), [HF](https://huggingface.co/facebook/seamless-m4t-v2-large/blob/main/README.md?code=true) |

### Họ 3 — Hai lượt qua văn bản, composite, cascade

ComSpeech ghép một mô hình S2TT pretrained với một TTS pretrained. Lệch từ vựng giữa hai bên (subword và âm vị) được xử lý bằng một **vocabulary adaptor dựa trên CTC**. Bản ComSpeech-ZS không cần tiếng nói song song mà chỉ kém 0.7 ASR-BLEU ([arXiv 2406.07289](https://arxiv.org/html/2406.07289v1)). Tuy vậy, toàn bộ mô hình được fine-tune, và việc "cắm bất kỳ S2TT/TTS nào" chỉ được khẳng định trên lý thuyết. S2ST-Omni dùng frontend Whisper + Qwen3 đóng băng có LoRA, cộng một backend TTS zero-shot (IndexTTS 2). Bài này phê phán adaptor kiểu ComSpeech là giao diện "nông, ít ngữ cảnh" ([S2ST-Omni, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf)).

| Bài | Năm / venue | Kiến trúc | Dữ liệu | Đóng băng | Kết quả chính | Link |
|---|---|---|---|---|---|---|
| ComSpeech / -ZS | 2024 / ACL | trạng thái S2TT → ×5 → adaptor CTC (70 âm vị) → FastSpeech 2 → HiFi-GAN | CVSS | không (fine-tune toàn bộ) | TB 23.70; ZS 23.01; UnitY 22.44; cascade 22.42 | [2406.07289](https://arxiv.org/html/2406.07289v1) |
| S2ST-Omni | 2026 / Findings ACL | Whisper + adapter + Qwen3 (LoRA) → IndexTTS 2 qua chữ | CVSS-C | encoder, base LLM | BLEU 35.67 → ASR-BLEU 33.45 **[chưa kiểm một phần: bảng 1 vỡ, bảng 2 khớp]** | [ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf) |
| VinAI Translate | — (venue chưa in trong PDF) | cascade Conformer-CTC (5.700 giờ) + mBART (18M cặp) + Tacotron2/HiFi-GAN | nội bộ | — | MT VI-EN 40.42 BLEU trên PhoMT; không giữ giọng | [OpenReview](https://openreview.net/references/pdf?id=COYmsn_KAJ) |

### Họ 4 — Token codec hoặc đơn vị cùng LLM

AudioPaLM, PolyVoice, VALL-E X, VioLA và SpeechGPT đều sinh token tiếng nói bên trong một LM lớn. Khối sinh tiếng nói ở đây không tách rời được ([Survey](https://arxiv.org/html/2411.14453v1)). Hibiki là decoder-only đa luồng, dịch đồng thời Fr→En ([arXiv 2502.03382](https://arxiv.org/html/2502.03382v1)). Hibiki-Zero bỏ yêu cầu dữ liệu căn chỉnh và dùng RL (GRPO) để giảm độ trễ. Nó có thể thích nghi một ngôn ngữ nguồn mới với dưới 1.000 giờ tiếng nói ([arXiv 2602.11072](https://arxiv.org/abs/2602.11072)). Nhóm này đòi mô hình nền cỡ tỷ tham số và dữ liệu hàng chục nghìn giờ, nên **không khả thi với ~3k cặp Vi–En**.

| Bài | Năm / venue | Kiến trúc | Tham số | Ghi chú | Link |
|---|---|---|---|---|---|
| AudioPaLM | 2023 / arXiv | PaLM-2 mở rộng từ vựng audio | 8B (AST) | giữ giọng trên CVSS-T; chi tiết **[chưa kiểm]** | [2306.12925](https://arxiv.org/html/2306.12925v1) |
| PolyVoice | 2023 / arXiv (ICLR 2024 theo survey) | LM dịch đơn vị + LM codec kiểu VALL-E X | — | Zh→En, En→Es **[chưa kiểm]** | [2306.02982](https://arxiv.org/abs/2306.02982) |
| Wang et al. (style transfer) | 2024 / ACL SRW | S2UT + acoustic LM UniAudio (prompt 3 s) + vocoder | 763.1M + 121.6M | SIM (Resemblyzer) 0.73 | [2309.07566](https://arxiv.org/html/2309.07566v2) |
| TransVIP | 2024 / NeurIPS | AR text + codec layer 0, NAR layer 1–15, encoder giọng riêng | 1.1B | Fr-En ASR-BLEU 32.60, SIM (WavLM) 0.320 **[chưa kiểm: bảng vỡ]** | [2405.17809](https://arxiv.org/html/2405.17809v3) |
| Hibiki / Hibiki-Zero | 2025 / ICML; 2026 | decoder-only đa luồng, đồng thời | 2B / 3B | chính thức chỉ Fr/Es/Pt/De→En | [2502.03382](https://arxiv.org/html/2502.03382v1), [2602.11072](https://arxiv.org/abs/2602.11072) |
| SLM-S2ST | 2025 / arXiv | LM đa phương thức + decoder streaming | — | train chỉ trên CVSS-C | [2506.04392](https://arxiv.org/pdf/2506.04392) |

### Họ 5 — Token ngữ nghĩa hoặc trạng thái ẩn, cộng flow matching âm học

CosyVoice lấy token ngữ nghĩa có giám sát bằng cách lượng tử hóa encoder Whisper. Một LLM sinh token, conditional flow matching chuyển token thành mel, rồi HiFiGAN tạo sóng. LLM lo nội dung và ngữ điệu, flow matching lo âm sắc ([arXiv 2407.05407](https://arxiv.org/html/2407.05407v1)). Đây là **phép chia vai gần nhất với cặp Bridge/CFM của mình**: c của mình nằm trong không gian encoder PhoWhisper, giống CosyVoice, nhưng ở dạng liên tục chứ không lượng tử hóa. Trong S2ST, MAVFlow dùng OT-CFM sinh mel cho dịch AV2AV zero-shot ([arXiv 2503.11026](https://arxiv.org/html/2503.11026v1)). Dub-S2ST dùng synthesizer OT-CFM khởi tạo từ CosyVoice-300M ([arXiv 2505.20899](https://arxiv.org/html/2505.20899v2)). Trong hội thoại, LLaMA-Omni và Freeze-Omni đặt một decoder tiếng nói lên trạng thái ẩn của LLM. Freeze-Omni giữ LLM **đóng băng hoàn toàn** ([arXiv 2409.06666](https://web3.arxiv.org/pdf/2409.06666); [arXiv 2411.00774](https://arxiv.org/html/2411.00774)).

| Bài | Năm / venue | Biểu diễn trung gian → khối âm học | Quy mô | Nhiệm vụ | Link |
|---|---|---|---|---|---|
| Matcha-TTS | 2023 | (TTS) văn bản + duration → OT-CFM mel | nhỏ | TTS, nền của CFM của mình | [2309.03199](https://arxiv.org/html/2309.03199v2) |
| CosyVoice / 2 | 2024 | token Whisper lượng tử hóa → CFM mel | 300M | TTS | [2407.05407](https://arxiv.org/html/2407.05407v1), [2412.10117](https://arxiv.org/pdf/2412.10117) |
| MAVFlow | 2025 / arXiv | đơn vị rời rạc + x-vector + cảm xúc → OT-CFM | — | AV2AV zero-shot | [2503.11026](https://arxiv.org/html/2503.11026v1) |
| Dub-S2ST | 2025 / Findings EMNLP | khuếch tán rời rạc S2U (61M) → OT-CFM (khởi tạo CosyVoice-300M) + CAM++ + prompt mel nguồn | CVSS-C Fr→En 264 giờ, LRS3 | S2ST lồng tiếng | [2505.20899](https://arxiv.org/html/2505.20899v2) |
| Flow-Omni | 2024 / arXiv | LLM → đầu flow matching mel liên tục | — | hội thoại | [2412.04917](https://arxiv.org/html/2412.04917v1) |
| LLaMA-Omni / Freeze-Omni | 2025 ICLR / 2024 | trạng thái ẩn LLM → decoder đơn vị (CTC) | — | hội thoại | [2409.06666](https://web3.arxiv.org/pdf/2409.06666), [2411.00774](https://arxiv.org/html/2411.00774) |
| DiffuseST | 2024 / arXiv | synthesizer diffusion giữ giọng zero-shot | — | S2ST đa ngữ → Anh | [2406.10223](https://export.arxiv.org/pdf/2406.10223) |

**Vị trí của hệ mình.** Hệ của mình thuộc họ 3 (hai lượt/composite). Lượt văn bản là ASR + MT đóng băng. Giao diện là trạng thái ẩn decoder NLLB (teacher-forced) tách theo ký tự, gần UnitY2 và ComSpeech về đơn vị ký tự. Khối âm học là Bridge kiểu FastSpeech với duration từ forced alignment, sinh ra một điều kiện liên tục trong không gian encoder ASR (giống CosyVoice), rồi đi qua OT-CFM kiểu Matcha và Vocos. Ghi chú tổng quan không tìm thấy bài nào dùng đúng *trạng thái ẩn decoder MT teacher-forced làm điều kiện cho flow matching mel trong S2ST*. Đây là chi tiết thiết kế mới khả dĩ, nhưng là chi tiết hẹp và chưa được chứng minh bằng ablation (mục 6).

---

## 2. SeamlessM4T đã đóng băng front-end trước mình; "plug-and-play" chỉ còn nghĩa hẹp

Cả SeamlessM4T v1 và v2 đều **đóng băng X2T và chỉ train T2U**. Ở v1, T2U được train trên 121K giờ. Ở v2, câu trong bài là "The X2T model is frozen, and only weights corresponding to the T2U model are updated", với 145K giờ dữ liệu ([arXiv 2308.11596](https://arxiv.org/abs/2308.11596); [arXiv 2312.05187](https://arxiv.org/abs/2312.05187)). Lúc suy luận, Seamless đưa giả thuyết tốt nhất qua decoder văn bản rồi mới gửi sang T2U. Đây chính là bước "teacher-force câu Anh qua NLLB" của mình. Sub2Char của UnitY2 lặp trạng thái subword theo từng ký tự và cộng thêm embedding ký tự. Char2Unit dùng duration để kéo dài chuỗi. Về cơ chế, hai khối này **giống MASBridge**. Khác biệt thật nằm ở năm điểm. Thứ nhất, kích thước: T2U của Seamless có 170–287M tham số, khối của mình khoảng 40M trainable. Thứ hai, đích sinh: Seamless sinh đơn vị cho HiFi-GAN, mình sinh mel bằng OT-CFM cho Vocos. Thứ ba, căn chỉnh: Seamless dùng aligner RAD-TTS không giám sát, mình dùng forced alignment wav2vec2 vì MAS tự học đã thất bại trên dữ liệu của mình. Thứ tư, giọng: mình có bộ dự đoán duration nhận vector giọng nguồn, trong khi SeamlessM4T v2 lõi không giữ giọng và phải ghép thêm PRETSSEL 65M trong SeamlessExpressive. Thứ năm, cặp ngôn ngữ ít tài nguyên và compute học thuật.

Mức mất mát ở khâu tiếng nói là con số reviewer sẽ đem ra so. Bảng dưới đặt số của mình cạnh các hệ hai lượt đã công bố. Các số khác nhau về ASR chấm, normalizer và tập test, nên chỉ nên đọc như dải tham chiếu, không phải so sánh trực tiếp.

| Hệ | Tập | S2TT BLEU → ASR-BLEU | Mất ở khâu tiếng nói | Nguồn |
|---|---|---|---|---|
| UnitY | đa miền Es→En dev | 38.3 → 33.2 | −5.1 | [2212.08055](https://arxiv.org/abs/2212.08055) |
| UnitY bỏ T2U encoder | như trên | 38.1 → 30.7 | −7.4 | như trên |
| Translatotron 2 | CVSS-C Fr/De/Es | 28.82→26.12 / 18.66→16.92 / 25.82→22.98 | −1.7 đến −2.8 | [2406.07289](https://arxiv.org/html/2406.07289v1) |
| ComSpeech | CVSS-C Fr/De/Es | 30.72→28.15 / 19.41→18.16 / 26.51→24.80 | −1.3 đến −2.6 | như trên |
| S2ST-Omni (IndexTTS 2) | CVSS-C TB | 35.67 → 33.45 | −2.2 **[chưa kiểm một phần]** | [ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf) |
| **Mình, front-end yếu** | FLEURS vi→en 50 câu | 19.73 → 17.08 (chạy lại 16.43) | **−2.65** (−3.3 ở lần chạy lại) | nội bộ |
| **Mình, front-end mạnh** | như trên | 27.61 → 22.41 | **−5.2** | nội bộ |
| XTTS-v2, cùng front-end | như trên | 19.73 → 19.69 / 27.61 → 26.77 | −0.04 / −0.84 | nội bộ |
| F5-TTS, front-end yếu | như trên | 19.73 → 18.41 | −1.32 | nội bộ |

Bảng này cho hai kết luận. Thứ nhất, với front-end yếu, mức mất 2.65 BLEU của mình **đã nằm trong dải −1.3 đến −5.1** của các hệ hai lượt công bố. Đây là thay đổi lớn so với mức −9 trong ghi chú cũ, và chủ yếu nhờ hạ temperature lấy mẫu CFM (10.95 → 17.08, chỉ đổi lúc suy luận). Thứ hai, mức mất **tăng khi front-end mạnh lên**: tỷ lệ giữ lại giảm từ 87% xuống 81%, trong khi XTTS vẫn giữ khoảng 97%. Có vẻ S2A có một trần độ rõ riêng: khi văn bản tốt hơn thì phần bị cắt bởi trần này lớn hơn. Oracle cho thấy trần này **không nằm ở CFM**. Khi CFM được nạp c\* lấy từ audio Anh thật, ASR-BLEU đạt 79.1 ở temperature 0.667, so với 53.3 ở temperature 1.0. Trên CVSS, audio tham chiếu thật chỉ đạt 75.5–88.5 qua pipeline ASR-BLEU ([arXiv 2406.07289](https://arxiv.org/html/2406.07289v1)), nên CFM đã ở gần vùng trần do ASR gây ra (khác tập, chỉ là gợi ý). Nút thắt vì thế là **Bridge, tức đường từ ký tự/NLLB sang c**, nơi chỉ được train trên khoảng 3k cặp FLEURS. Điều này khớp với ablation của UnitY: khối thích nghi trạng thái dịch trước khi sinh tiếng nói chiếm tới 2.5 ASR-BLEU, trong khi BLEU văn bản gần như không đổi ([arXiv 2212.08055](https://arxiv.org/abs/2212.08055)).

Về chữ "plug-and-play", tài liệu có ba dòng. Seamless đóng băng X2T nhưng không quảng bá T2U là khối cắm được. Bằng chứng gần nhất của họ là T2ST zero-shot (văn bản → NLLB → T2U) đạt 34.9 ASR-BLEU X→eng, so với S2ST 24.6 ([arXiv 2308.11596](https://arxiv.org/abs/2308.11596)). ComSpeech nói có thể "integrate any pretrained S2TT and TTS models", nhưng adaptor phải train lại cho từng cặp ([arXiv 2406.07289](https://arxiv.org/html/2406.07289v1)). S2ST-Omni dùng nguyên văn cụm "modular, plug-and-play TTS backend … without retraining", nhưng giao diện là chữ thuần, và hướng thay thế là đổi TTS dưới một front-end cố định ([ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf)). Ghi chú không tìm thấy bài nào train khối sinh trên trạng thái MT rồi **báo số khi thay các front-end ASR/MT khác nhau mà không train lại**. Lưu ý giới hạn: kết luận này dựa trên khoảng 15 truy vấn, không phải tổng quan hệ thống. Có một điểm phân biệt đáng nêu rõ: decoder của Freeze-Omni và LLaMA-Omni gắn chặt với không gian ẩn của một LLM cụ thể, còn S2A của mình luôn mã hóa lại văn bản qua cùng một NLLB đóng băng, bất kể văn bản do hệ nào sinh ra. Mặt trái của chính điểm này là reviewer sẽ nói: nếu giao diện thực chất là chữ thì đây chỉ là một cascade có TTS. Chỉ ablation ở mục 6 mới trả lời được câu đó.

---

## 3. Giữ giọng đã có từ 2021; SECS 0.68 chỉ có nghĩa trong cùng bộ đo

Giữ giọng trong S2ST có ba hướng. Hướng thứ nhất là vector giọng từ encoder xác minh người nói pretrained: StyleS2ST dùng ECAPA-TDNN, Dub-S2ST dùng CAM++. Hướng thứ hai là in-context learning theo prompt audio nguồn: Wang et al. 2024, PolyVoice, TransVIP. Hướng thứ ba là một encoder biểu cảm học riêng: PRETSSEL trong SeamlessExpressive ([arXiv 2305.17732](https://arxiv.org/html/2305.17732v4); [arXiv 2309.07566](https://arxiv.org/html/2309.07566v2); [arXiv 2405.17809](https://arxiv.org/html/2405.17809v3); [arXiv 2312.05187](https://arxiv.org/pdf/2312.05187)). Hệ của mình thuộc hướng thứ nhất, nhưng encoder giọng nhỏ, 192 chiều, và chỉ được train trên FLEURS. Translatotron 2 giữ giọng từ 2021–2022 và còn nhấn mạnh việc hạn chế lạm dụng nhân bản giọng ([arXiv 2107.08661](https://arxiv.org/abs/2107.08661)). Dub-S2ST dùng **chính OT-CFM cùng speaker embedding pretrained** để giữ giọng trong S2ST ([arXiv 2505.20899](https://arxiv.org/html/2505.20899v2)). Vì vậy cả "giữ giọng" lẫn "flow matching + giữ giọng trong S2ST" đều không còn là điểm mới.

| Bài | Năm / venue | Cách giữ giọng | Tham số khối sinh | Bộ đo SIM | Kết quả | Link |
|---|---|---|---|---|---|---|
| Translatotron 2 | 2022 / ICML | theo lượt người nói, không tách người nói | ~25M decoder | d-vector + SMOS | d-vector lệch so với chủ quan | [2107.08661](https://arxiv.org/pdf/2107.08661) |
| StyleS2ST | 2023 / Interspeech | style adaptor ECAPA-TDNN (>30K người nói) | — | không nêu tên | SECS unseen 0.820; bản không pretrain đa người nói 0.688 | [2305.17732](https://arxiv.org/html/2305.17732v4) |
| Wang et al. | 2024 / ACL SRW | prompt 3 s, LM codec | 763.1M + 121.6M | Resemblyzer | SIM 0.73; dữ liệu đa dạng hơn 0.67 → 0.78 | [2309.07566](https://arxiv.org/html/2309.07566v2) |
| SeamlessExpressive | 2023 | PRETSSEL, vector biểu cảm 512 chiều | 65M (PRETSSEL) | WavLM | eng→deu VSim 0.261 **[chưa kiểm: nguồn mirror thứ cấp]** | [2312.05187](https://arxiv.org/pdf/2312.05187), [HF](https://huggingface.co/facebook/seamless-expressive) |
| TransVIP | 2024 / NeurIPS | encoder âm học riêng, codec | 1.1B tổng | WavLM (UniSpeech) | SIM 0.320 vs Seamless 0.256 **[chưa kiểm]** | [2405.17809](https://arxiv.org/html/2405.17809v3) |
| Dub-S2ST | 2025 / Findings EMNLP | CAM++ + prompt mel nguồn, OT-CFM | khởi tạo CosyVoice-300M | WavLM-Large | SIM 0.266 vs S2UT 0.036; ASR-BLEU 24.16 | [2505.20899](https://arxiv.org/html/2505.20899v2) |
| **Mình** | — | vector giọng 192 chiều (encoder train trên FLEURS) → CFM + duration | ~41M | cùng một mô hình cho mọi hệ (cần xác minh là bộ đo độc lập) | SECS 0.67–0.68 vs XTTS 0.85–0.88, Seamless 0.74 | nội bộ |

Thang SIM giữa các bài **không so được với nhau**. Các bộ đo dựa trên WavLM cho khoảng 0.2–0.4 trong S2ST xuyên ngôn ngữ, Resemblyzer cho 0.67–0.78, ECAPA hoặc bộ không nêu tên cho 0.65–0.88. Thứ hạng giữa các hệ cũng có thể đổi theo extractor ([arXiv 2506.20190](https://arxiv.org/html/2506.20190v1)). Ngay Translatotron 2 cũng ghi nhận cosine d-vector mâu thuẫn với đánh giá của người nghe ([arXiv 2107.08661](https://arxiv.org/pdf/2107.08661)). Vì thế bảng nội bộ, nơi mọi hệ được đo bằng cùng một mô hình, là cách so hợp lệ duy nhất. Điều kiện là mô hình đó phải **độc lập với `spk_encoder` của mình**; nếu không, SECS bị thổi phồng vì tự chấm cho mình. Bằng chứng trực tiếp nhất về nút thắt encoder giọng là StyleS2ST. Thiếu pretrain đa người nói, SECS với người nói chưa gặp rơi từ 0.820 xuống 0.688. Với người nói đã gặp thì hai bản gần như không khác nhau (0.844 so với 0.838) ([arXiv 2305.17732](https://arxiv.org/html/2305.17732v4)). Một nghiên cứu năm 2025 thì cảnh báo rằng chỉ đổi sang ECAPA không chắc thắng encoder gốc, nên phải A/B ([arXiv 2506.20190](https://arxiv.org/html/2506.20190v1)). Cũng nên nói thẳng rằng SECS cao của XTTS có thể một phần do mang theo accent và kênh thu của audio Việt. Rò rỉ accent trong TTS xuyên ngôn ngữ là vấn đề đã được ghi nhận, và có đánh đổi giữa độ giống giọng với độ "bản ngữ" ([arXiv 2609.29123](https://arxiv.org/pdf/2609.29123), chỉ từ đoạn trích **[chưa kiểm]**; [arXiv 1907.04448](https://arxiv.org/pdf/1907.04448)). Tuy vậy, luận văn chỉ được dùng lập luận "mình đổi một phần SECS lấy tiếng Anh tự nhiên hơn" nếu có số UTMOS hoặc số đo accent đi kèm.

---

## 4. Vi→En chưa có bài bình duyệt; dữ liệu nhỏ giải thích vì sao bridge trực tiếp thất bại

Nghiên cứu học thuật về dịch tiếng nói Việt–Anh còn rất mỏng. PhoST (VinAI, Interspeech 2022) là bộ dữ liệu 508 giờ cho **En→Vi speech-to-text**, và kết luận cascade vẫn hơn end-to-end ([arXiv 2208.04243](https://arxiv.org/abs/2208.04243)). VinAI Translate là cascade nói-ra-nói hai chiều, không giữ giọng ([OpenReview](https://openreview.net/references/pdf?id=COYmsn_KAJ)). CoVoST 2 không có tiếng Việt ([arXiv 2007.10310](https://arxiv.org/pdf/2007.10310)), và VLSP chưa có task dịch tiếng nói. PiDA (Interspeech 2026) làm S2TT cascade Vi→En, tăng tối đa +2.04 BLEU bằng tăng cường dữ liệu theo nhầm lẫn âm vị, nhưng đầu ra vẫn là chữ ([arXiv 2606.12911](https://arxiv.org/abs/2606.12911)). Phản ví dụ mạnh nhất cho câu "đầu tiên" là bản fine-tune cộng đồng **Hibiki-Zero-vi**. Đây là mô hình S2ST trực tiếp, đồng thời, hai chiều Vi↔En, 3B tham số. Nó chưa được bình duyệt, chỉ báo chrF và không đo giữ giọng ([HF connect-hibiki-zero-vi](https://huggingface.co/anquachdev/connect-hibiki-zero-vi)). Ghi chú không tìm được số FLEURS vie→eng chính thức nào cho Seamless. Riêng bảng Fleurs-SLU bị lệch cột và không được dùng ([arXiv 2501.06117](https://arxiv.org/pdf/2501.06117)). Do đó con số Seamless 25.28 phải được ghi là "do chúng tôi tự đánh giá".

Về dữ liệu, Popuri et al. đo S2UT ở nhiều mức dữ liệu. Ở 10 giờ, "cả multitask lẫn pretraining đều không chạy được" (0.3–1.2 BLEU). Ở 30 giờ có pretraining thì đạt 10.5–18.9, ở 100 giờ đạt 26–27 ([arXiv 2204.02967](https://arxiv.org/abs/2204.02967)). Với Hokkien→En chỉ dùng dữ liệu người gán nhãn, S2UT đạt 0.1 và UnitY đạt 3.8 ([ar5iv 2211.06474](https://ar5iv.labs.arxiv.org/html/2211.06474)). Khoảng 3k cặp FLEURS (~10 giờ) của mình nằm đúng vùng 0–1 BLEU này. Dữ liệu giả gán nhãn qua ASR→MT→TTS cho thêm +6 đến +12 BLEU: ví dụ Es→En tăng 32.0 → 43.6 khi thêm 918 giờ giả ([arXiv 2205.08993](https://arxiv.org/abs/2205.08993)). Bộ huybik/en-vi-speech (phần cv27 có khoảng 685 giờ tiếng Việt tổng hợp ghép với tiếng Anh thật) đúng là công thức đó, nhưng nguồn tiếng Việt là TTS, độ giống giọng với người nói Anh chỉ khoảng 0.5, và có rủi ro lệch phân phối giữa train và test ([HF dataset card](https://huggingface.co/datasets/huybik/en-vi-speech)). Có một hệ quả quan trọng mà ghi chú chưa nói thẳng: **Stage 2 của mình không cần audio tiếng Việt**. Lúc train, đầu vào là văn bản Anh tham chiếu, nhãn c\* lấy từ audio Anh, và speaker cũng lấy từ audio Anh. Như vậy Bridge có thể train trên bất kỳ corpus tiếng Anh nào có chữ, như cv27 EN hoặc LibriTTS. Seamless đã chứng minh đòn bẩy này: pretrain T2U trên cặp văn bản–đơn vị dựng từ dữ liệu ASR nâng ASR-BLEU FLEURS từ 6.9 lên 18.1 sau 10K bước ([arXiv 2308.11596](https://arxiv.org/abs/2308.11596)).

Adapter tiếng nói nối vào MT đóng băng là nhánh phụ của luận văn, và kiến trúc của nó không mới. Adapter của mình gồm 2 Conv1d stride, đưa 50 Hz về 12.5 Hz, rồi Transformer 4 lớp, tổng ~52M. Về bản chất, đây là STE hoặc length adaptor kiểu SeamlessM4T ([arXiv 2411.18294](https://arxiv.org/html/2411.18294v1)). Các hệ chỉ dùng dữ liệu ASR mạnh nhất đều nén theo nội dung. ZeroSwot gộp CTC về ký tự rồi về subword NLLB, giữ NLLB đóng băng, và đạt ngang cascade AED (−0.4 đến +0.9 BLEU) với 1.5–3.1k giờ ASR ([arXiv 2402.10422](https://arxiv.org/html/2402.10422v2)). BLSP-KD dùng CIF cùng KL đầu vào/đầu ra, chỉ train adapter trên ~3k giờ, và vẫn kém cascade Whisper 1.6–2.8 BLEU ([arXiv 2405.19041](https://arxiv.org/html/2405.19041v1)). Adapter v1 của mình (CE trên ~3k cặp) đạt S2TT 13.21, so với đường chữ 20.01. Adapter v2 (130 giờ ASR Việt, seq-KD + word-KD top-64 + CTC, che thời gian) đạt **val S2TT 19.10 ở bước 3000; số test cuối chưa có**. Nếu số test xác nhận khoảng cách ~1 BLEU so với đường chữ, đó là mức "ngang cascade" của tài liệu với lượng dữ liệu nhỏ hơn 10–20 lần. Ghi chú không tìm thấy bài nào làm Vi→En với NLLB đóng băng và KD chỉ từ dữ liệu ASR Việt.

---

## 5. Đã có người làm và khoảng trống, theo từng tuyên bố

| Tuyên bố ứng viên | Đã có người làm | Khoảng trống còn lại | Bằng chứng nội bộ | Kết luận |
|---|---|---|---|---|
| Giữ giọng nguồn trong S2ST | Translatotron 2 ([2107.08661](https://arxiv.org/abs/2107.08661)), StyleS2ST ([2305.17732](https://arxiv.org/html/2305.17732v4)), SeamlessExpressive ([2312.05187](https://arxiv.org/pdf/2312.05187)), TransVIP ([2405.17809](https://arxiv.org/html/2405.17809v3)), Dub-S2ST ([2505.20899](https://arxiv.org/html/2505.20899v2)) | giữ giọng *trong một khối ~40M*, cho Vi→En | SECS 0.67–0.68, thấp hơn XTTS/Seamless | **Không mới**; chỉ nêu như một tính năng |
| Flow matching trong S2ST | Dub-S2ST (OT-CFM), MAVFlow ([2503.11026](https://arxiv.org/html/2503.11026v1)); CosyVoice ở TTS | OT-CFM nhỏ (~20M) mà không khởi tạo từ mô hình 300M | oracle 79.1; temperature 0.667 là cải thiện lớn nhất | **Không mới** |
| Plug-and-play / gắn vào front-end đóng băng | Seamless đóng băng X2T ([2308.11596](https://arxiv.org/abs/2308.11596)); ComSpeech "any S2TT+TTS" ([2406.07289](https://arxiv.org/html/2406.07289v1)); S2ST-Omni "plug-and-play TTS backend" ([ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf)) | **thay front-end ASR+MT khác loại mà không train lại, có số đo**; điều kiện trên trạng thái MT chứ không chỉ chữ | 17.08 → 22.41 khi đổi front-end | **Bị chiếm một phần**; còn đứng được nếu phát biểu hẹp và có ablation NLLB-vs-ký tự |
| Kiến trúc Bridge (ký tự + duration) | UnitY2 Sub2Char/Char2Unit + duration ([2312.05187](https://arxiv.org/abs/2312.05187)); Translatotron 2 synthesizer theo duration | đích mel liên tục + duration nhận vector giọng; forced alignment thay aligner không giám sát | MAS thất bại → w2v | **Phải trích UnitY2 là tiền lệ gần nhất** |
| Nhẹ và nhanh | T2U Seamless 170–287M; TransVIP 1.1B; Hibiki-Zero 3B | khối sinh nhỏ hơn 5–7× so với T2U Seamless | RTF 0.066 / 0.10 so với Seamless 0.13, XTTS ~0.22 | **Đứng được** nếu báo cả tổng tham số khi suy luận |
| S2ST Vi→En | Hibiki-Zero-vi (cộng đồng, chưa bình duyệt); VinAI Translate (cascade); Seamless (đa ngữ) | chưa thấy bài S2ST Vi→En có bình duyệt, đánh giá ASR-BLEU so với Seamless và các cascade nhân bản giọng | bảng benchmark 50 câu | **Đứng được** nếu thêm "theo hiểu biết của chúng tôi" và nhắc các phản ví dụ |
| Adapter chỉ dùng dữ liệu ASR vào MT đóng băng | ZeroSwot, BLSP-KD, DiVA, SONAR ([2402.10422](https://arxiv.org/html/2402.10422v2), [2405.19041](https://arxiv.org/html/2405.19041v1)) | Vi→En, NLLB đóng băng, KD chuỗi + KD từ + CTC, 130 giờ | val 19.10 so với đường chữ 20.01 (test chưa có) | **Mới về bối cảnh**, không mới về phương pháp |
| Bridge trực tiếp thất bại ở ~10 giờ | Translatotron không phụ trợ ~0.5; S2UT không MTL 0.86; Popuri 10 giờ ≈ 0–1 | — | ASR-BLEU 0 | Dùng làm **kết quả âm tính được dự báo** |

**Cách diễn đạt định vị đề xuất.** Tiếng Việt: *"Chúng tôi đề xuất một khối sinh tiếng nói nhẹ (~40M tham số huấn luyện), có giữ giọng nguồn, điều kiện trên trạng thái ẩn của mô hình dịch NLLB đóng băng, gắn được vào bất kỳ front-end nào sinh ra văn bản tiếng Anh mà không cần huấn luyện lại. Hệ thuộc họ S2ST hai lượt (two-pass/composite) như UnitY và ComSpeech; kiến trúc nâng mẫu ký tự + thời lượng kế thừa UnitY2, giữ giọng theo hướng speaker embedding (StyleS2ST), flow matching sinh mel theo Matcha-TTS/Dub-S2ST. Theo hiểu biết của chúng tôi, đây là nghiên cứu học thuật đầu tiên về S2ST Việt→Anh được đánh giá ASR-BLEU trên FLEURS so với SeamlessM4T-v2 và các cascade nhân bản giọng."* Tiếng Anh: *"a lightweight, voice-preserving speech generation module conditioned on frozen-MT semantic states, attachable to any text-producing front-end without retraining."* Nên tránh ba cách nói: gọi hệ là "direct S2ST" (chính bài SeamlessM4T cũng ghi nhận có hai quan điểm về chữ "direct"; [arXiv 2308.11596](https://arxiv.org/pdf/2308.11596)); "đầu tiên giữ giọng / đầu tiên dùng flow matching"; và "nhanh gấp 5–10 lần cascade". Số đo hiện tại chỉ cho thấy nhanh khoảng 2× so với Seamless và 2–3× so với cascade XTTS. Đồng thời phải báo tổng tham số khi suy luận: PhoWhisper-small ~240M + NLLB 600M + S2A ~54M (kể cả Vocos) ≈ 0.9B. Với front-end mạnh thì thêm PhoWhisper-large và VinAI-Translate, nhưng NLLB vẫn chạy để teacher-force. Ngoài ra, khoảng cách với cascade mạnh (22.41 so với 26.77) phải được nêu thẳng là điểm yếu chính.

---

## 6. Thí nghiệm tiếp theo, xếp theo sức nặng bằng chứng

Thứ tự dưới đây cân nhắc ba yếu tố: tài liệu ủng hộ mạnh đến đâu, thí nghiệm bảo vệ tuyên bố nào, và tốn bao nhiêu. Lưu ý về độ tin cậy thống kê: với 300 câu, Koehn (2004) cho thấy chỉ chênh từ 2–3 BLEU trở lên mới kết luận đáng tin. Với 100 câu, số kết luận sai đã tăng rõ ([Koehn 2004](https://aclanthology.org/W04-3250.pdf)). Do đó, trên 50 câu, các chênh như mình 17.08 so với XTTS 19.69 (−2.6) hay mình 22.41 so với Seamless 25.28 (−2.9) **chưa thể kết luận**. Ngược lại, các chênh nhỏ hơn mức dao động giữa lần chạy (~0.65), như quét tốc độ nói hay chuẩn hóa số (+0.3–0.7), phải được ghi là không có ý nghĩa.

| Hạng | Thí nghiệm | Bảo vệ tuyên bố nào | Bằng chứng tài liệu | Chi phí |
|---|---|---|---|---|
| 1 | Sửa đánh giá: chấm toàn bộ ~350 câu FLEURS test; dùng Whisper-large-v3 + EnglishTextNormalizer (giữ whisper-small làm kiểm tra độ bền thứ hạng); paired bootstrap; 3 seed; SECS bằng bộ đo độc lập (WavLM-SV hoặc ECAPA SpeechBrain); UTMOS; ASR-BLEU của audio Anh thật làm trần | mọi tuyên bố | Seamless dùng Whisper-Large + normalizer ([2312.05187](https://arxiv.org/html/2312.05187v1)); F5-TTS lấy trung bình 3 seed, dùng WavLM SIM và UTMOS ([2410.06885](https://arxiv.org/html/2410.06885v3)); Koehn 2004 | chỉ suy luận |
| 2 | Ablation điều kiện: S2A dùng trạng thái NLLB so với S2A chỉ dùng embedding ký tự (cùng dữ liệu, cùng số bước) | "điều kiện trên trạng thái MT, không chỉ là TTS nhận chữ" | bỏ T2U encoder trong UnitY: 33.2 → 30.7 ([2212.08055](https://arxiv.org/abs/2212.08055)); S2ST-Omni chê giao diện nông ([ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf)) | 1 lần train Stage 2 |
| 3 | Mở rộng dữ liệu Stage 2 bằng corpus tiếng Anh có chữ (cv27 EN, LibriTTS); Stage 1 trên dữ liệu nhiều người nói (`cfm_en_cv27`) | thu hẹp khoảng mất 2.7/5.2 BLEU; cải thiện trần Bridge | pretrain T2U trên dữ liệu dựng từ ASR: 6.9 → 18.1 ([2308.11596](https://arxiv.org/abs/2308.11596)); dữ liệu giả +6–12 BLEU ([2205.08993](https://arxiv.org/abs/2205.08993), [2204.02967](https://arxiv.org/abs/2204.02967)); oracle 79.1 cho thấy nút thắt nằm ở Bridge | train vài ngày GPU |
| 4 | Ma trận thay front-end: chữ vàng (giống T2ST), PhoWhisper-small + VinAI, PhoWhisper-large + NLLB, văn bản S2TT của Seamless; vẽ ASR-BLEU theo S2TT BLEU | "gắn được không cần train lại" và độ dốc giữ lại | T2ST của Seamless 34.9 so với S2ST 24.6 ([2308.11596](https://arxiv.org/abs/2308.11596)) | chỉ suy luận |
| 5 | Encoder giọng pretrained (ECAPA SpeechBrain 192 chiều, CAM++) và/hoặc prompt mel nguồn cho CFM; train lại Stage 1, A/B bằng bộ đo độc lập | nâng SECS | StyleS2ST unseen 0.688 → 0.820 ([2305.17732](https://arxiv.org/html/2305.17732v4)); Wang 0.67 → 0.78 ([2309.07566](https://arxiv.org/html/2309.07566v2)); prompt mel của Dub-S2ST; cảnh báo cần A/B ([2506.20190](https://arxiv.org/html/2506.20190v1)) | train lại Stage 1 + 2 |
| 6 | Bổ sung cho Bridge theo UnitY2: loss CTC ký tự trung gian, khối "T2U encoder" sâu hơn trước bước nâng mẫu | trần Bridge | UnitY2 dùng CTC ký tự trung gian + glancing ([2312.05187](https://arxiv.org/abs/2312.05187)) | 1–2 lần train |
| 7 | Adapter v2: lấy số test; thử nén theo nội dung (CTC/CIF), loss căn chỉnh đầu ra encoder NLLB, token `<lang>`/`</s>` thật | nhánh adapter | ablation ZeroSwot: speech embedder +1.0, nén subword giảm lệch độ dài ([2402.10422](https://arxiv.org/html/2402.10422v2)); CIF của BLSP-KD | trung bình |
| 8 | Núm suy luận cho CFM (CFG, sway sampling, NFE) | độ rõ, RTF | F5-TTS dùng CFG 2, sway −1, NFE 16/32 ([2410.06885](https://arxiv.org/html/2410.06885v3)); temperature đã cho cải thiện lớn nhất | chỉ suy luận; bằng chứng yếu |
| — | Không nên làm tiếp | — | fine-tune chung Bridge + CFM đã thua (val 23.55 so với 24.61); quét tốc độ nói không giúp; LLM/codec quá lớn so với tài nguyên | — |

---

## 7. Checklist đánh giá tối thiểu nhưng thuyết phục

| Hạng mục | Yêu cầu | Cơ sở |
|---|---|---|
| Tập test | toàn bộ FLEURS vi→en test (~350 câu; công bố số clip và cách chọn bản ghi khi một câu có nhiều bản). Nếu buộc phải dùng tập con: ≥200 câu lấy ngẫu nhiên có seed, rải khắp tập, công bố ID | [FLEURS 2205.12446](https://arxiv.org/abs/2205.12446v1); [Koehn 2004](https://aclanthology.org/W04-3250.pdf) |
| ASR-BLEU | Whisper-large-v3, greedy, temp 0, ép ngôn ngữ en; Whisper EnglishTextNormalizer cho cả hyp và ref; báo chữ ký SacreBLEU; giữ whisper-small làm kiểm tra độ bền; kèm chrF | [Seamless](https://arxiv.org/html/2312.05187v1); [fairseq S2UT](https://github.com/facebookresearch/fairseq/blob/main/examples/speech_to_speech/docs/direct_s2st_discrete_units.md) |
| Mốc trần và sàn | ASR-BLEU của audio Anh thật; S2TT BLEU văn bản trung gian; cascade cùng khối dịch; oracle c\* | [ComSpeech](https://arxiv.org/html/2406.07289v1) (trần 75.5–88.5 trên CVSS) |
| Thống kê | CI bootstrap 1000 lần cho từng hệ; paired bootstrap cho mỗi so sánh chính và mỗi ablation; 3 seed, báo mean ± std cho cả mình lẫn các baseline có lấy mẫu (XTTS, F5) | [Koehn 2004](https://aclanthology.org/W04-3250.pdf); [F5-TTS](https://arxiv.org/html/2410.06885v3) |
| Giữ giọng | SIM bằng bộ đo độc lập (WavLM-large + ECAPA từ UniSpeech, hoặc ECAPA SpeechBrain), báo ít nhất hai extractor; kèm mốc khác người, cùng người (hai câu Việt cùng người nói), và giọng cố định (MMS-TTS) | [2506.20190](https://arxiv.org/html/2506.20190v1); [Seamless](https://arxiv.org/html/2312.05187v1) |
| Độ tự nhiên | UTMOS cho mọi hệ và audio thật; nếu được, bài nghe nhỏ MOS/CMOS (10–15 người, ~20 câu/hệ, CI 95%) | [UTMOS 2204.02152](https://arxiv.org/abs/2204.02152); [Translatotron 2](https://arxiv.org/html/2107.08661v5) |
| Prosody (tùy chọn) | tương quan Spearman tốc độ nói nguồn/đích, tỷ lệ thời lượng | [Seamless](https://arxiv.org/html/2312.05187v1) |
| Hiệu năng | RTF end-to-end và tách theo khối (ASR, MT, Bridge, CFM, Vocos); ghi GPU, precision, batch = 1, NFE = 32, loại warm-up; báo tham số huấn luyện và tổng tham số khi suy luận | [F5-TTS](https://arxiv.org/html/2410.06885v3); [UnitY](https://arxiv.org/abs/2212.08055) |
| Mel L1 | chỉ là chỉ số phụ, không dùng để xếp hạng | — |
| Tái lập | công bố script chấm, phiên bản ASR và normalizer, seed, danh sách câu | — |

---

## Kết luận

Tổng quan này thay đổi trọng tâm của luận văn. Với temperature 0.667 và front-end yếu, khâu tiếng nói đã nằm trong dải mất mát của các hệ hai lượt công bố. Oracle 79.1 cho thấy CFM nhỏ đủ sức tạo tiếng rõ. Vì vậy câu hỏi khoa học thật không còn là "flow matching có dùng được cho S2ST không", vì Dub-S2ST đã trả lời câu đó. Câu hỏi là **một Bridge ~20M train trên ~10 giờ có giữ được độ rõ khi front-end tốt lên hay không**. Hiện tại câu trả lời là chưa: tỷ lệ giữ lại giảm từ 87% xuống 81%. Đây vừa là điểm yếu, vừa là thí nghiệm sắc nhất luận văn có thể đưa ra. Nếu mở rộng dữ liệu Stage 2 bằng corpus tiếng Anh có chữ mà kéo được độ dốc này về gần XTTS, tuyên bố "plug-and-play" sẽ có nội dung định lượng thay vì chỉ là cách gọi tên.

Rủi ro định vị lớn nhất không nằm ở chuyện bị chê thiếu mới, mà ở chuyện bị xếp vào nhóm "cascade có TTS nhỏ". Hai thí nghiệm rẻ nhất cũng là hai thí nghiệm quyết định: ablation trạng thái NLLB so với chỉ ký tự, và đo SECS bằng một bộ đo độc lập. Cả hai cần làm trước khi viết chương đóng góp. Nếu trạng thái NLLB không hơn ký tự, đóng góp nên chuyển sang "khối sinh nhẹ, nhanh, giữ giọng cho cặp ít tài nguyên, kèm phân tích thất bại có hệ thống của bridge trực tiếp". Đó vẫn là một luận văn trung thực và có giá trị.

---

## Tài liệu tham khảo

**Khảo sát và đánh giá**
- Survey S2ST (2024) — https://arxiv.org/html/2411.14453v1
- Koehn, Statistical Significance Tests for MT Evaluation (EMNLP 2004) — https://aclanthology.org/W04-3250.pdf
- FLEURS (2022) — https://arxiv.org/abs/2205.12446v1
- fairseq Direct S2ST with discrete units (docs) — https://github.com/facebookresearch/fairseq/blob/main/examples/speech_to_speech/docs/direct_s2st_discrete_units.md
- UTMOS (Interspeech 2022) — https://arxiv.org/abs/2204.02152
- F5-TTS (2024) — https://arxiv.org/html/2410.06885v3
- Kunešová et al., speaker encoders in YourTTS (TSD 2025) — https://arxiv.org/html/2506.20190v1
- COMPASS benchmark (2026) — https://arxiv.org/abs/2606.03241
- S2SCORE (2026) — https://arxiv.org/pdf/2611.29557

**Họ mel và hai lượt**
- Translatotron (Interspeech 2019) — https://arxiv.org/pdf/1904.06037
- Translatotron 2 (ICML 2022) — https://arxiv.org/abs/2107.08661
- Jia et al., Leveraging unsupervised and weakly-supervised data (2022) — https://arxiv.org/abs/2203.13339
- Translatotron 3 (ICASSP 2024) — https://arxiv.org/pdf/2305.17547
- DASpeech (NeurIPS 2023) — https://arxiv.org/pdf/2310.07403.pdf
- ComSpeech (ACL 2024) — https://arxiv.org/html/2406.07289v1
- S2ST-Omni (Findings ACL 2026) — https://aclanthology.org/2026.findings-acl.1004.pdf

**Họ đơn vị**
- UnitY (ACL 2023) — https://arxiv.org/abs/2212.08055
- DiffS2UT (EMNLP 2023) — https://arxiv.org/pdf/2310.17570
- TranSpeech (ICLR 2023) — https://arxiv.org/abs/2205.12523
- SeamlessM4T (2023) — https://arxiv.org/abs/2308.11596
- Seamless / SeamlessM4T v2 / SeamlessExpressive (2023) — https://arxiv.org/abs/2312.05187 ; https://huggingface.co/facebook/seamless-expressive

**Họ codec và LLM**
- AudioPaLM (2023) — https://arxiv.org/html/2306.12925v1
- PolyVoice (2023) — https://arxiv.org/abs/2306.02982
- Wang et al., Discrete-unit-based style transfer (ACL SRW 2024) — https://arxiv.org/html/2309.07566v2
- TransVIP (NeurIPS 2024) — https://arxiv.org/html/2405.17809v3
- Hibiki (ICML 2025) — https://arxiv.org/html/2502.03382v1
- Hibiki-Zero (2026) — https://arxiv.org/abs/2602.11072
- SLM-S2ST (2025) — https://arxiv.org/pdf/2506.04392
- LLaMA-Omni (ICLR 2025) — https://web3.arxiv.org/pdf/2409.06666
- Freeze-Omni (2024) — https://arxiv.org/html/2411.00774

**Họ ngữ nghĩa và flow matching, giữ giọng**
- Matcha-TTS (2023) — https://arxiv.org/html/2309.03199v2
- CosyVoice (2024) — https://arxiv.org/html/2407.05407v1 ; CosyVoice 2 — https://arxiv.org/pdf/2412.10117
- MAVFlow (2025) — https://arxiv.org/html/2503.11026v1
- Dub-S2ST (Findings EMNLP 2025) — https://arxiv.org/html/2505.20899v2
- Flow-Omni (2024) — https://arxiv.org/html/2412.04917v1
- DiffuseST (2024) — https://export.arxiv.org/pdf/2406.10223
- StyleS2ST (Interspeech 2023) — https://arxiv.org/html/2305.17732v4
- Zhang et al., cross-lingual voice cloning (2019) — https://arxiv.org/pdf/1907.04448
- Accent Analogy Guidance (2026, chỉ từ đoạn trích) — https://arxiv.org/pdf/2609.29123

**Tiếng Việt và ít tài nguyên**
- PhoST (Interspeech 2022) — https://arxiv.org/abs/2208.04243
- VinAI Translate — https://openreview.net/references/pdf?id=COYmsn_KAJ
- CoVoST 2 — https://arxiv.org/pdf/2007.10310
- PiDA (Interspeech 2026) — https://arxiv.org/abs/2606.12911
- Fleurs-SLU (COLM 2025) — https://arxiv.org/pdf/2501.06117
- Hibiki-Zero-vi (cộng đồng) — https://huggingface.co/anquachdev/connect-hibiki-zero-vi
- huybik/en-vi-speech — https://huggingface.co/datasets/huybik/en-vi-speech
- Popuri et al. (Interspeech 2022) — https://arxiv.org/abs/2204.02967
- Dong et al., pseudo-labeled data (Interspeech 2022) — https://arxiv.org/abs/2205.08993
- Chen et al., Hokkien S2ST (Findings ACL 2023) — https://ar5iv.labs.arxiv.org/html/2211.06474

**Adapter tiếng nói vào MT/LLM**
- ZeroSwot (Findings ACL 2024) — https://arxiv.org/html/2402.10422v2
- BLSP-KD (2024) — https://arxiv.org/html/2405.19041v1
- BLSP (2023) — https://arxiv.org/abs/2309.00916
- DiVA (ACL 2025) — https://arxiv.org/abs/2410.02678
- Aligning Pre-trained Models for SLT / STE (2024) — https://arxiv.org/html/2411.18294v1
- CTC compression (EACL 2021) — https://arxiv.org/abs/2102.01578
- Gaido et al., KD for direct ST (2020) — https://arxiv.org/pdf/2012.04964
- Liu et al., ST with KD (Interspeech 2019) — https://arxiv.org/pdf/1904.08075
- SONAR (2023) — https://arxiv.org/pdf/2308.11466
- LNA (ACL 2021) — https://aclanthology.org/2021.acl-long.68

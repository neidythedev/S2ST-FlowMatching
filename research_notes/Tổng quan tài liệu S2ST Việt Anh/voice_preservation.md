# Giữ giọng / phong cách trong S2ST và bộ sinh tiếng nói nhẹ có điều kiện người nói

> Ghi chú nghiên cứu (13/12/2026). Mọi số liệu đều kèm nguồn. Số nào trích từ bản HTML do công cụ trích xuất (có thể sai lệch bảng) được đánh dấu "(cần kiểm lại)". Các phần không tìm được nguồn đáng tin nằm ở mục Gaps.
> Bối cảnh hệ mình: khối sinh ~41M tham số (char bridge + OT-CFM + Vocos), vector giọng 192 chiều từ encoder nhỏ train trên FLEURS; SECS ≈ 0.68 so với XTTS ≈ 0.85–0.88, SeamlessM4T-v2 0.74 (cùng mô hình đo, tự đo).

## Câu hỏi 1 — Các phương pháp S2ST giữ giọng: kiến trúc sinh tiếng, encoder giọng, dữ liệu, tham số, độ giống giọng / ASR-BLEU / MOS

### Takeaway
Giữ giọng trong S2ST trực tiếp đã được làm nhiều từ 2021 (Translatotron 2) đến 2025 (Dub-S2ST dùng chính OT-CFM), với ba họ cách tiếp cận: (1) vector giọng từ encoder xác minh người nói pretrained (ECAPA-TDNN, CAM++) — StyleS2ST, Dub-S2ST; (2) in-context learning theo prompt âm thanh nguồn trong LM codec — Wang et al. 2024, PolyVoice, TransVIP; (3) encoder biểu cảm học riêng — PRETSSEL/SeamlessExpressive. Hệ mình rơi vào họ (1) nhưng với encoder nhỏ, ít người nói; đặc biệt Dub-S2ST (EMNLP 2025 Findings) đã dùng OT-CFM + speaker embedding pretrained để giữ giọng trong S2ST, nên "flow matching + giữ giọng trong S2ST" **không** còn mới.

### Cited Findings

**StyleS2ST (Song et al., Interspeech 2023, arXiv 2305.17732)**
- Kiến trúc: S2UT trực tiếp; unit-to-speech là FastSpeech + vocoder DSPGAN-mm; "style adaptor" dùng ECAPA-TDNN pretrained trên dữ liệu Trung + Anh (VoxCeleb 1&2, CN-Celeb 1&2, các bộ OpenSLR khác; tổng >10K giờ, >30K người nói) — [arXiv HTML v4](https://arxiv.org/html/2305.17732v4)
- Dữ liệu: corpus song song En→Zh 277K cặp (~263 h Anh, ~124 h Trung) tổng hợp bằng TTS đa người nói (20 người nói nội bộ, ~5 h/người); thêm 500 h tiếng Trung không song song từ 1.000 người nói (Internal, AISHELL-3, DiDiSpeech), 300 h dùng pretrain acoustic model — [arXiv HTML v4](https://arxiv.org/html/2305.17732v4)
- Kết quả (seen / unseen speakers): StyleS2ST ASR-BLEU 39.12 / 30.15, MOS 3.76 / 3.43, SMOS 3.83 / 3.56, SECS 0.844 / 0.820; StyleS2ST-base (không pretrain với dữ liệu Trung nhiều người nói) SECS 0.838 / **0.688**; Direct S2UT SECS 0.774 / 0.646; bản ghi thật SECS 0.885. Bài **không nêu tên** encoder dùng để tính SECS; không báo số tham số — [arXiv HTML v4](https://arxiv.org/html/2305.17732v4)
- Lưu ý: SECS tính giữa tiếng Trung tổng hợp và tiếng Anh ground-truth (tức là đo xuyên ngôn ngữ) — [arXiv HTML v4](https://arxiv.org/html/2305.17732v4)

**Speech-to-Speech Translation with Discrete-Unit-Based Style Transfer (Wang et al., ACL SRW 2024, arXiv 2309.07566)**
- Kiến trúc 3 tầng: S1 S2UT (đơn vị mHuBERT lớp 11, k-means 1.000); S2 acoustic LM kiểu UniAudio (global 20 lớp + local 6 lớp, hidden 1536, **763.1M tham số**) sinh token SoundStream (3 codebook), giữ giọng bằng in-context learning với **3 giây đầu** làm prompt; S3 vocoder kiểu BigVGAN 121.6M — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- Dữ liệu: CVSS-C (Fr-En, Es-En); Libri-Light unlab-60k (~57.7k h, 7.439 người nói) cho acoustic LM; LibriTTS (585.5 h, 2.456 người nói) cho codec/vocoder — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- SIM đo bằng **Resemblyzer** (cosine giữa nguồn và đầu ra). Kết quả: Ours SIM 0.73, MOS 3.86, SMOS 3.69, BLEU 16.30 (Fr-En) / 22.00 (Es-En); S2UT + YourTTS SIM 0.69; S2UT + NANSY 0.68; S2UT + PPG-VC 0.69; target CVSS-T SIM 0.69 — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- Ablation dữ liệu cho tầng S2: chỉ LibriTTS → SIM 0.67; Libri-Light → 0.73; Libri-Light + audio nguồn CVSS → **0.78** — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)

**TransVIP (Le et al., NeurIPS 2024, arXiv 2405.17809, Microsoft)**
- Kiến trúc: encoder-decoder AR chung dịch tiếng nói nguồn → văn bản đích + codec layer 0; NAR transformer 12 lớp (adaptive LN) sinh layer 1–15; codec SASCodec (DAC + SpeechTokenizer, chưng cất ngữ nghĩa từ MMS, 16 kHz, 50 token/s). Encoder âm học riêng (6 lớp transformer, hidden 1024, sum-pool thành 1 vector) để tách giọng khỏi ngữ nghĩa; khởi tạo từ SeamlessM4T S2T — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3)
- Tham số: TransVIP 1.1B (speech encoder 445M, decoder 415M, NAR 244M); SeamlessExpressive 1.7B — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3)
- Dữ liệu: CVSS-T, SeamlessAlign, ST nội bộ, Common Voice v15 (~5k h cho mô hình chung); NAR dùng LibriLight 52k h + VoxPopuli Fr 23k h — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3)
- SIM bằng mô hình xác minh người nói **WavLM** từ repo UniSpeech. Fr-En / En-Fr: TransVIP ASR-BLEU 32.60 / 27.28, SIM **0.320 / 0.395**; SeamlessExpressive ASR-BLEU 30.85 / 27.39, SIM **0.256 / 0.335**; AutoPCP TransVIP 2.49 / 2.67 vs Seamless 2.74 / 2.53 (cần kiểm lại — bảng 1 bị vỡ khi trích) — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a32539cb16274581a17e679f6046f4bf-Abstract.html)
- Lý do nêu trong bài: gần như không thể có dữ liệu song song cùng một người nói hai ngôn ngữ ở quy mô lớn — [arXiv](https://arxiv.org/abs/2405.17809)

**SeamlessExpressive / PRETSSEL (Seamless Communication, Meta, 2023, arXiv 2312.05187)**
- SeamlessExpressive = Prosody UnitY2 (speech-to-unit) nối với PRETSSEL (unit-to-speech); PRETSSEL gồm expressivity encoder (vector 512 chiều mang phong cách cấp cao) + acoustic model; hai khối train riêng rồi ghép — [Seamless paper](https://arxiv.org/pdf/2312.05187); [HF model card](https://huggingface.co/facebook/seamless-expressive)
- "Vocal style similarity" tính bằng encoder **dựa trên WavLM** (theo cách của Voicebox), cosine giữa nguồn và đầu ra; AutoPCP = điểm chuyển ngữ điệu cấp câu; mã ở repo stopes — [HF model card](https://huggingface.co/facebook/seamless-expressive); [Seamless paper](https://arxiv.org/pdf/2312.05187)
- Số dev (theo bản mirror tài liệu repo): eng→deu ASR-BLEU 36.94, vocal style sim **0.261**, AutoPCP 3.298; eng→cmn 26.08 / 0.207 / 3.168 (nguồn thứ cấp, cần kiểm lại với repo gốc) — [DagsHub mirror docs/expressive](https://www.dagshub.com/DagsHub-Science/seamless_communication/src/main/docs/expressive)
- Bài tiếp nối DINO-PRETSSEL (2024): PRETSSEL gốc mất khả năng phân biệt người nói/phong cách khi đầu vào nhiễu; thêm chưng cất tự giám sát DINO để bền nhiễu — [arXiv 2406.02733](https://arxiv.org/html/2406.02733v1)

**Dub-S2ST (Choi, Kim, Chung; EMNLP 2025 Findings, arXiv 2505.20899) — S2ST dùng OT-CFM**
- Speech-to-unit bằng discrete diffusion có điều khiển thời lượng (61M tham số), rồi **synthesizer OT-CFM** (U-Net conv + Transformer, 4 khối Down/Mid/Up) khởi tạo từ **CosyVoice-300M**, fine-tune 200k bước trên LRS3 — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)
- Điều kiện giọng: speaker embedding từ mô hình xác minh pretrained **CAM++**, cộng với mel nguồn (đệm theo độ dài unit, ghép kênh với unit embedding → in-context learning) — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)
- Chỉ Fr→En (CVSS-C, 264 h). SIM đo bằng mô hình xác minh dựa trên **WavLM-Large**: Dub-S2ST 0.266; S2UT / CTC-S2UT / UTUT ≈ 0.036; UTUT + vocoder zero-shot 0.145. ASR-BLEU Dub-S2ST 24.16 vs UTUT 26.49 — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)

**Các hệ khác**
- Translatotron 2 (Jia et al., ICML 2022, arXiv 2107.08661): giữ giọng qua lượt người nói mà không cần tách người nói; tác giả nhấn mạnh cách này bảo vệ quyền riêng tư và giảm nguy cơ lạm dụng nhân bản giọng; tăng tới +15.5 BLEU so với Translatotron — [arXiv](https://arxiv.org/abs/2107.08661)
- Translatotron 2 dùng cosine d-vector làm thước đo khách quan nhưng cảnh báo nó không khớp đánh giá chủ quan: Translatotron gốc có d-vector sim cao hơn trong khi người nghe ưa Translatotron 2, vì đầu ra encoder lớn hơn (2048 vs 144) mang thêm thông tin âm học không phải giọng — [arXiv PDF](https://arxiv.org/pdf/2107.08661)
- Translatotron 3 (2023, arXiv 2305.17547): train chỉ với dữ liệu đơn ngữ, đo speaker similarity bằng cosine trung bình và vượt cascade ASR + UMT + TTS "với khoảng cách lớn" — [arXiv PDF](https://arxiv.org/pdf/2305.17547); [Google Research blog](https://research.google/blog/unsupervised-speech-to-speech-translation-from-monolingual-data/)
- PolyVoice (arXiv 2306.02982, 2023): hai LM (dịch + tổng hợp), phần tổng hợp theo hướng VALL-E X dựa trên unit, giữ "đặc trưng giọng và phong cách nói"; thử Zh→En và En→Es — [arXiv](https://arxiv.org/abs/2306.02982)
- MAVFlow (KAIST, arXiv 2503.11026, 2025): renderer flow matching có điều kiện cho dịch đa phương thức AV2AV zero-shot, dùng x-vector + đặc trưng cảm xúc từ khuôn mặt — [arXiv HTML](https://arxiv.org/html/2503.11026v1)
- DiffuseST (arXiv 2406.10223, 2024): S2ST trực tiếp độ trễ thấp, synthesizer diffusion giữ giọng zero-shot — [arXiv](https://export.arxiv.org/pdf/2406.10223)
- SC-S2UT (Zhou, Ito, Nose; arXiv 2412.07316): nhận định unit rời rạc không mã hóa rõ thông tin người nói nên S2UT truyền thống ít đa dạng giọng; báo cáo cải thiện speaker similarity trên CVSS-T Es-En, Fr-En — [arXiv](https://arxiv.org/abs/2412.07316v3)

### Inferences
- Thang số của các bài **không so được với nhau**: Resemblyzer cho ~0.67–0.78 (Wang 2024), encoder không tên trong StyleS2ST cho 0.65–0.88, trong khi WavLM-based cho 0.2–0.4 (TransVIP, Dub-S2ST, Seamless). SECS 0.68 của mình chỉ có ý nghĩa khi so trong cùng bộ đo của mình (XTTS, Seamless đo cùng mô hình) — điều này đã làm đúng.
- Điểm giống hệ mình nhất là Dub-S2ST (OT-CFM + speaker embedding pretrained CAM++ + prompt mel nguồn). Nó khác ở: khởi tạo từ CosyVoice-300M (lớn hơn nhiều), chỉ Fr→En, synthesizer fine-tune trên LRS3 nhiều người nói.
- Mô hình hệ mình nhỏ (~41M) là điểm khác biệt hợp lý nhất để định vị, cùng với cặp Vi→En ít tài nguyên — không phải bản thân việc giữ giọng.

### Gaps
- Không lấy được bảng số của Seamless paper (PDF nén, không đọc được): vocal style sim của SeamlessM4T-v2 vs SeamlessExpressive, kích thước PRETSSEL, dữ liệu train. Chỉ có số dev từ bản mirror thứ cấp.
- Không lấy được số d-vector / MOS cụ thể của Translatotron 2 và bảng 2 (CS) của Translatotron 3; cơ chế giữ giọng của Translatotron 2 (theo trí nhớ là ConcatAug, không dùng speaker embedding) **chưa được kiểm chứng** trong phiên này.
- PolyVoice: không có số SIM / ASR-BLEU, dữ liệu, venue từ trang abstract.
- Không xác minh được StyleS2ST dùng encoder nào để tính SECS (bài không nêu).

## Câu hỏi 2 — Encoder giọng pretrained (nhiều nghìn người nói) so với encoder nhỏ trong miền: ảnh hưởng tới người nói chưa gặp

### Takeaway
Bằng chứng trực tiếp nhất trong S2ST là StyleS2ST: không có dữ liệu nhiều người nói, SECS cho người nói chưa gặp rơi từ 0.838 xuống 0.688 (gần đúng mức 0.68 của mình), còn khi có pretrain đa người nói thì unseen vẫn đạt 0.820. Wang 2024 cho thấy tăng đa dạng người nói của dữ liệu tầng sinh (2.456 → 7.439 người + audio nguồn) nâng SIM 0.67 → 0.78. Tuy vậy, trong TTS zero-shot, đổi sang ECAPA pretrained không tự động tốt hơn encoder gốc — cần đo thực nghiệm.

### Cited Findings
- StyleS2ST: style adaptor là ECAPA-TDNN pretrained >30K người nói; với người nói chưa gặp, StyleS2ST SECS 0.820 vs StyleS2ST-base (thiếu 500 h / 1.000 người nói tiếng Trung để pretrain) 0.688 và Direct S2UT 0.646; với người nói đã gặp thì hầu như không khác (0.844 vs 0.838) — [arXiv HTML v4](https://arxiv.org/html/2305.17732v4)
- Wang et al. 2024: SIM 0.67 (LibriTTS, 2.456 người) → 0.73 (Libri-Light, 7.439 người) → 0.78 (+ audio nguồn CVSS) — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- Kunešová et al. (TSD 2025, arXiv 2506.20190): trong YourTTS train trên 1.062 người nói Czech, so H/ASP (VoxCeleb2, 512 chiều), x-vector và ECAPA-TDNN (SpeechBrain, VoxCeleb1+2, **192 chiều**). Nghe thử 24 người chưa gặp (thang 0–100): H/ASP 47.28, ECAPA 42.62, x-vector 40.98; ECAPA tốt hơn x-vector nhưng không vượt encoder gốc. Kết luận: ECAPA "không nhất thiết cải thiện" độ giống giọng; cần đánh giá thực nghiệm — [arXiv HTML](https://arxiv.org/html/2506.20190v1)
- Dub-S2ST dùng CAM++ pretrained làm speaker embedding và thêm mel nguồn làm prompt; SIM 0.266 vs 0.036 của các S2UT không điều kiện giọng (WavLM-Large) — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)
- SelfTTS (arXiv 2603.22252, 2026, gửi OJSP) đi hướng ngược lại: chuyển phong cách xuyên người nói **không** cần encoder người nói/cảm xúc pretrained bên ngoài (GRL + contrastive) — chưa có số SIM trên trang abstract — [arXiv](https://arxiv.org/abs/2603.22252)
- Confucius4-TTS (arXiv 2608.11650, 2026): TTS zero-shot xuyên ngôn ngữ với encoder người nói **học được** — chỉ thấy tiêu đề trong kết quả tìm kiếm, chưa đọc nội dung — [arXiv PDF](https://arxiv.org/pdf/2608.11650)

### Inferences
- Encoder 192 chiều của mình train trên FLEURS (ít người nói) rất có thể là nút thắt khi gặp giọng Việt nguồn chưa từng thấy; StyleS2ST-base (0.688 unseen) là một tình huống tương tự đáng trích dẫn. Thay bằng ECAPA-TDNN SpeechBrain (VoxCeleb, cũng 192 chiều — có thể thay thẳng) hoặc CAM++ là cách rẻ nhất để thử, nhưng phải **train lại Stage 1** với embedding mới (decoder phải học cách dùng nó).
- Cách rẻ thứ hai: thêm prompt mel/khung của audio nguồn (in-context) như Dub-S2ST, hoặc train Stage 1 trên dữ liệu nhiều người nói hơn (cv27 = Common Voice). Bằng chứng từ Wang 2024 cho thấy đa dạng người nói của dữ liệu tầng sinh quan trọng ngang encoder.
- Cảnh báo vòng lặp: nếu dùng cùng một mô hình (ví dụ ECAPA) vừa làm điều kiện vừa đo SECS, điểm SECS có thể bị thổi phồng; nên đo bằng một mô hình khác (WavLM-TDNN) song song.

### Gaps
- Không tìm thấy nghiên cứu S2ST nào so trực tiếp encoder nhỏ trong miền với ECAPA/WavLM pretrained trên cùng hệ (ngoài ablation dữ liệu của StyleS2ST).
- Không có số định lượng về tác động của temperature lấy mẫu CFM (0.667) lên SECS trong các bài đã đọc.

## Câu hỏi 3 — Vấn đề giữ giọng xuyên ngôn ngữ (rò rỉ giọng địa phương/accent, timbre ngôn ngữ nguồn) và cách đo

### Takeaway
Rò rỉ accent của audio tham chiếu sang câu ngôn ngữ đích là vấn đề đã được ghi nhận trong TTS zero-shot xuyên ngôn ngữ, và có sự đánh đổi: độ giống giọng cao hơn thường kéo theo nhiều accent nguồn hơn. Các bài 2026 đề xuất đo accent leakage bằng cosine embedding accent và so độ giống giọng tại cùng mức accent; IWSLT 2026 đã có track riêng Cross-Lingual Voice Cloning.

### Cited Findings
- Accent Analogy Guidance (Cho & Lee, arXiv 2609.29123, 2026): trong TTS zero-shot xuyên ngôn ngữ, accent của tham chiếu rò rỉ sang tiếng nói đích; đề xuất trừ một "hướng accent" lúc lấy mẫu (không cần train), đánh giá bằng ΔSIM = độ giống giọng tăng thêm **tại cùng mức accent**; báo cáo trên OmniVoice, MaskGCT, CosyVoice 2 (OmniVoice ΔSIM +0.11 đến +0.27 trên 3 tập) — chỉ từ đoạn trích tìm kiếm, chưa đọc được PDF — [arXiv PDF](https://arxiv.org/pdf/2609.29123)
- CrossAccent-TTS (arXiv 2606.25403, 2026): định nghĩa Accent Leakage = cosine giữa embedding accent của tham chiếu và đầu ra (thấp hơn = ức chế accent nguồn tốt hơn); speaker similarity dùng **Resemblyzer**, chất lượng dùng UTMOS — chỉ từ đoạn trích tìm kiếm — [arXiv PDF](https://arxiv.org/pdf/2606.25403)
- Cross-Lingual F5-TTS 2 (arXiv 2609.15184, 2026): SIM-o bằng mô hình xác minh dựa trên WavLM-large + Similarity MOS chủ quan (timbre và ngữ điệu) — chỉ từ đoạn trích — [arXiv PDF](https://arxiv.org/pdf/2609.15184)
- Zhang et al. 2019 (arXiv 1907.04448, Google, nhân bản giọng xuyên ngôn ngữ): accent và danh tính người nói không tách hoàn toàn; người chấm không song ngữ làm đánh giá độ giống giọng xuyên ngôn ngữ khó hơn — [arXiv PDF](https://arxiv.org/pdf/1907.04448)
- IWSLT 2026 có track Cross-Lingual Voice Cloning với pipeline đánh giá thống nhất cho 4 hệ nhân bản giọng xuyên ngôn ngữ SOTA (không đọc được nội dung PDF) — [ACL Anthology 2026.iwslt-1.12](https://aclanthology.org/2026.iwslt-1.12.pdf)
- StyleS2ST và Wang 2024 đều đo SECS/SIM trực tiếp giữa audio nguồn (ngôn ngữ A) và đầu ra (ngôn ngữ B); Wang 2024 cho thấy chính target CVSS-T (giọng người thật được tổng hợp lại) chỉ có SIM 0.69 theo Resemblyzer, tức mốc trần xuyên ngôn ngữ thấp hơn nhiều so với 1.0 — [StyleS2ST](https://arxiv.org/html/2305.17732v4); [Wang 2024](https://arxiv.org/html/2309.07566v2)
- VLSP 2025 có bài chuyển giọng xuyên ngôn ngữ (đầu ra tiếng Anh) dùng ASR + TTS zero-shot, MOS 3.53, SMOS 3.66 trên tập đánh giá VLSP 2025 — liên quan Việt Nam gần nhất tìm được — [VLSP 2025.14](https://preview.aclanthology.org/vol-to-evt/2025.vlsp-1.14.pdf)

### Inferences
- XTTS SECS 0.85–0.88 có thể một phần do mang theo accent/kênh của audio Việt nguồn — SECS cao không đồng nghĩa với tiếng Anh tự nhiên. Nên báo thêm một chỉ số accent/độ tự nhiên (UTMOS, hoặc accent classifier) cạnh SECS để định vị công bằng, và có thể lập luận hệ mình đánh đổi một phần SECS lấy độ rõ tiếng Anh (cần số để chứng minh).
- Mốc trần hợp lý cho hệ mình: SECS giữa audio Việt nguồn và audio Anh thật của *cùng* người nói thì không có trong FLEURS (khác người đọc); có thể dùng SECS giữa hai câu Việt khác nhau của cùng người làm mốc trên.

### Gaps
- Không đọc được nội dung PDF IWSLT 2026 và Accent Analogy Guidance (PDF nén) — số liệu chỉ từ đoạn trích tìm kiếm, cần kiểm lại.
- Không có nghiên cứu nào về rò rỉ accent tiếng Việt (ngôn ngữ thanh điệu) sang tiếng Anh.

## Câu hỏi 4 — Mô hình đo độ giống giọng chuẩn (WavLM-TDNN, Resemblyzer, ECAPA...) và tính không so sánh được

### Takeaway
Ba "chuẩn" phổ biến cho thang số rất khác nhau: WavLM-based (UniSpeech / Voicebox; dùng bởi Seamless, TransVIP, Dub-S2ST, F5-TTS) cho ~0.2–0.4 trong S2ST xuyên ngôn ngữ; Resemblyzer cho ~0.67–0.78; ECAPA/khác cho 0.6–0.9. Thứ hạng giữa các hệ có thể đổi theo extractor; Resemblyzer bị nghi ngờ về độ bền. Không được so số giữa các bài.

### Cited Findings
- TransVIP dùng mô hình xác minh WavLM từ repo UniSpeech (SIM 0.26–0.40) — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3)
- SeamlessExpressive dùng encoder dựa trên WavLM theo Voicebox (vocal style sim ~0.21–0.26 trên dev) — [HF model card](https://huggingface.co/facebook/seamless-expressive); [DagsHub mirror](https://www.dagshub.com/DagsHub-Science/seamless_communication/src/main/docs/expressive)
- Dub-S2ST dùng WavLM-Large (SIM 0.266) — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)
- Wang 2024 dùng Resemblyzer (SIM 0.67–0.78) — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- Kunešová et al. 2025: đo với ECAPA-TDNN, x-vector, TitaNet-large, Resemblyzer; kết quả "không hoàn toàn nhất quán giữa các extractor" (ví dụ với extractor x-vector thì ECAPA thắng, với TitaNet thì H/ASP thắng) — [arXiv HTML](https://arxiv.org/html/2506.20190v1)
- ARDiT (arXiv 2406.05551): điểm ground-truth theo Resemblyzer giảm rõ, gây nghi ngờ độ bền của Resemblyzer; WavLM và các biến thể cho xu hướng tương đồng — chỉ từ đoạn trích — [arXiv PDF](https://arxiv.org/pdf/2406.05551)
- TacoLM dùng WavLM-TDNN và coi >0.86 là cùng người nói (ngưỡng gắn với thiết lập riêng) — chỉ từ đoạn trích — [arXiv PDF](https://arxiv.org/pdf/2406.15752)
- Nghiên cứu 2025 về giọng queer/transgender (arXiv 2611.20822): ECAPA-TDNN, TitaNet-L, ReDimNet-M cho kết luận trái ngược nhau trên cùng hệ — [arXiv PDF](https://arxiv.org/pdf/2611.20822)
- Translatotron 2: cosine d-vector mâu thuẫn với đánh giá chủ quan — [arXiv PDF](https://arxiv.org/pdf/2107.08661)
- S2SCORE (arXiv 2611.29557, 2026): metric không cần văn bản cho S2ST, báo cáo tương quan mạnh với đánh giá độ giống giọng của người — chưa xác nhận có tiếng Việt — [arXiv PDF](https://arxiv.org/pdf/2611.29557)

### Inferences
- Để định vị: báo SECS của mình bằng **ít nhất hai** extractor, trong đó có WavLM-TDNN (UniSpeech) để gần với Seamless/TransVIP/Dub-S2ST, và ghi rõ không so tuyệt đối với số trong bài khác. Bảng hiện tại (cùng mô hình cho XTTS / Seamless / mình) là cách so hợp lệ duy nhất.
- Nên thêm SMOS nhỏ (dù chỉ 10–20 câu) vì nhiều bài (StyleS2ST, Wang 2024, Translatotron 2) cho thấy chỉ số khách quan có thể lệch chủ quan.

### Gaps
- Không tìm thấy bài so đối đầu WavLM-TDNN vs ECAPA vs Resemblyzer trên cùng bộ S2ST.
- Chưa rõ SECS 0.68/0.74/0.85 của dự án dùng mô hình nào — cần ghi rõ trong báo cáo (thông tin nội bộ, không thuộc phạm vi tìm kiếm).

## Câu hỏi 5 — Khoảng trống: S2ST giữ giọng dùng flow matching nhẹ (<50M) cho cặp ít tài nguyên đã có ai làm chưa?

### Takeaway
Không tìm thấy bài nào làm S2ST Việt→Anh có giữ giọng, cũng không thấy hệ S2ST giữ giọng với khối sinh flow matching <50M tham số. Các hệ gần nhất đều lớn hơn nhiều (Dub-S2ST khởi tạo từ CosyVoice-300M; TransVIP 1.1B; SeamlessExpressive 1.7B; Wang 2024 có LM 763M) và chủ yếu cho Fr/Es/Zh↔En. Đây là góc định vị hợp lý (nhẹ + ít tài nguyên + nhanh), nhưng không phải "giữ giọng là mới" và không phải "flow matching trong S2ST là mới".

### Cited Findings
- Dub-S2ST: OT-CFM giữ giọng trong S2ST, khởi tạo CosyVoice-300M, chỉ Fr→En — [arXiv HTML v2](https://arxiv.org/html/2505.20899v2)
- MAVFlow: flow matching có điều kiện giữ yếu tố cận ngôn ngữ trong dịch AV2AV zero-shot đa ngôn ngữ — [arXiv HTML](https://arxiv.org/html/2503.11026v1)
- TransVIP 1.1B, SeamlessExpressive 1.7B — [arXiv HTML v3](https://arxiv.org/html/2405.17809v3)
- Wang 2024: acoustic LM 763.1M + vocoder 121.6M — [arXiv HTML v2](https://arxiv.org/html/2309.07566v2)
- Tìm kiếm "Vietnamese speech-to-speech translation voice preservation" chỉ ra bài chuyển giọng xuyên ngôn ngữ VLSP 2025 (ASR + TTS zero-shot, không phải S2ST), không có S2ST Vi→En giữ giọng — [VLSP 2025.14](https://preview.aclanthology.org/vol-to-evt/2025.vlsp-1.14.pdf); [VLSP 2025.15](https://preview.aclanthology.org/vol-to-evt/2025.vlsp-1.15.pdf)

### Inferences
- Câu định vị trung thực gợi ý: "Hệ đầu tiên (theo hiểu biết của chúng tôi) cho S2ST Việt→Anh có giữ giọng với khối sinh ~41M tham số dựa trên OT-CFM, RTF 0.066; giữ giọng theo hướng speaker-embedding đã có từ StyleS2ST (2023) và flow matching cho S2ST giữ giọng đã có ở Dub-S2ST (2025)."
- Các bước cải thiện SECS rẻ, xếp theo chi phí (suy luận từ các bài trên, chưa kiểm chứng trên hệ mình):
  1. Đo lại bằng WavLM-TDNN + Resemblyzer (không tốn train) để biết khoảng cách thật.
  2. Thay encoder giọng FLEURS bằng ECAPA-TDNN SpeechBrain (VoxCeleb, 192 chiều — khớp chiều hiện tại) hoặc CAM++, train lại Stage 1 trên cv27 (nhiều người nói). Bằng chứng: StyleS2ST unseen 0.688 → 0.820 nhờ dữ liệu/encoder đa người nói; nhưng Kunešová 2025 cảnh báo ECAPA không chắc thắng → phải A/B.
  3. Thêm prompt âm học từ audio nguồn (mel/khung) cho CFM như Dub-S2ST (in-context), thay vì chỉ một vector toàn cục.
  4. Thử giảm/tăng temperature lấy mẫu và đo SECS (chưa có bằng chứng tài liệu).

### Gaps
- Không thể khẳng định chắc chắn "chưa ai làm" — tìm kiếm có giới hạn (~17 lượt gọi), và nhiều bài 2026 (IWSLT 2026, VLSP 2025) chưa đọc được toàn văn.
- Chưa kiểm tra DiffuseST, SC-S2UT về số tham số khối sinh.

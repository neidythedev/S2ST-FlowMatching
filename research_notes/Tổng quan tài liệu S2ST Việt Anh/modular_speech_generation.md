# Modular / plug-and-play speech generation heads in S2ST

Scope: prior work that attaches a speech generator (T2U, unit decoder, TTS-like head, vocoder) to a translation model, compared with our claim of "a lightweight, voice-preserving, plug-and-play speech generation module for frozen translation front-ends". Our S2A: NLLB decoder states (teacher-forced on English text) split into characters → MASBridge (~20M) → OT-CFM mel decoder (~20M) → frozen Vocos.

Verification level: items marked **[read in full]** were checked against the paper text in this session (PDF text or HTML). Items marked **[abstract/secondary]** come from an abstract page or another paper's description. Items marked **[unverified, prior knowledge]** were NOT re-checked in this session. Treat their numbers as approximate and check them before putting them in the thesis.

---

## Q1. Two-pass / modular direct S2ST (UnitY, SeamlessM4T/v2 T2U, Translatotron 2/3, DASpeech, TranSpeech)

### Takeaway
The two-pass family (Translatotron 2 → UnitY → SeamlessM4T → UnitY2) already uses "first-pass translation decoder hidden states → separate speech-generation block". SeamlessM4T (v1 and v2) **freezes the translation model (X2T) and trains only the T2U**. SeamlessM4T v2's UnitY2 T2U is architecturally very close to our MASBridge: subword states upsampled to characters with added character embeddings, then a duration predictor upsamples to frame/unit length, then a non-autoregressive decoder. The main differences from our system are size (T2U 170M–287M vs our ~40M), output target (discrete units + HiFi-GAN vs continuous mel via OT-CFM + Vocos), how voice is preserved, and that the T2U is fine-tuned on states from its *own* X2T rather than presented as attachable to arbitrary front-ends.

### Cited Findings

**UnitY (Inaguma et al., ACL 2023, arXiv:2212.08055) [read in full]**
- Interface: the first-pass text decoder generates subwords. Its continuous decoder states D_text (the state "right before projecting it to the logit") go into a bidirectional **T2U encoder**, then an autoregressive second-pass unit decoder that attends *only* to the T2U encoder output, not to the speech encoder. At inference the states for the beam-searched hypothesis Ŷ are fed to the T2U. A separate unit HiFi-GAN vocoder (with duration prediction) produces the waveform. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- The authors write that D_text "contains rich acoustic information in addition to contextual information" through cross-attention over the speech encoder. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- The first-pass decoder is initialized from text mBART with its FFN frozen. The T2U encoder and unit decoder are initialized randomly. The whole model is trained jointly with L_s2u + w·L_s2t. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- Depth (N1st, N2nd, Nt2u) = (4,2,2) on Fisher/CVSS and (12,2,2) with t-mBART on multi-domain data. Whole models are about 0.79–0.89B parameters in the depth ablation, including a 0.6B w2v-BERT encoder. The authors conclude it is "most effective to pre-train the deep text decoder only and keep the unit decoder shallow". — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- Ablation: removing the T2U encoder drops ASR-BLEU from 33.2 to 30.7 while text BLEU barely moves (38.3 → 38.1). This shows that adapting translation states before speech generation matters. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- **S2TT-vs-S2ST gap (multi-domain Es→En dev):** UnitY text BLEU 38.3 vs ASR-BLEU 33.2 (gap 5.1). S2SpecT2 (improved Translatotron 2): 35.0 vs 30.8 (gap 4.2). — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- CVSS-C X→En average ASR-BLEU: UnitY 12.0 from scratch, 24.5 with w2v-BERT + t-mBART. Translatotron 2 + mSLAM + TTS augmentation: 22.0. Best cascade (S2TT→TTS with ASR pretraining): 12.7. Overall gains over single-pass S2UT: +2.5–4.2 ASR-BLEU, with 2.83× faster decoding. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- Adding cross-attention from the unit decoder to the speech encoder did not help (33.2 / 33.1). The second pass is not expected to fix translation errors. — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)

**SeamlessM4T v1 (Seamless Communication, 2023, arXiv:2308.11596) [read in full]**
- Multitask-UnitY: X2T (w2v-BERT 2.0 + NLLB-based T2TT) followed by a **T2U Transformer encoder-decoder (6+6 layers)** and a unit HiFi-GAN vocoder. Units are k-means (K=10k) on XLS-R-1B layer 35 at 50 Hz. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- **Frozen front-end:** in Stage 3 "We froze the model weights corresponding to the X2T model and only fine-tuned the T2U component", on 121K hours of X↔eng S2ST data. The T2U was first pre-trained on text-to-unit pairs built from ASR data, then distilled from a larger 12+12 teacher T2U. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- At inference the best first-pass hypothesis "is embedded with the text decoder and is sent to T2U". This is the same "re-encode the chosen text through the MT decoder" step that our S2A uses with NLLB teacher-forcing. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- **Size of the speech-generation part:** T2U = **287M** (Large) and **170M** (Medium). Medium total is 1.15B, with NLLB-600M-distilled as its T2TT. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- T2U pre-training matters. Fleurs dev X→eng ASR-BLEU after 10K updates: 6.9 with T2U from scratch vs 18.1 with a pre-trained T2U. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- Zero-shot **T2ST** (text in → T2TT → T2U → speech) reaches 34.9 ASR-BLEU X→eng on Fleurs, vs 24.6 for S2ST X→eng. So the same T2U already serves a different input path (text) without retraining. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- S2ST Fleurs X→eng (n=81): SeamlessM4T-Large 25.8, Medium 20.4. Strongest 3-stage cascade (Whisper-L-v2 + NLLB-3.3B + YourTTS): 23.2. 2-stage cascade (Whisper-L-v2 S2TT + YourTTS): 17.3. S2TT Fleurs X→eng: Large about 24.0 BLEU. **Uncertain:** the PDF table layout was scrambled in extraction, so the column assignment of some numbers is ambiguous. ASR-BLEU uses Whisper text normalization, so it can exceed S2TT BLEU. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)

**SeamlessM4T v2 / UnitY2 (Seamless Communication, 2023, arXiv:2312.05187) [read in full]**
- UnitY2 replaces the autoregressive T2U with a **non-autoregressive T2U** using hierarchical **subword → character → unit** upsampling:
  - Sub2Char repeats each subword-level T2U-encoder state for each character in the subword and adds a character embedding plus a character positional embedding.
  - Char2Unit uses a **duration predictor** (MSE on log duration) to repeat each character state by its unit count.
  - The authors motivate this by noting that first-pass decoder features "are not suitable for describing acoustic details". — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Duration targets come from an **unsupervised multilingual character-to-unit aligner** (RAD-TTS style: forward-sum CTC loss + MAS + binarization loss), "because forced aligners are unavailable for many low-resource languages". Training also uses span-based glancing and an intermediate character CTC loss. — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- **Frozen front-end again:** "The X2T model is frozen, and only weights corresponding to the T2U model are updated", on 145K hours, converging in under one epoch. The student T2U has 6 encoder + 6 decoder layers. The teacher T2U (12+12) takes ground-truth characters as input. — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Reported motivation for NAR: the autoregressive T2U "often hallucinates or truncates the output". NAR "rarely hallucinate[s] because duration modeling is decoupled". — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Numbers, read from Table 6 with **uncertain column alignment**: SeamlessM4T v2 Fleurs S2TT X→eng ≈ 26.6 BLEU, Fleurs S2ST X→eng ≈ 29.7 ASR-BLEU, CVSS X→eng ≈ 39.2. Verify these against the paper's table before citing. — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Voice and expressivity: SeamlessExpressive replaces the HiFi-GAN unit vocoder with **PRETSSEL**, an expressive unit-to-speech generator conditioned on the source speech (utterance-level style and voice). The paper calls it a smaller model with **65M parameters** and faster synthesis than its comparison system. Prosody-UnitY2 handles speech rate and pauses. — [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)

**Translatotron 2 (Jia et al., ICML 2022, arXiv:2107.08661) [abstract/secondary]**
- Four components: speech encoder, linguistic decoder (phonemes), acoustic synthesizer, and a single attention module connecting them. Voice preservation works on speaker turns without speaker segmentation, a design meant to reduce misuse for voice cloning. Quality is said to approach cascades, with up to +15.5 BLEU over Translatotron. — [arXiv:2107.08661](https://arxiv.org/abs/2107.08661)
- Trained end-to-end. The synthesizer is not reusable with another front-end. **[unverified, prior knowledge]** The synthesizer consumes the linguistic decoder output together with the attention context.
- Translatotron 2 decoders were about 25M parameters, with a 0.6B pre-trained encoder (multilingual CVSS-C setting in Jia et al. 2022, "Leveraging unsupervised and weakly-supervised data", arXiv:2203.13339). — [arXiv:2203.13339](https://arxiv.org/abs/2203.13339)
- CVSS-C S2TT vs ASR-BLEU (as reported by ComSpeech): Translatotron 2 Fr 28.82 / 26.12, De 18.66 / 16.92, Es 25.82 / 22.98. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)

**Translatotron 3 (Nachmani et al., ICASSP 2024, arXiv:2305.17547) [unverified, prior knowledge]**
- Unsupervised S2ST: shared encoder, masked autoencoder, back-translation. No pretrained translation front-end is attached, so it is of low relevance to our claim. — [arXiv:2305.17547](https://arxiv.org/abs/2305.17547)

**DASpeech (Fang et al., NeurIPS 2023, arXiv:2310.07403) [abstract/secondary + unverified]**
- Two-pass non-autoregressive model: a DA-Transformer linguistic decoder followed by a **FastSpeech 2 acoustic decoder** that consumes the linguistic decoder's hidden states. It is trained as a direct S2ST system on source–target speech pairs (description from S2ST-Omni). — [S2ST-Omni, ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1004.pdf)
- CVSS-C ASR-BLEU as tabulated by S2ST-Omni: Fr 25.03, Es 21.37, De 16.14, average 20.85. **Uncertain:** this table was garbled in extraction. — [S2ST-Omni](https://aclanthology.org/2026.findings-acl.1004.pdf)

**TranSpeech (Huang et al., ICLR 2023, arXiv:2205.12523) [unverified, prior knowledge]**
- Non-autoregressive speech-to-unit model with bilateral perturbation to normalize units. It is single-pass, with no text/MT interface, so it is not a reusable head. — [arXiv:2205.12523](https://arxiv.org/abs/2205.12523)

**ComSpeech / ComSpeech-ZS (Fang, Zhang, Feng, 2024, arXiv:2406.07289; ACL 2024 per ICTNLP, venue not stated on the arXiv page) [read in full, HTML]**
- Composite S2ST that "can seamlessly integrate any pretrained S2TT and TTS models". The path is: S2TT decoder hidden states (6k subwords) → upsampled ×5 → 4-layer Transformer **CTC vocabulary adaptor** over 70 phonemes → merged vectors → **FastSpeech 2** encoder → HiFi-GAN. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)
- The **whole model is fine-tuned** on S2ST data (L_S2TT + L_CTC + L_TTS). No modules are frozen. Plug-in of arbitrary S2TT/TTS is claimed only "theoretically", and the adaptor must be retrained for each pairing. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)
- CVSS ASR-BLEU (Fr / De / Es, avg): ComSpeech 28.15 / 18.16 / 24.80 (23.70). ComSpeech-ZS, trained without parallel speech: 23.01. UnitY 22.44. Translatotron 2 22.01. Cascade S2TT+G2P+TTS 22.42. Decoding is about 3.4× faster. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)
- S2TT BLEU / ASR-BLEU: ComSpeech 30.72/28.15 (Fr), 19.41/18.16 (De), 26.51/24.80 (Es). UnitY 30.37/26.90, 17.95/16.36, 26.59/24.06. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)

### Inferences
- "Frozen translation front-end + trained speech-generation head fed by MT decoder states" is **not novel by itself**: SeamlessM4T v1/v2 already do it at 170–287M parameters. Our MASBridge design (subword states → characters + duration predictor) also mirrors UnitY2's Sub2Char/Char2Unit. The thesis should cite UnitY2 explicitly as the closest architecture and frame our contributions as differences:
  - about 5–7× smaller speech head (~40M trainable vs 170–287M T2U);
  - continuous OT-CFM mel generation + Vocos instead of discrete units + HiFi-GAN;
  - forced alignment from wav2vec2 CTC (we found self-learned MAS fails on our data) vs Seamless's unsupervised RAD-TTS aligner;
  - a speaker-conditioned duration predictor and speaker vector taken from source audio (voice preservation inside a ~40M head), whereas core SeamlessM4T v2 is not voice-preserving and needs the separate 65M PRETSSEL in SeamlessExpressive;
  - a low-resource language pair (Vi→En) and academic compute.
- Seamless's T2U, like ours, consumes MT decoder states re-computed on the chosen hypothesis. Seamless T2ST (text → NLLB → T2U) already shows such a head working on another input path without retraining. Our "front-end swap" result (17.08 → 22.41 ASR-BLEU) is the same mechanism made explicit and *tested* with heterogeneous ASR+MT front-ends, which Seamless did not report.
- Reported S2TT→ASR-BLEU losses in two-pass systems are about 1.2–5 BLEU (UnitY 5.1 on Es→En dev; ComSpeech 1.2–2.6 on CVSS). Our ~9-point loss (S2TT 19.7 → 10.95 on 50 FLEURS sentences, from project notes) is larger than in the published systems. Our 22.41 figure with a strong front-end should be shown next to its S2TT BLEU to quantify the loss.

### Gaps
- Exact Seamless v2 Table 6 cell values could not be reliably aligned from the extracted PDF text.
- I found no per-language Vietnamese→English S2ST ASR-BLEU for Seamless in the parts read. Our own FLEURS 50-sentence measurement (25.3) is the usable figure.
- Translatotron 2 synthesizer parameter count for the Fisher/CVSS ICML configuration was not verified.
- DASpeech and TranSpeech primary papers were not opened in this session.

---

## Q2. Speech-LLM based S2ST (AudioPaLM, PolyVoice, SpeechGPT, VioLA, others)

### Takeaway
Speech-LLM S2ST systems either generate discrete speech tokens inside one decoder-only LM (AudioPaLM, VioLA, SpeechGPT, PolyVoice: semantic units, then a separate unit-to-speech or codec LM), or use a frozen or lightly adapted LLM with an external speech decoder reading the LLM's hidden states (LLaMA-Omni, Freeze-Omni; dialogue models, not translation). In none of them is the speech head a small, separately trained module meant to be reused across different MT front-ends. Freeze-Omni comes closest in spirit (frozen LLM, speech decoder on its hidden states).

### Cited Findings
- **AudioPaLM (Rubenstein et al., 2023, arXiv:2306.12925) [unverified, prior knowledge]:** extends PaLM-2's vocabulary with audio tokens (w2v-BERT/USM-derived). Speech output tokens go to AudioLM-style stages or SoundStream for waveform and can keep voice via a speaker prompt. Single decoder-only model; the speech generation is not a separable head. — [arXiv:2306.12925](https://arxiv.org/abs/2306.12925)
- SeamlessM4T reports that AudioPaLM-2-8B-AST was the previous best direct S2TT X→eng on Fleurs, beaten by SeamlessM4T-Large by 4.2 BLEU. On CoVoST 2 X→eng, AudioPaLM is still 3.7 BLEU ahead. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- **PolyVoice (Dong et al., 2023, arXiv:2306.02982) [unverified, prior knowledge]:** a decoder-only "translation LM" maps source units to target semantic units, then a VALL-E X-style unit-to-speech codec LM keeps the voice. The interface is discrete semantic units, not text or MT hidden states. — [arXiv:2306.02982](https://arxiv.org/abs/2306.02982)
- **SpeechGPT (Zhang et al., Findings EMNLP 2023, arXiv:2305.11000) [unverified, prior knowledge]:** LLaMA with HuBERT discrete units added to the vocabulary, with a unit vocoder. Chain-of-modality prompting (speech → text → text → speech units). Primarily dialogue/instruction following, not benchmarked as S2ST. — [arXiv:2305.11000](https://arxiv.org/abs/2305.11000)
- **VioLA (Wang et al., 2023, arXiv:2305.16107) [unverified, prior knowledge]:** a single decoder-only codec LM for ASR, MT, TTS and S2ST over EnCodec tokens. Its S2ST is a cascade inside one model (speech → text → translated text → codec tokens). — [arXiv:2305.16107](https://arxiv.org/abs/2305.16107)
- **LLaMA-Omni (Fang et al., ICLR 2025, arXiv:2409.06666):** speech encoder + adaptor + LLM + a **streaming non-autoregressive speech decoder that takes LLM output hidden states** and predicts discrete units with CTC. Text and speech come out together, with latency as low as 236 ms and training in under 3 days on 4 GPUs. A dialogue model, not S2ST. — [arXiv:2409.06666](https://web3.arxiv.org/pdf/2409.06666); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/90d1fc07f46e31387978b88e7e057a31-Paper-Conference.pdf)
- **Freeze-Omni (Tencent, 2024, arXiv:2411.00774):** the LLM stays **frozen** throughout. The speech decoder reads LLM hidden states (prefix KV-cache fine-tuning), training uses about 60K Q&A samples, and the paper says any LLM with a text modality can serve as the backbone. — [arXiv:2411.00774](https://arxiv.org/html/2411.00774)
- **FreezeEmpath (2026, arXiv:2604.18159):** a streaming speech decoder that gate-fuses LLM hidden states with decoded text tokens, based on LLaMA-Omni2. — [arXiv:2604.18159](https://arxiv.org/pdf/2604.18159)
- **S2ST-Omni (Pan et al., Findings ACL 2026):** Whisper encoder (frozen) + hybrid adapter + Qwen3 (frozen base + LoRA) as the S2TT front-end, with an external zero-shot TTS (IndexTTS 2) as the backend. Results in Q4–Q5. — [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1004.pdf)
- S2ST-Omni's comparison table also lists **Hibiki** (Labiausse et al., 2025, a decoder-only simultaneous S2ST model; arXiv:2502.03382, not opened here) and **StreamSpeech** (Zhang et al., 2024) among CVSS-C baselines. — [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1004.pdf)

### Inferences
- The LLM-era "speech decoder on frozen LLM hidden states" (LLaMA-Omni, Freeze-Omni) is the dialogue-domain analogue of our idea. These decoders are tied to one LLM's hidden-state space: changing the LLM needs retraining. Our S2A avoids that by always re-encoding text through the same frozen NLLB, whatever produced the text. This distinction is worth stating explicitly.

### Gaps
- AudioPaLM, PolyVoice, SpeechGPT and VioLA details (parameter counts, ASR-BLEU) were not re-verified in this session. VioLA and PolyVoice report on internal or limited benchmarks (uncertain).
- I did not find speech-head parameter counts for LLaMA-Omni or Freeze-Omni in the material read.

---

## Q3. Work explicitly about plug-and-play / reusable / frozen-backbone speech heads, or TTS conditioned on MT/LLM hidden states

### Takeaway
Three lines exist:
- (a) Frozen-X2T + trained-T2U (Seamless) uses MT decoder states as TTS conditioning but never markets the T2U as plug-and-play.
- (b) ComSpeech claims "integrate any pretrained S2TT and TTS" via a learned CTC adaptor, which must be retrained per pairing and is fine-tuned end-to-end.
- (c) S2ST-Omni (ACL 2026 Findings) explicitly uses "modular, plug-and-play TTS backend … without retraining". This is a plain text-interface cascade, and the plug-and-play direction is swapping the TTS under a fixed front-end.

### Cited Findings
- S2ST-Omni: "a modular, plug-and-play text-to-speech (TTS) backend, enabling independent optimization of translation and synthesis". The English text "is passed directly to an external TTS model, without any task-specific coupling", allowing practitioners to "select or swap TTS systems … without any retraining or modifying the S2TT frontend". — [S2ST-Omni, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1004.pdf)
- S2ST-Omni criticizes ComSpeech's adaptors and phoneme-level embeddings as "relatively shallow, weakly contextualized interfaces". — [S2ST-Omni](https://aclanthology.org/2026.findings-acl.1004.pdf)
- ComSpeech: "a general composite S2ST model architecture, which can seamlessly integrate any pretrained S2TT and TTS models into a direct S2ST model", but swapping is untested and requires training the adaptor. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1); [HF ICTNLP/ComSpeech_Models](https://huggingface.co/ICTNLP/ComSpeech_Models)
- SeamlessM4T v1/v2 freeze X2T and fine-tune only T2U on MT decoder states. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596); [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Freeze-Omni (frozen LLM + hidden-state speech decoder; "any multimodal LLM with a text modality" as backbone) and LLaMA-Omni (NAR CTC unit decoder on LLM hidden states). — [arXiv:2411.00774](https://arxiv.org/html/2411.00774); [arXiv:2409.06666](https://web3.arxiv.org/pdf/2409.06666)

### Inferences
- "Plug-and-play speech generation for translation" **is already used as wording** (S2ST-Omni 2026), but for a text-interface cascade with an off-the-shelf large zero-shot TTS. A reviewer could say that any text-input TTS is trivially plug-and-play in our direction too. Our claim needs to rest on what a text-only TTS lacks:
  - (i) conditioning on contextual MT semantic states (NLLB decoder), rather than on text alone;
  - (ii) light weight (~40M trainable) and trained jointly with an S2ST objective;
  - (iii) voice preservation from source-language audio (cross-lingual speaker vector);
  - (iv) measured front-end swaps that improve quality with no retraining.
- Point (i) should be justified empirically with an ablation, e.g. S2A with NLLB states vs S2A with character embeddings only. Otherwise the NLLB re-encoding looks equivalent to "a TTS that takes text".
- Safer wording: "a lightweight voice-preserving speech generation module conditioned on frozen-MT semantic states, attachable to any text-producing front-end without retraining". Cite UnitY2 (closest architecture), SeamlessM4T (frozen X2T + T2U), ComSpeech (composite, adaptor retrained) and S2ST-Omni (plug-and-play TTS via text) as prior art.

### Gaps
- I found no paper that trains a speech head on MT hidden states and then reports swapping in different *ASR/MT front-ends* without retraining, with numbers. This absence comes from a limited search (about 15 queries), not an exhaustive review.

---

## Q4. Cascaded vs direct comparisons: speech-generation stage BLEU loss (S2TT BLEU vs ASR-BLEU)

### Takeaway
Published two-pass systems lose roughly 1–5 BLEU from text to speech. On CVSS it is usually 1.2–3.5. With a strong modern TTS backend (S2ST-Omni + IndexTTS 2) the loss is about 2.2 on average.

### Cited Findings
- UnitY, multi-domain Es→En dev: text 38.3 → speech 33.2 (−5.1). Without the T2U encoder: 38.1 → 30.7 (−7.4). S2SpecT2: 35.0 → 30.8 (−4.2). — [arXiv:2212.08055](https://arxiv.org/abs/2212.08055)
- CVSS-C, S2TT → ASR-BLEU (from ComSpeech Table 3):
  - Translatotron 2: −2.7 / −1.7 / −2.8 (Fr/De/Es).
  - UnitY: −3.5 / −1.6 / −2.5.
  - ComSpeech: −2.6 / −1.3 / −1.7.
  - — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)
- S2ST-Omni, CVSS-C average: BLEU 35.67 vs ASR-BLEU 33.45 (−2.2). Per direction, approximately Fr 35.83/33.20, Es 37.85/35.90, De 33.34/31.25. The Table 1 extraction was partly garbled, but the Table 2 row matches. — [S2ST-Omni](https://aclanthology.org/2026.findings-acl.1004.pdf)
- SeamlessM4T: zero-shot T2ST X→eng 34.9 ASR-BLEU vs S2ST 24.6. The authors conclude that "non-English speech source is the most challenging input". — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)
- Ground-truth target speech through the ASR-BLEU pipeline scores about 84.5 / 75.5 / 88.5 on CVSS Fr/De/Es. That is the ceiling imposed by the ASR scorer itself. — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)

### Inferences
- Our measured gap (S2TT 19.7 → ASR-BLEU 10.95, about −9; project figures from CLAUDE.md, 50 FLEURS sentences, with the reconstruction WER of Stage 1 CFM at 29.2% vs 9.2% for real audio) is about 2–4× the published two-pass gaps. This is the main weakness a reviewer will raise. The speech head can be called "lightweight" and "plug-and-play", but its intelligibility cost should be reported honestly against these reference gaps.

### Gaps
- No published Vi→En S2TT-vs-ASR-BLEU gap was found for two-pass systems.

---

## Q5. Is "reusable speech head for any frozen front-end, no retraining" already claimed?

### Takeaway
Partly. S2ST-Omni (Findings ACL 2026) claims a "plug-and-play TTS backend" with no retraining, but via plain text into an external TTS, and in the direction "swap the TTS". ComSpeech claims integration of "any pretrained S2TT and TTS models", but needs adaptor training and end-to-end fine-tuning. SeamlessM4T freezes the MT side and trains a T2U on MT decoder states, without claiming reuse across front-ends. I found no paper claiming and demonstrating our exact combination: an MT-hidden-state-conditioned, voice-preserving, small head reused across different ASR+MT front-ends with measured gains.

### Cited Findings
- S2ST-Omni plug-and-play claim and design. — [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1004.pdf)
- ComSpeech "seamlessly integrate any pretrained S2TT and TTS models" (adaptor trained, whole model fine-tuned). — [arXiv:2406.07289](https://arxiv.org/html/2406.07289v1)
- SeamlessM4T v1/v2: frozen X2T, T2U-only fine-tuning, T2U input = text-decoder embedding of the chosen hypothesis. — [arXiv:2308.11596](https://arxiv.org/abs/2308.11596); [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)
- Freeze-Omni: frozen LLM, any text-modal LLM usable as backbone (dialogue). — [arXiv:2411.00774](https://arxiv.org/html/2411.00774)

### Inferences
- The novelty claim is defensible only if worded narrowly and backed by evidence, i.e. the 17.08 → 22.41 front-end swap and voice preservation (SECS 0.70). Recommended comparison table in the thesis: UnitY / SeamlessM4T v2 (UnitY2) / ComSpeech / S2ST-Omni / ours, with columns for interface, frozen parts, speech-head parameters, voice preservation, front-end reuse without retraining, and S2TT→ASR-BLEU gap.
- Expect reviewers to object that with text as the true interface this is just a cascade with a TTS. Answers:
  - the head is trained on an S2ST objective with MT semantic states;
  - it preserves the source voice cross-lingually;
  - it is far smaller than zero-shot TTS systems (IndexTTS 2, XTTS);
  - it is the fastest system in our benchmark (RTF 0.066).

### Gaps
- Late-2026 preprints beyond ACL 2026 Findings were not systematically searched. A targeted search ("plug-and-play speech decoder translation 2026", Interspeech 2026, ICASSP 2026 proceedings) is recommended before submission.

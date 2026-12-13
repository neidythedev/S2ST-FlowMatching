# Vietnamese–English speech translation work and low-resource direct S2ST strategies

Scope note: compiled 13/12/2026 from primary sources (arXiv, ISCA archive, Hugging Face cards, GitHub). Numbers marked "(unverified)" or "(flag)" could not be fully confirmed from the primary text.

## Q1. Vietnamese–English speech translation papers, datasets and published vi→en numbers

### Takeaway
Published academic Vi↔En speech translation is thin. The main items are VinAI's PhoST (En→Vi speech-to-text, 508 h, Interspeech 2022), where cascade beat end-to-end, and VinAI Translate (a cascaded ASR+MT+TTS demo system). CoVoST 2 has no Vietnamese, and there is no VLSP speech translation shared task. Vietnamese is covered only by massively multilingual systems (SeamlessM4T, Whisper) on FLEURS. I found no reliable published vie→eng FLEURS S2TT or ASR-BLEU figure, so the in-house 50-sentence measurements (Seamless 25.28, cascade 26.77) cannot yet be checked against an official number.

### Cited Findings
- **PhoST (VinAI, Interspeech 2022):** "A High-Quality and Large-Scale Dataset for English-Vietnamese Speech Translation", Nguyen L.T., Tran N.L., Doan L., Luong M., Nguyen D.Q. It has 508 audio hours and 331K triplets (audio, English transcript, Vietnamese subtitle). Direction is **English→Vietnamese**, speech-to-text. The authors say it is the first large-scale En-Vi speech translation study and find that **cascaded still outperforms end-to-end** — [arXiv 2208.04243](https://arxiv.org/abs/2208.04243); [ISCA archive](https://www.isca-archive.org/interspeech_2022/nguyen22_interspeech.html)
- PhoST license: research/education only, no redistribution — [GitHub VinAIResearch/PhoST](https://github.com/VinAIResearch/PhoST)
- **VinAI Translate** ("A Vietnamese-English Neural Machine Translation System", Nguyen T.H. et al., VinAI Research; Interspeech-style short system paper, venue/year not printed in the PDF (flag)). It is a cascade:
  - ASR: Conformer-CTC trained on 5,700 h of in-house Vietnamese data (WER ~1.4% on an internal test set) + 6-gram BPE LM.
  - MT: mBART fine-tuned on 18M pairs (PhoMT 3M + 6M filtered CCAligned/WikiMatrix, plus 9M lowercased/no-punctuation copies that simulate ASR output).
  - TTS: Tacotron2 + HiFi-GAN for English, Glow-TTS for Vietnamese.
  - BLEU on the PhoMT test set, VI-EN: VinAI Translate 40.42 vs Google 35.76 vs best PhoMT paper result 39.78. EN-VI: 44.29 / 39.86 / 43.46.
  - No voice preservation; it is a speech-in/speech-out cascade, so it is a prior Vi→En **cascaded** S2ST system — [OpenReview PDF](https://openreview.net/references/pdf?id=COYmsn_KAJ); weights released at [GitHub VinAI_Translate](https://github.com/VinAIResearch/VinAI_Translate)
- **CoVoST 2** covers 21 X→En and 15 En→X languages. **Vietnamese is not included in either direction** — [arXiv 2007.10310](https://arxiv.org/pdf/2007.10310); [GitHub facebookresearch/covost](https://www.github.com/facebookresearch/covost)
- **VLSP:** the 2020 shared task was English-Vietnamese *text* news MT. VLSP 2025 added the first Vietnamese voice conversion task. I found no VLSP speech translation task — [VLSP 2020 MT overview](https://preview.aclanthology.org/fix_video/2020.vlsp-1.18.pdf); [VLSP 2025 paper](https://preview.aclanthology.org/anlp-naacl/2025.vlsp-1.13.pdf)
- **PiDA (Interspeech 2026, arXiv 11/06/2026):** "Phonetically-Informed Data Augmentation for Robust Vietnamese Speech Translation", Nguyen G.S., …, Buntine W., Le D.D. It studies a **cascaded Vi→En S2TT** pipeline: Vietnamese ASR substitution errors are mostly phonetic confusions, which hurt NMT. PiDA swaps in phonetically similar words when fine-tuning on FLEURS vi-en and gains up to +2.04 BLEU on erroneous ASR output. It is text output only — [arXiv 2606.12911](https://arxiv.org/abs/2606.12911)
- **SeamlessM4T** lists Vietnamese (vie) as supported for both speech and text, on both the source and target side — [SeamlessM4T paper, arXiv 2308.11596](https://arxiv.org/pdf/2308.11596) (language table). Per-language FLEURS results are in that paper's appendix and in CSVs in the seamless_communication repo — [Seamless paper arXiv 2312.05187](https://arxiv.org/pdf/2312.05187)
- **Fleurs-SLU (COLM 2025),** Appendix A.4, has a per-language speech→English-text sacreBLEU table for Whisper-v3-Large vs SeamlessM4Tv2-Large. It pools FLEURS splits (AVG 13.4 vs 23.6). The extracted vie_Latn row reads 1.2 / 1.6, but the two-column table extraction is visibly misaligned (an orphan value row sits at the top of the right column). **Do not use this number** without checking the original PDF (flag) — [arXiv 2501.06117](https://arxiv.org/pdf/2501.06117)
- **Community/industry Vi↔En S2ST:**
  - `huybik/hibiki-zero-vi-full-sft` / `anquachdev/connect-hibiki-zero-vi`: a two-way Vi↔En **simultaneous direct S2ST** model, fine-tuned from Kyutai Hibiki-Zero 3B. Training was full SFT + GRPO on one H100, using EN-VI caches (Common Voice 27 EN + Libriheavy with Vietnamese translations + TTS) plus a "real-Vietnamese tranche". The only metric reported is chrF on FLEURS dev (4-bit loses ~4 chrF on Vi→En). License CC BY-NC-SA 4.0 — [HF connect-hibiki-zero-vi](https://huggingface.co/anquachdev/connect-hibiki-zero-vi); [GitHub huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx)
  - GitHub student projects: a UniSS re-implementation for Vi↔En (EnViT5 + Spark-TTS BiCodec), and a Vi→En direct ST repo with ~9.1 h of YouTube audio. Neither is peer reviewed — [KietReal/UniSS-VietNamese---English](https://github.com/KietReal/UniSS-VietNamese---English); [nganhuongg/vietnamese-english-direct-translaction](https://github.com/nganhuongg/vietnamese-english-direct-translaction)
- **huybik/en-vi-speech** (dataset used/considered by the thesis). Research-only, ~3.49M rows, ~444 GB, built "for Vietnamese-to-English simultaneous speech translation (Hibiki-Zero)":
  - Sources: cv27 train 522,251 rows (943.5 h EN / 685.3 h VI) and Libriheavy 2,958,303 rows (9,542 h EN / 8,561 h VI).
  - Vietnamese audio: VieNeu-TTS v3 Turbo, voice-cloned from the first 8 s of the English clip.
  - QC on 120 validation rows: speaker similarity 0.50 (CV) / 0.56 (Libriheavy), vs ~0.78 same-speaker; Whisper-large-v3-turbo CER 12% / 3%. Some shards are not yet voiced.
  - The card's description of which LLM produced the Vietnamese text appears mislabeled (flag) — [HF dataset card](https://huggingface.co/datasets/huybik/en-vi-speech)

### Inferences
- Novelty framing should avoid "first Vi–En speech translation": PhoST (S2TT, En→Vi) and VinAI Translate (cascaded speech↔speech, both directions) predate the thesis. A defensible framing is "first *academic* study of Vi→En S2ST with a direct/learned speech generator evaluated by ASR-BLEU on FLEURS against Seamless and voice-cloning cascades".
- PhoST's "cascade > E2E" result for En→Vi is consistent with the thesis's own finding (direct bridge failed; cascade-fed generator works). It is a citable precedent.
- Because no official vie→eng FLEURS ASR-BLEU number was found, the thesis's own 50-sentence Seamless measurement (25.28) is the comparison point. Report it as "our evaluation of SeamlessM4T-v2-large" rather than a published figure.

### Gaps
- Official SeamlessM4T(-v2) and Whisper FLEURS vie→eng S2TT BLEU / S2ST ASR-BLEU were not retrieved. The per-language CSVs in the seamless_communication GitHub repo (`docs`/metrics) are the place to check. The PDF tables could not be parsed reliably.
- I found no MuST-C-style Vi→En (Vietnamese-source) speech translation corpus. PhoST is English-source.
- No VLSP speech-translation shared task found (searched 2020–2025).
- The benchmark repo cited for the Hibiki-Zero-vi model (`anthoai97/onevoice-ai-challenge`) returned 404, so its metrics and the challenge organiser are unknown.

## Q2. Has anyone published Vi→En S2ST with voice preservation or flow matching? Is "first Vi→En S2ST with a lightweight voice-preserving flow-matching speech generator" defensible?

### Takeaway
I found no peer-reviewed Vi→En S2ST paper with voice preservation or flow matching. There are counterexamples that weaken an unqualified "first":
- The community Hibiki-Zero Vi↔En fine-tune: direct, simultaneous, and its base model claims SOTA voice transfer.
- Massively multilingual systems that include Vietnamese: SeamlessM4T-v2 (and SeamlessExpressive-style voice/prosody work in the Seamless family; Vietnamese coverage not verified).
- Flow-matching S2ST in other languages: MAVFlow, Dub-S2ST.

The claim is defensible only if narrowly qualified, e.g. "to our knowledge, the first published (peer-reviewed/academic) Vi→En S2ST study…", and the Hibiki-Zero-vi fine-tune and Seamless are acknowledged.

### Cited Findings
- **Hibiki-Zero (Kyutai; Labiausse, Fabre, Estève, Défossez, Zeghidour; arXiv 02/2026, listed as ICML 2026):**
  - Simultaneous S2ST without word-level aligned data: it first trains on sentence-level aligned data, then uses GRPO RL to cut latency.
  - Claims SOTA in accuracy, latency, voice transfer and naturalness on 5 X→En tasks.
  - Can be adapted to a new input language with <1000 h of speech — [arXiv 2602.11072](https://arxiv.org/abs/2602.11072)
  - Official languages: French, Spanish, Portuguese, German → English (no Vietnamese) — [GitHub kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero); [HF model card](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16)
- **Community Vietnamese Hibiki-Zero fine-tune** (Vi→En and En→Vi in one model, on-device builds). The page reports no voice-preservation measurement and no BLEU, only chrF — [HF anquachdev/connect-hibiki-zero-vi](https://huggingface.co/anquachdev/connect-hibiki-zero-vi); [GitHub huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx)
- **MAVFlow (arXiv 2503.11026):** conditional flow matching to preserve paralinguistic elements in zero-shot audio-visual multilingual speech-to-speech translation. Vietnamese coverage not verified — [arXiv 2503.11026](https://arxiv.org/pdf/2503.11026)
- **Dub-S2ST (arXiv 2505.20899):** textless S2ST for dubbing. A discrete-diffusion speech-to-unit translator plus a **conditional flow matching** synthesizer conditioned on the source speaker identity; reports better speaker similarity than baselines. Languages not verified as including Vietnamese — [arXiv 2505.20899](https://arxiv.org/pdf/2505.20899)
- **Translatotron 2 (Google, arXiv 2107.08661, ICML 2022):** direct S2ST with voice preservation. This is the canonical prior art for "voice-preserving direct S2ST", but not for Vietnamese — [arXiv 2107.08661](https://arxiv.org/pdf/2107.08661v5)
- **VinAI Translate:** Vi↔En speech-to-speech cascade with single-voice TTS (Tacotron2/Glow-TTS), no voice preservation — [OpenReview PDF](https://openreview.net/references/pdf?id=COYmsn_KAJ)
- **Zero-shot Vietnamese TTS / voice cloning exists** (e.g. "Zero-Shot Text-to-Speech for Vietnamese", arXiv 2506.01322, 06/2025; VieNeu-TTS used to voice en-vi-speech). Voice-cloning *cascades* for Vi↔En can therefore be assembled from off-the-shelf parts. The thesis's own XTTS-v2/F5-TTS baselines are examples — [ResearchGate entry](https://www.researchgate.net/publication/392334433_Zero-Shot_Text-to-Speech_for_Vietnamese); [en-vi-speech card](https://huggingface.co/datasets/huybik/en-vi-speech)

### Inferences
- The safest claim to defend combines all the specifics: Vi→En + lightweight (~20M-param generator) + mel-domain OT-CFM decoder + voice preservation + academic evaluation against Seamless and XTTS/F5 cascades on FLEURS. Each qualifier removes a counterexample: Hibiki-Zero-vi is a 3B, codec-LM, non-peer-reviewed model; Seamless is multilingual and unit-based; MAVFlow and Dub-S2ST are not Vi→En.
- Because the thesis system uses frozen PhoWhisper + MT (two-pass/composite), calling it "direct" invites the same debate the SeamlessM4T paper notes (two views of what counts as a "direct" model; UnitY-style two-pass is called direct by Meta) — [SeamlessM4T arXiv 2308.11596](https://arxiv.org/pdf/2308.11596) footnote on direct-model definitions. Claim "two-pass / text-conditioned speech generator" explicitly.

### Gaps
- I could not verify whether SeamlessExpressive (voice/prosody preservation) supports Vietnamese. Check the Seamless paper's expressive language list.
- I could not read the MAVFlow and Dub-S2ST abstracts in full, so their language pairs are unverified.
- Non-English-language (Vietnamese-language) venues (SoICT, RIVF, KSE, VNU journals) were searched only shallowly. No Vi→En S2ST paper turned up there, but absence is not proof.

## Q3. Low-resource direct S2ST strategies and how much data direct models need

### Takeaway
Across Meta and ByteDance studies, direct S2ST/S2UT trained only on small human-labelled sets (10–60 h) is near **0 BLEU**, the same failure the thesis saw with ~3k FLEURS pairs. What makes direct models work is:
1. Self-supervised pretraining (wav2vec2 encoder + unit mBART decoder), which needs roughly ≥30–50 h of parallel data to work.
2. Large pseudo-labelled parallel data made by ASR→MT→TTS: hundreds to thousands of hours, typically +6 to +12 BLEU.
3. Two-pass architectures with text auxiliary losses (UnitY).

With these, direct models reach or slightly pass cascades only at ~100 h+ real plus ~1k h+ pseudo data.

### Cited Findings
- **Popuri et al., "Enhanced Direct S2ST Using Self-supervised Pre-training and Data Augmentation" (Meta, Interspeech 2022)** — [arXiv 2204.02967](https://arxiv.org/abs/2204.02967); [ISCA](https://www.isca-archive.org/interspeech_2022/popuri22_interspeech.html)
  - Setup: S2UT with a wav2vec2-Large encoder and unit-mBART decoder pretrained on unlabeled speech, plus LNA partial fine-tuning. Pretraining gives an average **+6.6 to +12.1 BLEU** over multitask learning (Es-En).
  - **Data-scaling table (Table 4, avg dev/test BLEU, "S2ST-syn" subsets):**
    - 10 h: multitask 0.5/0.5 (En-Es), 0.8/0.7 (Es-En); pretrained 0.3/0.3, 1.2/1.1. Their words: at 10 h "both multitask learning and pre-training cannot work".
    - 30 h: multitask 7.6/7.9, 8.2/7.4; pretrained **10.5/11.3, 18.9/17.7**.
    - 50 h: multitask 9.7/10.1, 11.9/11.1; pretrained **19.3/18.9, 22.4/21.4**.
    - 100 h: multitask 12.1/13.1, 15.6/14.6; pretrained **26.8/26.1, 27.0/26.2**.
    - Pretraining with 50 h already beats supervised training with 100 h.
  - **Full data (Table 2), cascade vs direct:**
    - En-Es Europarl-ST: ASR+MT+TTS 28.9/28.8; S2T+TTS 33.0/32.6; S2UT w/ multitask 25.5/25.8; pretrained LNA-D 32.2/32.5; + MT data augmentation **32.9/32.7**.
    - Es-En: data augmentation adds ~+4 BLEU (e.g. mTEDx 26.6/24.2 → 33.4/29.1), which beats ASR+MT+TTS (29.3/32.4 dev/test, flag the column alignment) on some sets.
  - With real (VoxPopuli interpretation) targets, LNA-D gives +4.2 (En-Es) and +5.0 (Es-En) BLEU over prior work.
- **Dong et al., "Leveraging Pseudo-labeled Data to Improve Direct S2ST" (ByteDance/SJTU, Interspeech 2022)** — [arXiv 2205.08993](https://arxiv.org/abs/2205.08993); numbers from [ar5iv](https://ar5iv.labs.arxiv.org/html/2205.08993)
  - Method: ASR corpora → in-house MT → in-house TTS.
  - Es→En: Fisher 171 h real + MLS-Es 918 h pseudo. Translatotron-T **32.0 → 43.6 BLEU**; the cascade gets 45.1, so direct still trails.
  - En→Zh: TedEn2Zh 524 h + GigaSpeech subset 1,566 h pseudo. **11.2 → 20.8**, beating the cascade (19.7).
  - Pretraining on pseudo data alone: 39.2 / 14.8. The weak baseline is attributed to "unintelligible speech" output. (The text says the En-Zh gain is "about 7" while the table shows 9.6 — flag.)
- **Chen et al., "Speech-to-Speech Translation for a Real-world Unwritten Language" (Meta, Hokkien↔En, arXiv 2211.06474; ACL Findings 2023)** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.06474)
  - Data: 61.4 h human-labelled Hokkien→En, 35 h En→Hokkien; weak supervision 8k h Hokkien drama / 1.5k h English; mined 197 h S2ST + 8.1k h S2T.
  - ASR-BLEU test, Hokkien→En:
    - S2UT on human data only: **0.1**
    - UnitY on human data only: 3.8
    - S2UT + weak supervision: 8.1
    - UnitY + weak supervision: **12.5**
    - Three-stage cascade 8.8, two-stage cascade 10.5
  - ASR-BLEU test, En→Hokkien: UnitY + weak 7.3 vs cascade 6.8 / 6.6.
  - Conclusion: "pretraining alone is not enough" here. Pseudo-labelled data adds +5.9 to +8.7 BLEU. There is no systematic scaling curve, and mined-data gains diminish.
- **UnitY (Inaguma et al., Meta, ACL 2023):** two-pass direct S2ST (subword text first pass → discrete units second pass, deep text decoder + shallow unit decoder). It is the architecture SeamlessM4T adopted — [ACL Anthology 2023.acl-long.872](https://aclanthology.org/2023.acl-long.872); [arXiv 2212.08055](https://arxiv.org/abs/2212.08055)
- **SeamlessM4T** also handled S2ST data scarcity by converting S2TT text targets to synthetic speech with TTS, then to units ("common practice", citing Jia 2019b and Lee 2022a), plus mined S2ST data (SeamlessAlign) — [arXiv 2308.11596](https://arxiv.org/pdf/2308.11596)
- **Hibiki-Zero:** new input languages adapted with **<1000 h** of speech, starting from a strong multilingual base and synthetic sentence-aligned data — [arXiv 2602.11072](https://arxiv.org/abs/2602.11072)
- **PhoST (En→Vi, 508 h of real ST data):** cascade still beat end-to-end S2TT, even at 508 h — [arXiv 2208.04243](https://arxiv.org/abs/2208.04243)

### Inferences
- The thesis's ~3k FLEURS pairs (~10 h) sit right where Popuri et al. and Chen et al. report **~0–1 BLEU for direct models even with pretraining**, so the ASR-BLEU 0 of the learned direct bridge matches the literature. Cite it as an expected low-resource failure, not a bug.
- The en-vi-speech corpus (CV27 part: ~522k rows, ~685 h of synthetic Vietnamese audio paired with real English audio) is precisely the "pseudo-labelled/synthetic-source" recipe of Dong et al. and Seamless, at roughly the 100 h–1k h scale where direct models became competitive (Popuri 100 h ≈ 26 BLEU; Dong +918 h pseudo). This supports a direct-bridge retry on cv27 (synthetic Vi source → real En target).
  - Caveat 1: the source side is TTS, which risks a train/test mismatch on real Vietnamese speech. Mitigations: mix in real Vietnamese ASR corpora with MT-generated English text and TTS English targets.
  - Caveat 2: the CV27 Vietnamese voices have only ~0.5 speaker similarity to the English speaker.
- Two-pass / text auxiliary supervision (UnitY-style) is consistently the strongest direct variant in low-resource conditions (Hokkien: 3.8 vs 0.1 on human data only). The thesis's current two-pass design (PhoWhisper → MT text/hidden states → MASBridge) is in line with this.

### Gaps
- I found no published scaling curve for Vietnamese specifically, nor for mel/flow-matching targets (all curves above are for discrete-unit S2UT on Es/En/Zh/Hokkien).
- The Translatotron 2 / CVSS low-resource numbers and the "Textless S2ST on real data" (Lee et al., NAACL 2022) numbers were not retrieved in this pass.
- Popuri Table 2 Es-En column alignment in the extracted text is ambiguous. The En-Es numbers and Table 4 are reliable.

## Q4. Published speed/size comparisons, cascade vs direct (latency, RTF)

### Takeaway
Published speed evidence is mostly *direct-vs-direct*: UnitY decodes ~2.5–2.8× faster than Translatotron2/S2UT. Direct S2ST is commonly motivated by "faster inference", but I found few published head-to-head latency or RTF numbers against ASR→MT→TTS cascades. The thesis's own RTF measurement (0.066, fastest of the systems tested) is therefore a useful contribution, if it is measured carefully (same hardware, end-to-end including ASR/MT).

### Cited Findings
- **UnitY:** **2.51×** faster decoding than S2SpecT2 (improved Translatotron2) and **2.83×** faster than S2UT; **1.65× / 3.19×** fewer FLOPs. Measured on an Intel Xeon Gold 6230 CPU. Second-pass greedy decoding barely hurts quality; a wider first-pass beam helps, so the text pass is the hard part — [arXiv 2212.08055](https://arxiv.org/abs/2212.08055); [ACL 2023](https://aclanthology.org/2023.acl-long.872)
- Popuri et al. motivate direct S2ST by "faster inference [4]" and support for unwritten languages, citing Lee et al. 2022 S2UT. They give no cascade latency numbers in that paper — [arXiv 2204.02967](https://arxiv.org/abs/2204.02967)
- Hibiki-Zero claims SOTA latency in *simultaneous* translation (vs. other simultaneous systems), with 3B parameters. The community Vi build runs on-device: MLX 6-bit 3.28 GB, 4-bit 2.65 GB, BF16 7.7 GB — [arXiv 2602.11072](https://arxiv.org/abs/2602.11072); [GitHub huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx)
- COMPASS benchmark (Koudounas, …, Watanabe, Tsunoo; arXiv 06/2026, under submission): 46 metrics, 1,248 model-language configurations on FLEURS/CVSS, 10 pairs, covering both cascade and E2E. It finds architectures have "complementary strengths" and that single-metric rankings mislead. The abstract reports no translation-latency findings, and Vietnamese inclusion is unverified — [arXiv 2606.03241](https://arxiv.org/abs/2606.03241)

### Inferences
- Size argument for the thesis: the trainable speech generator (~20.5M CFM + ~20.4M bridge + 13M Vocos) is ~2 orders of magnitude smaller than SeamlessM4T-v2-large (2.3B, from general knowledge; verify) or Hibiki-Zero (3B). However, the full pipeline still includes PhoWhisper-large and VinAI-Translate/NLLB, so report total parameters and end-to-end RTF honestly.
- When reporting RTF, follow UnitY-style reporting: same device, batch size 1, per-stage breakdown.

### Gaps
- I found no paper giving end-to-end RTF/latency for ASR→MT→TTS cascades vs SeamlessM4T on the same hardware. Translatotron (2019) and Lee et al. S2UT (ACL 2022) may contain cascade runtime comparisons, but were not retrieved.
- The SeamlessM4T-v2 parameter count was not verified in this pass.

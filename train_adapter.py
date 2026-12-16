# -*- coding: utf-8 -*-
"""
ADAPTER ÂM THANH -> NLLB (07/12/2026) — bước 1 của hướng "two-pass" kiểu SeamlessM4T.

Hiện tại hệ đi:  audio Việt -> PhoWhisper (encoder + decoder) -> CHỮ Việt -> NLLB -> câu Anh -> Bridge -> CFM
Adapter thay khâu chép lời:
                 audio Việt -> PhoWhisper ENCODER (đóng băng) -> ADAPTER (train) -> NLLB encoder+decoder (đóng băng) -> câu Anh
ADAPTER biến đặc trưng âm thanh Việt (768 chiều, 50 Hz) thành chuỗi vector giống EMBEDDING văn bản Việt mà NLLB quen đọc
(1024 chiều, ~12.5 Hz). Cùng ngôn ngữ (Việt -> Việt), không dịch: phần dịch vẫn do NLLB làm.

Loss:
  L = L_CE  +  w_ctc · L_CTC
  L_CE : NLLB (đóng băng) đọc đầu ra adapter và phải sinh đúng câu Anh (cross-entropy theo token, như huấn luyện MT)
         -> gradient đi xuyên NLLB về adapter. Câu Anh đích: 'ref' (tham chiếu người dịch) | 'mt' (NLLB dịch lời chép
         Việt đúng — chưng cất chuỗi, dễ học hơn vì đúng "giọng" của NLLB).
  L_CTC: mỗi vector đầu ra adapter phải GIỐNG embedding của token NLLB (lời chép Việt) theo đúng thứ tự (CTC, logit =
         cosine(vector, embedding token)·s, chỉ trên các token có trong batch + 1 blank học được) -> adapter "nói" đúng
         ngôn ngữ embedding của NLLB, không đi tắt.

Đánh giá: S2TT-BLEU (câu Anh NLLB sinh ra vs tham chiếu) trên FLEURS — so với đường VĂN BẢN cùng cỡ encoder
(PhoWhisper-small chép lời -> NLLB) trên ĐÚNG các câu đó. Mốc 50 câu FLEURS test: văn bản small 19.73, large+VinAI 27.61.

BẢN 2 — CHƯNG CẤT (adapter_nllb_kd, config adapter_nllb_kd.yaml): bản 1 overfit vì chỉ có ~3k câu Việt thật CÓ cặp dịch.
Bản 2 chỉ cần audio Việt + LỜI CHÉP Việt (dữ liệu ASR, ~130 giờ giọng thật: VLSP2020 + FPT FOSD):
  * câu Anh đích = NLLB tự dịch lời chép đúng (target 'mt') -> không cần bản dịch người làm
  * thêm L_KD: "thầy" = NLLB đọc CHỮ Việt đúng, "trò" = NLLB đọc đầu ra adapter; cùng câu Anh đích (teacher forcing) ->
    KL(phân bố từ của thầy || của trò) trên top-k token của thầy, từng vị trí (word-level KD, Liu et al. 2019)
    -> adapter học để NLLB "hiểu" audio y như hiểu chữ, tín hiệu dày hơn nhiều so với 1 câu đích.
  * che ngẫu nhiên đoạn thời gian trên đặc trưng encoder (kiểu SpecAugment) để chống học thuộc.
  L = L_CE + w_kd · L_KD + w_ctc · L_CTC

Chạy: bash run.sh start adapter_nllb --fresh (bản 1) | bash run.sh start adapter_nllb_kd --fresh (bản 2)
Chỉ đánh giá: python train_adapter.py --config ... --exp-name ... --eval-only
"""
import argparse
import math
import os
import sys
import time

import train_bridge as tb                     # nạp kèm In-Memory Mock Torchaudio Shim (BẮT BUỘC trên Molab)

_ = tb.apply_torchaudio_mock_if_needed()

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from train_bridge import RealStreamingSpeechPipeline, bleu_with_ci
from train_utils import HFEnViSpeechPipeline, sync_to_drive

WHISPER_HOP = 320                             # mẫu 16 kHz / frame encoder Whisper (50 Hz)


def vi_itn(text):
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        from vi_textnorm import vi_words_to_digits
        return vi_words_to_digits(text)
    except Exception:
        return text


# ==============================================================================
# 1. ADAPTER
# ==============================================================================
class SpeechToNLLBAdapter(nn.Module):
    """[B, T, 768] (50 Hz) -> [B, T/4, d_model] (12.5 Hz), thang đo khớp embedding NLLB đã nhân scale."""

    def __init__(self, in_dim=768, d_model=1024, n_layers=4, n_heads=16, dropout=0.1, max_len=512, emb_rms=1.0):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=3, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.tf = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        # LayerNorm cho RMS ~1 mỗi phần tử -> nhân với RMS của embedding NLLB thật (học tiếp được)
        self.out_scale = nn.Parameter(torch.tensor(float(emb_rms)))
        self.max_len = max_len

    @staticmethod
    def out_lengths(lat_lens):
        L = [int(x) for x in lat_lens]
        for _ in range(2):
            L = [(x - 1) // 2 + 1 for x in L]
        return L

    def forward(self, lat, lat_lens):
        x = self.down(lat.transpose(1, 2)).transpose(1, 2)                  # [B, T', D]
        T = min(x.shape[1], self.max_len)
        x = x[:, :T] + self.pos[:, :T]
        lens = [min(T, l) for l in self.out_lengths(lat_lens)]
        pad = torch.arange(T, device=x.device).view(1, -1) >= torch.tensor(lens, device=x.device).view(-1, 1)
        x = self.tf(x, src_key_padding_mask=pad)
        return self.norm(x) * self.out_scale, lens


# ==============================================================================
# 2. NLLB ĐÓNG BĂNG + CÁCH ĐƯA EMBEDDING VÀO
# ==============================================================================
class FrozenNLLB:
    def __init__(self, model_id, device, dtype):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.device, self.dtype = device, dtype
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.mt = AutoModelForSeq2SeqLM.from_pretrained(model_id).eval().to(device=device, dtype=dtype)
        for p in self.mt.parameters():
            p.requires_grad = False
        self.d = int(self.mt.config.d_model)
        self.src_id = int(self.tok.convert_tokens_to_ids("vie_Latn"))
        self.tgt_id = int(self.tok.convert_tokens_to_ids("eng_Latn"))
        self.eos_id = int(self.tok.eos_token_id)
        self.pad_id = int(self.tok.pad_token_id)

    def embed(self, ids):
        """Embedding token ĐÚNG như encoder NLLB thấy (đã nhân embed_scale — khác nhau giữa các bản transformers)."""
        emb = self.mt.get_input_embeddings()
        e = emb(ids)
        if not hasattr(emb, "embed_scale"):
            e = e * float(getattr(self.mt.get_encoder(), "embed_scale", 1.0))
        return e

    def emb_rms(self):
        with torch.no_grad():
            ids = torch.arange(4, min(20000, self.mt.config.vocab_size), device=self.device)
            return float(self.embed(ids).float().pow(2).mean().sqrt())

    def ids(self, texts, lang_id=None, max_len=254):
        out = []
        for t in texts:
            q = self.tok(str(t), add_special_tokens=False).input_ids[:max_len]
            out.append(([lang_id] if lang_id is not None else []) + q + [self.eos_id])
        return out

    def build_inputs(self, x, lens):
        """Ghép <vie_Latn> + đầu ra adapter (độ dài thật) + </s> giống câu nguồn thật -> (inputs_embeds, attention_mask)."""
        B = x.shape[0]
        lang = self.embed(torch.tensor([self.src_id], device=x.device)).to(x.dtype)[0]
        eos = self.embed(torch.tensor([self.eos_id], device=x.device)).to(x.dtype)[0]
        L = max(lens) + 2
        out = x.new_zeros(B, L, x.shape[-1])
        att = torch.zeros(B, L, dtype=torch.long, device=x.device)
        for b, n in enumerate(lens):
            out[b, 0] = lang
            out[b, 1:n + 1] = x[b, :n]
            out[b, n + 1] = eos
            att[b, :n + 2] = 1
        return out, att

    def text_inputs(self, vi_texts):
        """Câu Việt (chữ) -> (input_ids, attention_mask) như nguồn thật: <vie_Latn> token... </s> <pad>..."""
        seqs = self.ids(vi_texts, self.src_id)
        L = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        return ids.to(self.device), att.to(self.device)

    def labels(self, en_texts):
        seqs = self.ids(en_texts, self.tgt_id)
        L = max(len(q) for q in seqs)
        lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        for i, q in enumerate(seqs):
            lab[i, :len(q)] = torch.tensor(q)
        return lab.to(self.device)

    @torch.no_grad()
    def translate_text(self, vi_texts, num_beams=4, max_new_tokens=160):
        seqs = self.ids(vi_texts, self.src_id)
        L = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        out = self.mt.generate(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                               forced_bos_token_id=self.tgt_id, num_beams=num_beams, max_new_tokens=max_new_tokens)
        return [t.strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    @torch.no_grad()
    def translate_embeds(self, emb, att, num_beams=4, max_new_tokens=160):
        out = self.mt.generate(inputs_embeds=emb.to(self.dtype), attention_mask=att, forced_bos_token_id=self.tgt_id,
                               num_beams=num_beams, max_new_tokens=max_new_tokens)
        return [t.strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)]


def ctc_to_embeddings(x, lens, nllb, vi_texts, blank, scale):
    """CTC: đầu ra adapter phải khớp (cosine) embedding các token NLLB của lời chép Việt, theo thứ tự.
    Chỉ chuẩn hóa trên các token có trong batch (+ blank) -> rẻ (từ điển NLLB 256k quá lớn cho softmax đầy đủ)."""
    seqs = [q[:-1] for q in nllb.ids(vi_texts)]                    # bỏ </s>
    uniq = sorted({t for q in seqs for t in q})
    if not uniq:
        return None
    remap = {t: i + 1 for i, t in enumerate(uniq)}                 # 0 = blank
    with torch.no_grad():
        E = nllb.embed(torch.tensor(uniq, device=x.device)).float()
    keys = F.normalize(torch.cat([blank.view(1, -1).float(), E], dim=0), dim=-1)     # [K+1, D]
    logits = scale * (F.normalize(x.float(), dim=-1) @ keys.t())                    # [B, T, K+1]
    logp = logits.log_softmax(-1).transpose(0, 1)                                    # [T, B, K+1]
    tgt = torch.tensor([remap[t] for q in seqs for t in q], dtype=torch.long, device=x.device)
    tl = torch.tensor([len(q) for q in seqs], dtype=torch.long)
    il = torch.tensor(lens, dtype=torch.long)
    return F.ctc_loss(logp, tgt, il, tl, blank=0, reduction="mean", zero_infinity=True)


# ==============================================================================
# 3. DỮ LIỆU: FLEURS (giọng THẬT) + cv27 (audio Việt TỔNG HỢP, tùy chọn)
# ==============================================================================
class ViASRStream:
    """Đọc streaming 1 bộ ASR tiếng Việt trên Hugging Face (cột 'audio' + lời chép) ở luồng nền, có hàng đợi.
    Hết dữ liệu -> đọc lại với seed mới. Chỉ dùng nghiên cứu, không phát tán lại dữ liệu."""

    def __init__(self, repo, max_sec=30.0, min_sec=1.0, text_cols=("transcription", "sentence", "text", "transcript"),
                 shuffle_buffer=2000, seed=0, prefetch=256):
        import queue
        import threading
        self.repo, self.max_sec, self.min_sec = repo, float(max_sec), float(min_sec)
        self.text_cols, self.shuffle_buffer, self.seed = text_cols, int(shuffle_buffer), int(seed)
        self.passes = self.n_err = self.n_skip = 0
        self.q = queue.Queue(maxsize=int(prefetch))
        threading.Thread(target=self._worker, daemon=True).start()
        print(f"📡 Nguồn ASR Việt {repo} (giọng thật, chỉ lời chép Việt), audio > {self.max_sec:.0f}s bị bỏ")

    def _worker(self):
        from datasets import load_dataset, Audio
        from train_utils import _resample_np_to_16k
        import io
        import soundfile as sf
        while True:
            try:
                ds = load_dataset(self.repo, split="train", streaming=True)
                try:
                    ds = ds.cast_column("audio", Audio(decode=False))
                except Exception:
                    pass
                ds = ds.shuffle(seed=self.seed + self.passes, buffer_size=self.shuffle_buffer)
                for row in ds:
                    txt = next((str(row[c]).strip() for c in self.text_cols if row.get(c)), "")
                    a = row.get("audio")
                    if not txt or a is None:
                        continue
                    try:
                        if isinstance(a, dict) and a.get("bytes"):
                            arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
                        elif isinstance(a, dict) and a.get("array") is not None:
                            import numpy as np
                            arr, sr = np.asarray(a["array"], dtype="float32").reshape(-1, 1), int(a["sampling_rate"])
                        else:
                            raise ValueError("không có audio")
                        w = _resample_np_to_16k(arr.mean(axis=1), sr)
                    except Exception:
                        self.n_err += 1
                        continue
                    if not (self.min_sec * 16000 <= len(w) <= self.max_sec * 16000):
                        self.n_skip += 1
                        continue
                    self.q.put((torch.from_numpy(w), txt))
                self.passes += 1
                print(f"   🔁 [{self.repo}] Hết 1 lượt -> lượt {self.passes + 1}")
            except Exception as e:
                print(f"   ⚠️ [{self.repo}] Lỗi đọc dữ liệu ({e}) — thử lại sau 10 s")
                time.sleep(10)

    def next(self, timeout=600):
        return self.q.get(timeout=timeout)


class AdapterData:
    """Trộn nguồn theo trọng số: fleurs (giọng thật, có câu Anh) | cv27 (audio Việt TỔNG HỢP) | asr (giọng thật, chỉ lời
    chép Việt -> câu Anh = None, dùng bản dịch NLLB của lời chép)."""

    def __init__(self, cfg, max_sec):
        self.fleurs = RealStreamingSpeechPipeline(split="train", max_sec=max_sec, src_lang="vi_vn", tgt_lang="en_us",
                                                  skip_long=True, max_pairs=int(cfg.get("fleurs_pairs", 20000)))   # thiếu max_pairs -> chỉ 600 cặp
        wc, wa = float(cfg.get("cv27_weight", 0.0)), float(cfg.get("asr_weight", 0.0))
        self.cv27 = None
        if wc > 0:
            self.cv27 = HFEnViSpeechPipeline(source="cv27", shards=int(cfg.get("cv27_shards", 5)), max_sec=max_sec,
                                             audio_lang="vi", name="cv27-vi(tổng hợp)")
        self.asr = [ViASRStream(r, max_sec=max_sec) for r in (cfg.get("asr_sources") or [])] if wa > 0 else []
        if not self.asr:
            wa = 0.0
        self.wc, self.wa = wc, wa                     # còn lại (1 - wc - wa) là FLEURS
        if wc + wa >= 1.0:
            raise ValueError("cv27_weight + asr_weight phải < 1 (để còn FLEURS giọng thật có câu Anh)")
        self.n_f = self.n_c = self.n_a = 0

    def batch(self, bs):
        """-> list (audio Việt 16k, câu Việt, câu Anh hoặc None)."""
        out = []
        for _ in range(bs):
            r = torch.rand(1).item()
            if r < self.wa:
                src = self.asr[torch.randint(len(self.asr), (1,)).item()]
                w, vi = src.next()
                en = None
                self.n_a += 1
            elif r < self.wa + self.wc:
                w, _, en, vi = self.cv27.next_pair()          # next_pair trả (audio, audio, en, vi)
                self.n_c += 1
            else:
                a, _, en_l, vi_l = self.fleurs.fetch_batch(batch_size=1, return_text=True)
                w, en, vi = a[0, :self.fleurs.last_src_lengths[0]], en_l[0], vi_l[0]
                self.n_f += 1
            out.append((w, vi, en))
        return out


def time_mask(lat, lat_lens, n_masks=2, max_frac=0.1):
    """Che ngẫu nhiên n_masks đoạn thời gian (mỗi đoạn <= max_frac độ dài thật) trên đặc trưng encoder -> 0 (SpecAugment)."""
    lat = lat.clone()
    for b, L in enumerate(lat_lens):
        for _ in range(n_masks):
            w = int(torch.randint(0, max(1, int(L * max_frac)) + 1, (1,)))
            if w == 0 or L <= w:
                continue
            s0 = int(torch.randint(0, L - w, (1,)))
            lat[b, s0:s0 + w] = 0.0
    return lat


def kd_topk_loss(student_logits, teacher_logits, labels, k=64):
    """Word-level KD: -Σ_{top-k của thầy} p_thầy · log p_trò, trung bình trên các vị trí có nhãn (labels != -100).
    Chỉ lấy top-k của thầy (từ điển NLLB 256k) -> rẻ; log p_trò chuẩn hóa trên TOÀN từ điển."""
    mask = (labels != -100).float()
    tv, ti = teacher_logits.float().topk(k, dim=-1)                              # [B, L, k]
    pt = tv.softmax(-1)
    s = student_logits.float()
    logp_s = s.gather(-1, ti) - torch.logsumexp(s, dim=-1, keepdim=True)
    loss = -(pt * logp_s).sum(-1)                                                # [B, L]
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def pad_audio(waves):
    n = max(int(w.shape[-1]) for w in waves)
    return torch.stack([F.pad(w.float(), (0, n - int(w.shape[-1]))) for w in waves]), [int(w.shape[-1]) for w in waves]


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/adapter_nllb.yaml")
    ap.add_argument("--exp-name", default="adapter_nllb")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Chỉ đo S2TT trên FLEURS test với -best (hoặc --ckpt)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--test-n", type=int, default=50, help="Số câu FLEURS test khi đo cuối (khớp benchmark: 50)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mc, tc = cfg["model"], cfg["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(int(tc.get("seed", 0)))
    os.makedirs("checkpoints", exist_ok=True)
    print("=" * 75)
    print(f"🧩 ADAPTER âm thanh Việt -> embedding NLLB [{args.exp_name}] (chỉ đo DỊCH, chưa nối Bridge)")
    print(f"   • Device {device} | encoder {mc['whisper_model']} (đóng băng) | dịch {mc['nllb_model']} (đóng băng)")
    print("=" * 75)

    from transformers import WhisperFeatureExtractor, WhisperModel, WhisperForConditionalGeneration, WhisperProcessor
    feat = WhisperFeatureExtractor.from_pretrained(mc["whisper_model"])
    wenc = WhisperModel.from_pretrained(mc["whisper_model"]).encoder.eval().to(device=device, dtype=dtype)
    for p in wenc.parameters():
        p.requires_grad = False
    nllb = FrozenNLLB(mc["nllb_model"], device, dtype)
    rms = nllb.emb_rms()
    adapter = SpeechToNLLBAdapter(in_dim=int(wenc.config.d_model), d_model=nllb.d, n_layers=int(mc.get("layers", 4)),
                                  n_heads=int(mc.get("heads", 16)), dropout=float(mc.get("dropout", 0.1)),
                                  emb_rms=rms).to(device)
    blank = nn.Parameter(torch.randn(nllb.d, device=device) * 0.02)
    ctc_scale = float(tc.get("ctc_scale", 10.0))
    n_par = sum(p.numel() for p in adapter.parameters())
    print(f"ℹ️ Adapter: {n_par / 1e6:.1f}M tham số (train) | RMS embedding NLLB {rms:.3f} | "
          f"loss = CE(câu Anh '{tc.get('target', 'mt')}') + {tc.get('ctc_weight', 0.5)}·CTC(embedding token Việt)")

    def encode(waves):
        audio, n = pad_audio(waves)
        f = feat(list(audio.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            h = wenc(f).last_hidden_state                                   # [B, 1500, 768]
        lat_lens = [max(4, min(1500, (x + WHISPER_HOP - 1) // WHISPER_HOP)) for x in n]
        return h[:, :max(lat_lens)].float(), lat_lens

    def adapt_translate(waves, beams=4):
        lat, ll = encode(waves)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            x, lens = adapter(lat, ll)
            emb, att = nllb.build_inputs(x.to(dtype), lens)
        return nllb.translate_embeds(emb, att, num_beams=beams)

    max_sec = float(cfg.get("data", {}).get("max_audio_sec", 30.0))

    # ---------------- Tập val CỐ ĐỊNH (FLEURS validation, giọng thật) ----------------
    def load_fixed(split, n, msec):
        pipe = RealStreamingSpeechPipeline(split=split, max_sec=msec, src_lang="vi_vn", tgt_lang="en_us")
        items = []
        for _ in range(n):
            a, _, en, vi = pipe.fetch_batch(batch_size=1, return_text=True)
            items.append((a[0, :pipe.last_src_lengths[0]], vi[0], en[0]))
        return items

    def eval_set(items, beams, bs=8):
        hyps = []
        adapter.eval()
        for i in range(0, len(items), bs):
            hyps += adapt_translate([w for w, _, _ in items[i:i + bs]], beams=beams)
        adapter.train()
        refs = [en for _, _, en in items]
        b, lo, hi = bleu_with_ci(hyps, refs)
        return b, lo, hi, hyps, refs

    ck_best = os.path.join("checkpoints", f"{args.exp_name}-best.pth")
    ck_last = os.path.join("checkpoints", f"{args.exp_name}-last.pth")

    def final_test(path):
        """S2TT trên FLEURS test (giọng thật), cùng câu với benchmark (eval_benchmark lấy 50 câu đầu, cắt 40 s):
        adapter -> NLLB  vs  PhoWhisper-small chép lời (+ITN) -> NLLB (đường văn bản cùng cỡ encoder)."""
        sd = torch.load(path, map_location=device, weights_only=False)
        adapter.load_state_dict(sd["adapter"])
        print(f"\n📏 FLEURS test — {args.test_n} câu — adapter {path} (epoch/bước {sd.get('step')})")
        items = load_fixed("test", args.test_n, 40.0)
        b_ad, lo, hi, hyps, refs = eval_set(items, beams=4)
        proc = WhisperProcessor.from_pretrained(mc["whisper_model"])
        asr = WhisperForConditionalGeneration.from_pretrained(mc["whisper_model"]).to(device=device, dtype=dtype).eval()
        vi_hyp = []
        for w, _, _ in items:
            fx = proc.feature_extractor(w.numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                ids = asr.generate(fx, max_new_tokens=128, language="vi", task="transcribe")
            vi_hyp.append(vi_itn(proc.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()))
        txt = []
        for i in range(0, len(vi_hyp), 8):
            txt += nllb.translate_text([v or "." for v in vi_hyp[i:i + 8]])
        b_tx, lo2, hi2 = bleu_with_ci(txt, refs)
        print("=" * 75)
        print(f"   Adapter -> NLLB              : S2TT-BLEU {b_ad:.2f} [95% CI {lo:.1f}–{hi:.1f}]")
        print(f"   PhoWhisper chép lời -> NLLB  : S2TT-BLEU {b_tx:.2f} [95% CI {lo2:.1f}–{hi2:.1f}]  (benchmark 06/12: 19.73)")
        print("=" * 75)
        for k in range(3):
            print(f"   • ref : {refs[k][:90]}\n     ad  : {hyps[k][:90]}\n     text: {txt[k][:90]}")
        os.makedirs("outputs/adapter", exist_ok=True)
        import json
        with open(f"outputs/adapter/{args.exp_name}_test.json", "w", encoding="utf-8") as f:
            json.dump({"adapter_bleu": b_ad, "adapter_ci": [lo, hi], "text_bleu": b_tx, "text_ci": [lo2, hi2],
                       "samples": [{"ref": r, "adapter": h, "text": t, "asr_vi": v}
                                   for r, h, t, v in zip(refs, hyps, txt, vi_hyp)]}, f, ensure_ascii=False, indent=1)
        print(f"📁 outputs/adapter/{args.exp_name}_test.json")

    if args.eval_only:
        final_test(args.ckpt or ck_best)
        return

    val = load_fixed("validation", int(tc.get("val_n", 64)), max_sec)
    print(f"✓ Tập val cố định: {len(val)} câu FLEURS validation (giọng thật)")

    data = AdapterData(cfg.get("data", {}), max_sec)
    target = tc.get("target", "mt")
    params = list(adapter.parameters()) + [blank]
    opt = torch.optim.AdamW(params, lr=float(tc["learning_rate"]), weight_decay=float(tc.get("weight_decay", 0.01)),
                            betas=(0.9, 0.98))
    total, warm = int(tc["steps"]), int(tc.get("warmup_steps", 500))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.05, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    step, best, hist = 0, -1.0, []
    init_from = tc.get("init_from")
    if init_from and not args.resume:
        if os.path.exists(init_from):
            sd0 = torch.load(init_from, map_location=device, weights_only=False)
            adapter.load_state_dict(sd0["adapter"])
            blank.data.copy_(sd0["blank"].to(device))
            print(f"🔁 Khởi tạo adapter từ {init_from} (bước {sd0.get('step')}, val {sd0.get('best')})")
        else:
            print(f"ℹ️ Không thấy {init_from} -> adapter khởi tạo ngẫu nhiên")
    if args.resume and os.path.exists(ck_last):
        sd = torch.load(ck_last, map_location=device, weights_only=False)
        adapter.load_state_dict(sd["adapter"])
        blank.data.copy_(sd["blank"].to(device))
        opt.load_state_dict(sd["opt"])
        step, best, hist = sd["step"], sd.get("best", -1.0), sd.get("hist", [])
        for _ in range(step):
            sched.step()
        print(f"⚡ Nối tiếp từ bước {step} (best val BLEU {best:.2f})")

    bs, acc = int(tc.get("batch_size", 8)), int(tc.get("grad_accum", 2))
    w_ctc = float(tc.get("ctc_weight", 0.5))
    w_kd, kd_k = float(tc.get("kd_weight", 0.0)), int(tc.get("kd_topk", 64))
    n_tmask, tmask_frac = int(tc.get("time_masks", 0)), float(tc.get("time_mask_frac", 0.1))
    if w_kd > 0 or n_tmask > 0:
        print(f"🎓 Chưng cất: KD ×{w_kd} (top-{kd_k} của NLLB đọc chữ Việt) | che thời gian {n_tmask} đoạn ≤{tmask_frac:.0%}")
    log_every, eval_every = int(tc.get("log_every", 20)), int(tc.get("eval_every", 500))
    print(f"[Training] {total} bước × batch {bs}×{acc} | LR {tc['learning_rate']} | đo val BLEU mỗi {eval_every} bước")
    adapter.train()
    mt_cache = {}                                                 # lời chép Việt -> câu Anh NLLB (target 'mt')
    t0, run_ce, run_ctc, run_kd, n_run = time.time(), 0.0, 0.0, 0.0, 0
    while step < total:
        opt.zero_grad(set_to_none=True)
        for _ in range(acc):
            items = data.batch(bs)
            waves = [w for w, _, _ in items]
            vi = [v for _, v, _ in items]
            en = [e for _, _, e in items]
            # Câu Anh đích: 'mt' = NLLB dịch lời chép ĐÚNG (chưng cất chuỗi); mẫu ASR không có câu Anh -> luôn dùng mt
            need = [v for v, e in zip(vi, en) if target == "mt" or e is None]
            miss = [v for v in dict.fromkeys(need) if v not in mt_cache]
            if miss:
                mt_cache.update(zip(miss, nllb.translate_text(miss, num_beams=1)))
            en = [mt_cache[v] if (target == "mt" or e is None) else e for v, e in zip(vi, en)]
            lat, ll = encode(waves)
            if n_tmask > 0:
                lat = time_mask(lat, ll, n_tmask, tmask_frac)
            lab = nllb.labels(en)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                x, lens = adapter(lat, ll)
                emb, att = nllb.build_inputs(x.to(dtype), lens)
                out = nllb.mt(inputs_embeds=emb, attention_mask=att, labels=lab)
                ce = out.loss.float()
            loss = ce
            kd = None
            if w_kd > 0:
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                    tids, tatt = nllb.text_inputs(vi)                      # "thầy": NLLB đọc CHỮ Việt đúng
                    t_logits = nllb.mt(input_ids=tids, attention_mask=tatt, labels=lab).logits
                kd = kd_topk_loss(out.logits, t_logits, lab, k=kd_k)
                loss = loss + w_kd * kd
                del t_logits
            ctc = None
            if w_ctc > 0:
                ctc = ctc_to_embeddings(x, lens, nllb, vi, blank, ctc_scale)
                if ctc is not None:
                    loss = loss + w_ctc * ctc
            (loss / acc).backward()
            run_ce += float(ce)
            run_ctc += float(ctc) if ctc is not None else 0.0
            run_kd += float(kd) if kd is not None else 0.0
            n_run += 1
        torch.nn.utils.clip_grad_norm_(params, float(tc.get("max_grad_norm", 1.0)))
        opt.step()
        sched.step()
        step += 1
        if step % log_every == 0:
            print(f"   [Bước {step:05d}] CE {run_ce / n_run:.3f} | KD {run_kd / n_run:.3f} | CTC {run_ctc / n_run:.3f} "
                  f"| LR {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s | dữ liệu FLEURS {data.n_f} / cv27 {data.n_c} "
                  f"/ ASR {data.n_a}", flush=True)
            run_ce = run_ctc = run_kd = 0.0
            n_run = 0
        if step % eval_every == 0 or step == total:
            b, lo, hi, hyps, refs = eval_set(val, beams=1)
            hist.append({"step": step, "val_bleu": b})
            print(f"   🎧 Val S2TT-BLEU (adapter -> NLLB, greedy): {b:.2f} [95% CI {lo:.1f}–{hi:.1f}] | best trước {best:.2f}")
            for h, r in list(zip(hyps, refs))[:2]:
                print(f"      • ref : {r[:80]}\n        pred: {h[:80]}")
            state = {"adapter": adapter.state_dict(), "blank": blank.detach().cpu(), "opt": opt.state_dict(),
                     "step": step, "best": max(best, b), "hist": hist, "config": cfg}
            torch.save(state, ck_last)
            files = [ck_last]
            if b > best:
                best = b
                torch.save(state, ck_best)
                files.append(ck_best)
                print(f"   ⭐ Best mới (val BLEU {b:.2f})")
            sync_to_drive(files, args.exp_name, enabled=bool(tc.get("sync_drive", True)))
    print(f"✓ Xong {total} bước | best val S2TT-BLEU {best:.2f}")
    if os.path.exists(ck_best):
        final_test(ck_best)


if __name__ == "__main__":
    main()

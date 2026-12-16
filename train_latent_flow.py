# -*- coding: utf-8 -*-
"""
DỊCH BẰNG FLOW MATCHING TRONG KHÔNG GIAN VECTOR NGHĨA (16/12/2026) — thử nghiệm có điểm dừng.

  audio Việt -> PhoWhisper ENCODER (đóng băng) -> LatentFlow (TỰ TRAIN) -> chuỗi vector nghĩa câu ANH -> token tiếng Anh

KHÁC adapter: adapter chỉ đổi audio Việt thành embedding tiếng VIỆT, còn NLLB dịch. Ở đây chính LatentFlow học dịch;
NLLB chỉ (1) định nghĩa không gian vector đích = đầu ra encoder NLLB khi đọc câu ANH, (2) cho bảng embedding token,
(3) dịch lời chép của dữ liệu ASR Việt để có nhãn câu Anh. Lúc suy luận KHÔNG dùng NLLB để dịch.

Theo ý tưởng ELF-S2T (arXiv 2606.10368), viết lại gọn cho Việt -> Anh. Khác ELF-S2T: không gian NLLB thay T5, train từ đầu
(ELF-S2T khởi tạo từ mô hình văn bản pretrain), thêm điều kiện chữ Việt lúc train.

Công thức (x0 = vector nghĩa thật đã chuẩn hóa, eps ~ N(0, I), t: 0 = nhiễu, 1 = sạch):
  z_t = t·x0 + (1 − t)·eps ;  mạng đoán x0_hat = f(z_t, t, điều kiện) ;  vận tốc v_hat = (x0_hat − z_t) / (1 − t)
  L_flow = || v_hat − (x0 − eps) ||² = || x0_hat − x0 ||² / (1 − t)²          (nửa batch)
  L_tok  = cross-entropy token Anh, đọc từ lam·x0 + (1 − lam)·eps             (nửa batch còn lại, cùng mạng, "chế độ" khác)
Suy luận: z_0 = nhiễu -> Euler K bước (classifier-free guidance w) -> x0_hat -> đọc token một lượt, cắt ở </s> đầu tiên.

Điểm dừng:
  1. --check-latent : vector nghĩa + nhiễu -> giải mã lại có ra đúng câu không (không cần train)
  2. --overfit 2000 : học thuộc 16 câu
  3. train đủ       : S2TT-BLEU 350 câu FLEURS test; mốc adapter 18.28, đường chữ Việt 24.24

Chạy: bash run.sh start latent_flow --fresh   |   chỉ đo test: python train_latent_flow.py --eval-only
"""
import argparse
import copy
import json
import math
import os
import queue
import random
import sys
import threading
import time

import train_bridge as tb                     # nạp kèm In-Memory Mock Torchaudio Shim (BẮT BUỘC trên Molab)

_ = tb.apply_torchaudio_mock_if_needed()

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from train_adapter import FrozenNLLB, ViASRStream, WHISPER_HOP, pad_audio, time_mask
from train_bridge import RealStreamingSpeechPipeline, bleu_with_ci
from train_utils import HFEnViSpeechPipeline, sync_to_drive

FLOW, DECODE = 0, 1                           # "chế độ" của mạng
AUDIO, TEXT = 0, 1                            # loại điều kiện


# ==============================================================================
# 1. MẠNG
# ==============================================================================
class Block(nn.Module):
    """Transformer pre-norm hai chiều, chuẩn hóa query/key cho ổn định."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.drop = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.qn, self.kn = nn.LayerNorm(d // heads), nn.LayerNorm(d // heads)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        B, S, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, S, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q).to(v.dtype), self.kn(k).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(B, S, D)), self.drop, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)


def sinusoid(t, d):
    """t [B] trong [0, 1] -> [B, d]."""
    f = torch.exp(-math.log(10000.0) * torch.arange(d // 2, device=t.device).float() / (d // 2))
    a = 1000.0 * t.float().view(-1, 1) * f
    return torch.cat([a.sin(), a.cos()], dim=-1)


class LatentFlow(nn.Module):
    """[thời gian, chế độ] + điều kiện (audio hoặc chữ Việt) + L vector nhiễu -> L vector nghĩa sạch / L token."""

    def __init__(self, audio_dim, lat_dim, d=768, layers=12, heads=12, dropout=0.1, max_len=96, max_audio=400,
                 max_text=160):
        super().__init__()
        self.lat_dim, self.max_len, self.max_audio, self.max_text = lat_dim, max_len, max_audio, max_text
        self.audio_in = nn.Sequential(nn.Conv1d(audio_dim, d, 3, stride=2, padding=1), nn.GELU(),
                                      nn.Conv1d(d, d, 3, stride=2, padding=1))      # 50 Hz -> 12.5 Hz
        self.audio_norm = nn.LayerNorm(d)
        self.text_in = nn.Sequential(nn.LayerNorm(lat_dim), nn.Linear(lat_dim, d))
        self.lat_in = nn.Linear(2 * lat_dim, d)                                   # [z_t ; x0_hat của bước trước]
        self.pos_lat = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.pos_aud = nn.Parameter(torch.randn(1, max_audio, d) * 0.02)
        self.pos_txt = nn.Parameter(torch.randn(1, max_text, d) * 0.02)
        self.kind = nn.Embedding(2, d)
        self.mode = nn.Embedding(2, d)
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.to_lat = nn.Linear(d, lat_dim)
        self.to_key = nn.Linear(d, lat_dim)
        self.key_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        nn.init.zeros_(self.to_lat.weight)
        nn.init.zeros_(self.to_lat.bias)
        self.d = d

    def encode_audio(self, lat, lens):
        """Đặc trưng PhoWhisper [B, T, C] -> (điều kiện [B, T/4, d], mask True = có thật)."""
        x = self.audio_in(lat.transpose(1, 2)).transpose(1, 2)[:, :self.max_audio]
        n = torch.tensor([min(x.shape[1], (int(l) + 3) // 4) for l in lens], device=x.device)
        x = self.audio_norm(x) + self.pos_aud[:, :x.shape[1]] + self.kind.weight[AUDIO]
        return x, torch.arange(x.shape[1], device=x.device).view(1, -1) < n.view(-1, 1)

    def encode_text(self, emb, att):
        """Embedding TĨNH của token Việt (chưa qua encoder NLLB, tức chưa có kiến thức dịch) -> điều kiện."""
        emb, att = emb[:, :self.max_text], att[:, :self.max_text]
        x = self.text_in(emb.float()) + self.pos_txt[:, :emb.shape[1]] + self.kind.weight[TEXT]
        return x, att.bool()

    def forward(self, z, xsc, t, mode, cond, cmask):
        """z, xsc [B, L, C]; t [B]; mode [B]; cond [B, S, d]; cmask [B, S] -> vector ẩn [B, L, d]."""
        te = self.time(sinusoid(t, self.d))
        me = self.mode(mode)
        x = self.lat_in(torch.cat([z, xsc], -1)) + self.pos_lat[:, :z.shape[1]] + (te + me).unsqueeze(1)
        h = torch.cat([te.unsqueeze(1), me.unsqueeze(1), cond.to(x.dtype), x], dim=1)
        ones = torch.ones(z.shape[0], 1, dtype=torch.bool, device=z.device)
        m = torch.cat([ones, ones, cmask, ones.expand(-1, z.shape[1])], dim=1)[:, None, None, :]
        for b in self.blocks:
            h = b(h, m)
        return self.norm(h[:, -z.shape[1]:])

    def logits(self, h, emb_table):
        """Độ giống cosine giữa vector ẩn và bảng embedding token NLLB (đóng băng) × hệ số học được."""
        return (F.normalize(self.to_key(h).float(), dim=-1) @ emb_table.t()) * self.key_scale.exp().clamp(max=100.0)


# ==============================================================================
# 2. KHÔNG GIAN VECTOR NGHĨA (encoder NLLB đọc câu ANH)
# ==============================================================================
class EnglishLatent:
    def __init__(self, nllb, max_len):
        self.nllb, self.L, self.mu, self.sd = nllb, int(max_len), None, None
        self.table = F.normalize(nllb.mt.get_input_embeddings().weight.detach().float(), dim=-1)

    def token_ids(self, text):
        return self.nllb.tok(str(text), add_special_tokens=False).input_ids + [self.nllb.eos_id]

    def fits(self, text):
        return len(self.token_ids(text)) <= self.L

    @torch.no_grad()
    def raw(self, texts):
        """-> (trạng thái encoder bỏ vị trí mã ngôn ngữ [B, n, C], mask [B, n], ids [B, n])."""
        seqs = [self.token_ids(t) for t in texts]
        n = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), n + 1), self.nllb.pad_id, dtype=torch.long)
        ids[:, 0] = self.nllb.tgt_id
        for i, q in enumerate(seqs):
            ids[i, 1:len(q) + 1] = torch.tensor(q)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            att[i, :len(q) + 1] = 1
        ids, att = ids.to(self.nllb.device), att.to(self.nllb.device)
        h = self.nllb.mt.get_encoder()(input_ids=ids, attention_mask=att).last_hidden_state
        return h[:, 1:].float(), att[:, 1:].bool(), ids[:, 1:]

    def fit_stats(self, texts, bs=64):
        xs = []
        for i in range(0, len(texts), bs):
            h, m, _ = self.raw(texts[i:i + bs])
            xs.append(h[m].cpu())
        x = torch.cat(xs)
        self.mu, self.sd = x.mean(0).to(self.nllb.device), x.std(0).clamp(min=1e-4).to(self.nllb.device)
        print(f"📐 Chuẩn hóa vector nghĩa: {x.shape[0]} token từ {len(texts)} câu Anh, {x.shape[1]} chiều")

    def target(self, texts):
        """-> x0 [B, L, C] (phần đệm = 0), real [B, L] True = token thật kể cả </s>, ids [B, L] (phần đệm = </s>)."""
        h, m, ids = self.raw(texts)
        B, n, C = h.shape
        x0, real = h.new_zeros(B, self.L, C), torch.zeros(B, self.L, dtype=torch.bool, device=h.device)
        full = torch.full((B, self.L), self.nllb.eos_id, dtype=torch.long, device=h.device)
        x0[:, :n] = (h - self.mu) / self.sd * m.unsqueeze(-1)
        real[:, :n] = m
        full[:, :n] = torch.where(m, ids, full[:, :n])
        return x0, real, full

    @torch.no_grad()
    def nllb_decode(self, x, n_valid):
        """Đọc vector nghĩa bằng decoder NLLB (Anh -> Anh). Chỉ để CHẨN ĐOÁN, không phải đường chính."""
        from transformers.modeling_outputs import BaseModelOutput
        att = (torch.arange(x.shape[1], device=x.device).view(1, -1) < n_valid.view(-1, 1)).long()
        h = (x.float() * self.sd + self.mu).to(self.nllb.dtype)
        out = self.nllb.mt.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h), attention_mask=att,
                                    forced_bos_token_id=self.nllb.tgt_id, num_beams=1, max_new_tokens=self.L + 10)
        return [s.strip() for s in self.nllb.tok.batch_decode(out, skip_special_tokens=True)]


# ==============================================================================
# 3. LOSS + LẤY MẪU
# ==============================================================================
def losses(model, space, texts, cond, cmask, cfg_drop=0.1, self_cond=0.5, pad_w=0.1, t_min=0.1):
    """Nửa batch học khử nhiễu (L_flow), nửa batch học đọc token (L_tok). -> (L_flow, L_tok, % token đúng)."""
    x0, real, ids = space.target(texts)
    B, dev = x0.shape[0], x0.device
    n_dec = B // 2
    mode = torch.full((B,), FLOW, dtype=torch.long, device=dev)
    mode[:n_dec] = DECODE
    t = torch.rand(B, device=dev)
    # Đọc token: mức tín hiệu ngẫu nhiên, 25% hoàn toàn sạch (gần giống lúc suy luận)
    lam = torch.sigmoid(torch.randn(B, device=dev) * 1.5)
    lam = torch.where(torch.rand(B, device=dev) < 0.25, torch.ones_like(lam), lam)
    t = torch.where(mode == DECODE, lam, t)
    tt = t.view(-1, 1, 1)
    z = tt * x0 + (1 - tt) * torch.randn_like(x0)
    cm = cmask & (torch.rand(B, 1, device=dev) >= cfg_drop)            # bỏ điều kiện ngẫu nhiên (cho guidance)
    xsc = torch.zeros_like(x0)
    if n_dec < B and random.random() < self_cond:                     # tự điều kiện: cho xem dự đoán bước trước
        with torch.no_grad():
            prev = model.to_lat(model(z, xsc, t, mode, cond, cm)).float()
        xsc = torch.where((mode == FLOW).view(-1, 1, 1), prev, xsc)
    h = model(z, xsc, t, mode, cond, cm)
    # --- khử nhiễu ---
    xh, f = model.to_lat(h[n_dec:]).float(), slice(n_dec, B)
    w = (real[f].float() + pad_w * (~real[f]).float()) / (1 - t[f]).clamp(min=t_min).pow(2).view(-1, 1)
    l_flow = ((xh - x0[f]).pow(2).mean(-1) * w).sum() / (real[f].float() + pad_w * (~real[f]).float()).sum()
    # --- đọc token: token thật + 2 vị trí đệm ngay sau </s> ---
    if n_dec == 0:
        return l_flow, l_flow * 0.0, 0.0
    n = real[:n_dec].sum(1, keepdim=True)
    sel = torch.arange(x0.shape[1], device=dev).view(1, -1) < n + 2
    lg = model.logits(h[:n_dec][sel], space.table)
    tgt = ids[:n_dec][sel]
    return l_flow, F.cross_entropy(lg, tgt), float((lg.argmax(-1) == tgt).float().mean())


@torch.no_grad()
def translate(model, space, cond, cmask, steps=32, guidance=2.0, seed=0, also_nllb=False):
    """Điều kiện -> câu Anh. Trả (danh sách câu, danh sách câu đọc bằng decoder NLLB hoặc None)."""
    B, dev = cond.shape[0], cond.device
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(B, space.L, model.lat_dim, device=dev, generator=g)
    xsc = torch.zeros_like(z)
    use_g = guidance != 1.0
    c2 = torch.cat([cond, cond]) if use_g else cond
    m2 = torch.cat([cmask, torch.zeros_like(cmask)]) if use_g else cmask

    def run(z_, xsc_, t_, mode_):
        k = 2 if use_g else 1
        return model(z_.repeat(k, 1, 1), xsc_.repeat(k, 1, 1), torch.full((k * B,), t_, device=dev),
                     torch.full((k * B,), mode_, dtype=torch.long, device=dev), c2, m2)

    def guide(o):
        if not use_g:
            return o
        a, b = o.chunk(2)
        return b + guidance * (a - b)

    for i in range(steps):
        t = i / steps
        xh = guide(model.to_lat(run(z, xsc, t, FLOW)).float())
        z = z + (xh - z) / (1 - t) / steps                              # bước cuối: z = xh
        xsc = xh
    h = guide(run(z, torch.zeros_like(z), 1.0, DECODE).float())
    out, n_valid = [], []
    for b in range(B):
        ids = model.logits(h[b], space.table).argmax(-1).tolist()
        n = ids.index(space.nllb.eos_id) if space.nllb.eos_id in ids else len(ids)
        out.append(space.nllb.tok.decode(ids[:n], skip_special_tokens=True).strip())
        n_valid.append(min(n + 1, space.L))
    alt = space.nllb_decode(z, torch.tensor(n_valid, device=dev)) if also_nllb else None
    return out, alt


# ==============================================================================
# 4. DỮ LIỆU
# ==============================================================================
def raw_text(item):
    """FLEURS: ưu tiên bản có hoa/dấu câu (cùng kiểu với cv27 và đầu ra NLLB)."""
    return (item.get("raw_transcription") or item.get("transcription") or "").strip()


class LatentData:
    """Trộn cv27 (audio Việt TỔNG HỢP + câu Anh thật) | ASR Việt (giọng THẬT, câu Anh = NLLB dịch lời chép) |
    FLEURS train (giọng THẬT + câu Anh thật). Gom batch ở luồng nền."""

    def __init__(self, cfg, max_sec, batch_size, seed=0):
        self.max_sec, self.rng = float(max_sec), random.Random(seed)
        # max_pairs BẮT BUỘC: mặc định của RealStreamingSpeechPipeline chỉ lấy 600 cặp train
        self.fl = RealStreamingSpeechPipeline(split="train", max_sec=max_sec, max_pairs=int(cfg.get("fleurs_pairs", 20000)))
        self.pairs = list(self.fl._parallel_pairs)
        self.fl_i = len(self.pairs)
        wc, wa = float(cfg.get("cv27_weight", 0.7)), float(cfg.get("asr_weight", 0.25))
        shards, workers = int(cfg.get("cv27_shards", 20)), int(cfg.get("cv27_workers", 4))
        self.cv = []
        if wc > 0:
            per = max(1, shards // workers)
            self.cv = [HFEnViSpeechPipeline(source="cv27", shards=per, shard_start=k * per, max_sec=max_sec, audio_lang="vi",
                                            shuffle_buffer=500, prefetch=128, seed=seed + k, name=f"cv27-vi[{k * per}–{k * per + per - 1}]")
                       for k in range(max(1, shards // per))]
        self.asr = [ViASRStream(r, max_sec=max_sec) for r in (cfg.get("asr_sources") or [])] if wa > 0 else []
        self.w = [wc if self.cv else 0.0, wa if self.asr else 0.0, float(cfg.get("fleurs_weight", 0.05))]
        self.n = [0, 0, 0]
        self.q = queue.Queue(maxsize=4)
        threading.Thread(target=self._worker, args=(batch_size,), daemon=True).start()

    def fleurs(self):
        while True:
            if self.fl_i >= len(self.pairs):
                self.rng.shuffle(self.pairs)
                self.fl_i = 0
            s, t = self.pairs[self.fl_i]
            self.fl_i += 1
            try:
                w = self.fl._extract_audio_tensor(s["audio"], truncate=False)
            except Exception:
                continue
            if w.shape[-1] <= int(16000 * self.max_sec):
                return w, raw_text(s), raw_text(t)

    def one(self):
        k = self.rng.choices([0, 1, 2], weights=self.w)[0]
        self.n[k] += 1
        if k == 0:
            w, _, en, vi = self.rng.choice(self.cv).next_pair()
            return w, vi, en
        if k == 1:
            w, vi = self.rng.choice(self.asr).next()
            return w, vi, None
        return self.fleurs()

    def _worker(self, bs):
        while True:
            try:
                self.q.put([self.one() for _ in range(bs)])
            except Exception as e:
                self.q.put(e)
                return

    def batch(self):
        b = self.q.get(timeout=1200)
        if isinstance(b, Exception):
            raise RuntimeError(f"Luồng dữ liệu dừng: {b!r}")
        return b


def fleurs_fixed(split, n, max_sec):
    """n câu đầu của split, đúng thứ tự benchmark (eval_benchmark). -> [(audio, câu Việt, câu Anh tham chiếu)]."""
    pipe = RealStreamingSpeechPipeline(split=split, max_sec=max_sec, src_lang="vi_vn", tgt_lang="en_us")
    out = []
    for _ in range(min(n, len(pipe._parallel_pairs))):
        a, _, en, vi = pipe.fetch_batch(batch_size=1, return_text=True)
        out.append((a[0, :pipe.last_src_lengths[0]], vi[0], en[0]))
    if len(out) < n:
        print(f"⚠️ Chỉ có {len(out)}/{n} câu {split}")
    return out


# ==============================================================================
# 5. MAIN
# ==============================================================================
def check_latent(space, texts):
    """Điểm dừng 1: nhiễu dần vector nghĩa rồi đọc lại bằng decoder NLLB (Anh -> Anh). Không cần train."""
    print("\n🔎 ĐIỂM DỪNG 1 — vector nghĩa câu Anh + nhiễu -> đọc lại câu (64 câu FLEURS)")
    x0, real, _ = space.target(texts)
    n, res = real.sum(1), {}
    g = torch.Generator(device=x0.device).manual_seed(0)
    for t in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        z = t * x0 + (1 - t) * torch.randn(x0.shape, device=x0.device, generator=g)
        hyp = space.nllb_decode(z / math.sqrt(t * t + (1 - t) ** 2), n)
        res[t] = bleu_with_ci(hyp, texts)[0]
        print(f"   tín hiệu {t:.1f} / nhiễu {1 - t:.1f}: BLEU đọc lại {res[t]:6.2f} | {hyp[0][:80]}")
    ok = res[1.0] >= 80 and res[0.8] >= 60
    print(f"{'✅ ĐẠT' if ok else '❌ CHƯA ĐẠT'} (cần: sạch ≥ 80 và tín hiệu 0.8 ≥ 60)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/latent_flow.yaml")
    ap.add_argument("--exp-name", default="latent_flow")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-latent", action="store_true", help="Điểm dừng 1 (không train)")
    ap.add_argument("--overfit", type=int, default=0, help="Điểm dừng 2: số bước học thuộc 16 câu FLEURS train")
    ap.add_argument("--eval-only", action="store_true", help="Chỉ đo FLEURS test với -best (hoặc --ckpt)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--test-n", type=int, default=350)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mc, tc, sc, dc = cfg["model"], cfg["training"], cfg["sampling"], cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(int(tc.get("seed", 0)))
    random.seed(int(tc.get("seed", 0)))
    os.makedirs("checkpoints", exist_ok=True)
    print("=" * 75)
    print(f"🌊 DỊCH BẰNG FLOW MATCHING [{args.exp_name}] audio Việt -> vector nghĩa Anh -> chữ Anh (chưa nối Bridge)")
    print(f"   • Device {device} | encoder nghe {mc['whisper_model']} | không gian vector {mc['nllb_model']} (đều đóng băng)")
    print("=" * 75)

    nllb = FrozenNLLB(mc["nllb_model"], device, dtype)
    space = EnglishLatent(nllb, mc.get("max_len", 96))
    amp = lambda: torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda")
    ck_best = os.path.join("checkpoints", f"{args.exp_name}-best.pth")
    ck_last = os.path.join("checkpoints", f"{args.exp_name}-last.pth")

    if args.check_latent:
        pipe = RealStreamingSpeechPipeline(split="train", max_pairs=20000)
        texts = [t for t in dict.fromkeys(raw_text(p[1]) for p in pipe._parallel_pairs) if t and space.fits(t)]
        space.fit_stats(texts[64:])
        check_latent(space, texts[:64])
        return

    from transformers import WhisperFeatureExtractor, WhisperModel
    feat = WhisperFeatureExtractor.from_pretrained(mc["whisper_model"])
    wenc = WhisperModel.from_pretrained(mc["whisper_model"]).encoder.eval().to(device=device, dtype=dtype)
    for p in wenc.parameters():
        p.requires_grad = False
    model = LatentFlow(int(wenc.config.d_model), nllb.d, d=int(mc["dim"]), layers=int(mc["layers"]), heads=int(mc["heads"]),
                       dropout=0.0 if args.overfit else float(mc.get("dropout", 0.1)), max_len=space.L).to(device)
    print(f"ℹ️ LatentFlow: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M tham số (train)")

    @torch.no_grad()
    def whisper_encode(waves):
        audio, n = pad_audio(waves)
        f = feat(list(audio.numpy()), sampling_rate=16000, return_tensors="pt", device=str(device)).input_features
        h = wenc(f.to(device=device, dtype=dtype)).last_hidden_state
        ln = [max(4, min(1500, (x + WHISPER_HOP - 1) // WHISPER_HOP)) for x in n]
        return h[:, :max(ln)].float(), ln

    def text_cond(net, vi):
        ids, att = nllb.text_inputs(vi)
        return net.encode_text(nllb.embed(ids), att)

    steps, gw = int(sc.get("steps", 32)), float(sc.get("guidance", 2.0))

    def eval_set(net, items, kind=AUDIO, also_nllb=False, bs=32):
        was = net.training
        net.eval()
        hyp, alt = [], []
        with torch.no_grad(), amp():
            for i in range(0, len(items), bs):
                part = items[i:i + bs]
                c, m = net.encode_audio(*whisper_encode([w for w, _, _ in part])) if kind == AUDIO \
                    else text_cond(net, [v for _, v, _ in part])
                h, a = translate(net, space, c, m, steps=steps, guidance=gw, seed=i, also_nllb=also_nllb)
                hyp += h
                alt += a or []
        net.train(was)
        return hyp, alt

    def final_test(path):
        sd = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"])
        space.mu, space.sd = sd["mu"].to(device), sd["sd"].to(device)
        items = fleurs_fixed("test", args.test_n, 40.0)
        refs = [e for _, _, e in items]
        print(f"\n📏 ĐIỂM DỪNG 3 — FLEURS test {len(items)} câu — {path} (bước {sd.get('step')})")
        ha, alt = eval_set(model, items, AUDIO, also_nllb=True)
        ht, _ = eval_set(model, items, TEXT)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        from rescore_s2st import bleu_from, make_normalizers, sent_stats
        norms = make_normalizers("openai/whisper-large-v3")
        out = {"step": sd.get("step"), "n": len(items)}
        print("=" * 75)
        for name, h in (("audio Việt -> flow -> chữ Anh (KẾT QUẢ CHÍNH)", ha),
                        ("audio Việt -> flow -> decoder NLLB (chẩn đoán)", alt),
                        ("chữ Việt ĐÚNG -> flow -> chữ Anh (chẩn đoán)", ht)):
            b = {k: bleu_from([sum(c) for c in zip(*[sent_stats(nf(x), nf(r)) for x, r in zip(h, refs)])])
                 for k, nf in norms.items()}
            _, lo, hi = bleu_with_ci(h, refs)
            out[name] = b
            print(f"   {name:48s}: S2TT {b.get('whisper', float('nan')):5.2f} | cách cũ {b['cu']:5.2f} [95% CI {lo:.1f}–{hi:.1f}]")
        print("   Mốc cùng 350 câu (chuẩn hóa Whisper): adapter + NLLB 18.28 | PhoWhisper-small + NLLB 24.24")
        print("=" * 75)
        for k in range(min(5, len(refs))):
            print(f"   • ref : {refs[k][:100]}\n     flow: {ha[k][:100]}")
        os.makedirs("outputs/latent_flow", exist_ok=True)
        out["samples"] = [{"vi": v, "ref": r, "flow": h, "flow_nllb": a, "text_flow": t}
                          for (_, v, r), h, a, t in zip(items, ha, alt, ht)]
        p = f"outputs/latent_flow/{args.exp_name}_test.json"
        json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"📁 {p}")

    if args.eval_only:
        final_test(args.ckpt or ck_best)
        return

    bs, total, warm = int(tc["batch_size"]), int(args.overfit or tc["steps"]), int(tc.get("warmup_steps", 1000))
    if args.overfit:
        warm = min(warm, 100)
        pipe = RealStreamingSpeechPipeline(split="train", max_sec=30.0, max_pairs=200)
        fixed, seen = [], set()
        for s, t in pipe._parallel_pairs:
            if raw_text(t) not in seen and space.fits(raw_text(t)):
                seen.add(raw_text(t))
                fixed.append((pipe._extract_audio_tensor(s["audio"]), raw_text(s), raw_text(t)))
            if len(fixed) == 16:
                break
        space.fit_stats([e for _, _, e in fixed])
        val, data = fixed, None
        print("🔬 ĐIỂM DỪNG 2 — học thuộc 16 câu (chỉ điều kiện audio)")
    else:
        val = fleurs_fixed("validation", int(tc.get("val_n", 128)), 30.0)
        data = LatentData(dc, float(dc.get("max_audio_sec", 20.0)), bs, seed=int(tc.get("seed", 0)))
        print(f"✓ Val {len(val)} câu FLEURS | FLEURS train {len(data.pairs)} cặp | trộn cv27/ASR/FLEURS = {data.w}")

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["learning_rate"]), betas=(0.9, 0.95),
                            weight_decay=float(tc.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.05, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    step, best, hist = 0, -1.0, []
    if args.resume and os.path.exists(ck_last):
        sd = torch.load(ck_last, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"])
        ema.load_state_dict(sd["ema"])
        opt.load_state_dict(sd["opt"])
        sched.load_state_dict(sd["sched"])
        space.mu, space.sd = sd["mu"].to(device), sd["sd"].to(device)
        step, best, hist = sd["step"], sd["best"], sd["hist"]
        print(f"⚡ Nối tiếp từ bước {step} (best val BLEU {best:.2f})")
    elif not args.overfit:
        texts = [raw_text(p[1]) for p in data.pairs] + [e for _ in range(20) for _, _, e in data.batch() if e]
        space.fit_stats([t for t in dict.fromkeys(texts) if t and space.fits(t)])

    p_text, ema_d = float(tc.get("text_cond_prob", 0.3)), float(tc.get("ema", 0.9995))
    n_mask, mask_frac = int(tc.get("time_masks", 2)), float(tc.get("time_mask_frac", 0.1))
    w_tok, log_every = float(tc.get("token_weight", 1.0)), int(tc.get("log_every", 50))
    eval_every = max(1, total // 4) if args.overfit else int(tc.get("eval_every", 2000))
    mt_cache, run, n_run, n_drop, t0 = {}, [0.0, 0.0, 0.0], 0, 0, time.time()
    print(f"[Training] {total} bước × batch {bs} | LR {tc['learning_rate']} | đo val mỗi {eval_every} bước")
    model.train()
    while step < total:
        items = data.batch() if data else [fixed[i % len(fixed)] for i in range(bs)]
        miss = list(dict.fromkeys(v for _, v, e in items if not e and v not in mt_cache))
        if miss:
            mt_cache.update(zip(miss, nllb.translate_text(miss, num_beams=1)))
        items = [(w, v, e or mt_cache[v]) for w, v, e in items]
        keep = [it for it in items if it[2] and space.fits(it[2])]
        n_drop += len(items) - len(keep)
        if len(keep) < 2:
            continue
        vi, en = [v for _, v, _ in keep], [e for _, _, e in keep]
        use_text = data is not None and random.random() < p_text      # cả batch dùng chữ Việt hoặc cả batch dùng audio
        with amp():
            if use_text:
                cond, cm = text_cond(model, vi)
            else:
                lat, ln = whisper_encode([w for w, _, _ in keep])
                if data is not None and n_mask:
                    lat = time_mask(lat, ln, n_mask, mask_frac)
                cond, cm = model.encode_audio(lat, ln)
            lf, lt, acc = losses(model, space, en, cond, cm, cfg_drop=float(tc.get("cond_drop", 0.1)))
            loss = lf + w_tok * lt
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss không hữu hạn ở bước {step} (flow {float(lf)}, token {float(lt)})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        d = min(ema_d, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        run = [a + b for a, b in zip(run, (float(lf), float(lt), acc))]
        n_run += 1
        if step % log_every == 0:
            mix = f" | cv27/ASR/FLEURS {data.n[0]}/{data.n[1]}/{data.n[2]} (bỏ {n_drop} câu dài)" if data else ""
            print(f"   [Bước {step:06d}] flow {run[0] / n_run:.3f} | token CE {run[1] / n_run:.3f} (đúng {run[2] / n_run:.1%}) "
                  f"| LR {sched.get_last_lr()[0]:.2e} | {(time.time() - t0) / n_run:.2f} s/bước{mix}", flush=True)
            run, n_run, t0 = [0.0, 0.0, 0.0], 0, time.time()
        if step % eval_every == 0 or step == total:
            refs = [e for _, _, e in val]
            ha, _ = eval_set(ema, val, AUDIO)
            b, lo, hi = bleu_with_ci(ha, refs)
            msg = f"   🎧 Val S2TT-BLEU audio -> flow: {b:.2f} [95% CI {lo:.1f}–{hi:.1f}]"
            if not args.overfit:
                ht, _ = eval_set(ema, val, TEXT)
                msg += f" | chữ Việt -> flow: {bleu_with_ci(ht, refs)[0]:.2f}"
            print(msg + f" | best trước {best:.2f}")
            for h, r in list(zip(ha, refs))[:3]:
                print(f"      • ref : {r[:90]}\n        flow: {h[:90]}")
            hist.append({"step": step, "val_bleu": b})
            base = {"step": step, "config": cfg, "mu": space.mu.cpu(), "sd": space.sd.cpu(), "hist": hist}
            if b > best:
                best = b
                torch.save({**base, "best": best, "model": ema.state_dict()}, ck_best)
                print(f"   ⭐ Best mới (val BLEU {b:.2f})")
            torch.save({**base, "best": best, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict()}, ck_last)
            if not args.overfit:
                sync_to_drive([ck_best], args.exp_name, enabled=bool(tc.get("sync_drive", True)))
            t0, n_run, run = time.time(), 0, [0.0, 0.0, 0.0]
    if args.overfit:
        print(f"{'✅ ĐẠT' if best >= 90 else '❌ CHƯA ĐẠT'} ĐIỂM DỪNG 2: BLEU học thuộc {best:.2f} (cần ≥ 90)")
        return
    print(f"✓ Xong {total} bước | best val S2TT-BLEU {best:.2f}")
    final_test(ck_best)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==============================================================================
# TIỆN ÍCH DÙNG CHUNG CHO HUẤN LUYỆN STAGE 1 (train_cfm.py) VÀ STAGE 2 (train_bridge.py)
#   - Độ dài thật của từng câu trong batch đã đệm (latent Whisper, frame Mel)
#   - Mask + loss bỏ qua phần đệm (padding)
#   - Trích đặc trưng Whisper encoder cho batch
#   - ASR tiếng Anh + WER để đo chất lượng tái tạo
#   - Đồng bộ checkpoint lên Google Drive (không chặn tiến trình train)
# File này KHÔNG import torchaudio nên không cần Mock Shim.
# ==============================================================================
import math
import os
import time
import re
import shutil
import subprocess

import torch
import torch.nn.functional as F

WHISPER_SAMPLES_PER_FRAME = 320   # Whisper encoder: 16kHz, 50 frame/giây
MEL_HOP = 256                      # Mel 24kHz của Vocos: hop 256, center=True


# ------------------------------------------------------------------------------
# Độ dài & mask
# ------------------------------------------------------------------------------
def latent_lengths(n_samples_16k):
    """Số frame latent Whisper ứng với từng câu (n mẫu ở 16kHz)."""
    return [max(1, (int(n) + WHISPER_SAMPLES_PER_FRAME - 1) // WHISPER_SAMPLES_PER_FRAME) for n in n_samples_16k]


def mel_lengths(n_samples_16k):
    """Số frame Mel 24kHz (hop 256, center=True) ứng với từng câu (n mẫu ở 16kHz)."""
    out = []
    for n in n_samples_16k:
        n24 = int(round(int(n) * 24000.0 / 16000.0))
        out.append(n24 // MEL_HOP + 1)
    return out


def length_mask(lengths, max_len, device):
    """Mask [B, max_len]: 1 ở frame thật, 0 ở phần đệm."""
    lens = torch.as_tensor(lengths, device=device).view(-1, 1)
    ar = torch.arange(max_len, device=device).view(1, -1)
    return (ar < lens).float()


def masked_mse(pred, target, mask):
    """MSE chỉ tính trên frame thật. pred/target: [B, C, T]; mask: [B, T]."""
    pred, target = pred.float(), target.float()          # loss luôn tính ở fp32 (ổn định khi autocast bf16)
    if mask is None:
        return F.mse_loss(pred, target)
    m = mask.to(pred.dtype).unsqueeze(1)
    se = (pred - target).pow(2) * m
    return se.sum() / (m.sum() * pred.shape[1]).clamp(min=1.0)


def masked_l1(pred, target, mask):
    """L1 chỉ tính trên frame thật. pred/target: [B, C, T]; mask: [B, T]."""
    pred, target = pred.float(), target.float()
    if mask is None:
        return F.l1_loss(pred, target)
    m = mask.to(pred.dtype).unsqueeze(1)
    ae = (pred - target).abs() * m
    return ae.sum() / (m.sum() * pred.shape[1]).clamp(min=1.0)


# ------------------------------------------------------------------------------
# CFM DECODER DÙNG CHUNG CHO STAGE 1 + STAGE 2 (một định nghĩa duy nhất -> không thể lệch kiến trúc)
# ------------------------------------------------------------------------------
import torch.nn as nn


class MaskedGroupNorm(nn.GroupNorm):
    """GroupNorm chỉ tính mean/var trên frame thật (bỏ phần đệm) -> train (batch có đệm) và
    suy luận (1 câu, không đệm) cùng một phân phối. mask=None -> GroupNorm thường."""
    def forward(self, x, mask=None):
        if mask is None:
            return super().forward(x)
        B, C, T = x.shape
        g = self.num_groups
        xg = x.view(B, g, C // g, T)
        m = mask.to(x.dtype).view(B, 1, 1, T)
        n = (m.sum(dim=(2, 3), keepdim=True) * (C // g)).clamp(min=1.0)
        mean = (xg * m).sum(dim=(2, 3), keepdim=True) / n
        var = (((xg - mean) ** 2) * m).sum(dim=(2, 3), keepdim=True) / n
        xn = ((xg - mean) / torch.sqrt(var + self.eps)).view(B, C, T)
        if self.affine:
            xn = xn * self.weight.view(1, C, 1) + self.bias.view(1, C, 1)
        return xn


class ResidualBlock1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm = MaskedGroupNorm(8, channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x, mask=None):
        res = x
        x = self.conv1(x)
        x = self.norm(x, mask)
        x = self.act(x)
        if mask is not None:
            # Đưa phần đệm về 0 trước conv2 -> frame biên không "nhìn thấy" phần đệm (giống hệt chạy 1 câu)
            x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.conv2(x)
        out = x + res
        return out * mask.unsqueeze(1).to(out.dtype) if mask is not None else out


class CFMDecoderV1(nn.Module):
    """Decoder v1 (cũ, giữ lại để SO SÁNH): t chỉ là 1 kênh hằng số ở lớp đầu, conv k=3 không dilation
    (tầm nhìn ~±10 frame ≈ 0.1s), 4 khối, ~4.6M tham số."""
    def __init__(self, n_mels=100, cond_dim=512, spk_dim=192, hidden_dim=384, num_res_blocks=4, **_):
        super().__init__()
        self.n_mels = n_mels
        self.cond_dim = cond_dim
        self.spk_dim = spk_dim
        self.hidden_dim = hidden_dim
        self.config = {"arch": "v1", "n_mels": n_mels, "cond_dim": cond_dim, "spk_dim": spk_dim,
                       "hidden_dim": hidden_dim, "num_res_blocks": num_res_blocks}
        total_in_channels = n_mels + 1 + cond_dim + spk_dim
        self.in_proj = nn.Conv1d(total_in_channels, hidden_dim, kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList([ResidualBlock1D(hidden_dim) for _ in range(num_res_blocks)])
        self.out_proj = nn.Conv1d(hidden_dim, n_mels, kernel_size=3, padding=1)

    def forward(self, x_t, t, cond, spk_emb, mask=None):
        """mask [B, T] (1 = frame thật): phần đệm bị đưa về 0 sau mỗi lớp và không vào thống kê GroupNorm."""
        B, C, T = x_t.shape
        t_embed = t.view(B, 1, 1).expand(B, 1, T).to(x_t.dtype)
        spk_expand = spk_emb.unsqueeze(-1).expand(B, -1, T)
        net_in = torch.cat([x_t, t_embed, cond, spk_expand], dim=1)
        if mask is not None:
            net_in = net_in * mask.unsqueeze(1).to(net_in.dtype)
        h = self.in_proj(net_in)
        if mask is not None:
            h = h * mask.unsqueeze(1).to(h.dtype)
        for block in self.res_blocks:
            h = block(h, mask)
        return self.out_proj(h)


class SinusoidalTimeEmbedding(nn.Module):
    """t ∈ [0,1] -> vector sin/cos nhiều tần số (chuẩn của diffusion / flow-matching)."""
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        ang = (t.float() * 1000.0)[:, None] * freqs[None, :]
        return torch.cat([ang.sin(), ang.cos()], dim=-1)


class FiLMResBlock1D(nn.Module):
    """Khối residual v2:
       h += Conv1x1(c)                         (điều kiện nội dung c đưa vào TỪNG khối)
       x = DilatedConv(h) -> MaskedGroupNorm -> FiLM(t, speaker) -> GELU -> Conv -> + h
    FiLM: x * (1 + scale) + shift, scale/shift sinh từ embedding toàn cục (t + speaker)."""
    def __init__(self, channels, cond_dim, glob_dim, dilation=1):
        super().__init__()
        self.cond_in = nn.Conv1d(cond_dim, channels, kernel_size=1)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = MaskedGroupNorm(8, channels)
        self.film = nn.Linear(glob_dim, 2 * channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        # Khởi tạo 0 cho nhánh residual -> mỗi khối ban đầu là ánh xạ đồng nhất (train ổn định hơn)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, cond, glob, mask=None):
        m = mask.unsqueeze(1).to(h.dtype) if mask is not None else None
        x = h + self.cond_in(cond)
        if m is not None:
            x = x * m
        x = self.conv1(x)
        x = self.norm(x, mask)
        scale, shift = self.film(glob).unsqueeze(-1).chunk(2, dim=1)
        x = x * (1.0 + scale) + shift
        x = self.act(x)
        if m is not None:
            x = x * m
        x = self.conv2(x)
        out = h + x
        return out * m if m is not None else out


class CFMDecoderV2(nn.Module):
    """Decoder v2 (khuyến nghị):
    - t: sinusoidal -> MLP; speaker: Linear; cộng lại thành embedding toàn cục đưa vào MỌI khối qua FiLM
    - c (nội dung): nối ở đầu vào + Conv1x1 vào từng khối
    - Conv giãn (dilation 1,3,9,27 lặp lại) -> tầm nhìn ~±90 frame ≈ ±1 giây
    - 8 khối, hidden 512 (~20M tham số)"""
    def __init__(self, n_mels=100, cond_dim=512, spk_dim=192, hidden_dim=512, num_res_blocks=8,
                 dilations=(1, 3, 9, 27), time_dim=256, **_):
        super().__init__()
        self.n_mels = n_mels
        self.cond_dim = cond_dim
        self.spk_dim = spk_dim
        self.hidden_dim = hidden_dim
        dilations = list(dilations)
        self.config = {"arch": "v2", "n_mels": n_mels, "cond_dim": cond_dim, "spk_dim": spk_dim,
                       "hidden_dim": hidden_dim, "num_res_blocks": num_res_blocks,
                       "dilations": dilations, "time_dim": time_dim}
        glob_dim = hidden_dim
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, glob_dim), nn.SiLU(), nn.Linear(glob_dim, glob_dim))
        self.spk_mlp = nn.Linear(spk_dim, glob_dim)
        self.in_proj = nn.Conv1d(n_mels + cond_dim, hidden_dim, kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList([
            FiLMResBlock1D(hidden_dim, cond_dim, glob_dim, dilation=dilations[i % len(dilations)])
            for i in range(num_res_blocks)
        ])
        self.out_norm = MaskedGroupNorm(8, hidden_dim)
        self.out_proj = nn.Conv1d(hidden_dim, n_mels, kernel_size=3, padding=1)

    def forward(self, x_t, t, cond, spk_emb, mask=None):
        m = mask.unsqueeze(1).to(x_t.dtype) if mask is not None else None
        glob = self.time_mlp(self.time_emb(t).to(x_t.dtype)) + self.spk_mlp(spk_emb.to(x_t.dtype))
        net_in = torch.cat([x_t, cond], dim=1)
        if m is not None:
            net_in = net_in * m
        h = self.in_proj(net_in)
        if m is not None:
            h = h * m
        for block in self.res_blocks:
            h = block(h, cond, glob, mask)
        h = F.gelu(self.out_norm(h, mask))
        if m is not None:
            h = h * m
        return self.out_proj(h)


DECODER_PRESETS = {
    "v1": {"arch": "v1", "hidden_dim": 384, "num_res_blocks": 4},
    "v2": {"arch": "v2", "hidden_dim": 512, "num_res_blocks": 8, "dilations": [1, 3, 9, 27], "time_dim": 256},
    "v2-small": {"arch": "v2", "hidden_dim": 384, "num_res_blocks": 4, "dilations": [1, 3, 9, 27], "time_dim": 256},
}
DEFAULT_DECODER = "v2"


def FlowMatchingTargetDecoder(n_mels=100, cond_dim=512, spk_dim=192, arch=None, preset=None, **kwargs):
    """Tạo decoder CFM. Dùng chung cho Stage 1, Stage 2 và eval (một định nghĩa duy nhất).
    - preset: "v1" | "v2" | "v2-small" (mặc định v2)
    - hoặc truyền thẳng cấu hình đã lưu trong checkpoint: FlowMatchingTargetDecoder(**decoder.config)"""
    cfg = dict(DECODER_PRESETS[preset or DEFAULT_DECODER]) if (preset or not arch) else {}
    cfg.update({k: v for k, v in kwargs.items() if v is not None})
    if arch:
        cfg["arch"] = arch
    a = cfg.pop("arch", "v2")
    cls = CFMDecoderV1 if a == "v1" else CFMDecoderV2
    return cls(n_mels=n_mels, cond_dim=cond_dim, spk_dim=spk_dim, **cfg)


def sample_t(batch, device, dtype, mode="uniform"):
    """Lấy mẫu thời điểm t khi train: 'uniform' hoặc 'logit_normal' (dồn về giữa, thường giúp chi tiết tốt hơn)."""
    if mode == "logit_normal":
        return torch.sigmoid(torch.randn(batch, device=device)).to(dtype)
    return torch.rand(batch, device=device, dtype=dtype)


def masked_mel_l1(pred_mel, ref_mel, mask):
    """Mel L1 giữa Mel sinh ra và Mel thật, chỉ trên frame thật (đo độ sát phổ âm)."""
    return masked_l1(pred_mel.float(), ref_mel.float(), mask).item()


# ------------------------------------------------------------------------------
# Whisper encoder
# ------------------------------------------------------------------------------
def encode_whisper(audio_16k_padded, feat_extractor, whisper_enc, device, dtype):
    """Trích latent Whisper cho batch audio 16kHz đã đệm [B, N]. Trả về [B, T_lat, 768],
    T_lat = độ dài theo câu dài nhất trong batch (giống cách cắt cũ của dự án)."""
    in_p = feat_extractor(list(audio_16k_padded.cpu().numpy()), sampling_rate=16000,
                          return_tensors="pt", padding="max_length")
    f = in_p.input_features.to(device=device, dtype=dtype)
    if f.shape[-1] < 3000:
        f = F.pad(f, (0, 3000 - f.shape[-1]))
    elif f.shape[-1] > 3000:
        f = f[:, :, :3000]
    with torch.no_grad():
        fl = whisper_enc(f).last_hidden_state
    real_len = max(10, min(1500, (audio_16k_padded.shape[-1] + WHISPER_SAMPLES_PER_FRAME - 1) // WHISPER_SAMPLES_PER_FRAME))
    return fl[:, :real_len, :]


# ------------------------------------------------------------------------------
# ASR tiếng Anh + WER (đo chất lượng tái tạo / dịch)
# ------------------------------------------------------------------------------
def normalize_en(text):
    t = str(text or "").lower().replace("’", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---- Chuẩn hóa "đọc thành lời" cho đầu vào Bridge (chỉ suy luận) ----
# Bridge đọc theo KÝ TỰ: chữ số ("2019", "3.5", "45%") ít gặp lúc train nên phát âm kém -> đổi sang chữ.
# CHỈ đổi các cụm số / ký hiệu; phần chữ giữ nguyên hoa/thường. Bản dịch dùng tính S2TT và câu tham chiếu
# KHÔNG bị đụng tới (chỉ bản sao đưa vào char_states mới qua hàm này).
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]
_ORD_IRR = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def _int_words(n):
    """Số nguyên không âm -> chữ tiếng Anh (1234 -> 'one thousand two hundred thirty four')."""
    n = int(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _int_words(n % 100))
    for v, name in _SCALES:
        if n >= v:
            rest = n % v
            return _int_words(n // v) + " " + name + ("" if rest == 0 else " " + _int_words(rest))
    return str(n)


def _year_words(n):
    """Năm 1100-2099: 1990 -> 'nineteen ninety', 2005 -> 'two thousand five', 2019 -> 'twenty nineteen'."""
    hi, lo = divmod(n, 100)
    if 2000 <= n <= 2009:
        return _int_words(n)
    if lo == 0:
        return _int_words(hi) + " hundred"
    return _int_words(hi) + " " + (("oh " + _ONES[lo]) if lo < 10 else _int_words(lo))


def _ordinal_words(n):
    w = _int_words(n).split()
    last = w[-1]
    if last in _ORD_IRR:
        w[-1] = _ORD_IRR[last]
    elif last.endswith("y"):
        w[-1] = last[:-1] + "ieth"
    else:
        w[-1] = last + "th"
    return " ".join(w)


def spoken_en(text):
    """Câu Anh -> dạng đọc thành lời: chữ số/ký hiệu -> chữ; phần chữ giữ nguyên (kể cả viết hoa)."""
    t = str(text or "")

    def num(m):
        raw, cur, pct, ordsfx = m.group("num"), m.group("cur") or "", m.group("pct") or "", m.group("ord") or ""
        plural = m.group("pl") or ""
        digits = raw.replace(",", "")
        try:
            if ordsfx:
                words = _ordinal_words(int(digits))
            elif "." in digits:
                a, b = digits.split(".", 1)
                words = _int_words(int(a or 0)) + " point " + " ".join(_ONES[int(d)] for d in b)
            else:
                v = int(digits)
                words = _year_words(v) if ("," not in raw and len(digits) == 4 and 1100 <= v <= 2099
                                           and not cur and not pct) else _int_words(v)
        except (ValueError, IndexError):
            return m.group(0)
        if plural:   # 1990s -> nineteen nineties
            w = words.split()
            w[-1] = (w[-1][:-1] + "ies") if w[-1].endswith("y") else (w[-1] + "s")
            words = " ".join(w)
        if pct:
            words += " percent"
        if cur:
            unit = {"$": "dollars", "€": "euros", "£": "pounds"}[cur]
            words += " " + (unit[:-1] if words == "one" else unit)
        return words

    t = re.sub(r"(?P<cur>[$€£])?(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)(?P<ord>st|nd|rd|th)?(?P<pl>s)?(?P<pct>\s?%)?(?![\w])",
               num, t)
    t = t.replace("&", " and ").replace("%", " percent ")
    return re.sub(r"\s+", " ", t).strip()


# ---- CTC phụ trên văn bản tiếng Anh (chỉ dùng làm loss lúc train; suy luận KHÔNG cần text) ----
EN_CTC_CHARS = " abcdefghijklmnopqrstuvwxyz'0123456789"   # id 0 = blank, ký tự thứ k -> id k+1
EN_CTC_VOCAB = len(EN_CTC_CHARS) + 1
_EN_CTC_IDX = {c: i + 1 for i, c in enumerate(EN_CTC_CHARS)}


def en_text_to_ids(text):
    """Văn bản Anh -> list id ký tự (chuẩn hóa như ASR-BLEU; ký tự ngoài bảng bị bỏ)."""
    return [_EN_CTC_IDX[c] for c in normalize_en(text) if c in _EN_CTC_IDX]


def ctc_greedy_decode(ids):
    """Giải mã tham lam CTC: gộp ký tự lặp liên tiếp, bỏ blank -> chuỗi."""
    out, prev = [], 0
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(EN_CTC_CHARS[i - 1])
        prev = i
    return re.sub(r"\s+", " ", "".join(out)).strip()


def char_error_rate(hyps, refs):
    """CER gộp trên toàn tập (edit distance theo ký tự / tổng ký tự tham chiếu), sau normalize_en."""
    errs = tot = 0
    for h, r in zip(hyps, refs):
        h, r = normalize_en(h), normalize_en(r)
        prev = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            cur = [i] + [0] * len(h)
            for j in range(1, len(h) + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
            prev = cur
        errs += prev[-1]
        tot += len(r)
    return errs / max(1, tot)


# ---- Forced alignment ký tự tiếng Anh bằng mô hình CTC pretrain (wav2vec2-base-960h), không cần torchaudio ----
def ctc_viterbi_align(logp, target, blank=0, wildcard=None):
    """Căn chỉnh CTC cưỡng bức (Viterbi): logp [T, V] (log-softmax), target: list id (−1 = ký tự KHÔNG có trong bộ
    từ vựng, ví dụ chữ số -> dùng max log-prob trên `wildcard`). -> list frame bắt đầu của từng ký tự + frame kết thúc
    (sau frame cuối của ký tự cuối). None nếu không đủ frame."""
    import numpy as np
    lp = np.asarray(logp, dtype=np.float32)
    T, L = lp.shape[0], len(target)
    if L == 0 or T < L:
        return None
    wild = lp[:, wildcard].max(axis=1) if wildcard is not None and len(wildcard) else lp.max(axis=1)
    z = [blank]
    for y in target:
        z += [y, blank]
    S = len(z)
    em = np.stack([wild if s == -1 else lp[:, s] for s in z], axis=1)           # [T, S]
    neg = np.float32(-1e30)
    alpha = np.full(S, neg, dtype=np.float32)
    alpha[0] = em[0, 0]
    alpha[1] = em[0, 1]
    zz = np.array(z)
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[2:] = (zz[2:] != blank) & (zz[2:] != zz[:-2])
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        a1 = np.concatenate([[neg], alpha[:-1]])
        a2 = np.concatenate([[neg, neg], alpha[:-2]])
        a2 = np.where(skip_ok, a2, neg)
        stack = np.stack([alpha, a1, a2])                                        # dịch 0 / 1 / 2 trạng thái
        k = stack.argmax(axis=0)
        alpha = stack[k, np.arange(S)] + em[t]
        bp[t] = k
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(bp[t, s])
    starts, last_end = [None] * L, None
    for t, st in enumerate(states):
        if st % 2 == 1:
            k = (st - 1) // 2
            if starts[k] is None:
                starts[k] = t
            if k == L - 1:
                last_end = t + 1
    for k in range(L):                       # (an toàn) ký tự bị bỏ qua -> dùng biên của ký tự trước
        if starts[k] is None:
            starts[k] = starts[k - 1] if k > 0 else 0
    return starts, (last_end if last_end is not None else T)


class CTCCharAligner:
    """Biết mỗi KÝ TỰ tiếng Anh nằm ở frame nào trong audio tiếng Anh — dùng wav2vec2-base-960h (ASR tiếng Anh CTC
    theo ký tự, pretrain 960 giờ, ĐÓNG BĂNG). Thay cho MAS: MAS phải tự học căn chỉnh cùng lúc với μ ("con gà – quả
    trứng") và thất bại trên FLEURS nhiều giọng (26/11: 55-70% ký tự chỉ 1 frame). Chỉ dùng lúc TRAIN."""

    def __init__(self, model_id="facebook/wav2vec2-base-960h", device="cpu"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.device = device
        self.proc = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).eval().to(device)   # fp32 cho log-prob ổn định
        for p in self.model.parameters():
            p.requires_grad = False
        vocab = self.proc.tokenizer.get_vocab()
        self.blank = int(self.proc.tokenizer.pad_token_id)
        self.map = {}
        for c in EN_CTC_CHARS:
            key = "|" if c == " " else (c.upper() if c.isalpha() else c)
            self.map[c] = vocab.get(key, -1)                                    # chữ số -> -1 (wildcard)
        self.wildcard = [i for k, i in vocab.items() if len(k) == 1 and (k.isalpha() or k == "'")]

    @torch.no_grad()
    def logprobs(self, wav_16k):
        x = self.proc(wav_16k.float().cpu().numpy(), sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        return torch.log_softmax(self.model(x).logits[0].float(), dim=-1).cpu().numpy()    # [T_w, V], 50 fps

    def durations(self, wav_16k, char_ids, mel_len):
        """char_ids: id ký tự theo EN_CTC_CHARS (id 0 = đơn vị LẶNG ở đầu/cuối) -> thời lượng (frame Mel) từng đơn vị,
        tổng = mel_len. Đơn vị lặng đầu nhận phần trước ký tự đầu, đơn vị lặng cuối nhận phần sau ký tự cuối."""
        import numpy as np
        ids = [int(i) for i in char_ids]
        core = [k for k, i in enumerate(ids) if i != 0]
        target = [self.map[EN_CTC_CHARS[ids[k] - 1]] for k in core]
        lp = self.logprobs(wav_16k)
        Tw = lp.shape[0]
        res = ctc_viterbi_align(lp, target, blank=self.blank, wildcard=self.wildcard)
        if res is None:                                  # không căn được -> chia đều (hiếm)
            b = np.linspace(0, mel_len, len(ids) + 1)
            return np.diff(np.round(b)).astype(np.float32)
        starts, end = res
        # biên theo frame wav2vec2: [lặng đầu | ký tự 1 ... ký tự L | lặng cuối]
        bounds_w = [0] + starts + [end, Tw]
        bm = np.round(np.array(bounds_w, dtype=np.float64) * (mel_len / max(1, Tw)))
        bm[0], bm[-1] = 0, mel_len
        bm = np.maximum.accumulate(bm)
        d_core = np.diff(bm).astype(np.float32)              # [L + 2]: lặng đầu, L ký tự, lặng cuối
        out = np.zeros(len(ids), dtype=np.float32)
        # ghép vào đúng vị trí (đơn vị lặng nằm ở đầu/cuối chuỗi char_states)
        out[0] += d_core[0]
        for j, k in enumerate(core):
            out[k] = d_core[1 + j]
        out[-1] += d_core[-1]
        return out


def word_errors(hyp, ref):
    """(số lỗi edit distance theo từ, số từ tham chiếu)."""
    h, r = normalize_en(hyp).split(), normalize_en(ref).split()
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1], len(r)


def corpus_wer(hyps, refs):
    err = tot = 0
    for h, r in zip(hyps, refs):
        e, n = word_errors(h, r)
        err += e
        tot += n
    return 100.0 * err / max(1, tot)


class EnglishASR:
    """Whisper tiếng Anh (mặc định openai/whisper-small) — nạp lười, dùng để đo WER."""
    def __init__(self, device, model_id="openai/whisper-small"):
        self.device, self.model_id = device, model_id
        self.feat = self.tok = self.mod = None

    def _load(self):
        if self.mod is None:
            from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperForConditionalGeneration
            try:   # tắt cảnh báo lặp "max_new_tokens ... max_length" làm rối log
                from transformers.utils import logging as hf_logging
                hf_logging.set_verbosity_error()
            except Exception:
                pass
            self.feat = WhisperFeatureExtractor.from_pretrained(self.model_id)
            self.tok = WhisperTokenizer.from_pretrained(self.model_id, language="en", task="transcribe")
            self.mod = WhisperForConditionalGeneration.from_pretrained(self.model_id).to(self.device).eval()
            if getattr(self.mod, "generation_config", None) is not None:
                self.mod.generation_config.max_length = None

    @torch.no_grad()
    def transcribe(self, wav_16k):
        """wav_16k: tensor 1D (16kHz). Trả về chuỗi tiếng Anh."""
        self._load()
        w = torch.as_tensor(wav_16k).float().reshape(-1).cpu().numpy()
        inp = self.feat(w, sampling_rate=16000, return_tensors="pt")
        ids = self.mod.generate(inp.input_features.to(self.device), language="en", task="transcribe",
                                max_new_tokens=128)
        return self.tok.batch_decode(ids, skip_special_tokens=True)[0].strip()


def resample_24k_to_16k_fft(w24):
    """Resample FFT 24k -> 16k cho 1 waveform 1D (dùng trước khi đưa vào Whisper)."""
    w = torch.as_tensor(w24).float().reshape(-1)
    n = w.shape[-1]
    m = int(round(n * 16000 / 24000))
    X = torch.fft.rfft(w)[: m // 2 + 1]
    return torch.fft.irfft(X, n=m) * (m / n)


# ------------------------------------------------------------------------------
# Nguồn dữ liệu audio cục bộ (manifest jsonl, VD PhoST) + trộn nhiều nguồn
# ------------------------------------------------------------------------------
class ManifestAudioPipeline:
    """Đọc audio 16kHz từ manifest jsonl (mỗi dòng có trường `audio_key`, đường dẫn tương đối so với
    thư mục chứa manifest). Xáo trộn lại mỗi lượt (seed + số lượt). Giao diện giống pipeline FLEURS:
    fetch_batch(batch_size) -> (audio_đệm [B, N], transcripts) và thuộc tính last_lengths."""
    def __init__(self, manifest, audio_key="en_wav", text_key="en_text", max_sec=12.0, shuffle_seed=0, name=None):
        import json
        self.root = os.path.dirname(os.path.abspath(manifest))
        with open(manifest, "r", encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f if l.strip()]
        if not self.rows:
            raise RuntimeError(f"Manifest rỗng: {manifest}")
        self.audio_key, self.text_key = audio_key, text_key
        self.max_samples = int(16000 * max_sec) if max_sec else None
        self.seed, self.pass_idx, self.pos = shuffle_seed, 0, 0
        self.name = name or os.path.basename(manifest)
        self.last_lengths = []
        self._shuffle()
        hours = sum(float(r.get("en_dur", 0)) for r in self.rows) / 3600.0
        print(f"✓ Manifest {self.name}: {len(self.rows)} câu, ~{hours:.1f} giờ")

    def _shuffle(self):
        import random
        self.order = list(range(len(self.rows)))
        random.Random(self.seed * 1000 + self.pass_idx).shuffle(self.order)
        self.pos = 0

    def next_item(self):
        import soundfile as sf
        for _ in range(50):
            if self.pos >= len(self.order):
                self.pass_idx += 1
                self._shuffle()
                print(f"   🔁 [{self.name}] Đã đọc hết -> bắt đầu lượt thứ {self.pass_idx + 1}")
            r = self.rows[self.order[self.pos]]
            self.pos += 1
            try:
                w, sr = sf.read(os.path.join(self.root, r[self.audio_key]), dtype="float32", always_2d=True)
            except Exception:
                continue           # file lỗi -> bỏ qua, lấy câu kế tiếp
            w = torch.from_numpy(w.mean(axis=1))
            if sr != 16000:
                raise RuntimeError(f"{r[self.audio_key]} có sample rate {sr}, cần 16000")
            if self.max_samples:
                w = w[: self.max_samples]
            if w.numel() >= 1600:
                return w, r.get(self.text_key, "")
        raise RuntimeError(f"Quá nhiều file lỗi liên tiếp trong {self.name}")

    def fetch_batch(self, batch_size=4):
        items = [self.next_item() for _ in range(batch_size)]
        return pad_batch(items, self)


def pad_batch(items, owner):
    """[(wave 1D, text)] -> (tensor đệm [B, N], [text]); ghi owner.last_lengths."""
    owner.last_lengths = [int(w.shape[0]) for w, _ in items]
    n = max(owner.last_lengths)
    return torch.stack([F.pad(w, (0, n - w.shape[0])) for w, _ in items]), [t for _, t in items]


class MixedAudioPipeline:
    """Trộn nhiều nguồn theo tỉ lệ: mỗi câu trong batch được lấy từ nguồn i với xác suất weights[i]
    (seed cố định -> tái lập được). Nguồn cần có next_item() hoặc fetch_batch(1)."""
    def __init__(self, sources, weights, seed=0):
        import random
        total = float(sum(weights))
        self.sources, self.weights = sources, [w / total for w in weights]
        self.rng = random.Random(seed)
        self.last_lengths = []
        self.counts = [0] * len(sources)

    def _one(self, src):
        if hasattr(src, "next_item"):
            return src.next_item()
        wav, txt = src.fetch_batch(batch_size=1)
        return wav[0, : src.last_lengths[0]], txt[0]

    def fetch_batch(self, batch_size=4):
        items = []
        for _ in range(batch_size):
            i = self.rng.choices(range(len(self.sources)), weights=self.weights)[0]
            self.counts[i] += 1
            items.append(self._one(self.sources[i]))
        return pad_batch(items, self)


# ------------------------------------------------------------------------------
# Nguồn dữ liệu lớn: huybik/en-vi-speech (Common Voice 27 tiếng Anh + bản dịch Việt) — dùng cho Stage 1 và Stage 2
# ------------------------------------------------------------------------------
def _resample_np_to_16k(x, sr):
    """numpy float32 1D ở sr bất kỳ -> 16 kHz (polyphase nếu có scipy, không thì FFT)."""
    import numpy as np
    if sr == 16000:
        return x.astype(np.float32)
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        return resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    except Exception:
        n = int(round(len(x) * 16000 / sr))
        X = np.fft.rfft(x)
        m = n // 2 + 1
        Y = np.zeros(m, dtype=X.dtype)
        Y[:min(m, len(X))] = X[:min(m, len(X))]
        return (np.fft.irfft(Y, n) * (n / max(1, len(x)))).astype(np.float32)


class HFEnViSpeechPipeline:
    """Đọc streaming bộ huybik/en-vi-speech (chỉ phần cv27 = Common Voice 27 tiếng Anh, đọc câu ngắn giống FLEURS):
    audio Anh THẬT + câu Anh + bản dịch Việt (LLM). Đủ cho Stage 2 bản ngữ nghĩa (Bridge học từ câu Anh + audio Anh;
    câu Việt chỉ làm ngữ cảnh cho NLLB encoder). Audio Việt (tổng hợp) KHÔNG đọc ở đây.
    Giải mã MP3 + resample ở luồng nền (hàng đợi) để không chặn vòng train. Hết dữ liệu -> đọc lại với seed mới.
    Giấy phép: chỉ dùng nghiên cứu; Common Voice cấm phát tán lại -> không upload lại dữ liệu này."""
    ROWS_PER_SHARD = 6000          # cv27: 522k dòng / 87 shard

    def __init__(self, repo="huybik/en-vi-speech", source="cv27", shards=10, max_sec=30.0, min_sec=1.0,
                 shuffle_buffer=2000, seed=0, prefetch=512, name=None, split="train", loop=True, audio_lang="en",
                 shard_start=0):
        self.repo, self.source, self.shards = repo, source, int(shards)
        # audio_lang = "en": audio Anh THẬT (mặc định) | "vi": audio Việt TỔNG HỢP (cùng âm sắc, dùng cho adapter)
        self.audio_col, self.dur_col = f"{audio_lang}_audio", f"{audio_lang}_duration_s"
        self.max_sec, self.min_sec = float(max_sec), float(min_sec)
        self.shuffle_buffer, self.seed = int(shuffle_buffer), int(seed)
        self.split, self.loop = split, bool(loop)       # validation: 1 shard, KHÔNG xáo, không lặp (đánh giá cố định)
        self.name = name or f"{repo}:{source}x{shards}" + ("" if split == "train" else f"[{split}]")
        self.files = [f"data/{split}/{source}-{i:05d}.parquet" for i in range(int(shard_start), int(shard_start) + self.shards)]
        self.n_rows_hint = self.ROWS_PER_SHARD * self.shards
        self.n_skipped_long = 0
        self.n_decode_errors = 0
        self.passes = 0
        import queue
        import threading
        self.q = queue.Queue(maxsize=int(prefetch))
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print(f"📡 Nguồn {self.name}: {self.shards} shard (~{self.n_rows_hint} câu, ~{self.shards * 10.8:.0f} giờ audio Anh), "
              f"audio > {self.max_sec:.0f}s bị bỏ")

    def _open(self, seed):
        from datasets import load_dataset, Audio
        kw = dict(data_files={"train": self.files}, split="train", streaming=True)
        try:
            ds = load_dataset(self.repo, columns=["id", self.audio_col, "text_en", "text_vi", self.dur_col], **kw)
        except Exception:
            ds = load_dataset(self.repo, **kw)
        try:
            ds = ds.cast_column(self.audio_col, Audio(decode=False))
        except Exception:
            pass
        if self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=seed, buffer_size=self.shuffle_buffer)
        return ds

    def _decode(self, audio):
        import io
        import numpy as np
        import soundfile as sf
        b = audio.get("bytes") if isinstance(audio, dict) else None
        if not b:
            raise ValueError("không có bytes audio")
        arr, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        return _resample_np_to_16k(arr.mean(axis=1), sr)

    def _worker(self):
        while not self._stop:
            try:
                ds = self._open(self.seed + self.passes)
                for row in ds:
                    if self._stop:
                        return
                    dur = float(row.get(self.dur_col) or 0.0)
                    en, vi = (row.get("text_en") or "").strip(), (row.get("text_vi") or "").strip()
                    if not en or not vi:
                        continue
                    if dur and (dur > self.max_sec or dur < self.min_sec):
                        self.n_skipped_long += int(dur > self.max_sec)
                        continue
                    try:
                        w = self._decode(row[self.audio_col])
                    except Exception:
                        self.n_decode_errors += 1
                        continue
                    if len(w) > int(16000 * self.max_sec):
                        self.n_skipped_long += 1
                        continue
                    self.q.put((torch.from_numpy(w), en, vi))
                self.passes += 1
                if not self.loop:
                    self.q.put(None)          # báo hết dữ liệu
                    return
                print(f"   🔁 [{self.name}] Đã đọc hết {self.shards} shard -> lượt {self.passes + 1}")
            except Exception as e:
                print(f"   ⚠️ [{self.name}] Lỗi đọc dữ liệu ({e}) — thử lại sau 10 s")
                time.sleep(10)

    def next_pair(self, timeout=600):
        """-> (audio nguồn 16k, audio Anh 16k, câu Anh, câu Việt). Bản ngữ nghĩa không dùng audio nguồn (chỉ dùng văn
        bản Việt) -> trả audio Anh làm chỗ giữ (placeholder) cho đúng giao diện."""
        item = self.q.get(timeout=timeout)
        if item is None:
            raise StopIteration(f"{self.name}: đã hết dữ liệu")
        w, en, vi = item
        return w, w, en, vi

    def next_item(self, timeout=600):
        """Giao diện nguồn đơn (Stage 1 / MixedAudioPipeline): -> (audio Anh 16k, câu Anh)."""
        item = self.q.get(timeout=timeout)
        if item is None:
            raise StopIteration(f"{self.name}: đã hết dữ liệu")
        w, en, _ = item
        return w, en


# ------------------------------------------------------------------------------
# Đồng bộ Google Drive (không chặn)
# ------------------------------------------------------------------------------
def sync_to_drive(files, exp_name, enabled=True):
    """Đẩy các file checkpoint lên gdrive:runs/<exp>/checkpoints/ ở tiến trình nền.
    Bỏ qua im lặng nếu máy không có rclone; in cảnh báo nếu không khởi chạy được."""
    if not enabled or shutil.which("rclone") is None:
        return
    dest = f"gdrive:runs/{exp_name}/checkpoints/"
    for fpath in files:
        if fpath and os.path.exists(fpath):
            try:
                subprocess.Popen(["rclone", "copyto", fpath, dest + os.path.basename(fpath)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                print(f"[Drive] Không đồng bộ được {fpath}: {e}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHẤM LẠI benchmark S2ST một cách CÔNG BẰNG trên các audio đã sinh (không sinh lại).

Vì sao cần (tổng quan tài liệu 13/12, docs/research/TONG_QUAN_TAI_LIEU.md):
  * 50 câu quá ít: chênh < ~2-3 BLEU không kết luận được (Koehn 2004) -> chấm trên ~350 câu FLEURS test.
  * ASR-BLEU phụ thuộc mô hình ASR + cách chuẩn hóa -> dùng Whisper-large-v3 + EnglishTextNormalizer của Whisper
    (như Seamless), đồng thời in cả cách cũ (chữ thường, bỏ dấu câu) để so.
  * So hai hệ phải dùng PAIRED bootstrap (cùng mẫu câu lấy lại), không so 2 khoảng tin cậy độc lập.
  * CFM lấy mẫu ngẫu nhiên (dao động ~0.65 BLEU giữa 2 lần chạy) -> mỗi hệ có thể có nhiều seed: báo trung bình ± độ lệch.
  * Thêm UTMOS (độ tự nhiên tự động) và trần "audio Anh thật".

Đầu vào: mỗi hệ = tên + 1 hay nhiều thư mục case (thư mục chứa metrics.json + wavs/sample_XXX_case*_gen.wav do
eval_benchmark.py sinh ra). Nhiều thư mục = nhiều seed của cùng hệ.

Ví dụ:
  python tools/rescore_s2st.py \\
    --run "S2A (yếu)=outputs/full_s2a_s0,outputs/full_s2a_s1,outputs/full_s2a_s2" \\
    --run "XTTS (yếu)=outputs/full_xtts_weak" --run "Seamless=outputs/full_seamless" \\
    --baseline "XTTS (yếu)" --utmos --gt --out outputs/rescore/full

Bản chép lời được lưu đệm ở <thư mục case>/rescore_<asr>.json -> chạy lại chỉ tốn thời gian tính BLEU.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_bridge as tb                      # nạp kèm In-Memory Mock Torchaudio Shim (BẮT BUỘC trên Molab)

_ = tb.apply_torchaudio_mock_if_needed()

import numpy as np
import torch


# ==============================================================================
# 1. TÌM FILE CỦA MỘT LẦN CHẠY
# ==============================================================================
def find_case_dir(path):
    """path = thư mục case (có metrics.json) hoặc thư mục cha chứa ĐÚNG MỘT case."""
    if os.path.exists(os.path.join(path, "metrics.json")):
        return path
    found = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(path, "**", "metrics.json"), recursive=True))
    # Case nhân bản giọng ghi thêm bản sao "case_6" bên cạnh "case_6_xtts_3step_..." -> bỏ bản sao
    found = [d for d in found if not any(o != d and os.path.basename(o).startswith(os.path.basename(d) + "_") for o in found)]
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(f"Không thấy metrics.json trong {path}")
    raise RuntimeError(f"{path} có {len(found)} case — chỉ rõ một thư mục:\n  " + "\n  ".join(found))


def load_run(path):
    """-> dict sample_id -> {ref, mt, gen_wav, tgt_wav, secs, rtf}"""
    cdir = find_case_dir(path)
    m = json.load(open(os.path.join(cdir, "metrics.json"), encoding="utf-8"))
    wavs = os.path.join(cdir, "wavs")
    out = {}
    for s in m.get("samples", []):
        sid = int(s["sample_id"])
        name = f"sample_{sid:03d}"
        gen = sorted(glob.glob(os.path.join(wavs, f"{name}_case*_gen.wav")))
        if not gen:
            continue
        tgt = os.path.join(wavs, f"{name}_tgt.wav")
        out[sid] = {"ref": s.get("ref_en_text", ""), "src_vi": s.get("ref_vi_text", ""),
                    "mt": s.get("semantic_mt_en") or s.get("translated_en"),
                    "gen_wav": gen[0], "tgt_wav": tgt if os.path.exists(tgt) else None,
                    "secs": s.get("secs_timbre"), "rtf": s.get("rtf")}
    return cdir, m, out


# ==============================================================================
# 2. ASR (Whisper-large-v3) + CHUẨN HÓA
# ==============================================================================
def read_16k(path):
    import soundfile as sf
    from train_utils import _resample_np_to_16k
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return _resample_np_to_16k(x.mean(axis=1), sr)


class ASR:
    def __init__(self, model_id, device, batch=16):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.model_id, self.device, self.batch = model_id, device, batch
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=self.dtype).to(device).eval()
        print(f"🎧 ASR chấm điểm: {model_id} (greedy, tiếng Anh)")

    @torch.no_grad()
    def transcribe(self, paths):
        out = []
        for i in range(0, len(paths), self.batch):
            waves = [read_16k(p) for p in paths[i:i + self.batch]]
            f = self.proc.feature_extractor(waves, sampling_rate=16000, return_tensors="pt").input_features
            ids = self.model.generate(f.to(self.device, self.dtype), language="en", task="transcribe", max_new_tokens=200)
            out += [t.strip() for t in self.proc.tokenizer.batch_decode(ids, skip_special_tokens=True)]
            print(f"   … chép lời {min(i + self.batch, len(paths))}/{len(paths)}", flush=True)
        return out


def make_normalizers(asr_model_id):
    """-> {'whisper': chuẩn hóa EnglishTextNormalizer (như Seamless), 'cu': chữ thường + bỏ dấu câu (cách cũ)}"""
    from train_utils import normalize_en
    norms = {"cu": normalize_en}
    try:
        from transformers import WhisperTokenizer
        tok = WhisperTokenizer.from_pretrained(asr_model_id)
        norms["whisper"] = lambda t: tok.normalize(str(t or ""))
    except Exception as e:
        print(f"⚠️ Không nạp được EnglishTextNormalizer ({e}) -> chỉ dùng cách chuẩn hóa cũ")
    return norms


# ==============================================================================
# 2b. BLASER 2.0 (bản có tham chiếu) — thước đo theo NGHĨA, Seamless dùng cho S2ST
# ==============================================================================
class Blaser:
    """BLASER 2.0-ref chạy KHÔNG cần fairseq2/sonar (Molab: torch 2.11 / Python 3.13 khó cài fairseq2):
      * nhúng câu: encoder SONAR bản transformers (cointegrated/SONAR_200_text_encoder), mean-pooling theo mask
      * đầu chấm: MLP của facebook/blaser-2.0-ref (model.pt), dựng lại theo sonar/models/blaser/model.py:
          chuẩn hóa L2 src/ref/mt -> [ref, mt, src·mt, ref·mt, |mt−src|, |mt−ref|] (6144) -> Linear 3072 -> Tanh
          -> Linear 1536 -> Tanh -> Linear 1 (không chặn giá trị; thang ~1–5, cao = gần nghĩa hơn)
      * tự kiểm: ví dụ trên model card ("Le chat s'assit sur le tapis." / "The cat sat on the mat." /
        "The cat sat down on the carpet.") phải ra ≈ 4.688; lệch thì in cảnh báo.
    Chế độ VĂN BẢN: src = câu Việt nguồn (FLEURS), mt = lời Whisper chép từ audio sinh ra, ref = câu Anh tham chiếu."""
    ENC_ID = "cointegrated/SONAR_200_text_encoder"
    BLASER_ID = "facebook/blaser-2.0-ref"

    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(self.ENC_ID)
        self.enc = M2M100Encoder.from_pretrained(self.ENC_ID).to(device).eval()
        sd = torch.load(hf_hub_download(self.BLASER_ID, "model.pt"), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        # Lấy các lớp Linear theo thứ tự chỉ số trong nn.Sequential (mlp.1 / mlp.4 / mlp.7 ...), không phụ thuộc tên cụ thể
        ws = sorted([k for k, v in sd.items() if k.endswith("weight") and getattr(v, "dim", lambda: 0)() == 2],
                    key=lambda k: [int(t) if t.isdigit() else t for t in re.split(r"[.]", k)])
        layers = []
        for i, k in enumerate(ws):
            lin = torch.nn.Linear(sd[k].shape[1], sd[k].shape[0])
            lin.weight.data.copy_(sd[k].float())
            lin.bias.data.copy_(sd[k[:-len("weight")] + "bias"].float())
            layers.append(lin)
            if i < len(ws) - 1:
                layers.append(torch.nn.Tanh())
        self.mlp = torch.nn.Sequential(*layers).to(device).eval()
        print(f"✓ BLASER 2.0-ref: MLP {' -> '.join(str(sd[k].shape[1]) for k in ws)} -> 1 | encoder {self.ENC_ID}")
        if ws and sd[ws[0]].shape[1] != 6144:
            print(f"⚠️ Lớp đầu nhận {sd[ws[0]].shape[1]} chiều (mong đợi 6144) -> kiểm tra lại cấu trúc model.pt")
        chk = self.score(["Le chat s'assit sur le tapis."], ["The cat sat down on the carpet."], ["The cat sat on the mat."],
                         src_lang="fra_Latn")[0]
        print(f"🔎 Tự kiểm BLASER (ví dụ model card): {chk:.3f} (chính thức 4.688)"
              + ("" if abs(chk - 4.688) < 0.05 else "  ⚠️ LỆCH -> bản port encoder chưa khớp, chỉ dùng để so tương đối"))

    @torch.no_grad()
    def embed(self, texts, lang, bs=32):
        out = []
        # transformers 5.x nạp tokenizer này thành TokenizersBackend chung: đặt src_lang KHÔNG đổi token ngôn ngữ
        # (mọi câu bị gắn eng_Latn -> câu Pháp/Việt nhúng sai, BLASER tự kiểm ra 3.63 thay vì 4.688).
        # -> tự ghi token ngôn ngữ vào vị trí đầu (định dạng NLLB/SONAR: [lang] câu </s>).
        lang_id = self.tok.convert_tokens_to_ids(lang)
        if lang_id is None or lang_id == self.tok.unk_token_id:
            raise ValueError(f"Tokenizer SONAR không có mã ngôn ngữ {lang}")
        lang_ids = set(self.tok.convert_tokens_to_ids(["eng_Latn", "vie_Latn", "fra_Latn"]))
        for i in range(0, len(texts), bs):
            b = self.tok([t or "." for t in texts[i:i + bs]], return_tensors="pt", padding=True, truncation=True,
                         max_length=512)
            ids = b["input_ids"]
            first = ids[torch.arange(ids.shape[0]), (b["attention_mask"].cumsum(1) == 1).float().argmax(1)]
            if not all(int(x) in lang_ids or int(x) >= 256000 for x in first):
                raise RuntimeError("Tokenizer SONAR không đặt token ngôn ngữ ở đầu câu như mong đợi")
            pos = (b["attention_mask"].cumsum(1) == 1).float().argmax(1)          # vị trí token thật đầu tiên (đệm trái/phải)
            ids[torch.arange(ids.shape[0]), pos] = lang_id
            b = {k: v.to(self.device) for k, v in b.items()}
            h = self.enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1)).float())
        return torch.cat(out)

    @torch.no_grad()
    def score(self, src, mt, ref, src_lang="vie_Latn", tgt_lang="eng_Latn", src_emb=None, ref_emb=None):
        F_ = torch.nn.functional
        s = F_.normalize(src_emb if src_emb is not None else self.embed(src, src_lang))
        r = F_.normalize(ref_emb if ref_emb is not None else self.embed(ref, tgt_lang))
        m = F_.normalize(self.embed(mt, tgt_lang))
        x = torch.cat([r, m, s * m, r * m, (m - s).abs(), (m - r).abs()], dim=-1)
        return self.mlp(x).squeeze(-1).cpu().numpy()


# ==============================================================================
# 3. BLEU THEO THỐNG KÊ TỪNG CÂU (để bootstrap nhanh) — khớp sacreBLEU trên văn bản đã chuẩn hóa
# ==============================================================================
def sent_stats(hyp, ref):
    """-> [match1..4, total1..4, len_hyp, len_ref] (văn bản đã chuẩn hóa, tách theo khoảng trắng)."""
    h, r = hyp.split(), ref.split()
    st = []
    tot = []
    for n in range(1, 5):
        hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        st.append(sum(min(c, rc[g]) for g, c in hc.items()))
        tot.append(max(0, len(h) - n + 1))
    return st + tot + [len(h), len(r)]


def bleu_from(S):
    """S: tổng thống kê [10] -> corpus BLEU (0-100), như sacreBLEU (không làm mượt)."""
    m, t, lh, lr = S[:4], S[4:8], S[8], S[9]
    if min(m) <= 0 or lh <= 0:
        return 0.0
    logp = sum(math.log(m[i] / t[i]) for i in range(4)) / 4.0
    bp = 1.0 if lh > lr else math.exp(1.0 - lr / max(lh, 1e-9))
    return 100.0 * bp * math.exp(logp)


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Chấm lại benchmark S2ST: Whisper-large-v3, paired bootstrap, nhiều seed, UTMOS")
    ap.add_argument("--run", action="append", required=True, help='"Tên hệ=thư_mục[,thư_mục_seed2,...]" (lặp lại cho mỗi hệ)')
    ap.add_argument("--baseline", default=None, help="Tên hệ làm mốc cho paired bootstrap (mặc định: hệ đầu tiên)")
    ap.add_argument("--asr", default="openai/whisper-large-v3")
    ap.add_argument("--norm", default="whisper", choices=["whisper", "cu"], help="Chuẩn hóa dùng cho bảng chính")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--utmos", action="store_true", help="Tính UTMOS (cần mạng để tải tarepan/SpeechMOS lần đầu)")
    ap.add_argument("--blaser", action="store_true", help="Tính BLASER 2.0-ref (theo nghĩa; tải ~3.3 GB encoder SONAR lần đầu)")
    ap.add_argument("--gt", action="store_true", help="Thêm dòng trần: ASR-BLEU của audio Anh THẬT")
    ap.add_argument("--out", default="outputs/rescore/summary")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Nạp các lần chạy ----
    systems = []                                     # [(tên, [(cdir, metrics, samples), ...])]
    for spec in args.run:
        name, paths = spec.split("=", 1)
        runs = [load_run(p.strip()) for p in paths.split(",") if p.strip()]
        systems.append((name.strip(), runs))
        print(f"📁 {name.strip()}: {len(runs)} lần chạy | " + " | ".join(f"{len(r[2])} câu ({r[0]})" for r in runs))

    # Câu chung cho MỌI lần chạy + kiểm tra câu tham chiếu khớp nhau
    common = None
    ref_of, ref_vi_of = {}, {}
    for _, runs in systems:
        for _, _, smp in runs:
            ids = set(smp)
            common = ids if common is None else common & ids
            for sid, v in smp.items():
                if sid in ref_of and ref_of[sid] != v["ref"]:
                    print(f"⚠️ sample {sid}: câu tham chiếu khác nhau giữa các lần chạy -> loại")
                    common.discard(sid)
                ref_of.setdefault(sid, v["ref"])
                ref_vi_of.setdefault(sid, v.get("src_vi", ""))
    ids = sorted(common or [])
    if not ids:
        raise SystemExit("❌ Không có câu chung giữa các lần chạy (kiểm tra --num-samples / tập dữ liệu).")
    print(f"✓ {len(ids)} câu chung cho mọi hệ/seed")

    # ---- Chép lời (có lưu đệm) ----
    asr = None
    tag = re.sub(r"[^A-Za-z0-9]+", "_", args.asr)

    def transcripts(cdir, files):
        nonlocal asr
        cache_p = os.path.join(cdir, f"rescore_{tag}.json")
        cache = json.load(open(cache_p, encoding="utf-8")) if os.path.exists(cache_p) else {}
        miss = [f for f in files if os.path.basename(f) not in cache]
        if miss:
            if asr is None:
                asr = ASR(args.asr, device, args.batch)
            print(f"⏳ Chép lời {len(miss)} file trong {cdir}")
            for f, t in zip(miss, asr.transcribe(miss)):
                cache[os.path.basename(f)] = t
            json.dump(cache, open(cache_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return [cache[os.path.basename(f)] for f in files]

    norms = make_normalizers(args.asr)
    norm = norms.get(args.norm, norms["cu"])
    refs_n = {k: [nf(ref_of[i]) for i in ids] for k, nf in norms.items()}

    utmos_model = None
    if args.utmos:
        try:
            utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
            print("✓ UTMOS (utmos22_strong) đã nạp")
        except Exception as e:
            print(f"⚠️ Không nạp được UTMOS ({e}) -> bỏ cột UTMOS")

    @torch.no_grad()
    def utmos_of(files):
        vals = []
        for f in files:
            w = torch.from_numpy(read_16k(f)).unsqueeze(0).to(device)
            vals.append(float(utmos_model(w, 16000)))
        return vals

    import sacrebleu
    blaser = src_emb = ref_emb = None
    if args.blaser:
        try:
            blaser = Blaser(device)
            src_emb = blaser.embed([ref_vi_of[i] for i in ids], "vie_Latn")
            ref_emb = blaser.embed([ref_of[i] for i in ids], "eng_Latn")
        except Exception as e:
            print(f"⚠️ Không chạy được BLASER ({e}) -> bỏ cột BLASER")
            blaser = None

    def extra(hyps):
        """chrF (corpus, cùng chuẩn hóa với bảng chính) + BLASER từng câu."""
        chrf = sacrebleu.corpus_chrf([norm(h) for h in hyps], [refs_n[args.norm]]).score
        bl = blaser.score(None, hyps, None, src_emb=src_emb, ref_emb=ref_emb) if blaser is not None else None
        return chrf, bl

    rows = {}
    for name, runs in systems:
        seeds = []
        for cdir, m, smp in runs:
            files = [smp[i]["gen_wav"] for i in ids]
            hyps = transcripts(cdir, files)
            st = {k: np.array([sent_stats(nf(h), r) for h, r in zip(hyps, refs_n[k])], dtype=np.float64)
                  for k, nf in norms.items()}
            mt = [smp[i]["mt"] for i in ids]
            s2tt = None
            if all(x is not None for x in mt):
                s2tt = bleu_from(np.array([sent_stats(norm(h), r) for h, r in zip(mt, refs_n[args.norm])]).sum(0))
            chrf, bl = extra(hyps)
            seeds.append({"cdir": cdir, "stats": st, "s2tt": s2tt, "chrf": chrf, "blaser": bl,
                          "secs": float(np.nanmean([smp[i]["secs"] for i in ids if smp[i]["secs"] is not None] or [np.nan])),
                          "rtf": float(np.nanmean([smp[i]["rtf"] for i in ids if smp[i]["rtf"] is not None] or [np.nan])),
                          "utmos": (float(np.mean(utmos_of(files))) if utmos_model is not None else None)})
        rows[name] = seeds

    if args.gt:
        cdir, _, smp = systems[0][1][0]
        tg = [smp[i]["tgt_wav"] for i in ids]
        if all(tg):
            hyps = transcripts(cdir, tg)
            st = {k: np.array([sent_stats(nf(h), r) for h, r in zip(hyps, refs_n[k])], dtype=np.float64)
                  for k, nf in norms.items()}
            chrf, bl = extra(hyps)
            rows["Audio Anh thật (trần)"] = [{"cdir": cdir, "stats": st, "s2tt": None, "secs": None, "rtf": None,
                                              "chrf": chrf, "blaser": bl,
                                              "utmos": (float(np.mean(utmos_of(tg))) if utmos_model is not None else None)}]

    # ---- Bootstrap (cùng chỉ số câu cho mọi hệ -> PAIRED) ----
    rng = np.random.default_rng(12345)
    n = len(ids)
    boot_idx = rng.integers(0, n, size=(args.n_boot, n))

    def bleu_seeds(seeds, k, idx=None):
        return [bleu_from(s["stats"][k][idx].sum(0) if idx is not None else s["stats"][k].sum(0)) for s in seeds]

    base = args.baseline or systems[0][0]
    if base not in rows:
        raise SystemExit(f"❌ --baseline '{base}' không có trong danh sách hệ")
    boot = {name: np.array([np.mean(bleu_seeds(seeds, args.norm, bi)) for bi in boot_idx]) for name, seeds in rows.items()}
    # BLASER: trung bình từng câu (trung bình qua seed) -> paired bootstrap với cùng chỉ số câu
    bl_mean = {name: (np.mean([s["blaser"] for s in seeds], axis=0) if seeds[0].get("blaser") is not None else None)
               for name, seeds in rows.items()}
    bl_boot = {name: (v[boot_idx].mean(1) if v is not None else None) for name, v in bl_mean.items()}

    # Kiểm tra khớp sacreBLEU trên toàn bộ (hệ đầu, seed đầu)
    try:
        import sacrebleu
        first = rows[systems[0][0]][0]
        hy = transcripts(first["cdir"], [systems[0][1][0][2][i]["gen_wav"] for i in ids])
        sb = sacrebleu.corpus_bleu([norm(h) for h in hy], [refs_n[args.norm]], tokenize="none").score
        mine = bleu_from(first["stats"][args.norm].sum(0))
        print(f"🔎 Kiểm tra: BLEU tự tính {mine:.2f} vs sacreBLEU {sb:.2f}")
    except Exception as e:
        print(f"ℹ️ Bỏ qua kiểm tra sacreBLEU ({e})")

    # ---- Bảng ----
    res = []
    for name, seeds in rows.items():
        b = bleu_seeds(seeds, args.norm)
        b_old = bleu_seeds(seeds, "cu")
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        d = boot[name] - boot[base]
        d_lo, d_hi = np.percentile(d, [2.5, 97.5])
        p = float(np.mean(d <= 0)) if name != base else None
        s2 = [s["s2tt"] for s in seeds if s["s2tt"] is not None]
        ut = [s["utmos"] for s in seeds if s["utmos"] is not None]
        res.append({"he": name, "n_seed": len(seeds), "asr_bleu": float(np.mean(b)), "std": float(np.std(b)),
                    "ci": [float(lo), float(hi)], "asr_bleu_cach_cu": float(np.mean(b_old)),
                    "delta_vs_baseline": float(np.mean(b) - np.mean(bleu_seeds(rows[base], args.norm))),
                    "delta_ci": [float(d_lo), float(d_hi)], "p_khong_hon_baseline": p,
                    "s2tt": (float(np.mean(s2)) if s2 else None),
                    "secs": (float(np.nanmean([s["secs"] for s in seeds])) if seeds[0]["secs"] is not None else None),
                    "rtf": (float(np.nanmean([s["rtf"] for s in seeds])) if seeds[0]["rtf"] is not None else None),
                    "utmos": (float(np.mean(ut)) if ut else None),
                    "chrf": float(np.mean([s["chrf"] for s in seeds])),
                    "blaser": (float(bl_mean[name].mean()) if bl_mean[name] is not None else None),
                    "blaser_delta_ci": ([float(x) for x in np.percentile(bl_boot[name] - bl_boot[base], [2.5, 97.5])]
                                        if bl_mean[name] is not None and bl_mean[base] is not None else None)})

    f2 = lambda x, k=2: "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{k}f}"
    lines = [f"# Chấm lại S2ST — {n} câu, ASR {args.asr}, chuẩn hóa '{args.norm}', {args.n_boot} lần bootstrap (paired)",
             "",
             f"Mốc so sánh (paired bootstrap): **{base}**. Δ = chênh ASR-BLEU so với mốc; p = tỉ lệ lần lấy lại mà hệ "
             "KHÔNG hơn mốc (p < 0.05 và khoảng Δ không chứa 0 → khác biệt có ý nghĩa).",
             "",
             "| Hệ | Seed | ASR-BLEU (TB ± lệch) | 95% CI | Δ vs mốc [95% CI] | p | ASR-BLEU cách cũ | chrF | BLASER 2.0 | "
             "Δ BLASER [95% CI] | S2TT | SECS | UTMOS | RTF |",
             "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
    for r in res:
        lines.append(f"| {r['he']} | {r['n_seed']} | {f2(r['asr_bleu'])} ± {f2(r['std'])} | {f2(r['ci'][0], 1)}–{f2(r['ci'][1], 1)} | "
                     f"{'mốc' if r['he'] == base else f2(r['delta_vs_baseline']) + ' [' + f2(r['delta_ci'][0], 1) + ', ' + f2(r['delta_ci'][1], 1) + ']'} | "
                     f"{'—' if r['p_khong_hon_baseline'] is None else f2(r['p_khong_hon_baseline'], 3)} | {f2(r['asr_bleu_cach_cu'])} | "
                     f"{f2(r['chrf'], 1)} | {f2(r['blaser'], 3)} | "
                     f"{'mốc' if r['he'] == base else ('—' if r['blaser_delta_ci'] is None else f2(r['blaser'] - (bl_mean[base].mean() if bl_mean[base] is not None else float('nan')), 3) + ' [' + f2(r['blaser_delta_ci'][0], 3) + ', ' + f2(r['blaser_delta_ci'][1], 3) + ']')} | "
                     f"{f2(r['s2tt'])} | {f2(r['secs'], 3)} | {f2(r['utmos'])} | {f2(r['rtf'], 3)} |")
    lines += ["", "- *ASR-BLEU cách cũ*: cùng ASR nhưng chuẩn hóa chữ thường + bỏ dấu câu như bảng trước đây.",
              "- *SECS*: lấy từ metrics.json (WavLM-base-plus-sv, độc lập với spk_encoder của hệ).",
              "- *S2TT*: BLEU của câu dịch văn bản trước khi sinh tiếng (nếu hệ có).",
              "- *chrF*: F-score theo ký tự (sacreBLEU), ít khắt khe với khác biệt hình thái từ hơn BLEU.",
              "- *BLASER 2.0*: facebook/blaser-2.0-ref, chế độ văn bản (nguồn = câu Việt, bản dịch = lời Whisper chép từ audio "
              "sinh ra, tham chiếu = câu Anh); đo theo NGHĨA, thang ~1–5. Δ BLASER: paired bootstrap so với mốc."]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({"n": n, "asr": args.asr, "norm": args.norm, "baseline": base, "rows": res, "sample_ids": ids},
              open(args.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(lines))
    print(f"\n📁 {args.out}.md | {args.out}.json")


if __name__ == "__main__":
    main()

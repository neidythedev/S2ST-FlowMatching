#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gom vài câu audio từ outputs/full (benchmark 350 câu) thành MỘT file HTML nghe được ngay (audio nhúng sẵn).
Câu được chọn cách đều trong các câu nguồn dài 4–9 giây, không chọn theo điểm -> không phải "chọn câu đẹp".
Chạy trên máy có outputs/full:  python tools/gom_audio_bao_cao.py            (4 câu)
                                python tools/gom_audio_bao_cao.py --ids 12 185  (tự chọn câu)"""
import argparse
import base64
import html
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rescore_s2st import load_run

SYS = [("Hệ của em, dịch mạnh", "s2a_strong_s0"), ("Hệ của em, dịch nhẹ", "s2a_weak_s0"),
       ("XTTS-v2, dịch nhẹ", "xtts_weak"), ("SeamlessM4T-v2", "seamless")]


def player(path):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f'<audio controls preload="none" src="data:audio/wav;base64,{b}"></audio>'


ap = argparse.ArgumentParser()
ap.add_argument("--root", default="outputs/full")
ap.add_argument("--ids", type=int, nargs="*", help="Số thứ tự câu (như sample_185 -> 185)")
ap.add_argument("-n", type=int, default=4)
ap.add_argument("--out", default="bao_cao_thay/2_NGHE_THU.html")
args = ap.parse_args()

runs = []
for name, d in SYS:
    p = os.path.join(args.root, d)
    if os.path.isdir(p):
        runs.append((name, load_run(p)))
    else:
        print(f"⚠️ Không có {p} -> bỏ {name}")
if not runs:
    raise SystemExit("❌ Không có hệ nào trong " + args.root)
wavs = os.path.join(runs[0][1][0], "wavs")
src = lambda i: os.path.join(wavs, f"sample_{i:03d}_src.wav")
common = sorted(i for i in set.intersection(*[set(r[2]) for _, r in runs]) if os.path.exists(src(i)))
ids = args.ids
if not ids:
    ok = [i for i in common if 4.0 <= sf.info(src(i)).duration <= 9.0] or common
    ids = [ok[int((k + 0.5) * len(ok) / args.n)] for k in range(min(args.n, len(ok)))]
bad = [i for i in ids if i not in common]
if bad:
    raise SystemExit(f"❌ Câu không có đủ ở mọi hệ: {bad}")

out = ["<!doctype html><html lang='vi'><meta charset='utf-8'><title>Nghe thử S2ST Việt–Anh</title>",
       "<style>body{font:17px/1.5 Arial,sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1b2230}"
       "section{border-top:1px solid #d5dbe5;padding:14px 0}.r{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin:8px 0}"
       ".r b{width:210px}audio{height:36px}.m{background:#d6e4f7;padding:4px 8px;border-radius:6px}p{margin:4px 0}</style>",
       "<h1>Nghe thử: dịch nói Việt → Anh</h1><p>Câu được lấy cách đều trong tập test, không chọn theo điểm.</p>"]
for k, i in enumerate(ids, 1):
    s0 = runs[0][1][2][i]
    out += [f"<section><h2>Câu {k} <small>(mẫu {i})</small></h2><p>🇻🇳 {html.escape(s0['src_vi'])}</p>"
            f"<p>🇬🇧 {html.escape(s0['ref'])}</p>", f"<div class='r'><b>Audio Việt gốc</b>{player(src(i))}</div>"]
    for name, (_, _, smp) in runs:
        c = "r m" if name.startswith("Hệ của em") else "r"
        out.append(f"<div class='{c}'><b>{name}</b>{player(smp[i]['gen_wav'])}</div>")
    out.append("</section>")
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
open(args.out, "w", encoding="utf-8").write("\n".join(out))
print(f"📁 {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) — câu {ids}")

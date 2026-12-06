#!/usr/bin/env python3
"""Gộp mọi kết quả benchmark (metrics.json) trong các thư mục outputs/benchmark*/ thành MỘT bảng.

Dùng sau khi chạy Case 4 nhiều lần với --output-dir khác nhau (benchmark_old, benchmark_fix, benchmark_cv27...),
cộng baseline (benchmark, benchmark_strong):
    python tools/collect_bench.py                 # quét outputs/benchmark*
    python tools/collect_bench.py --out outputs/bench_all.md
Cột "Mất ở TTS" = S2TT-BLEU − ASR-BLEU (điểm mất ở khâu sinh tiếng nói, khi cùng bản dịch).
Lưu ý: RTF chỉ so được giữa các lần chạy trên GPU KHÔNG dùng chung với job khác.
"""
import argparse
import glob
import json
import math
import os


def _f(x, nd=2):
    try:
        v = float(x)
        return "—" if math.isnan(v) else f"{v:.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def load_rows(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(pattern, "**", "metrics.json"), recursive=True)):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        run = os.path.basename(os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)).startswith("case_")
                               else os.path.dirname(p))
        case_dir = os.path.basename(os.path.dirname(p))
        s2tt = d.get("corpus_s2tt_bleu", d.get("semantic_s2tt_bleu"))
        asr = d.get("corpus_asr_bleu")
        loss = None
        try:
            loss = float(s2tt) - float(asr)
        except (TypeError, ValueError):
            pass
        rows.append({
            "run": run, "case_dir": case_dir, "name": d.get("case_name", case_dir),
            "n": d.get("num_samples"), "s2tt": s2tt, "asr": asr, "loss": loss,
            "secs": d.get("avg_secs_timbre"), "rtf": d.get("avg_rtf"), "gt": d.get("gt_audio_asr_bleu"),
            "path": p,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs", help="thư mục chứa các outputs/benchmark*")
    ap.add_argument("--glob", default="benchmark*", help="mẫu tên thư mục kết quả")
    ap.add_argument("--out", default="outputs/bench_all.md")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, a.glob))):
        if os.path.isdir(d):
            rows += load_rows(d)
    # bỏ bản sao 'case_6' / 'case_7' (thư mục chuẩn) khi đã có thư mục biến thể chi tiết cùng run
    detail = {(r["run"], r["case_dir"].split("_")[1]) for r in rows if r["case_dir"].count("_") >= 2}
    rows = [r for r in rows if not (r["case_dir"].count("_") == 1 and (r["run"], r["case_dir"].split("_")[1]) in detail
                                    and r["case_dir"] in ("case_6", "case_7"))]
    rows.sort(key=lambda r: -(float(r["asr"]) if r["asr"] is not None else -1))
    hdr = "| Thư mục kết quả | Hệ | Số câu | S2TT-BLEU | ASR-BLEU | Mất ở TTS | SECS | RTF |"
    lines = ["# Tổng hợp benchmark S2ST (FLEURS test Vi→En)", "", hdr, "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in rows:
        name = r["name"] + (f" (audio gốc {_f(r['gt'])})" if r["gt"] is not None else "")
        lines.append(f"| {r['run']} | {name} | {r['n'] or '—'} | {_f(r['s2tt'])} | {_f(r['asr'])} | "
                     f"{_f(-r['loss']) if r['loss'] is not None else '—'} | {_f(r['secs'], 3)} | {_f(r['rtf'], 3)} |")
    lines += ["", "Mất ở TTS = ASR-BLEU − S2TT-BLEU (âm = mất điểm khi sinh tiếng nói). RTF chỉ so được giữa các lần "
              "chạy trên GPU không dùng chung với job khác."]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n📁 Đã lưu: {a.out}")


if __name__ == "__main__":
    main()

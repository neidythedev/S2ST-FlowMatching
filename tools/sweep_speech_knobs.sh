#!/usr/bin/env bash
# Quét núm SUY LUẬN của khâu tiếng nói (không train lại): tốc độ nói (length_scale) x đọc số thành chữ.
# Mỗi cấu hình = Case 4 trên 50 câu FLEURS test, _fix + cfm_en + nhiệt độ 0.667, khối dịch yếu (PhoWhisper-small + NLLB).
# Dùng: bash tools/sweep_speech_knobs.sh            -> chạy tuần tự, log ở logs/sweep_speech.log
#       bash tools/sweep_speech_knobs.sh show       -> in bảng kết quả
set -u
cd "$(dirname "$0")/.."
BR=checkpoints/bridge_vien_mas_fix-best.pth
CFM=checkpoints/cfm_en-best.pth
CONFIGS="1.0:0 1.0:1 1.1:1 1.2:1 1.1:0"

if [ "${1:-}" = "show" ]; then
  printf "%-28s %8s %8s %6s %6s\n" "cấu hình" "ASR-BLEU" "S2TT" "SECS" "RTF"
  for d in outputs/sweep_ls*; do
    f=$(find "$d" -name metrics.json | head -1); [ -z "$f" ] && continue
    python - "$f" "$(basename "$d")" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
g = lambda k: s.get(k, float("nan"))
print(f"{sys.argv[2]:<28} {g('corpus_asr_bleu'):>8} {g('semantic_s2tt_bleu'):>8} {g('avg_secs_timbre'):>6} {g('avg_rtf'):>6}")
PY
  done
  echo "Mốc: _fix t0.667 (length_scale 1.0, không đọc số) = 17.08"
  exit 0
fi

[ -f "$BR" ] || { echo "❌ Thiếu $BR -> bash run.sh restore bridge_vien_mas_fix"; exit 1; }
[ -f "$CFM" ] || { echo "❌ Thiếu $CFM -> bash run.sh restore cfm_en"; exit 1; }
for c in $CONFIGS; do
  ls_=${c%%:*}; sn=${c##*:}
  name="sweep_ls${ls_}_num${sn}"
  extra=""; [ "$sn" = "1" ] && extra="--spoken-norm"
  echo "===== $name (length_scale $ls_, đọc số $sn) — $(date +%H:%M) ====="
  python eval_benchmark.py --case 4 --num-samples 50 --split test \
    --bridge-ckpt "$BR" --cfm-ckpt "$CFM" --temperature 0.667 \
    --length-scale "$ls_" $extra --output-dir "outputs/$name"
  echo "===== XONG $name ====="
done
echo "🏁 Quét xong. Xem bảng: bash tools/sweep_speech_knobs.sh show"

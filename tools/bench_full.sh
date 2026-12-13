#!/usr/bin/env bash
# ==============================================================================
# BENCHMARK ĐẦY ĐỦ (13/12) — theo tổng quan tài liệu (docs/research/TONG_QUAN_TAI_LIEU.md):
#   * N câu FLEURS vi->en test (mặc định 350 thay vì 50) -> đủ lớn để thấy khác biệt ~1-2 BLEU
#   * hệ đề xuất chạy 3 seed (trung bình ± độ lệch), các hệ khác 1 lần (tất định hoặc gần tất định)
#   * sau khi sinh: chấm lại MỌI hệ cùng một cách — Whisper-large-v3 + chuẩn hóa Whisper, paired bootstrap,
#     UTMOS, trần audio Anh thật (tools/rescore_s2st.py)
# Mỗi bước ghi vào outputs/full/<tên>; đã có metrics.json thì BỎ QUA (chạy lại an toàn sau khi bị ngắt).
#
# Dùng:  bash tools/bench_full.sh gen <nhóm> [N]   nhóm: s2a | s2a_strong | xtts | f5 | cascade_strong | seamless | adapter
#                                                  | gold (câu tham chiếu vào S2A) | charonly (ablation, cần train trước) | all
#        bash tools/bench_full.sh score [N]        chấm lại tất cả những gì đã sinh -> outputs/full/rescore.md
#        bash tools/bench_full.sh status           xem cái nào đã xong
# Chỉ MỘT tài khoản GPU: chạy TỪNG nhóm một, ngồi theo dõi; không chạy song song.
# ==============================================================================
set -u
cd "$(dirname "$0")/.."
N_DEFAULT=350
OUT=outputs/full
BR=checkpoints/bridge_vien_mas_fix-best.pth
CFM=checkpoints/cfm_en-best.pth
AD=checkpoints/adapter_nllb_kd-best.pth
BR_CO=checkpoints/bridge_vien_mas_charonly-best.pth
S2A_ARGS="--bridge-ckpt $BR --cfm-ckpt $CFM --temperature 0.667 --spoken-norm"
mkdir -p "$OUT" logs

run_one () {   # run_one <tên> <case> <s2tt_mode> <mt_model> [tham số thêm...]
  local name=$1 case=$2 mode=$3 mt=$4; shift 4
  if find "$OUT/$name" -name metrics.json 2>/dev/null | grep -q .; then
    echo "⏭️  $name đã có kết quả — bỏ qua"; return 0
  fi
  echo "===== BẮT ĐẦU $name (case $case, $N câu) — $(date +%H:%M) ====="
  bash run.sh eval "$case" "$mode" "$N" "$mt" --split test --output-dir "$OUT/$name" "$@"
  echo "===== XONG $name — $(date +%H:%M) ====="
}

gen () {
  local g=$1
  case "$g" in
    s2a)            for s in 0 1 2; do run_one "s2a_weak_s$s" 4 both auto $S2A_ARGS --seed $s; done ;;
    s2a_strong)     for s in 0 1 2; do run_one "s2a_strong_s$s" 4 both auto $S2A_ARGS --seed $s \
                      --sem-asr-model vinai/PhoWhisper-large --sem-mt vinai; done ;;
    xtts)           run_one xtts_weak xtts 3step nllb --vi-asr-models vinai/PhoWhisper-small ;;
    f5)             run_one f5_weak f5 3step nllb --vi-asr-models vinai/PhoWhisper-small ;;
    cascade_strong) run_one xtts_strong xtts 3step vinai --vi-asr-models vinai/PhoWhisper-large ;;
    seamless)       run_one seamless 5 both auto ;;
    adapter)        [ -f "$AD" ] || { echo "❌ Thiếu $AD"; return 1; }
                    for s in 0 1 2; do run_one "s2a_adapter_s$s" 4 both auto $S2A_ARGS --seed $s --adapter-ckpt "$AD"; done ;;
    gold)           run_one s2a_gold 4 both auto $S2A_ARGS --seed 0 --gold-text ;;
    charonly)       [ -f "$BR_CO" ] || { echo "❌ Thiếu $BR_CO (train: bash run.sh start bridge_vien_mas_charonly --fresh)"; return 1; }
                    for s in 0 1 2; do run_one "charonly_weak_s$s" 4 both auto --bridge-ckpt "$BR_CO" --cfm-ckpt $CFM \
                      --temperature 0.667 --spoken-norm --seed $s; done ;;
    all)            for x in s2a xtts f5 seamless s2a_strong cascade_strong adapter; do gen $x; done ;;
    *) echo "Nhóm không hợp lệ: $g"; exit 1 ;;
  esac
}

runs_of () {   # danh sách thư mục đã có của một tiền tố, nối bằng dấu phẩy
  ls -d $OUT/$1* 2>/dev/null | while read d; do find "$d" -name metrics.json | grep -q . && echo "$d"; done | paste -sd, -
}

case "${1:-status}" in
  gen)
    N=${3:-$N_DEFAULT}
    G=${2:-s2a}
    # Nhóm dùng khối sinh tiếng nói của mình -> BẮT BUỘC có checkpoint (trước đây chỉ cảnh báo -> 3 seed lỗi trong 1 phút)
    if [[ "$G" == s2a* || "$G" == gold || "$G" == adapter || "$G" == charonly || "$G" == all ]]; then
      for f in "$BR" "$CFM"; do
        [ -f "$f" ] || { echo "❌ Thiếu $f -> bash run.sh restore bridge_vien_mas_fix ; bash run.sh restore cfm_en"; exit 1; }
      done
    fi
    gen "${2:-s2a}"
    echo "🏁 Xong nhóm ${2:-s2a}. Xem: bash tools/bench_full.sh status"
    ;;
  score)
    ARGS=()
    BASE=""
    add () { local r; r=$(runs_of "$2"); if [ -n "$r" ]; then ARGS+=(--run "$1=$r"); [ -z "$BASE" ] && BASE="$1"; fi; }
    add "XTTS-v2 (khối dịch nhẹ)" xtts_weak
    add "S2A đề xuất (khối dịch nhẹ)" s2a_weak_s
    add "S2A + adapter (không chữ Việt)" s2a_adapter_s
    add "F5-TTS (khối dịch nhẹ)" f5_weak
    add "SeamlessM4T-v2" seamless
    add "Cascade mạnh XTTS" xtts_strong
    add "S2A đề xuất (khối dịch mạnh)" s2a_strong_s
    add "ABLATION: S2A chỉ ký tự (khối dịch nhẹ)" charonly_weak_s
    add "S2A + chữ vàng (trần khâu tiếng nói)" s2a_gold
    [ ${#ARGS[@]} -gt 0 ] || { echo "❌ Chưa có kết quả nào trong $OUT"; exit 1; }
    pip install sacrebleu soundfile -q 2>/dev/null || true
    python -u tools/rescore_s2st.py "${ARGS[@]}" --baseline "$BASE" --utmos --blaser --gt --out "$OUT/rescore" \
      2>&1 | tee logs/rescore_full.log
    ;;
  status)
    for d in $OUT/*/; do
      m=$(find "$d" -name metrics.json | head -1)
      if [ -n "$m" ]; then echo "✅ $(basename $d): $(python -c "import json;d=json.load(open('$m'));print(len(d.get('samples',[])),'câu')")"
      else echo "⏳ $(basename $d): chưa xong"; fi
    done
    ;;
  *) echo "Dùng: gen <nhóm> [N] | score | status"; exit 1 ;;
esac

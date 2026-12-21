#!/usr/bin/env bash
set -uo pipefail
GPU_ID="$1"
shift
MODELS=("$@")

cd ~/notebooks/TA-TI-Kel04
export CUDA_VISIBLE_DEVICES="$GPU_ID"
OUT_ROOT="training/hasil_grid/split_80_10_10"
mkdir -p "$OUT_ROOT"

kirim_alert() {
  local PESAN="$1"
  python3 training/kirim_wa.py --message "$PESAN" || true
}

cek_gpu_aktif() {
  local GPU_ERR
  if ! GPU_ERR=$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader 2>&1); then
    echo "[ERROR] GPU ${GPU_ID} / NVML GAGAL: ${GPU_ERR}"
    return 1
  fi
  if ! python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA False'" 2>/dev/null; then
    echo "[ERROR] PyTorch CUDA tidak tersedia di GPU ${GPU_ID}"
    return 1
  fi
  return 0
}

if ! cek_gpu_aktif; then
  kirim_alert "*[TA-TI-Kel04] ALERT: GPU ${GPU_ID} MATI / TIDAK TERDETEKSI*
Waktu : $(date '+%Y-%m-%d %H:%M:%S')
Antrean: ${MODELS[*]}
Status : Training dihentikan sebelum mulai (NVML/CUDA gagal). Mohon cek nvidia-smi atau restart container."
  exit 1
fi

echo "[GPU ${GPU_ID}] SIAP — memulai arsitektur: ${MODELS[*]}"

for MODEL in "${MODELS[@]}"; do
  for LR in 1e-4 5e-5 1e-5; do
    for BS in 16 32 64; do
      OUT_DIR="${OUT_ROOT}/${MODEL}_lr${LR}_bs${BS}"
      LOG_FILE="${OUT_ROOT}/log_${MODEL}_lr${LR}_bs${BS}.txt"

      if [ -f "${OUT_DIR}/final_summary.json" ]; then
        echo "[GPU ${GPU_ID} | SKIP] ${OUT_DIR} sudah selesai"
        continue
      fi

      if ! cek_gpu_aktif; then
        kirim_alert "*[TA-TI-Kel04] ALERT: GPU ${GPU_ID} MATI / NVML ERROR*
Waktu : $(date '+%Y-%m-%d %H:%M:%S')
Run   : ${MODEL}_lr${LR}_bs${BS}
Status : Berhenti otomatis sebelum run dimulai. Progres sebelumnya tetap aman (--resume)."
        exit 1
      fi

      echo "=========================================================="
      echo "[GPU ${GPU_ID} | START] ${MODEL} | lr=${LR} | bs=${BS} | workers=20"
      echo "=========================================================="
      python3 training/train.py \
        --model "$MODEL" \
        --mode freeze \
        --split 80_10_10 \
        --lr_adapter "$LR" \
        --batch_size "$BS" \
        --workers 20 \
        --out_dir "$OUT_DIR" \
        --require_gpu \
        --resume \
        2>&1 | tee "$LOG_FILE"
      RC=${PIPESTATUS[0]}

      if [ "$RC" -ne 0 ]; then
        if nvidia-smi -i "$GPU_ID" >/dev/null 2>&1; then
          PENYEBAB="Error runtime / OOM / crash pada train.py (GPU masih terdeteksi, exit code ${RC})"
        else
          PENYEBAB="GPU ${GPU_ID} / NVML TERPUTUS (exit code ${RC})"
        fi
        LAST_ERR=$(sed 's/.*\r//' "$LOG_FILE" 2>/dev/null | grep -v '^$' | tail -n 3 | head -c 250)
        kirim_alert "*[TA-TI-Kel04] ALERT TRAINING BERHENTI (GPU ${GPU_ID})*
Waktu   : $(date '+%Y-%m-%d %H:%M:%S')
Run     : ${MODEL}_lr${LR}_bs${BS}
Penyebab: ${PENYEBAB}
Log     : ${LAST_ERR}
Progres tersimpan di last_checkpoint.pth (lanjut pakai --resume)."
        exit "$RC"
      fi

      if [ -f "${OUT_DIR}/final_summary.json" ]; then
        python3 training/kirim_wa.py --mode model --out_dir "$OUT_DIR" --tag "${MODEL}_lr${LR}_bs${BS} (GPU ${GPU_ID})"
      fi
    done
  done
  python3 training/rekap_grid_search.py --models "$MODEL" --buat_grafik_param
  python3 training/kirim_wa.py --mode arsitektur --model "$MODEL" --root_dir "$OUT_ROOT" --gpu "$GPU_ID"
done

kirim_alert "*[TA-TI-Kel04] BATCH GPU ${GPU_ID} SELESAI SEMUA*
Waktu : $(date '+%Y-%m-%d %H:%M:%S')
Model : ${MODELS[*]}"
echo "[GPU ${GPU_ID}] SEMUA MODEL (${MODELS[*]}) SELESAI!"

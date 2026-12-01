#!/bin/bash
# ==============================================================================
# Grid Search Hyperparameter untuk 15 Model Ablasi (Mode FREEZE)
# Sesuai Tabel_Kombinasi_Arsitektur.pdf:
#   - 15 Arsitektur : h1..h9 (Hybrid), c1..c3 (ConvNeXt), v4..v6 (ViT)
#   - Learning Rate (Adapter / Head) : (1e-4 / 1e-3), (5e-5 / 1e-3), (1e-5 / 1e-3)
#   - Batch Size                     : 64, 32, 16
#   - Fixed Hyperparameter           : AdamW, Patience=5, Epoch=25, Imgsz=224,
#                                      Dropout=0.1/0.3 (Hybrid) & 0.3 (Baseline)
#   Total: 9 kombinasi per arsitektur (15 x 9 = 135 skenario)
#
# Cara pakai (dari ROOT repo, di dalam tmux):
#   bash eksperimen_split_resmi/run_grid_search.sh            # semua 15 model (135 run)
#   bash eksperimen_split_resmi/run_grid_search.sh h5         # 9 kombinasi untuk H5 saja
#   bash eksperimen_split_resmi/run_grid_search.sh h4 h5 c2   # hanya model H4, H5, C2
#   WORKERS=4 bash eksperimen_split_resmi/run_grid_search.sh h5
#   SPLIT=lama_76_12_12 bash eksperimen_split_resmi/run_grid_search.sh h5
# ==============================================================================
set -o pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
DATA_DIR=${DATA_DIR:-./CelebA_Spoof}
WORKERS=${WORKERS:-4}
SPLIT=${SPLIT:-80_10_10}
EPOCHS=${EPOCHS:-25}
PATIENCE=${PATIENCE:-5}
LR_HEAD=${LR_HEAD:-1e-3}
HASIL_ROOT="eksperimen_split_resmi/hasil_grid/split_$SPLIT"

# Pastikan split.csv sudah tersedia
if [ ! -f "eksperimen_split_resmi/split_$SPLIT/split.csv" ]; then
    SKEMA=$([ "$SPLIT" = "80_10_10" ] && echo 80_10_10 || echo resmi)
    $PYTHON eksperimen_split_resmi/buat_split.py --data_dir "$DATA_DIR" --skema "$SKEMA" --cek_file || exit 1
fi

if [ $# -ge 1 ]; then
    DAFTAR_MODEL=("$@")
else
    DAFTAR_MODEL=(h1 h2 h3 h4 h5 h6 h7 h8 h9 c1 c2 c3 v4 v5 v6)
fi

LRS=(1e-4 5e-5 1e-5)
BATCHES=(64 32 16)

TOTAL_RUN=$((${#DAFTAR_MODEL[@]} * ${#LRS[@]} * ${#BATCHES[@]}))
SELESAI=(); DILEWATI=(); GAGAL=()
IDX=0

echo "================================================================================"
echo "GRID SEARCH HYPERPARAMETER (MODE: FREEZE)"
echo "Model       : ${DAFTAR_MODEL[*]} (${#DAFTAR_MODEL[@]} arsitektur)"
echo "LR Adapter  : ${LRS[*]} (LR Head: $LR_HEAD)"
echo "Batch Size  : ${BATCHES[*]}"
echo "Fixed       : AdamW | Patience=$PATIENCE | Epochs=$EPOCHS | Imgsz=224 | Dropout=0.1/0.3"
echo "Split       : $SPLIT | Workers: $WORKERS | Total Skenario: $TOTAL_RUN"
echo "Mulai       : $(date)"
echo "================================================================================"

mkdir -p "$HASIL_ROOT"

for model in "${DAFTAR_MODEL[@]}"; do
    for lr in "${LRS[@]}"; do
        for bs in "${BATCHES[@]}"; do
            IDX=$((IDX + 1))
            TAG="${model}_lr${lr}_bs${bs}"
            OUT_DIR="$HASIL_ROOT/$TAG"
            LOG_FILE="$HASIL_ROOT/log_${TAG}.txt"

            if [ -f "$OUT_DIR/final_summary.json" ]; then
                echo "[$IDX/$TOTAL_RUN] [LEWATI] $TAG sudah selesai."
                DILEWATI+=("$TAG")
                continue
            fi

            echo ""
            echo "================================================================================"
            echo "[$IDX/$TOTAL_RUN] >>> MULAI: $TAG | $(date)"
            echo ">>> Output : $OUT_DIR"
            echo "================================================================================"

            if $PYTHON eksperimen_split_resmi/train.py \
                --model "$model" \
                --mode freeze \
                --split "$SPLIT" \
                --data_dir "$DATA_DIR" \
                --out_dir "$OUT_DIR" \
                --epochs "$EPOCHS" \
                --batch_size "$bs" \
                --lr_adapter "$lr" \
                --lr_head "$LR_HEAD" \
                --patience "$PATIENCE" \
                --workers "$WORKERS" \
                --resume 2>&1 | tee -a "$LOG_FILE"; then
                SELESAI+=("$TAG")
                echo "[$IDX/$TOTAL_RUN] >>> SELESAI: $TAG | $(date)"
                $PYTHON eksperimen_split_resmi/kirim_wa.py --out_dir "$OUT_DIR" --tag "$TAG" || true
            else
                GAGAL+=("$TAG")
                echo "[$IDX/$TOTAL_RUN] >>> [GAGAL] $TAG | lanjut ke kombinasi berikutnya..."
                $PYTHON eksperimen_split_resmi/kirim_wa.py --tag "$TAG" --message "[TA-TI-Kel4] GAGAL pada $TAG. Cek log: $LOG_FILE" || true
            fi
        done
    done
done

echo ""
echo "================================================================================"
echo "RINGKASAN GRID SEARCH SELESAI: $(date)"
echo "  Selesai baru : ${#SELESAI[@]}"
echo "  Dilewati     : ${#DILEWATI[@]}"
echo "  Gagal        : ${#GAGAL[@]}"
if [ ${#GAGAL[@]} -gt 0 ]; then
    echo "  Daftar gagal : ${GAGAL[*]}"
fi
echo "================================================================================"

# Otomatis rekap hasil ke CSV
$PYTHON eksperimen_split_resmi/rekap_grid_search.py --split "$SPLIT" || true


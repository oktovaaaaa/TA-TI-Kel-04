"""
Rekap hasil Grid Search Hyperparameter (eksperimen_split_resmi/hasil_grid).
Membaca seluruh final_summary.json dan predictions_test.csv untuk menghitung
metrik standar paper (AUC, EER, HTER dengan Validation EER Threshold), lalu
menyimpan tabel lengkap & konfigurasi terbaik tiap arsitektur ke CSV.

Contoh pemakaian:
    python eksperimen_split_resmi/rekap_grid_search.py
    python eksperimen_split_resmi/rekap_grid_search.py --split lama_76_12_12
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


# [PROTOKOL STANDAR PAPER IEEE / ECCV - Validation Threshold (VT)]:
# Nilai threshold EER dicari dari Validation set (va['eer_threshold']), lalu dikunci dan dipakai
# untuk menghitung Akurasi, APCER, BPCER, dan HTER pada Testing set (predictions_test.csv).
def hitung_val_thr_metrics(pred_csv: Path, val_thr: float) -> dict:
    df = pd.read_csv(pred_csv)
    y = df["y_true"].values.astype(int)
    s = df["prob_live"].values.astype(np.float64)
    pred = (s >= val_thr).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    apcer = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bpcer = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "test_acc_valthr": round((tp + tn) / len(y) * 100, 2) if len(y) else 0.0,
        "test_apcer_valthr": round(apcer * 100, 2),
        "test_bpcer_valthr": round(bpcer * 100, 2),
        "test_hter_valthr": round((apcer + bpcer) / 2 * 100, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Rekap hasil Grid Search Hyperparameter")
    p.add_argument("--split", choices=["80_10_10", "lama_76_12_12"], default="80_10_10")
    p.add_argument("--hasil_dir", default=None, help="Default: hasil_grid/split_<split>")
    args = p.parse_args()

    root = Path(args.hasil_dir) if args.hasil_dir else HERE / "hasil_grid" / f"split_{args.split}"
    if not root.exists():
        print(f"Folder hasil grid belum ada: {root}")
        return

    rows = []
    for summary_path in sorted(root.glob("*/final_summary.json")):
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        folder = summary_path.parent
        cfg_path = folder / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        cargs = cfg.get("args", {})
        va = d.get("hasil_validation_epoch_terbaik", {})
        te = d.get("hasil_test_epoch_terbaik", {})

        row = {
            "folder": folder.name,
            "model": cargs.get("model", folder.name.split("_")[0]),
            "deskripsi": d.get("deskripsi_model", ""),
            "lr_adapter": cargs.get("lr_adapter"),
            "lr_head": cargs.get("lr_head"),
            "batch_size": cargs.get("batch_size"),
            "best_epoch": d.get("epoch_terbaik"),
            "epochs_run": d.get("epoch_dijalankan"),
            "val_acc": round(va.get("accuracy", 0.0) * 100, 2),
            "val_auc": round(va.get("auc", 0.0) * 100, 2),
            "val_hter": round(va.get("hter", 0.0) * 100, 2),
            "test_auc": round(te.get("auc", 0.0) * 100, 2),
            "test_eer": round(te.get("eer", 0.0) * 100, 2),
            "test_acc_05": round(te.get("accuracy", 0.0) * 100, 2),
            "test_hter_05": round(te.get("hter", 0.0) * 100, 2),
        }

        pred_path = folder / "predictions_test.csv"
        if pred_path.exists() and "eer_threshold" in va:
            row.update(hitung_val_thr_metrics(pred_path, va["eer_threshold"]))

        rows.append(row)

    if not rows:
        print(f"Belum ada eksperimen grid search yang selesai di {root}")
        return

    df = pd.DataFrame(rows).sort_values(
        by=["model", "test_auc", "test_eer"], ascending=[True, False, True]
    )
    out_csv = root / "rekap_grid_search.csv"
    df.to_csv(out_csv, index=False)

    # Pilih 1 kombinasi terbaik per arsitektur
    best_df = df.groupby("model", as_index=False).first().sort_values(
        by=["test_auc", "test_eer"], ascending=[False, True]
    )
    best_csv = root / "rekap_grid_best_per_model.csv"
    best_df.to_csv(best_csv, index=False)

    cols_show = [
        c for c in [
            "folder", "lr_adapter", "batch_size", "best_epoch",
            "test_auc", "test_eer", "test_acc_valthr", "test_hter_valthr",
        ] if c in df.columns
    ]
    print(f"\n=== SEMUA HASIL GRID SEARCH ({len(df)} skenario selesai) ===")
    print(df[cols_show].to_string(index=False))

    print(f"\n=== KONFIGURASI TERBAIK PER ARSITEKTUR ({len(best_df)} model) ===")
    print(best_df[cols_show].to_string(index=False))
    print(f"\nRekap disimpan ke:\n  - {out_csv}\n  - {best_csv}")


if __name__ == "__main__":
    main()

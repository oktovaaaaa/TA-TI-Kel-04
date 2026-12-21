"""
Rekap hasil Grid Search Hyperparameter & Pembuat Grafik Otomatis Bab 4
======================================================================
Membaca seluruh final_summary.json, config.json, training_history.csv, dan
predictions_test.csv pada training/hasil_grid/split_<split>, lalu:
  1. Menyimpan rekap_grid_search.csv & rekap_grid_best_per_model.csv
     (termasuk Total/Trainable/Frozen Param, % Trainable, GFLOPs, Throughput, HTER).
  2. Otomatis membuat 6 grafik standar Bab 4 di folder grafik_rekap/:
       - 01_Grid_Search_Heatmap.png                   (Gambar 4.1)
       - 02_Confusion_Matrix_Best.png                 (Gambar 4.2)
       - 03_ROC_Curve_Best.png                        (Gambar 4.3)
       - 04_Training_History_Best.png                 (Gambar 4.5)
       - 05_Perbandingan_HTER_dan_Throughput_Best.png (Gambar 4.6)
       - 06_Tradeoff_HTER_vs_GFLOPs_Best.png          (Gambar 4.4)

Contoh pemakaian:
    python training/rekap_grid_search.py
    python training/rekap_grid_search.py --models h1 h2 h3
    python training/rekap_grid_search.py --buat_grafik_param
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import GFLOPS_MODEL, hitung_kalibrasi  # noqa: E402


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

    def _bagi(a, b):
        return (a / b) if b > 0 else 0.0

    apcer = _bagi(fp, tn + fp)
    bpcer = _bagi(fn, tp + fn)
    prec_live = _bagi(tp, tp + fp)
    rec_live = _bagi(tp, tp + fn)
    f1_live = _bagi(2 * prec_live * rec_live, prec_live + rec_live)
    prec_spoof = _bagi(tn, tn + fn)
    rec_spoof = _bagi(tn, tn + fp)
    f1_spoof = _bagi(2 * prec_spoof * rec_spoof, prec_spoof + rec_spoof)
    kal = hitung_kalibrasi(y, s)
    return {
        "test_tp_valthr": tp,
        "test_tn_valthr": tn,
        "test_fp_valthr": fp,
        "test_fn_valthr": fn,
        "test_acc_valthr": round(_bagi(tp + tn, len(y)) * 100, 2),
        "test_precision_live_valthr": round(prec_live * 100, 2),
        "test_recall_live_valthr": round(rec_live * 100, 2),
        "test_f1_live_valthr": round(f1_live * 100, 2),
        "test_precision_spoof_valthr": round(prec_spoof * 100, 2),
        "test_recall_spoof_valthr": round(rec_spoof * 100, 2),
        "test_f1_spoof_valthr": round(f1_spoof * 100, 2),
        "test_precision_macro_valthr": round((prec_live + prec_spoof) / 2 * 100, 2),
        "test_recall_macro_valthr": round((rec_live + rec_spoof) / 2 * 100, 2),
        "test_f1_macro_valthr": round((f1_live + f1_spoof) / 2 * 100, 2),
        "test_apcer_valthr": round(apcer * 100, 2),
        "test_bpcer_valthr": round(bpcer * 100, 2),
        "test_hter_valthr": round((apcer + bpcer) / 2 * 100, 2),
        "test_ece": round(kal["ece"], 6),
        "test_brier": round(kal["brier_score"], 6),
    }


def _urutan_model(kode: str):
    k = str(kode).lower()
    grup = {"h": 0, "c": 1, "v": 2}.get(k[:1], 3)
    num = int("".join(ch for ch in k[1:] if ch.isdigit()) or 99)
    return (grup, num, k)


def _metric_hter(row) -> float:
    v = row.get("test_hter_valthr")
    return float(v) if pd.notna(v) else float(row.get("test_hter_05", 0.0))


def _metric_acc(row) -> float:
    v = row.get("test_acc_valthr")
    return float(v) if pd.notna(v) else float(row.get("test_acc_05", 0.0))


def plot_01_grid_heatmap(df: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(df["model"].unique(), key=_urutan_model)
    n_mod = len(models)
    ncols = min(3, n_mod)
    nrows = math.ceil(n_mod / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.3 * nrows), squeeze=False)
    lrs = sorted(df["lr_adapter"].dropna().unique(), reverse=True)
    bss = sorted(df["batch_size"].dropna().unique())

    for idx, m in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["model"] == m]
        mat_hter = np.full((len(lrs), len(bss)), np.nan)
        mat_acc = np.full((len(lrs), len(bss)), np.nan)
        for _, r in sub.iterrows():
            if r["lr_adapter"] in lrs and r["batch_size"] in bss:
                ri = lrs.index(r["lr_adapter"])
                ci = bss.index(r["batch_size"])
                mat_hter[ri, ci] = _metric_hter(r)
                mat_acc[ri, ci] = _metric_acc(r)

        valid = mat_hter[~np.isnan(mat_hter)]
        vmin = float(valid.min()) if len(valid) else 0.0
        vmax = float(valid.max()) if len(valid) else 1.0
        if vmax == vmin:
            vmax = vmin + 0.1

        im = ax.imshow(mat_hter, cmap="YlOrRd", vmin=vmin, vmax=vmax, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Test HTER (%)")
        ax.set_xticks(range(len(bss)), [f"BS {int(b)}" for b in bss])
        ax.set_yticks(range(len(lrs)), [f"LR {lr:.0e}" for lr in lrs])
        ax.set_title(f"Arsitektur {m.upper()}", fontsize=11, fontweight="bold")

        best_val = vmin
        for ri in range(len(lrs)):
            for ci in range(len(bss)):
                h = mat_hter[ri, ci]
                a = mat_acc[ri, ci]
                if np.isnan(h):
                    ax.text(ci, ri, "-", ha="center", va="center", color="gray")
                else:
                    norm_v = (h - vmin) / (vmax - vmin)
                    txt_col = "white" if norm_v > 0.58 else "black"
                    weight = "bold" if abs(h - best_val) < 1e-6 else "normal"
                    ax.text(ci, ri, f"HTER {h:.2f}%\nAcc {a:.2f}%",
                            ha="center", va="center", fontsize=8.5, color=txt_col, fontweight=weight)

    for idx in range(n_mod, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Heatmap Grid Search Hyperparameter (Test HTER & Akurasi)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_02_confusion_matrix_best(best_df: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = best_df.sort_values(by="model", key=lambda s: s.map(_urutan_model))
    n_mod = len(rows)
    ncols = min(3, n_mod)
    nrows = math.ceil(n_mod / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows), squeeze=False)
    for idx, (_, r) in enumerate(rows.iterrows()):
        ax = axes[idx // ncols][idx % ncols]
        tp = int(r["test_tp_valthr"]) if pd.notna(r.get("test_tp_valthr")) else int(r["test_tp_05"])
        tn = int(r["test_tn_valthr"]) if pd.notna(r.get("test_tn_valthr")) else int(r["test_tn_05"])
        fp = int(r["test_fp_valthr"]) if pd.notna(r.get("test_fp_valthr")) else int(r["test_fp_05"])
        fn = int(r["test_fn_valthr"]) if pd.notna(r.get("test_fn_valthr")) else int(r["test_fn_05"])

        cm = np.array([[tn, fp], [fn, tp]])
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1], ["Pred Spoof", "Pred Live"], fontsize=9)
        ax.set_yticks([0, 1], ["Akt Spoof", "Akt Live"], fontsize=9)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm_norm[i, j] * 100:.2f}%\n({cm[i, j]:,})",
                        ha="center", va="center", fontsize=10,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
        ax.set_title(
            f"{r['model'].upper()} (LR {r['lr_adapter']:.0e}, BS {int(r['batch_size'])})\n"
            f"HTER {_metric_hter(r):.2f}% | Acc {_metric_acc(r):.2f}%",
            fontsize=10, fontweight="bold",
        )

    for idx in range(n_mod, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Confusion Matrix Testing Set — Model Terbaik per Arsitektur", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_03_roc_best(best_df: pd.DataFrame, root: Path, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = best_df.sort_values(by="model", key=lambda s: s.map(_urutan_model))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    curves = []
    for _, r in rows.iterrows():
        pred_csv = root / r["folder"] / "predictions_test.csv"
        if not pred_csv.exists():
            continue
        pdf = pd.read_csv(pred_csv)
        fpr, tpr, _ = roc_curve(pdf["y_true"].values.astype(int), pdf["prob_live"].values.astype(np.float64))
        lbl = f"{r['model'].upper()} (AUC={r['test_auc']:.2f}%, EER={r['test_eer']:.2f}%)"
        ax.plot(fpr, tpr, lw=2, label=lbl)
        curves.append((fpr, tpr))

    if not curves:
        plt.close(fig)
        return

    ax.plot([0, 1], [0, 1], ls=":", color="gray", label="Acak (AUC=50%)")
    ax.set_xlabel("False Positive Rate (APCER)")
    ax.set_ylabel("True Positive Rate (1 - BPCER)")
    ax.set_title("Perbandingan Kurva ROC pada Testing Set (Model Terbaik)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

    ins = ax.inset_axes([0.36, 0.28, 0.42, 0.38])
    for fpr, tpr in curves:
        ins.plot(fpr, tpr, lw=1.8)
    ins.set_xlim(0, 0.05)
    ins.set_ylim(0.90, 1.002)
    ins.set_title("Zoom FPR 0–5%", fontsize=8.5)
    ins.tick_params(labelsize=7.5)
    ins.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_04_training_history_best(best_df: pd.DataFrame, root: Path, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rows = best_df.sort_values(by="model", key=lambda s: s.map(_urutan_model))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("Validation Loss", "val_loss", 1.0, "Loss"),
        ("Validation HTER (%)", "val_hter", 100.0, "HTER (%)"),
        ("Validation Accuracy (%)", "val_accuracy", 100.0, "Accuracy (%)"),
        ("Validation AUC (%)", "val_auc", 100.0, "AUC (%)"),
    ]

    plotted = False
    for _, r in rows.iterrows():
        h_csv = root / r["folder"] / "training_history.csv"
        if not h_csv.exists():
            continue
        hdf = pd.read_csv(h_csv)
        lbl = f"{r['model'].upper()} (best ep {int(r['best_epoch'])})"
        for ax, (_, col, scale, _) in zip(axes.flat, panels):
            if col in hdf.columns:
                ax.plot(hdf["epoch"], hdf[col] * scale, marker="o", ms=3.5, lw=1.8, label=lbl)
                plotted = True

    if not plotted:
        plt.close(fig)
        return

    for ax, (title, _, _, ylabel) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Grafik Pelatihan (Validation) — Model Terbaik per Arsitektur", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_05_hter_vs_throughput(best_df: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = best_df.sort_values(by="model", key=lambda s: s.map(_urutan_model))
    labels = [r["model"].upper() for _, r in rows.iterrows()]
    hters = [_metric_hter(r) for _, r in rows.iterrows()]
    tputs = [float(r.get("test_throughput", 0.0) or 0.0) for _, r in rows.iterrows()]

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(max(7.5, 1.15 * len(labels) + 2.5), 5.2))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hters, width=w, color="#DC2626", alpha=0.85, label="Test HTER (%) — makin rendah makin baik")
    ax1.set_ylabel("Test HTER (%)", color="#DC2626", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#DC2626")
    ax1.set_xticks(x, labels, fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    for bar, val in zip(b1, hters):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, color="#991B1B")

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, tputs, width=w, color="#2563EB", alpha=0.85, label="Throughput (citra/detik) — makin tinggi makin cepat")
    ax2.set_ylabel("Throughput Inferensi (citra/detik)", color="#2563EB", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2563EB")
    for bar, val in zip(b2, tputs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, color="#1E40AF")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    ax1.set_title("Perbandingan Test HTER (%) dan Throughput Inferensi — Model Terbaik", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_06_tradeoff_hter_gflops(best_df: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = best_df.sort_values(by="model", key=lambda s: s.map(_urutan_model))
    gflops = [float(r["gflops"]) for _, r in rows.iterrows() if pd.notna(r.get("gflops"))]
    if not gflops:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    cmap = plt.cm.tab10
    for idx, (_, r) in enumerate(rows.iterrows()):
        if pd.isna(r.get("gflops")):
            continue
        gf = float(r["gflops"])
        ht = _metric_hter(r)
        tot_m = float(r.get("total_params", 30e6) or 30e6) / 1e6
        ax.scatter(gf, ht, s=max(90, tot_m * 3.2), color=cmap(idx % 10), alpha=0.85, edgecolors="black", lw=1.0, zorder=4)
        ax.annotate(
            f"{r['model'].upper()}\n({gf:.1f}G, {ht:.2f}%)",
            (gf, ht), textcoords="offset points", xytext=(8, 6), fontsize=8.5, fontweight="bold",
        )

    ax.set_xlabel("Kompleksitas Komputasi (GFLOPs, 1 citra 224×224)", fontweight="bold")
    ax.set_ylabel("Test HTER (%) — makin rendah makin baik", fontweight="bold")
    ax.set_title("Trade-off Test HTER (%) vs Kompleksitas Model (GFLOPs)", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Rekap hasil Grid Search Hyperparameter & Pembuat 6 Grafik Bab 4")
    p.add_argument("--split", choices=["80_10_10", "lama_76_12_12"], default="80_10_10")
    p.add_argument("--hasil_dir", default=None, help="Default: hasil_grid/split_<split>")
    p.add_argument("--models", nargs="*", default=None, help="Opsional: filter arsitektur tertentu, mis. --models h1 h2 h3")
    p.add_argument("--no_plots", action="store_true", help="Hanya buat CSV tanpa membuat grafik PNG")
    p.add_argument("--buat_grafik_param", action="store_true",
                   help="Sekalian buat parameter_breakdown.png untuk setiap arsitektur terbaik")
    args = p.parse_args()

    root = Path(args.hasil_dir) if args.hasil_dir else HERE / "hasil_grid" / f"split_{args.split}"
    if not root.exists():
        print(f"Folder hasil grid belum ada: {root}")
        return

    filter_set = {m.lower() for m in args.models} if args.models else None
    rows = []
    for summary_path in sorted(root.glob("*/final_summary.json")):
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        folder = summary_path.parent
        cfg_path = folder / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        cargs = cfg.get("args", {})
        par = d.get("parameter", cfg.get("parameter", {}))
        va = d.get("hasil_validation_epoch_terbaik", {})
        te = d.get("hasil_test_epoch_terbaik", {})

        model_code = str(cargs.get("model", folder.name.split("_")[0])).lower()
        if filter_set and model_code not in filter_set:
            continue

        best_pth = folder / "best_checkpoint.pth"
        ukuran_mb = d.get("ukuran_checkpoint_mb")
        if ukuran_mb is None and best_pth.exists():
            ukuran_mb = round(best_pth.stat().st_size / (1024 * 1024), 2)

        mem = d.get("memori_model", cfg.get("memori_model", {}))
        res = d.get("resource_runtime", {})
        max_vram_gb = res.get("max_vram_allocated_gb")
        if max_vram_gb is None:
            hist_csv = folder / "training_history.csv"
            if hist_csv.exists():
                try:
                    hdf = pd.read_csv(hist_csv, usecols=["gpu_peak_mem_gb"])
                    if hdf["gpu_peak_mem_gb"].notna().any():
                        max_vram_gb = round(float(hdf["gpu_peak_mem_gb"].max()), 2)
                except Exception:
                    pass

        tput = float(te.get("throughput_img_per_sec", 0.0) or 0.0)
        avg_img_lat = te.get("avg_image_latency_ms")
        if avg_img_lat is None and tput > 0:
            avg_img_lat = round(1000.0 / tput, 3)

        val_tput = float(va.get("throughput_img_per_sec", 0.0) or 0.0)
        val_img_lat = va.get("avg_image_latency_ms")
        if val_img_lat is None and val_tput > 0:
            val_img_lat = round(1000.0 / val_tput, 3)

        rinc = d.get("parameter_rincian", cfg.get("parameter_rincian", {}))
        cn = rinc.get("convnext", {})
        cn_st = cn.get("per_stage", {})
        vt = rinc.get("vit", {})
        sa = rinc.get("s_adapter", {})
        fu = rinc.get("fusi", {})
        cl = rinc.get("classifier", {})

        tot_p = par.get("total_parameters")
        row = {
            "folder": folder.name,
            "model": model_code,
            "deskripsi": d.get("deskripsi_model", ""),
            "lr_adapter": cargs.get("lr_adapter"),
            "lr_head": cargs.get("lr_head"),
            "batch_size": cargs.get("batch_size"),
            "best_epoch": d.get("epoch_terbaik"),
            "epochs_run": d.get("epoch_dijalankan"),
            "total_params": tot_p,
            "total_params_m": par.get("total_params_m", round(tot_p / 1e6, 3) if tot_p else None),
            "trainable_params": par.get("trainable_parameters"),
            "frozen_params": par.get("frozen_parameters"),
            "non_trainable_params": par.get("non_trainable_parameters", par.get("frozen_parameters")),
            "trainable_pct": par.get("trainable_percentage"),
            "convnext_frozen": cn.get("frozen"),
            "convnext_stage4_trainable": cn_st.get("stage_4", {}).get("trainable"),
            "convnext_token_proj_trainable": cn_st.get("token_proj", {}).get("trainable"),
            "vit_backbone_frozen": vt.get("frozen"),
            "vit_backbone_trainable": vt.get("trainable"),
            "s_adapter_convnext_trainable": sa.get("convnext", {}).get("trainable"),
            "s_adapter_vit_trainable": sa.get("vit", {}).get("trainable"),
            "s_adapter_total_trainable": sa.get("trainable"),
            "fusi_trainable": fu.get("trainable"),
            "classifier_trainable": cl.get("trainable"),
            "gflops": par.get("gflops", GFLOPS_MODEL.get(model_code)),
            "input_size_mb": mem.get("input_size_mb"),
            "fwd_bwd_size_mb": mem.get("forward_backward_pass_size_mb"),
            "params_size_mb": mem.get("params_size_mb"),
            "est_total_size_mb": mem.get("estimated_total_size_mb"),
            "ukuran_pth_mb": ukuran_mb,
            "max_vram_gb": max_vram_gb,
            "ram_process_mb": res.get("ram_process_mb"),
            "cpu_util_pct": res.get("cpu_util_pct"),
            "val_acc": round(va.get("accuracy", 0.0) * 100, 2),
            "val_precision_live": round(va.get("precision_live", 0.0) * 100, 2),
            "val_recall_live": round(va.get("recall_live", 0.0) * 100, 2),
            "val_f1_live": round(va.get("f1_live", 0.0) * 100, 2),
            "val_precision_spoof": round(va.get("precision_spoof", 0.0) * 100, 2),
            "val_recall_spoof": round(va.get("recall_spoof", 0.0) * 100, 2),
            "val_f1_spoof": round(va.get("f1_spoof", 0.0) * 100, 2),
            "val_precision_macro": round(va.get("precision_macro", 0.0) * 100, 2),
            "val_recall_macro": round(va.get("recall_macro", 0.0) * 100, 2),
            "val_f1_macro": round(va.get("f1_macro", 0.0) * 100, 2),
            "val_auc": round(va.get("auc", 0.0) * 100, 2),
            "val_eer": round(va.get("eer", 0.0) * 100, 2),
            "val_apcer": round(va.get("apcer", 0.0) * 100, 2),
            "val_bpcer": round(va.get("bpcer", 0.0) * 100, 2),
            "val_hter": round(va.get("hter", 0.0) * 100, 2),
            "val_ece": round(va["ece"], 6) if "ece" in va and va["ece"] is not None else None,
            "val_brier": round(va["brier_score"], 6) if "brier_score" in va and va["brier_score"] is not None else None,
            "val_fps": round(va.get("fps", val_tput), 2) if val_tput > 0 else None,
            "val_batch_latency_ms": round(va["avg_batch_latency_ms"], 2) if "avg_batch_latency_ms" in va else None,
            "val_image_latency_ms": round(val_img_lat, 3) if val_img_lat is not None else None,
            "test_auc": round(te.get("auc", 0.0) * 100, 2),
            "test_eer": round(te.get("eer", 0.0) * 100, 2),
            "test_acc_05": round(te.get("accuracy", 0.0) * 100, 2),
            "test_precision_live_05": round(te.get("precision_live", 0.0) * 100, 2),
            "test_recall_live_05": round(te.get("recall_live", 0.0) * 100, 2),
            "test_f1_live_05": round(te.get("f1_live", 0.0) * 100, 2),
            "test_precision_spoof_05": round(te.get("precision_spoof", 0.0) * 100, 2),
            "test_recall_spoof_05": round(te.get("recall_spoof", 0.0) * 100, 2),
            "test_f1_spoof_05": round(te.get("f1_spoof", 0.0) * 100, 2),
            "test_precision_macro_05": round(te.get("precision_macro", 0.0) * 100, 2),
            "test_recall_macro_05": round(te.get("recall_macro", 0.0) * 100, 2),
            "test_f1_macro_05": round(te.get("f1_macro", 0.0) * 100, 2),
            "test_hter_05": round(te.get("hter", 0.0) * 100, 2),
            "test_ece": round(te["ece"], 6) if "ece" in te and te["ece"] is not None else None,
            "test_brier": round(te["brier_score"], 6) if "brier_score" in te and te["brier_score"] is not None else None,
            "test_tp_05": te.get("tp", 0),
            "test_tn_05": te.get("tn", 0),
            "test_fp_05": te.get("fp", 0),
            "test_fn_05": te.get("fn", 0),
            "test_throughput": round(tput, 2),
            "test_fps": round(te.get("fps", tput), 2),
            "test_batch_latency_ms": round(te["avg_batch_latency_ms"], 2) if "avg_batch_latency_ms" in te else None,
            "test_image_latency_ms": round(avg_img_lat, 3) if avg_img_lat is not None else None,
            "single_image_latency_ms": res.get("single_image_latency_ms"),
            "single_image_fps": res.get("single_image_fps"),
        }

        val_pred_path = folder / "predictions_val.csv"
        if val_pred_path.exists() and (row["val_ece"] is None or row["val_brier"] is None):
            vpdf = pd.read_csv(val_pred_path)
            vkal = hitung_kalibrasi(vpdf["y_true"].values.astype(int), vpdf["prob_live"].values.astype(np.float64))
            row["val_ece"] = round(vkal["ece"], 6)
            row["val_brier"] = round(vkal["brier_score"], 6)

        pred_path = folder / "predictions_test.csv"
        if pred_path.exists() and "eer_threshold" in va:
            row.update(hitung_val_thr_metrics(pred_path, va["eer_threshold"]))
        elif pred_path.exists():
            pdf = pd.read_csv(pred_path)
            kal = hitung_kalibrasi(pdf["y_true"].values.astype(int), pdf["prob_live"].values.astype(np.float64))
            row["test_ece"] = round(kal["ece"], 6)
            row["test_brier"] = round(kal["brier_score"], 6)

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
            "test_ece", "test_brier", "gflops", "test_throughput",
        ] if c in df.columns
    ]
    print(f"\n=== SEMUA HASIL GRID SEARCH ({len(df)} skenario selesai) ===")
    print(df[cols_show].to_string(index=False))

    print(f"\n=== KONFIGURASI TERBAIK PER ARSITEKTUR ({len(best_df)} model) ===")
    print(best_df[cols_show].to_string(index=False))
    print(f"\nRekap CSV disimpan ke:\n  - {out_csv}\n  - {best_csv}")

    if not args.no_plots:
        grafik_dir = root / "grafik_rekap"
        grafik_dir.mkdir(parents=True, exist_ok=True)
        plot_01_grid_heatmap(df, grafik_dir / "01_Grid_Search_Heatmap.png")
        plot_02_confusion_matrix_best(best_df, grafik_dir / "02_Confusion_Matrix_Best.png")
        plot_03_roc_best(best_df, root, grafik_dir / "03_ROC_Curve_Best.png")
        plot_04_training_history_best(best_df, root, grafik_dir / "04_Training_History_Best.png")
        plot_05_hter_vs_throughput(best_df, grafik_dir / "05_Perbandingan_HTER_dan_Throughput_Best.png")
        plot_06_tradeoff_hter_gflops(best_df, grafik_dir / "06_Tradeoff_HTER_vs_GFLOPs_Best.png")
        print(f"\n6 Grafik Bab 4 otomatis disimpan di: {grafik_dir.resolve()}")

    if args.buat_grafik_param:
        from common import buat_model, rincian_parameter, plot_parameter_breakdown
        grafik_dir = root / "grafik_rekap"
        grafik_dir.mkdir(parents=True, exist_ok=True)
        for m_code in sorted(best_df["model"].unique(), key=_urutan_model):
            mdl = buat_model(m_code, "freeze", pretrained=False)
            rinc = rincian_parameter(mdl)
            p_out = grafik_dir / f"parameter_breakdown_{m_code}.png"
            plot_parameter_breakdown(rinc, f"Rincian Parameter {m_code.upper()} (Freeze)", p_out)
        print(f"Grafik parameter breakdown disimpan di: {grafik_dir.resolve()}")


if __name__ == "__main__":
    main()

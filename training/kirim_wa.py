"""
Mengirim notifikasi WhatsApp via Fonnte dengan 2 jenis pesan berbeda:
  1. [MODEL SELESAI]      : dikirim tiap 1 kombinasi hyperparameter selesai (--mode model --out_dir ...)
  2. [ARSITEKTUR SELESAI] : dikirim tiap 1 arsitektur penuh selesai (--mode arsitektur --model h1 --root_dir ...)

Membaca konfigurasi rahasia dari ~/.fonnte_env (atau environment variable):
  FONNTE_TOKEN="..."
  WA_TARGET="08xxxxxxxxxx"

Jika ~/.fonnte_env atau FONNTE_TOKEN tidak ada, script keluar diam (tidak menggagalkan training).
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


def load_env(env_path: Path) -> dict:
    env = dict(os.environ)
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _hitung_valthr(out_dir: Path, va: dict):
    pred_path = out_dir / "predictions_test.csv"
    if not (pred_path.exists() and "eer_threshold" in va):
        return None
    df = pd.read_csv(pred_path)
    y = df["y_true"].values.astype(int)
    s = df["prob_live"].values.astype(np.float64)
    pred = (s >= va["eer_threshold"]).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    apcer = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bpcer = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    acc_vt = (tp + tn) / len(y) * 100 if len(y) else 0.0
    hter_vt = (apcer + bpcer) / 2 * 100
    return {
        "acc": acc_vt,
        "apcer": apcer * 100,
        "bpcer": bpcer * 100,
        "hter": hter_vt,
    }


def format_model_summary(out_dir: Path, tag: str) -> str:
    """Format notifikasi WA ketika 1 MODEL (1 kombinasi LR x BS) selesai."""
    summary_path = out_dir / "final_summary.json"
    if not summary_path.exists():
        return f"*[MODEL SELESAI]* {tag} (final_summary.json tidak ditemukan)."

    d = json.loads(summary_path.read_text(encoding="utf-8"))
    va = d.get("hasil_validation_epoch_terbaik", {})
    te = d.get("hasil_test_epoch_terbaik", {})
    par = d.get("parameter", {})
    res = d.get("resource_runtime", {})
    waktu = d.get("waktu", {}).get("total_training", "-")
    best_ep = d.get("epoch_terbaik", "-")

    tr_line = ""
    hist_path = out_dir / "training_history.csv"
    if hist_path.exists() and isinstance(best_ep, int):
        hdf = pd.read_csv(hist_path)
        row = hdf[hdf["epoch"] == best_ep]
        if not row.empty:
            r = row.iloc[0]
            tr_line = (
                f"Train : Acc {r.get('train_accuracy', 0)*100:.2f}% | "
                f"HTER {r.get('train_hter', 0)*100:.2f}% | Loss {r.get('train_loss', 0):.4f}"
            )

    hp_line = ""
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cargs = json.loads(cfg_path.read_text(encoding="utf-8")).get("args", {})
        hp_line = (
            f"Config: LR {cargs.get('lr_adapter', '-')} / {cargs.get('lr_head', '-')} | "
            f"Batch {cargs.get('batch_size', '-')}"
        )

    lines = [
        f"*[TA-TI-Kel04] MODEL SELESAI: {tag}*",
        f"Arsitektur: {d.get('deskripsi_model', '-')}",
    ]
    if hp_line:
        lines.append(hp_line)
    lines.append(f"Epoch : {best_ep}/{d.get('epoch_dijalankan', '-')} | Waktu: {waktu}")
    if tr_line:
        lines.append(tr_line)
    lines.append(
        f"Val   : Acc {va.get('accuracy', 0)*100:.2f}% | AUC {va.get('auc', 0)*100:.2f}% | "
        f"HTER {va.get('hter', 0)*100:.2f}% | ECE {va.get('ece', 0):.4f}"
    )
    lines.append(
        f"Test  : AUC {te.get('auc', 0)*100:.2f}% | EER {te.get('eer', 0)*100:.2f}% | "
        f"F1m {te.get('f1_macro', 0)*100:.2f}% | ECE {te.get('ece', 0):.4f} | Brier {te.get('brier_score', 0):.4f}"
    )
    lines.append(
        f"Test (0.5)   : Acc {te.get('accuracy', 0)*100:.2f}% | APCER {te.get('apcer', 0)*100:.2f}% | "
        f"BPCER {te.get('bpcer', 0)*100:.2f}% | HTER {te.get('hter', 0)*100:.2f}%"
    )

    vt = _hitung_valthr(out_dir, va)
    if vt:
        lines.append(
            f"Test (ValThr): Acc {vt['acc']:.2f}% | APCER {vt['apcer']:.2f}% | "
            f"BPCER {vt['bpcer']:.2f}% | HTER {vt['hter']:.2f}%"
        )

    gf = par.get("gflops")
    vram = res.get("max_vram_allocated_gb")
    fps = res.get("single_image_fps") or te.get("throughput_img_per_sec")
    pth_mb = d.get("ukuran_checkpoint_mb")
    res_parts = []
    if gf is not None:
        res_parts.append(f"{gf} GFLOPs")
    if fps:
        res_parts.append(f"{fps:.1f} FPS")
    if vram is not None:
        res_parts.append(f"VRAM {vram} GB")
    if pth_mb is not None:
        res_parts.append(f"{pth_mb} MB")
    if res_parts:
        lines.append("Resource: " + " | ".join(res_parts))

    return "\n".join(lines)


def format_architecture_summary(root_dir: Path, model_code: str, gpu_label: str = "") -> str:
    """Format notifikasi WA ketika SELURUH kombinasi pada 1 ARSITEKTUR (mis. H1) selesai."""
    code = model_code.lower()
    rows = []
    desc = code.upper()
    total_sec = 0.0
    gflops = None
    total_params = None
    trainable_params = None
    trainable_pct = None

    for summary_path in sorted(root_dir.glob(f"{code}_*/final_summary.json")):
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        folder = summary_path.parent
        desc = d.get("deskripsi_model", desc)
        va = d.get("hasil_validation_epoch_terbaik", {})
        te = d.get("hasil_test_epoch_terbaik", {})
        par = d.get("parameter", {})
        gflops = gflops or par.get("gflops")
        total_params = total_params or par.get("total_parameters")
        trainable_params = trainable_params or par.get("trainable_parameters")
        trainable_pct = trainable_pct or par.get("trainable_percentage")
        total_sec += float(d.get("waktu", {}).get("total_training_detik", 0.0) or 0.0)

        cfg_path = folder / "config.json"
        cargs = json.loads(cfg_path.read_text(encoding="utf-8")).get("args", {}) if cfg_path.exists() else {}
        vt = _hitung_valthr(folder, va)
        test_hter = vt["hter"] if vt else te.get("hter", 0.0) * 100
        test_acc = vt["acc"] if vt else te.get("accuracy", 0.0) * 100

        rows.append({
            "folder": folder.name,
            "lr": cargs.get("lr_adapter", "-"),
            "bs": cargs.get("batch_size", "-"),
            "best_ep": d.get("epoch_terbaik", "-"),
            "val_hter": va.get("hter", 0.0) * 100,
            "test_hter": test_hter,
            "test_acc": test_acc,
            "test_auc": te.get("auc", 0.0) * 100,
            "test_eer": te.get("eer", 0.0) * 100,
        })

    if not rows:
        return f"*[TA-TI-Kel04] ARSITEKTUR SELESAI: {code.upper()}* (belum ada final_summary.json di {root_dir})"

    rows.sort(key=lambda r: (r["test_hter"], r["test_eer"], -r["test_auc"]))
    best = rows[0]
    jam = int(total_sec // 3600)
    mnt = int((total_sec % 3600) // 60)

    hdr = f"*[TA-TI-Kel04] ARSITEKTUR SELESAI: {code.upper()}*"
    if gpu_label:
        hdr += f" (GPU {gpu_label})"

    lines = [
        hdr,
        f"Nama : {desc}",
        f"Total model selesai: {len(rows)} kombinasi | Total waktu: {jam}j {mnt}m",
    ]
    if total_params and trainable_params:
        lines.append(
            f"Param: {total_params:,} | Trainable {trainable_params:,} ({trainable_pct}%)"
            + (f" | {gflops} GFLOPs" if gflops else "")
        )
    lines.append("")
    lines.append(
        f"*TERBAIK {code.upper()}:* `{best['folder']}` (ep {best['best_ep']})\n"
        f"  Val HTER {best['val_hter']:.2f}% | Test HTER {best['test_hter']:.2f}% | "
        f"Acc {best['test_acc']:.2f}% | AUC {best['test_auc']:.2f}% | EER {best['test_eer']:.2f}%"
    )
    lines.append("")
    lines.append("Ringkasan semua kombinasi (urut Test HTER):")
    for i, r in enumerate(rows, 1):
        lines.append(
            f"{i}. LR {r['lr']} BS {r['bs']}: HTER {r['test_hter']:.2f}% | Acc {r['test_acc']:.2f}% | EER {r['test_eer']:.2f}%"
        )
    lines.append("\nRekap CSV & 6 grafik Bab 4 otomatis dibuat oleh rekap_grid_search.py.")
    return "\n".join(lines)


def send_fonnte(token: str, target: str, message: str):
    data = urllib.parse.urlencode({"target": target, "message": message}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.fonnte.com/send",
        data=data,
        headers={"Authorization": token},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def main():
    p = argparse.ArgumentParser(description="Kirim notifikasi WA Fonnte (per model & per arsitektur)")
    p.add_argument("--mode", choices=["model", "arsitektur"], default="model")
    p.add_argument("--out_dir", default=None, help="Folder hasil 1 model (berisi final_summary.json)")
    p.add_argument("--root_dir", default=None, help="Folder root grid search (untuk --mode arsitektur)")
    p.add_argument("--model", default="", help="Kode arsitektur, mis. h1..h9, c1..c3, v4..v6")
    p.add_argument("--gpu", default="", help="Label GPU opsional, mis. 5")
    p.add_argument("--tag", default="", help="Label run/model")
    p.add_argument("--message", default=None, help="Pesan kustom langsung")
    p.add_argument("--dry_run", action="store_true", help="Cetak pesan tanpa mengirim ke Fonnte")
    p.add_argument("--env_file", default=str(Path.home() / ".fonnte_env"))
    args = p.parse_args()

    if args.message:
        msg = args.message
    elif args.mode == "arsitektur":
        if not args.root_dir or not args.model:
            print("[WA] --mode arsitektur membutuhkan --root_dir dan --model")
            return
        msg = format_architecture_summary(Path(args.root_dir), args.model, args.gpu)
    elif args.out_dir:
        msg = format_model_summary(Path(args.out_dir), args.tag or Path(args.out_dir).name)
    else:
        msg = f"[TA-TI-Kel04] Selesai: {args.tag}"

    if args.dry_run:
        print(msg)
        return

    env = load_env(Path(args.env_file))
    token = env.get("FONNTE_TOKEN", "").strip()
    target = env.get("WA_TARGET", "").strip()
    if not token or not target:
        return

    try:
        res = send_fonnte(token, target, msg)
        print(f"[WA] Notifikasi ({args.mode}) terkirim ke {target}: {res}")
    except Exception as e:
        print(f"[WA] Gagal mengirim notifikasi (tidak mengganggu training): {e}")


if __name__ == "__main__":
    main()

    """
Mengirim notifikasi WhatsApp via Fonnte setiap 1 model selesai dilatih.
Membaca konfigurasi rahasia dari ~/.fonnte_env (atau environment variable):
  FONNTE_TOKEN="..."
  WA_TARGET="0881080811110"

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


def format_summary(out_dir: Path, tag: str) -> str:
    summary_path = out_dir / "final_summary.json"
    if not summary_path.exists():
        return f"[TA-TI-Kel4] Model {tag} selesai (final_summary.json tidak ditemukan)."

    d = json.loads(summary_path.read_text(encoding="utf-8"))
    va = d.get("hasil_validation_epoch_terbaik", {})
    te = d.get("hasil_test_epoch_terbaik", {})
    waktu = d.get("waktu", {}).get("total_training", "-")
    best_ep = d.get("epoch_terbaik", "-")

    # Ambil metrik train pada best_epoch dari training_history.csv
    tr_line = ""
    hist_path = out_dir / "training_history.csv"
    if hist_path.exists() and isinstance(best_ep, int):
        hdf = pd.read_csv(hist_path)
        row = hdf[hdf["epoch"] == best_ep]
        if not row.empty:
            r = row.iloc[0]
            tr_acc = r.get("train_accuracy", 0) * 100
            tr_loss = r.get("train_loss", 0)
            tr_line = f"Train : Acc {tr_acc:.2f}% | Loss {tr_loss:.4f}"

    # Ambil info LR & Batch dari config.json jika ada
    hp_line = ""
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cargs = json.loads(cfg_path.read_text(encoding="utf-8")).get("args", {})
        hp_line = f"Config: LR {cargs.get('lr_adapter', '-')} / {cargs.get('lr_head', '-')} | Batch {cargs.get('batch_size', '-')}"

    lines = [
        f"*[TA-TI-Kel4] Training Selesai: {tag}*",
        f"Model : {d.get('deskripsi_model', '-')}",
    ]
    if hp_line:
        lines.append(hp_line)
    lines.append(f"Epoch : {best_ep}/{d.get('epoch_dijalankan', '-')} | Waktu: {waktu}")
    if tr_line:
        lines.append(tr_line)
    lines.append(
        f"Val   : Acc {va.get('accuracy', 0)*100:.2f}% | AUC {va.get('auc', 0)*100:.2f}% | "
        f"HTER {va.get('hter', 0)*100:.2f}% | Loss {va.get('loss', 0):.4f}"
    )
    lines.append(
        f"Test  : AUC {te.get('auc', 0)*100:.2f}% | EER {te.get('eer', 0)*100:.2f}% | Loss {te.get('loss', 0):.4f}"
    )
    lines.append(
        f"Test (0.5): Acc {te.get('accuracy', 0)*100:.2f}% | APCER {te.get('apcer', 0)*100:.2f}% | "
        f"BPCER {te.get('bpcer', 0)*100:.2f}% | HTER {te.get('hter', 0)*100:.2f}%"
    )

    pred_path = out_dir / "predictions_test.csv"
    if pred_path.exists() and "eer_threshold" in va:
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
        lines.append(
            f"Test (ValThr): Acc {acc_vt:.2f}% | APCER {apcer*100:.2f}% | BPCER {bpcer*100:.2f}% | HTER {hter_vt:.2f}%"
        )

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
    p = argparse.ArgumentParser(description="Kirim notifikasi WA Fonnte saat model selesai")
    p.add_argument("--out_dir", default=None, help="Folder hasil model (berisi final_summary.json)")
    p.add_argument("--tag", default="", help="Label run/model")
    p.add_argument("--message", default=None, help="Pesan kustom langsung")
    p.add_argument("--env_file", default=str(Path.home() / ".fonnte_env"))
    args = p.parse_args()

    env = load_env(Path(args.env_file))
    token = env.get("FONNTE_TOKEN", "").strip()
    target = env.get("WA_TARGET", "").strip()
    if not token or not target:
        return

    if args.message:
        msg = args.message
    elif args.out_dir:
        msg = format_summary(Path(args.out_dir), args.tag or Path(args.out_dir).name)
    else:
        msg = f"[TA-TI-Kel4] Selesai: {args.tag}"

    try:
        res = send_fonnte(token, target, msg)
        print(f"[WA] Notifikasi terkirim ke {target}: {res}")
    except Exception as e:
        print(f"[WA] Gagal mengirim notifikasi (tidak mengganggu training): {e}")


if __name__ == "__main__":
    main()

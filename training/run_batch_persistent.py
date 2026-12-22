"""
Persistent Single-Process Multi-Architecture Batch Runner
=========================================================
Menjalankan seluruh antrean (MODEL x LR x BS) di dalam SATU proses Python dan
SATU CUDA context yang tetap terbuka sejak awal sampai seluruh antrean selesai.

Tujuan:
  Menghindari terputusnya antrean saat container Docker mengalami bug
  `nvidia-container-toolkit` + `systemd` cgroup v2 (`Failed to initialize NVML: Unknown Error`).
  Selama proses Python utama masih hidup dan tensor keepalive tetap di VRAM,
  CUDA context lama tidak ditutup antar-model dan skrip tidak pernah memanggil `nvidia-smi`.

Contoh penggunaan:
  python3 training/run_batch_persistent.py --gpu 3 --models h1 h2 h3 h4 h5
  python3 training/run_batch_persistent.py --gpu 4 --models h6 h7 h8 h9 c1
  python3 training/run_batch_persistent.py --gpu 5 --models c2 c3 v4 v5 v6
"""

import argparse
import gc
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def _kirim_wa_cmd(args_list):
    """Panggil kirim_wa.py sebagai subprocess ringan (tidak menyentuh CUDA)."""
    cmd = [sys.executable, str(HERE / "kirim_wa.py"), *args_list]
    try:
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    except Exception as exc:
        print(f"[WA] Gagal memanggil kirim_wa.py (tidak mengganggu training): {exc}", flush=True)


def _kirim_alert(pesan: str):
    _kirim_wa_cmd(["--message", pesan])


def _rekap_arsitektur(model_code: str, buat_grafik_param: bool = True):
    """Panggil rekap_grid_search.py di subprocess CPU terpisah."""
    cmd = [sys.executable, str(HERE / "rekap_grid_search.py"), "--models", model_code]
    if buat_grafik_param:
        cmd.append("--buat_grafik_param")
    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    except Exception as exc:
        print(f"[REKAP] Gagal menjalankan rekap_grid_search.py untuk {model_code}: {exc}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Persistent single-process grid-search runner")
    p.add_argument("--gpu", required=True, help="Index GPU (mis. 3, 4, atau 5)")
    p.add_argument("--models", nargs="+", required=True, help="Daftar arsitektur (mis. h1 h2 h3 h4 h5)")
    p.add_argument("--lrs", nargs="+", default=["1e-4", "5e-5", "1e-5"])
    p.add_argument("--batch_sizes", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--mode", default="freeze", choices=["freeze", "fullft"])
    p.add_argument("--split", default="80_10_10", choices=["80_10_10", "lama_76_12_12"])
    p.add_argument("--data_dir", default="./CelebA_Spoof")
    p.add_argument("--out_root", default="training/hasil_grid/split_80_10_10")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=0.0005)
    p.add_argument("--workers", type=int, default=20 if os.name != "nt" else 0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_rekap", action="store_true", help="Lewati rekap_grid_search.py per arsitektur")
    return p.parse_args()


def main():
    args = parse_args()

    # HARUS diset sebelum import torch agar CUDA context langsung terkunci pada GPU target
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.chdir(str(REPO_ROOT))
    sys.path.insert(0, str(HERE))

    import torch  # noqa: E402

    if not torch.cuda.is_available():
        msg = (
            f"*[TA-TI-Kel04] ALERT: GPU {args.gpu} MATI / TIDAK TERDETEKSI*\n"
            f"Waktu : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
            f"Antrean: {' '.join(args.models)}\n"
            f"Status : Training persistent berhenti sebelum mulai (CUDA False). "
            f"Cek nvidia-smi atau minta docker restart container."
        )
        print(msg, flush=True)
        _kirim_alert(msg)
        sys.exit(1)

    # Pin 1 tensor kecil selama seluruh lifetime proses agar CUDA context tidak pernah ditutup
    _cuda_keepalive = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[PERSISTENT | GPU {args.gpu}] CUDA context aktif: {gpu_name}", flush=True)
    print(f"[PERSISTENT | GPU {args.gpu}] Antrean arsitektur: {' '.join(args.models)}", flush=True)

    import train as train_mod  # noqa: E402

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for model_code in args.models:
        model_code = model_code.lower()
        for lr in args.lrs:
            for bs in args.batch_sizes:
                run_name = f"{model_code}_lr{lr}_bs{bs}"
                out_dir = out_root / run_name
                summary_path = out_dir / "final_summary.json"

                if summary_path.exists():
                    print(f"[GPU {args.gpu} | SKIP] {out_dir} sudah selesai", flush=True)
                    continue

                print("\n" + "=" * 70, flush=True)
                print(
                    f"[PERSISTENT | GPU {args.gpu} | START] {model_code} | lr={lr} | bs={bs} | workers={args.workers}",
                    flush=True,
                )
                print("=" * 70, flush=True)

                train_argv = [
                    "--model", model_code,
                    "--mode", args.mode,
                    "--data_dir", args.data_dir,
                    "--split", args.split,
                    "--lr_adapter", str(lr),
                    "--batch_size", str(bs),
                    "--epochs", str(args.epochs),
                    "--patience", str(args.patience),
                    "--min_delta", str(args.min_delta),
                    "--workers", str(args.workers),
                    "--seed", str(args.seed),
                    "--out_dir", str(out_dir),
                    "--require_gpu",
                    "--resume",
                ]

                try:
                    train_mod.main(train_argv)
                except (SystemExit, Exception) as exc:
                    if isinstance(exc, SystemExit) and exc.code in (0, None):
                        pass
                    else:
                        tb_tail = traceback.format_exc().strip().splitlines()[-3:]
                        tb_msg = " | ".join(tb_tail)[:250]
                        alert = (
                            f"*[TA-TI-Kel04] ALERT TRAINING BERHENTI (GPU {args.gpu})*\n"
                            f"Waktu   : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                            f"Run     : {run_name}\n"
                            f"Penyebab: {type(exc).__name__}: {exc}\n"
                            f"Detail  : {tb_msg}\n"
                            f"Progres tersimpan di last_checkpoint.pth (lanjut pakai --resume)."
                        )
                        print(alert, flush=True)
                        _kirim_alert(alert)
                        sys.exit(1)
                finally:
                    # Bersihkan memori model yang baru selesai, tapi PERTAHANKAN _cuda_keepalive
                    gc.collect()
                    torch.cuda.empty_cache()
                    _ = _cuda_keepalive.item()

                if summary_path.exists():
                    _kirim_wa_cmd([
                        "--mode", "model",
                        "--out_dir", str(out_dir),
                        "--tag", f"{run_name} (GPU {args.gpu})",
                    ])

        if not args.no_rekap:
            _rekap_arsitektur(model_code, buat_grafik_param=True)

        _kirim_wa_cmd([
            "--mode", "arsitektur",
            "--model", model_code,
            "--root_dir", str(out_root),
            "--gpu", str(args.gpu),
        ])

    selesai_msg = (
        f"*[TA-TI-Kel04] BATCH GPU {args.gpu} SELESAI SEMUA*\n"
        f"Waktu : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"Model : {' '.join(args.models)}"
    )
    print(selesai_msg, flush=True)
    _kirim_alert(selesai_msg)


if __name__ == "__main__":
    main()

"""
Benchmark Latensi & FPS Server FastAPI Face Anti-Spoofing (POST /predict)
=========================================================================
Contoh penggunaan di terminal (CMD / PowerShell):
    python evaluation/benchmark_api_fps.py
    python evaluation/benchmark_api_fps.py --n 10 --mode live
    python evaluation/benchmark_api_fps.py --n 50 --mode mixed
    python evaluation/benchmark_api_fps.py --url http://100.68.116.102:8000 --n 20
"""

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


DEFAULT_URL = "https://gnome-portraits-college-modified.trycloudflare.com"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "CelebA_Spoof" / "Data" / "test"


def collect_images(data_dir: Path, mode: str, limit: int):
    """Ambil daftar gambar dari subjek berbeda pada CelebA-Spoof test set."""
    live_list, spoof_list = [], []
    for subj_dir in sorted(data_dir.iterdir()):
        if not subj_dir.is_dir():
            continue
        if mode in ("live", "mixed"):
            d = subj_dir / "live"
            if d.is_dir():
                pngs = sorted(d.glob("*.png"))
                if pngs:
                    live_list.append((pngs[0], "LIVE"))
        if mode in ("spoof", "mixed"):
            d = subj_dir / "spoof"
            if d.is_dir():
                pngs = sorted(d.glob("*.png"))
                if pngs:
                    spoof_list.append((pngs[0], "SPOOF"))
        if len(live_list) >= limit + 10 and (mode == "live" or len(spoof_list) >= limit + 10):
            break
        if mode == "spoof" and len(spoof_list) >= limit + 10:
            break

    if mode == "live":
        return live_list
    if mode == "spoof":
        return spoof_list

    # mixed: selang-seling live & spoof
    mixed = []
    for a, b in zip(live_list, spoof_list):
        mixed.extend([a, b])
    return mixed


def encode_jpeg(img_path: Path, max_size: int = 640, quality: int = 85) -> bytes:
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def send_predict(base_url: str, img_bytes: bytes, filename: str, session=None):
    url = f"{base_url.rstrip('/')}/predict"
    t0 = time.perf_counter()
    if session is not None:
        resp = session.post(
            url,
            files={"image": (filename, img_bytes, "image/jpeg")},
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
    else:
        boundary = "----FASBenchmarkBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode() + img_bytes + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "FAS-Mobile-Benchmark/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode())
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    return e2e_ms, data


def main():
    parser = argparse.ArgumentParser(description="Benchmark latensi & FPS API FastAPI Face Anti-Spoofing")
    parser.add_argument("--url", default=DEFAULT_URL, help="Base URL server FastAPI")
    parser.add_argument("--n", type=int, default=10, help="Jumlah request benchmark (default: 10)")
    parser.add_argument("--mode", choices=["live", "spoof", "mixed"], default="live", help="Jenis citra uji")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder CelebA_Spoof/Data/test")
    args = parser.parse_args()

    session = requests.Session() if HAS_REQUESTS else None
    if session is not None:
        session.headers.update({"User-Agent": "FAS-Mobile-Benchmark/1.0"})

    # 1. Cek status server
    status_url = f"{args.url.rstrip('/')}/api/status"
    if session is not None:
        info = session.get(status_url, timeout=10).json()
    else:
        with urllib.request.urlopen(status_url, timeout=10) as r:
            info = json.loads(r.read().decode())
    print(f"Server   : {args.url}")
    print(f"Model    : {info.get('model_info', {}).get('model_name')}")
    print(f"Detector : {info.get('face_detector')}")
    print(f"HTTP     : {'requests.Session (keep-alive)' if session else 'urllib (new conn)'}\n")

    # 2. Kumpulkan citra
    candidates = collect_images(args.data_dir, args.mode, args.n)
    if not candidates:
        raise FileNotFoundError(f"Tidak menemukan gambar di {args.data_dir}")

    # Warm-up 1 request (tidak dihitung)
    warm_bytes = encode_jpeg(candidates[0][0])
    send_predict(args.url, warm_bytes, "warmup.jpg", session=session)

    # 3. Jalankan benchmark
    print(f"{'No':>2} | {'Subjek/File':20s} | {'Aktual':6s} | {'Prediksi':8s} | {'Live %':7s} | {'Server ms':9s} | {'E2E ms':8s}")
    print("-" * 78)

    results = []
    for fp, gt in candidates[1:]:
        if len(results) >= args.n:
            break
        jpg = encode_jpeg(fp)
        e2e_ms, res = send_predict(args.url, jpg, fp.name, session=session)
        if not res.get("face_detected", False):
            continue
        pred = res["prediction"]
        p_live = res["confidence_live"]
        srv_ms = res["latency_ms"]
        tag = f"{fp.parent.parent.name}/{fp.name}"
        results.append((tag, gt, pred, p_live, srv_ms, e2e_ms))
        print(f"{len(results):>2} | {tag:20s} | {gt:6s} | {pred:8s} | {p_live:6.2f}% | {srv_ms:9.1f} | {e2e_ms:8.1f}")

    srv_arr = np.array([r[4] for r in results])
    e2e_arr = np.array([r[5] for r in results])
    correct = sum(1 for r in results if r[1] == r[2])

    print("-" * 78)
    print(f"Akurasi ({args.mode.upper():5s})                     : {correct}/{len(results)} ({correct/len(results)*100:.1f}%)")
    print(f"Server Inference (YuNet + H3 CUDA)   : avg {srv_arr.mean():.1f} ms (min {srv_arr.min():.1f}, max {srv_arr.max():.1f}) -> {1000.0/srv_arr.mean():.2f} FPS")
    print(f"End-to-End (Jaringan + Server API)   : avg {e2e_arr.mean():.1f} ms (min {e2e_arr.min():.1f}, max {e2e_arr.max():.1f}) -> {1000.0/e2e_arr.mean():.2f} FPS")


if __name__ == "__main__":
    main()

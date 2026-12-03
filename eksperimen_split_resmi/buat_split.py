"""
Pembuatan Split Data Resmi CelebA-Spoof (Per Subjek)
====================================================

Aturan pembagian (disepakati dengan dosen pembimbing):
1. Sumber data & label  : file anotasi resmi `metas/intra_test/train_label.txt` dan
                          `test_label.txt` (BUKAN dari nama folder).
2. Test                 : seluruh data test resmi CelebA-Spoof, utuh (67.170 citra).
3. Validation           : sebagian SUBJEK (orang) dari data train resmi, dipilih acak
                          (seed tetap) sampai jumlah citranya ~ sama dengan test.
4. Train                : sisa subjek dari data train resmi.
5. Subjek tumpang tindih: subjek yang muncul di train resmi DAN test resmi dibuang
                          dari sisi train, agar tidak ada wajah yang sama antar bagian.

Konvensi label proyek : 1 = live, 0 = spoof
Konvensi label resmi  : 0 = live, 1 = spoof  (dibalik saat dibaca)

Output (folder ./split):
- split.csv                      : daftar seluruh citra + bagian (train/val/test)
- ringkasan_split.csv / .json    : tabel jumlah subjek, citra, live, spoof per bagian
- citra_dibuang_overlap.csv      : citra train dari subjek yang juga ada di test
- label_folder_vs_resmi.csv      : citra yang label foldernya berbeda dari label resmi

Cara pakai:
    python eksperimen_split_resmi/buat_split.py --data_dir ./CelebA_Spoof
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42


# [1] BACA LABEL RESMI: membaca file anotasi resmi CelebA-Spoof (bukan nama folder)
# dan membalik konvensi label menjadi 1 = live (asli), 0 = spoof (serangan).
def baca_label_resmi(data_dir: Path, nama_file: str, split_resmi: str) -> pd.DataFrame:
    path = data_dir / "metas" / "intra_test" / nama_file
    if not path.exists():
        raise FileNotFoundError(f"File label resmi tidak ditemukan: {path}")
    df = pd.read_csv(path, sep=" ", header=None, names=["path", "label_resmi"], dtype={"path": str})
    # Path contoh: Data/train/4154/live/001021.jpg
    bagian = df["path"].str.split("/")
    df["subject"] = bagian.str[2].astype(int)
    df["folder"] = bagian.str[3]
    df["split_resmi"] = split_resmi
    # Balik ke konvensi proyek: 1 = live, 0 = spoof
    df["label"] = (df["label_resmi"] == 0).astype(int)
    df["label_name"] = np.where(df["label"] == 1, "live", "spoof")
    return df


def ringkas(df: pd.DataFrame, total_citra: int, total_subjek: int) -> list:
    baris = []
    for nama in ["train", "val", "test"]:
        d = df[df["split"] == nama]
        baris.append({
            "bagian": nama,
            "jumlah_subjek": int(d["subject"].nunique()),
            "persen_subjek": round(100 * d["subject"].nunique() / total_subjek, 2),
            "jumlah_citra": int(len(d)),
            "persen_citra": round(100 * len(d) / total_citra, 2),
            "jumlah_live": int((d["label"] == 1).sum()),
            "jumlah_spoof": int((d["label"] == 0).sum()),
            "rasio_live_persen": round(100 * (d["label"] == 1).mean(), 2) if len(d) else 0.0,
        })
    baris.append({
        "bagian": "total",
        "jumlah_subjek": int(df["subject"].nunique()),
        "persen_subjek": 100.0,
        "jumlah_citra": int(len(df)),
        "persen_citra": 100.0,
        "jumlah_live": int((df["label"] == 1).sum()),
        "jumlah_spoof": int((df["label"] == 0).sum()),
        "rasio_live_persen": round(100 * (df["label"] == 1).mean(), 2),
    })
    return baris


def bagi_resmi(train_resmi, test_resmi, seed):
    """Test resmi dipertahankan; validation = subjek dari train resmi seukuran test."""
    subjek_overlap = sorted(set(train_resmi["subject"]) & set(test_resmi["subject"]))
    dibuang = train_resmi[train_resmi["subject"].isin(subjek_overlap)]
    train_bersih = train_resmi[~train_resmi["subject"].isin(subjek_overlap)].copy()
    print(f"[3] Subjek ada di train & test resmi : {subjek_overlap} -> {len(dibuang):,} citra train dibuang")

    target_val = len(test_resmi)
    jumlah_per_subjek = train_bersih.groupby("subject").size().sort_index()
    urutan = np.random.default_rng(seed).permutation(jumlah_per_subjek.index.to_numpy())
    subjek_val, terkumpul = [], 0
    for sid in urutan:
        if terkumpul >= target_val:
            break
        subjek_val.append(int(sid))
        terkumpul += int(jumlah_per_subjek[sid])
    train_bersih["split"] = np.where(train_bersih["subject"].isin(set(subjek_val)), "val", "train")
    test_resmi = test_resmi.copy()
    test_resmi["split"] = "test"
    print(f"[4] Validation dipilih : {len(subjek_val):,} subjek, {terkumpul:,} citra (~ukuran test)")
    return pd.concat([train_bersih, test_resmi], ignore_index=True), dibuang, subjek_overlap


# [2] PEMBAGIAN 80:10:10 BERBASIS SUBJEK: menggabungkan seluruh citra (561.575 citra / 9.193 subjek),
# lalu membagi per ID subjek (seed=42) sehingga semua foto milik 1 orang hanya masuk ke 1 bagian
# (train 80%, val 10%, atau test 10%) sambil menyeimbangkan rasio citra dan kelas live/spoof.
def bagi_80_10_10(semua, seed, rasio=(("train", 0.8), ("val", 0.1), ("test", 0.1))):
    """
    Seluruh citra (train + test resmi) digabung lalu dibagi PER SUBJEK 80:10:10.
    Semua citra seorang subjek (live & spoof, dari folder mana pun) masuk ke SATU bagian,
    sehingga 3 subjek yang dulu ada di train & test resmi otomatis disatukan (tidak ada yang dibuang).
    Subjek dibagikan satu per satu (urutan acak, seed tetap) ke bagian yang paling jauh di bawah
    targetnya, menyeimbangkan JUMLAH CITRA dan JUMLAH LIVE sekaligus.
    """
    per = semua.groupby("subject").agg(n=("label", "size"), live=("label", "sum")).sort_index()
    N, L = per["n"].sum(), per["live"].sum()
    nama = [k for k, _ in rasio]
    target_n = {k: r * N for k, r in rasio}
    target_l = {k: r * L for k, r in rasio}
    isi_n = {k: 0 for k in nama}
    isi_l = {k: 0 for k in nama}
    bagian = {}
    for sid in np.random.default_rng(seed).permutation(per.index.to_numpy()):
        n, l = int(per.at[sid, "n"]), int(per.at[sid, "live"])
        k = max(nama, key=lambda b: (target_n[b] - isi_n[b]) / target_n[b]
                                    + (target_l[b] - isi_l[b]) / target_l[b])
        bagian[int(sid)] = k
        isi_n[k] += n
        isi_l[k] += l
    df = semua.copy()
    df["split"] = df["subject"].map(bagian)
    print(f"[3] Seluruh {N:,} citra dari {len(per):,} subjek digabung (train + test resmi)")
    print("[4] Dibagi per subjek: " + ", ".join(f"{k} {isi_n[k]:,} ({100 * isi_n[k] / N:.2f}%)" for k in nama))
    return df, semua.iloc[0:0], []


def main():
    parser = argparse.ArgumentParser(description="Buat split resmi CelebA-Spoof per subjek")
    parser.add_argument("--data_dir", type=str, default="./CelebA_Spoof")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Default: split_80_10_10/ atau split_lama_76_12_12/ sesuai --skema")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skema", choices=["80_10_10", "resmi"], default="80_10_10",
                        help="80_10_10: semua citra digabung lalu dibagi per subjek 80:10:10 (saran dosen). "
                             "resmi: test resmi dipertahankan, validation diambil dari train resmi.")
    parser.add_argument("--cek_file", action="store_true",
                        help="Cek bahwa setiap file gambar di split benar-benar ada di disk (lebih lama)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    nama_folder = {"80_10_10": "split_80_10_10", "resmi": "split_lama_76_12_12"}[args.skema]
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).parent / nama_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(f"MEMBUAT SPLIT CELEBA-SPOOF PER SUBJEK  (skema: {args.skema})")
    print("=" * 75)

    train_resmi = baca_label_resmi(data_dir, "train_label.txt", "train")
    test_resmi = baca_label_resmi(data_dir, "test_label.txt", "test")
    print(f"[1] Label resmi dibaca : train={len(train_resmi):,} citra, test={len(test_resmi):,} citra")

    # --- Laporan ketidakcocokan label folder vs label resmi ---
    semua = pd.concat([train_resmi, test_resmi], ignore_index=True)
    beda = semua[semua["folder"] != semua["label_name"]]
    beda[["path", "subject", "split_resmi", "folder", "label_name"]].rename(
        columns={"label_name": "label_resmi_dipakai"}
    ).to_csv(out_dir / "label_folder_vs_resmi.csv", index=False)
    print(f"[2] Citra dengan label folder != label resmi : {len(beda):,} (memakai label resmi)")

    if args.skema == "80_10_10":
        df, dibuang, subjek_overlap = bagi_80_10_10(semua, args.seed)
    else:
        df, dibuang, subjek_overlap = bagi_resmi(train_resmi, test_resmi, args.seed)
    dibuang[["path", "subject", "label_name"]].to_csv(out_dir / "citra_dibuang_overlap.csv", index=False)

    # [3] VERIFIKASI ANTI DATA LEAKAGE: memastikan irisan subjek antar train, val, dan test = 0 (kosong).
    # Artinya subjek di testing benar-benar wajah baru (unseen subjects) yang belum pernah dilihat saat training.
    s_tr = set(df.loc[df.split == "train", "subject"])
    s_va = set(df.loc[df.split == "val", "subject"])
    s_te = set(df.loc[df.split == "test", "subject"])
    assert not (s_tr & s_va), "Ada subjek di train & val!"
    assert not (s_tr & s_te), "Ada subjek di train & test!"
    assert not (s_va & s_te), "Ada subjek di val & test!"
    assert df["path"].is_unique, "Ada path ganda!"
    print("[5] Verifikasi: TIDAK ada subjek yang sama antar train / val / test  ✔")

    if args.cek_file:
        hilang = [p for p in df["path"] if not (data_dir / p).exists()]
        print(f"[6] Cek file di disk : {len(hilang):,} file tidak ditemukan")
        if hilang:
            pd.Series(hilang, name="path").to_csv(out_dir / "file_tidak_ditemukan.csv", index=False)

    # --- Simpan ---
    kolom = ["path", "subject", "label", "label_name", "folder", "split_resmi", "split"]
    df = df[kolom].sort_values(["split", "subject", "path"]).reset_index(drop=True)
    df.to_csv(out_dir / "split.csv", index=False)

    total_citra_resmi = len(train_resmi) + len(test_resmi)
    tabel = ringkas(df, total_citra=len(df), total_subjek=df["subject"].nunique())
    pd.DataFrame(tabel).to_csv(out_dir / "ringkasan_split.csv", index=False)
    with open(out_dir / "ringkasan_split.json", "w", encoding="utf-8") as f:
        json.dump({
            "skema": args.skema,
            "seed": args.seed,
            "sumber_label": "metas/intra_test/train_label.txt & test_label.txt (resmi)",
            "konvensi_label": "1 = live, 0 = spoof",
            "total_citra_resmi": total_citra_resmi,
            "citra_dibuang_overlap": int(len(dibuang)),
            "subjek_overlap_dibuang_dari_train": subjek_overlap,
            "citra_label_folder_berbeda_dari_resmi": int(len(beda)),
            "tabel": tabel,
        }, f, indent=4)

    print("\n" + "-" * 75)
    print(f"{'Bagian':<8}{'Subjek':>8}{'%Subj':>8}{'Citra':>10}{'%Citra':>8}{'Live':>9}{'Spoof':>9}")
    for r in tabel:
        print(f"{r['bagian']:<8}{r['jumlah_subjek']:>8,}{r['persen_subjek']:>7.2f}%"
              f"{r['jumlah_citra']:>10,}{r['persen_citra']:>7.2f}%"
              f"{r['jumlah_live']:>9,}{r['jumlah_spoof']:>9,}")
    print("-" * 75)
    print(f"Disimpan di: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

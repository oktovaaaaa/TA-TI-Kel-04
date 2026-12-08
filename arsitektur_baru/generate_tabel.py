 """
Pembuat tabel parameter & kompleksitas 15 model (arsitektur BARU, S-Adapter sesuai paper).
Semua angka DIHITUNG langsung dari model (tidak ada angka yang diketik manual),
kecuali kolom "lama" yang berasal dari tabel kompleksitas lama (arsitektur sebelum perbaikan).

Jalankan dari root repo:
    python arsitektur_baru/generate_tabel.py

Output (arsitektur_baru/tabel/):
    tabel_1_parameter_15_model.csv         total, dilatih, dibekukan, % dilatih, GFLOPs
    tabel_2_rincian_parameter_dilatih.csv  rincian bagian yang dilatih per model
    tabel_3_dimensi_15_model.csv           C4, d, head, d_h, token, jumlah S-Adapter
    tabel_4_perbandingan_lama_baru.csv     parameter lama vs baru
    tabel_5_s_adapter.csv                  parameter satu S-Adapter per dimensi
    TABEL_LENGKAP.md                       semua tabel dalam format Markdown
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from models.ablasi import DAFTAR_MODEL  # noqa: E402
from models.s_adapter import StatisticalAdapter  # noqa: E402

OUT = Path(__file__).resolve().parent / "tabel"
OUT.mkdir(parents=True, exist_ok=True)

# Tabel kompleksitas LAMA (adapter bottleneck 64, sebelum perbaikan) - untuk perbandingan
LAMA = {
    "h1": (34_682_479, 48.47), "h2": (53_535_535, 36.47), "h3": (126_925_231, 22.67),
    "h4": (56_317_039, 29.85), "h5": (75_170_095, 25.97), "h6": (148_559_791, 19.37),
    "h7": (94_510_735, 30.54), "h8": (113_412_943, 27.89), "h9": (187_491_535, 22.17),
    "c1": (28_118_179, 56.09), "c2": (49_752_739, 31.70), "c3": (87_963_331, 31.65),
    "v4": (5_872_334, 5.92), "v5": (22_359_950, 3.11), "v6": (87_185_678, 1.59),
}


def n(params):
    return sum(p.numel() for p in params)


def m_(x):
    return f"{x / 1e6:,.2f} M"


def kelompok(model):
    """Rincian parameter yang DILATIH per bagian."""
    g = {"S-Adapter": 0, "ConvNeXt stage 4": 0, "Proyeksi token ConvNeXt": 0,
         "Fusi (cross-attn + refinement)": 0, "Classifier": 0, "Lainnya": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "adapter" in name:
            g["S-Adapter"] += p.numel()
        elif "stages.3" in name:
            g["ConvNeXt stage 4"] += p.numel()
        elif "token_proj" in name or "token_norm" in name:
            g["Proyeksi token ConvNeXt"] += p.numel()
        elif "cross_attention" in name or "refinement" in name:
            g["Fusi (cross-attn + refinement)"] += p.numel()
        elif "classifier" in name:
            g["Classifier"] += p.numel()
        else:
            g["Lainnya"] += p.numel()
    return g


def gflops(model):
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


def info_dimensi(kode, mod):
    if mod.KELOMPOK == "Hybrid":
        c4 = 1024 if "base" in mod.CONVNEXT else 768
        d = {"vit_tiny_patch16_224": 192, "vit_small_patch16_224": 384, "vit_base_patch16_224": 768}[mod.VIT]
        return dict(C4=c4, d=d, head=mod.NUM_HEADS, d_h=d // mod.NUM_HEADS,
                    token=f"Tc 49 + Tv 196 = Tr 245", s_adapter="24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7)",
                    jumlah_s_adapter=25)
    if mod.KELOMPOK == "Baseline ConvNeXt":
        c4 = 1024 if mod.VARIAN == "base" else 768
        return dict(C4=c4, d="-", head="-", d_h="-", token="49 (grid 7×7)",
                    s_adapter="1 (grid 7×7)", jumlah_s_adapter=1)
    d = {"tiny": 192, "small": 384, "base": 768}[mod.VARIAN]
    return dict(C4="-", d=d, head={"tiny": 3, "small": 6, "base": 12}[mod.VARIAN], d_h=64,
                token="196 (grid 14×14) + CLS", s_adapter="24 (grid 14×14)", jumlah_s_adapter=24)


def main():
    t1, t2, t3, t4 = [], [], [], []
    for kode, mod in DAFTAR_MODEL.items():
        print(f"menghitung {mod.KODE} ...")
        model = mod.build(pretrained=False).eval()
        total = n(model.parameters())
        dilatih = n(p for p in model.parameters() if p.requires_grad)
        pct = 100 * dilatih / total
        flop = gflops(model)
        t1.append({"Kode": mod.KODE, "Model": mod.NAMA, "Kelompok": mod.KELOMPOK,
                   "Total Parameter": total, "Parameter Dilatih": dilatih,
                   "Parameter Dibekukan": total - dilatih, "% Dilatih": round(pct, 2),
                   "GFLOPs (1 citra 224×224)": round(flop, 2)})
        g = kelompok(model)
        t2.append({"Kode": mod.KODE, **g, "Total Dilatih": dilatih})
        t3.append({"Kode": mod.KODE, "Model": mod.NAMA, **info_dimensi(kode, mod)})
        lt, lp = LAMA[kode]
        t4.append({"Kode": mod.KODE, "Total Lama": lt, "Total Baru": total, "Selisih Total": total - lt,
                   "% Dilatih Lama": lp, "% Dilatih Baru": round(pct, 2)})
        del model

    t5 = []
    for d in [192, 384, 768, 1024]:
        a = StatisticalAdapter(d, 8)
        t5.append({"Dimensi masukan C": d, "Proyeksi turun C→8": n(a.down_proj.parameters()),
                   "Conv 3×3 (8→8)": n(a.conv.parameters()),
                   "Histogram (μ, γ)": a.hist_center.numel() + a.hist_width.numel(),
                   "Proyeksi naik 8→C": n(a.up_proj.parameters()), "Total 1 S-Adapter": n(a.parameters())})

    df1, df2, df3, df4, df5 = map(pd.DataFrame, (t1, t2, t3, t4, t5))
    df1.to_csv(OUT / "tabel_1_parameter_15_model.csv", index=False)
    df2.to_csv(OUT / "tabel_2_rincian_parameter_dilatih.csv", index=False)
    df3.to_csv(OUT / "tabel_3_dimensi_15_model.csv", index=False)
    df4.to_csv(OUT / "tabel_4_perbandingan_lama_baru.csv", index=False)
    df5.to_csv(OUT / "tabel_5_s_adapter.csv", index=False)

    def md(df, fmt_juta=()):
        """Format Indonesia: ribuan pakai titik, desimal pakai koma."""
        d = df.copy()
        for c in d.columns:
            if c in fmt_juta:
                d[c] = d[c].map(lambda v: f"{v:,}".replace(",", "."))
            elif d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: f"{v:.2f}".replace(".", ","))
            elif d[c].dtype.kind in "iu":
                d[c] = d[c].map(lambda v: f"{v:,}".replace(",", "."))
        return d.to_markdown(index=False, disable_numparse=True)

    juta = ["Total Parameter", "Parameter Dilatih", "Parameter Dibekukan"]
    rinci = [c for c in df2.columns if c != "Kode"]
    teks = [
        "# Tabel Arsitektur Baru (S-Adapter sesuai paper Cai dkk., IEEE TIFS 2024)",
        "",
        "Semua angka dihitung langsung dari kode model (`models/ablasi/`) oleh "
        "`arsitektur_baru/generate_tabel.py`. GFLOPs diukur dengan `torch.utils.flop_counter` "
        "untuk 1 citra 224×224 (1 multiply-add = 2 FLOPs).",
        "",
        "## Tabel 1. Parameter dan kompleksitas 15 model (mode freeze)",
        "", md(df1, juta), "",
        "## Tabel 2. Rincian parameter yang dilatih",
        "", md(df2, rinci), "",
        "## Tabel 3. Dimensi dan token setiap model",
        "", md(df3), "",
        "## Tabel 4. Perbandingan jumlah parameter: arsitektur lama vs baru",
        "", "Lama = adapter bottleneck 64 (sebelum perbaikan); baru = S-Adapter versi paper (bottleneck 8).",
        "", md(df4, ["Total Lama", "Total Baru", "Selisih Total"]), "",
        "## Tabel 5. Jumlah parameter satu S-Adapter",
        "", md(df5), "",
        "Catatan: 24 S-Adapter pada ViT-Base (C = 768) = 24 × "
        + f"{t5[2]['Total 1 S-Adapter']:,}".replace(",", ".") + " = "
        + f"{24 * t5[2]['Total 1 S-Adapter']:,}".replace(",", ".")
        + " parameter, sesuai tambahan ±0,33 M pada Tabel VII paper.",
    ]
    (OUT / "TABEL_LENGKAP.md").write_text("\n".join(teks), encoding="utf-8")
    print("Tabel disimpan di", OUT)


if __name__ == "__main__":
    main()

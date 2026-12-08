"""
Pembuat gambar arsitektur BARU (S-Adapter sesuai paper Cai dkk., IEEE TIFS 2024).

Jalankan dari root repo:
    python arsitektur_baru/generate_gambar.py

Output (arsitektur_baru/gambar/):
    00_Arsitektur_TA_Baru.png            gambaran umum 3 kolom (pengganti "Arsitektur TA.png")
    10_ConvNeXt_Branch_General_2D.png    cabang ConvNeXt + S-Adapter
    11_ViT_Branch_General_2D.png         cabang ViT + 2 S-Adapter per blok
    12_Fusion_Module_General_2D.png      modul fusi & klasifikasi
    13_S_Adapter_Detail.png              isi S-Adapter (statistical token) sesuai paper
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers_fusion import *  # noqa: F401,F403  (helper gambar + fusion() dari script lama)
from _helpers_fusion import fusion  # noqa: E402

C_HIST = "#f7c6e0"   # histogram statistik


# ═══════════════════════ 10. ConvNeXt ═══════════════════════
def convnext_baru():
    fig, ax = canvas()
    t(ax, W / 2, 0.42, "ConvNeXt Branch (Local Feature Extraction) + S-Adapter (Statistical Token)",
      fs=17, w="bold", c=GREEN_D)
    panel(ax, 0.2, 0.8, 19.6, 4.45, "#f1f8ef", GREEN_D, "")
    Y, Hs = 1.75, 2.4
    YC = Y + Hs / 2

    face(ax, 0.35, YC - .5, 1.0)
    t(ax, .85, YC + .85, "Input\n224×224×3", fs=9, w="bold")
    arr(ax, 1.4, YC, 1.6, YC)
    xe = slab(ax, 1.65, Y, .42, Hs, C_CONV, "Stem: Conv 4×4, s=4 + LN", fs=8.5)
    t(ax, 1.86, Y - .35, "56×56×C₁", fs=8, c=MUTED, st="italic")
    arr(ax, xe + .02, YC, 2.3, YC)

    stages = [("Stage 1", "×N₁", "56×56×C₁", False, False),
              ("Stage 2", "×N₂", "28×28×C₂", True, False),
              ("Stage 3", "×N₃", "14×14×C₃", True, False),
              ("Stage 4", "×N₄", "7×7×C₄", True, True)]
    sx = 2.3
    blk = {}
    for name, rep, dim, has_down, train in stages:
        w = 1.3 if has_down else .9
        frame(ax, sx, 1.2, w, 3.85, ORANGE_D if train else GREEN_D, f"{name} {rep}",
              lw=2.4 if train else 1.5, tfs=9)
        t(ax, sx + w / 2, 1.42, dim, fs=8, c=MUTED, st="italic")
        bx = sx + .15
        if has_down:
            e = slab(ax, bx, Y, .42, Hs, C_DOWN, "Downsample: LN + Conv 2×2, s=2", fs=8)
            arr(ax, e + .01, YC, e + .12, YC, ms=8)
            bx = e + .13
        slab(ax, bx, Y, .45, Hs, C_CONV, "ConvNeXt Block", fs=8.5)
        blk[name] = bx + .22
        sx += w
        arr(ax, sx + .02, YC, sx + .22, YC)
        sx += .24

    xe = cube(ax, sx, YC - .42, .84, 7, "#c9efbd", GREEN_D)
    t(ax, sx + .42, YC + .75, "Feature Map\n7×7×C₄", fs=8.5, w="bold")
    arr(ax, xe + .03, YC, xe + .28, YC)

    # S-Adapter (versi paper)
    a0 = xe + .3
    blocks = [(C_LIN, "Linear C₄→8 (per token)"), (C_ADP, "Conv 3×3 central-diff θ=0.7"),
              (C_HIST, "Soft histogram exp(−γ²(z−μ)²)"), (C_MISC, "AvgPool 3×3 (J=K=3)"),
              (C_LIN, "Linear 8→C₄"), ("+", None)]
    dims = ["7×7×8", "7×7×8", "7×7×8", "7×7×8", "7×7×C₄", ""]
    xe, pos = chain(ax, a0 + .22, Y + .1, Hs - .2, blocks, w=.42, gap=.24, yc=YC, dims=dims,
                    dim_y=Y + Hs + .25)
    frame(ax, a0, 1.2, xe - a0 + .2, 3.85, RED_D, "S-Adapter (7×7 Grid)", lw=2.2, tfs=9.5)
    skip(ax, a0 + .1, pos[-1][0], YC, 1.45)
    a_end = xe + .2
    arr(ax, a_end + .02, YC, a_end + .22, YC)

    xe, pos2 = chain(ax, a_end + .24, Y, Hs, [(C_NORM, "Final LayerNorm (Pretrained)"),
                                              (C_LIN, "Flatten + Linear C₄→d"),
                                              (C_NORM, "LayerNorm")], w=.42, gap=.24, yc=YC)
    # Frame biru tipis membungkus blok Flatten + Linear C4->d & LayerNorm (Tokenization)
    tok_x0 = pos2[1][0] - .30
    tok_w = (pos2[2][0] + .30) - tok_x0
    frame(ax, tok_x0, 1.2, tok_w, 3.85, BLUE_D, "Tokenization", lw=1.6, tfs=8.5)
    arr(ax, xe + .02, YC, xe + .2, YC)
    tx = xe + .22
    xe = vstack(ax, tx, YC, 6, C_TOK_C, s=.18)
    t(ax, tx + .09, YC + 1.32, "$T_c$\n49×d", fs=10, w="bold")
    arr(ax, xe + .02, YC, xe + .2, YC)
    to_box(ax, xe + .22, YC, 2.4, "#f1e4fb", "Fusion")

    # ───── baris 2 ─────
    panel(ax, 0.2, 5.55, 9.50, 4.25, "#fafdf9", GREEN_D, "ConvNeXt Block")
    Y2, H2 = 6.55, 2.3
    YC2 = Y2 + H2 / 2
    t(ax, .70, YC2, "$x$\nH×W×C", fs=10)
    arr(ax, 1.10, YC2, 1.44, YC2)
    blocks = [(C_CONV, "Depthwise Conv 7×7"), (C_NORM, "LayerNorm"), (C_LIN, "Conv 1×1 (C→4C)"),
              (C_ACT, "GELU"), (C_LIN, "Conv 1×1 (4C→C)"), (C_DOWN, "Layer Scale γ"),
              (C_NORM, "Drop Path"), ("+", None)]
    dims = ["H×W×C", "", "H×W×4C", "", "H×W×C", "", "", ""]
    xe, pos = chain(ax, 1.48, Y2, H2, blocks, w=.50, gap=.44, dims=dims, dim_y=Y2 + H2 + .3)
    skip(ax, 1.28, pos[-1][0], YC2, 6.2)
    arr(ax, xe + .02, YC2, xe + .40, YC2)
    t(ax, xe + .82, YC2, "$y$\nH×W×C", fs=10)
    arr(ax, blk["Stage 1"], 5.05, blk["Stage 1"], 5.53, c=GREEN_D, lw=1.3, ms=10, ls=(0, (3, 3)))

    panel(ax, 9.92, 5.55, 3.63, 4.25, "#fffdf3", "#b08a00", "Downsampling")
    t(ax, 10.45, YC2, "H×W×C", fs=9.2)
    arr(ax, 10.85, YC2, 11.05, YC2, ms=10)
    xe, _ = chain(ax, 11.10, Y2, H2, [(C_NORM, "LayerNorm"), (C_DOWN, "Conv 2×2, s=2")], w=.48, gap=.34)
    arr(ax, xe + .02, YC2, xe + .22, YC2, ms=10)
    t(ax, xe + .27, YC2 - .22, "H/2×W/2", fs=9.2, ha="left")
    t(ax, xe + .27, YC2 + .14, "×2C", fs=9.2, ha="left")

    # Panel besar: Feature Map -> Token (Tokenization)
    panel(ax, 13.77, 5.55, 6.03, 4.25, "#f4f9ff", BLUE_D, "Tokenization (Feature Map → Token)")
    fx0 = 14.08
    gs = 1.12
    fxe = cube(ax, fx0, YC2 - gs / 2, gs, 7, "#c9efbd", GREEN_D)
    cell = gs / 7
    t(ax, fx0 + cell * .5, YC2 - gs / 2 + cell * .5, "1", fs=6.8, w="bold", c=GREEN_D)
    t(ax, fx0 + cell * 1.5, YC2 - gs / 2 + cell * .5, "2", fs=6.8, w="bold", c=GREEN_D)
    t(ax, fx0 + cell * 6.5, YC2 - gs / 2 + cell * 6.5, "49", fs=6.3, w="bold", c=GREEN_D)
    t(ax, fx0 + gs / 2, YC2 + .95, "Feature Map\n7×7×C₄", fs=9.0, w="bold")

    # Panah Flatten
    arr(ax, fxe + .08, YC2, fxe + .88, YC2, ms=11)
    t(ax, fxe + .48, YC2 - .30, "Flatten", fs=8.8, w="bold", c=BLUE_D)
    t(ax, fxe + .48, YC2 + .28, "7×7 → 49", fs=8.0, c=MUTED, st="italic")

    # Deretan 49 token hasil Flatten (49 x C4)
    tx1 = fxe + .98
    tx1e = vstack(ax, tx1, YC2, 4, C_TOK_C, s=.24, g=.06)
    t(ax, tx1 + .12, YC2 + 1.12, "49×C₄", fs=9.0, w="bold")

    # Panah -> Linear C4->d -> LayerNorm
    arr(ax, tx1e + .08, YC2, tx1e + .38, YC2, ms=10)
    pxe, _ = chain(ax, tx1e + .42, Y2 + .08, H2 - .16,
                   [(C_LIN, "Linear C₄→d"), (C_NORM, "LayerNorm")], w=.48, gap=.32, yc=YC2)

    # Panah -> Token akhir Tc (49 x d)
    arr(ax, pxe + .08, YC2, pxe + .38, YC2, ms=10)
    tx2 = pxe + .42
    vstack(ax, tx2, YC2, 4, C_TOK_C, s=.24, g=.06)
    t(ax, tx2 + .12, YC2 + 1.12, "$T_c$\n49×d", fs=9.4, w="bold", c=BLUE_D)

    t(ax, 16.78, 9.48, "1 spatial cell = 1 token; linear projection aligns dim to ViT (d)",
      fs=8.3, c=MUTED, st="italic")
    # Panah putus-putus lurus dari pusat tepi bawah frame Tokenization ke panel detail
    tok_cx = tok_x0 + tok_w / 2
    arr(ax, tok_cx, 5.05, tok_cx, 5.53, c=BLUE_D, lw=1.3, ms=10, ls=(0, (3, 3)))
    save(fig, "10_ConvNeXt_Branch_General_2D.png")


# ═══════════════════════ 11. ViT ═══════════════════════
def vit_baru():
    fig, ax = canvas()
    t(ax, W / 2, 0.42, "Vision Transformer Branch (Global Feature Extraction) + 2 S-Adapter per Blok",
      fs=17, w="bold", c=BLUE_D)
    panel(ax, 0.2, 0.8, 19.6, 4.45, "#eef5fd", BLUE_D, "")
    Y, Hs = 1.9, 2.3
    YC = Y + Hs / 2

    face(ax, .35, YC - .5, 1.0)
    t(ax, .85, YC + .85, "Input\n224×224×3", fs=9, w="bold")
    arr(ax, 1.4, YC, 1.58, YC)
    xe = slab(ax, 1.62, Y, .42, Hs, C_MISC, "Renormalisasi mean/std 0.5", fs=8)
    arr(ax, xe + .02, YC, xe + .2, YC)
    face(ax, xe + .22, YC - .5, 1.0, grid_n=14)
    t(ax, xe + .72, YC + .85, "Patch 16×16\n14×14 = 196", fs=9, w="bold")
    xe = xe + 1.24
    arr(ax, xe + .02, YC, xe + .2, YC)
    xe = slab(ax, xe + .22, Y, .42, Hs, C_LIN, "Linear Projection (Conv 16×16, s=16)", fs=8)
    t(ax, xe - .25, Y - .35, "196×d", fs=8, c=MUTED, st="italic")
    arr(ax, xe + .02, YC, xe + .2, YC)
    cx = xe + .22
    xe = vstack(ax, cx, YC, 6, C_TOK_V, first=C_CLS, s=.18)
    t(ax, cx + .09, YC + 1.32, "[CLS] +\n196 patch", fs=8.5, w="bold")
    px = xe + .4
    arr(ax, xe + .02, YC, px - .19, YC)
    plus(ax, px, YC)
    ax.add_patch(FancyBboxPatch((px - .5, 1.05), 1.0, .4, boxstyle="round,pad=0,rounding_size=.08",
                                fc=C_POS, ec="#333", lw=.9, zorder=5))
    t(ax, px, 1.25, "Pos. Embed", fs=8)
    arr(ax, px, 1.45, px, YC - .17, ms=10)
    t(ax, px, YC + .45, "197×d", fs=8, c=MUTED, st="italic")
    arr(ax, px + .17, YC, px + .45, YC)

    ex0 = px + .48
    blocks = [(C_NORM, "LayerNorm"), (C_ATT, "Multi-Head Self-Attention (h)"), ("+", None),
              (C_ADP, "S-Adapter (setelah MHSA)"), ("+", None),
              (C_NORM, "LayerNorm"), (C_LIN, "MLP (d→4d→d)"), ("+", None),
              (C_ADP, "S-Adapter (setelah MLP)"), ("+", None)]
    xe, pos = chain(ax, ex0 + .3, Y, Hs, blocks, w=.5, gap=.36)
    frame(ax, ex0, 1.2, xe - ex0 + .22, 3.85, BLUE_D, "Transformer Encoder Block + S-Adapter   × 12",
          lw=2.0, tfs=10)
    skip(ax, ex0 + .15, pos[2][0], YC, 1.5)
    skip(ax, pos[2][0] + .22, pos[4][0], YC, 1.5)
    skip(ax, pos[4][0] + .22, pos[7][0], YC, 1.5)
    skip(ax, pos[7][0] + .22, pos[9][0], YC, 1.5)
    adp1, adp2, mhsa_x, mlp_x = pos[3][0], pos[8][0], pos[1][0], pos[6][0]
    ee = xe + .22
    arr(ax, ee + .02, YC, ee + .2, YC)
    xe = slab(ax, ee + .22, Y, .42, Hs, C_NORM, "LayerNorm")
    arr(ax, xe + .02, YC, xe + .2, YC)
    rx = xe + .22
    xe = vstack(ax, rx, YC, 6, C_TOK_V, first=C_CLS, cross_first=True, s=.18)
    t(ax, rx + .09, YC + 1.32, "Buang\n[CLS]", fs=8.5, w="bold")
    arr(ax, xe + .02, YC, xe + .6, YC)
    tx = xe + .62
    xe = vstack(ax, tx, YC, 6, C_TOK_V, s=.18)
    t(ax, tx + .09, YC + 1.32, "$T_v$\n196×d", fs=10, w="bold")
    arr(ax, xe + .02, YC, xe + .2, YC)
    to_box(ax, xe + .22, YC, 2.4, "#f1e4fb", "Fusion")

    # ───── baris 2 ─────
    Y2, H2 = 6.65, 2.1
    YC2 = Y2 + H2 / 2
    panel(ax, 0.2, 5.55, 8.6, 4.25, "#fffcf0", "#b08a00", "Multi-Head Self-Attention (h heads, $d_h$ = d / h = 64)")
    t(ax, .6, YC2, "$X$", fs=11)
    for lab, yy in [("Linear Q", Y2 + .05), ("Linear K", YC2 - .3), ("Linear V", Y2 + H2 - .65)]:
        ax.add_patch(FancyBboxPatch((1.1, yy), .95, .55, boxstyle="round,pad=0,rounding_size=.06",
                                    fc=C_LIN, ec="#333", lw=.9, zorder=5))
        t(ax, 1.58, yy + .275, lab, fs=8.5)
        arr(ax, .78, YC2, 1.08, yy + .275, ms=8, lw=1)
    x1 = 2.4
    e, p2 = chain(ax, x1, Y2, H2, [(C_ATT, "MatMul $QK^T$"), (C_NORM, r"Scale ÷ $\sqrt{d_h}$"),
                                   (C_ACT, "Softmax"), (C_ATT, "MatMul ·V"), (C_DOWN, "Concat heads"),
                                   (C_LIN, "Linear $W_o$")], w=.48, gap=.4,
                  dims=["", "", "197×197 (×h)", "", "197×d", ""], dim_y=Y2 + H2 + .3)
    arr(ax, 2.07, Y2 + .33, x1 - .02, Y2 + .33, ms=8, lw=1)
    arr(ax, 2.07, YC2 - .02, x1 - .02, YC2 - .02, ms=8, lw=1)
    vx = p2[3][0]
    ln(ax, [2.07, 2.2, 2.2, vx], [Y2 + H2 - .37, Y2 + H2 - .37, Y2 + H2 + .5, Y2 + H2 + .5], lw=1)
    arr(ax, vx, Y2 + H2 + .5, vx, Y2 + H2 + .02, ms=8, lw=1)
    arr(ax, e + .02, YC2, e + .25, YC2, ms=10)
    t(ax, e + .45, YC2, "out", fs=9)

    panel(ax, 9.0, 5.55, 3.9, 4.25, "#f4f9ff", BLUE_D, "MLP (Feed Forward)")
    chain(ax, 9.4, Y2, H2, [(C_LIN, "Linear d→4d"), (C_ACT, "GELU"), (C_LIN, "Linear 4d→d")],
          w=.55, gap=.5)
    t(ax, 10.95, Y2 + H2 + .4, "197×d → 197×4d → 197×d", fs=8.5, c=MUTED, st="italic")

    panel(ax, 13.1, 5.55, 6.7, 4.25, "#fff6f6", RED_D, "S-Adapter (detail: gambar 13)")
    t(ax, 13.5, YC2, "$x$", fs=11)
    arr(ax, 13.62, YC2, 13.85, YC2, ms=10)
    e, p3 = chain(ax, 13.9, Y2, H2, [(C_DOWN, "Token patch → grid 14×14"), (C_LIN, "Linear d→8"),
                                     (C_ADP, "Conv 3×3 central-diff"), (C_HIST, "Soft histogram"),
                                     (C_LIN, "Linear 8→d"), ("+", None)], w=.42, gap=.28)
    skip(ax, 13.75, p3[-1][0], YC2, 6.25)
    arr(ax, e + .02, YC2, e + .22, YC2, ms=10)
    t(ax, e + .38, YC2, "$x'$", fs=11)
    t(ax, 16.45, Y2 + H2 + .4, "[CLS] tidak diubah adapter;  bottleneck 8;  θ = 0.7", fs=8.5,
      c=MUTED, st="italic")
    for sx_, tx_ in [(mhsa_x, 4.5), (mlp_x, 10.95), (adp1, 16.45), (adp2, 16.45)]:
        ln(ax, [sx_, tx_], [5.05, 5.55], c=BLUE_D, lw=1.1, ls=(0, (3, 3)))
    save(fig, "11_ViT_Branch_General_2D.png")


# ═══════════════════════ 13. S-Adapter ═══════════════════════
def s_adapter_detail():
    fig, ax = canvas()
    t(ax, W / 2, 0.42, "S-Adapter (Statistical Adapter) — Cai dkk., IEEE TIFS 2024",
      fs=17, w="bold", c=RED_D)
    panel(ax, 0.2, 0.8, 19.6, 5.0, "#fff6f6", RED_D, "")
    Y, Hs = 1.85, 2.6
    YC = Y + Hs / 2

    xe = vstack(ax, 1.0, YC, 6, C_TOK_V, s=.2)
    t(ax, 1.1, YC + 1.45, "Token masukan\nN×C", fs=9.5, w="bold")
    ax.add_patch(Circle((xe + .35, YC), .045, fc=TXT, zorder=7))
    arr(ax, xe + .05, YC, xe + .85, YC)
    x0 = xe + .9
    blocks = [(C_DOWN, "Bentuk ulang grid H×W"), (C_LIN, "Proyeksi turun C→8"),
              (C_ADP, "Conv 3×3 + central difference"), (C_HIST, "Pusat μ & lebar γ (dipelajari)"),
              (C_HIST, "exp(−γ²(z−μ)²)"), (C_MISC, "AvgPool 3×3, stride 1, pad 1"),
              (C_LIN, "Proyeksi naik 8→C"), (C_DOWN, "Kembali ke token N×C"), ("+", None)]
    dims = ["C×H×W", "8×H×W", "8×H×W", "8×H×W", "8×H×W", "8×H×W", "C×H×W", "N×C", ""]
    xe, pos = chain(ax, x0, Y, Hs, blocks, w=.65, gap=.95, yc=YC, dims=dims, dim_y=Y + Hs + .3)
    skip(ax, x0 - .55, pos[-1][0], YC, 1.3)
    t(ax, (x0 + pos[-1][0]) / 2, 1.15, "residual: token keluaran = X + Y", fs=9, c=MUTED, st="italic")
    arr(ax, xe + .02, YC, xe + .35, YC)
    xe2 = vstack(ax, xe + .38, YC, 6, C_TOK_V, s=.2)
    t(ax, xe + .48, YC + 1.45, "Token keluaran\nN×C", fs=9.5, w="bold")
    frame(ax, x0 - .25, 1.55, pos[-2][0] - x0 + .65, 3.55, RED_D, "", lw=1.6)
    t(ax, (pos[1][0] + pos[5][0]) / 2, Y + Hs + .75, "Statistical token (histogram lunak lokal)",
      fs=10, w="bold", c=RED_D)

    # rumus
    panel(ax, 0.2, 6.0, 9.7, 3.8, "#ffffff", "#444444", "Rumus (notasi paper)")
    rumus = [
        r"Peta token:  $Z = W^{Conv}(X^M)$,  $X^M \in \mathbb{R}^{C\times H\times W}$ (tanpa [CLS])",
        r"Central difference:  $Z^g_n=\sum_{p\in P^n}\omega(p)\,(Z_p-Z_n)$",
        r"$Z^{*}=(1-\theta)\,Z+\theta\,Z^g$,   $\theta = 0.7$",
        r"Histogram lunak:  $Z^{Hist}_{c,h,w}=\frac{1}{JK}\sum_{j,k}\exp\!\left(-\gamma_c^2\,(Z^{*}_{c,h+j,w+k}-\mu_c)^2\right)$",
        r"$J=K=3$, stride 1, padding 1;   $\mu_c,\gamma_c$ dipelajari",
        r"Keluaran:  $Y=\mathrm{Linear}(Z^{Hist})$,   token baru $=X+Y$",
    ]
    for i, r_ in enumerate(rumus):
        t(ax, .5, 6.75 + i * .5, r_, fs=10.5, ha="left")

    panel(ax, 10.1, 6.0, 9.7, 3.8, "#ffffff", "#444444", "Penempatan pada model")
    teks = [
        "ViT (Tiny/Small/Base, 12 blok):",
        "   x ← x + MHSA(LN x);  x ← x + S-Adapter(x)",
        "   x ← x + MLP(LN x);   x ← x + S-Adapter(x)        → 24 S-Adapter, grid 14×14",
        "ConvNeXt (Tiny/Small/Base):",
        "   peta fitur stage 4 (C₄×7×7) ← + S-Adapter        → 1 S-Adapter, grid 7×7",
        "Backbone dibekukan; S-Adapter dilatih (lr 1e-4).",
        "Proyeksi naik diinisialisasi 0 → awal training = backbone pretrained.",
    ]
    for i, s_ in enumerate(teks):
        t(ax, 10.4, 6.7 + i * .45, s_, fs=10, ha="left", w="bold" if s_.endswith(":") else "normal")
    save(fig, "13_S_Adapter_Detail.png")


# ═══════════════════════ 00. Gambaran umum ═══════════════════════
def gambaran_umum():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch as FB
    fig = plt.figure(figsize=(19.2, 10.8), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 19.2)
    ax.set_ylim(10.8, 0)
    ax.axis("off")

    def kotak(x, y, w, h, teks, fc="white", ec="#333", fs=10.5, w_="normal", c=TXT, lw=1.2, ls="-"):
        ax.add_patch(FB((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec,
                        lw=lw, ls=ls, zorder=3))
        ax.text(x + w / 2, y + h / 2, teks, ha="center", va="center", fontsize=fs, fontweight=w_,
                color=c, zorder=4)

    def panah(x1, y1, x2, y2):
        arr(ax, x1, y1, x2, y2, ms=11)

    kolom = [(0.35, "#e6f4e1", GREEN_D, "ConvNeXt Branch\n(Local Feature Extraction)"),
             (6.75, "#e3effb", BLUE_D, "Vision Transformer Branch\n(Global Feature Extraction)"),
             (13.15, "#efe3fa", PURPLE_D, "Fusion and Classification\n(Fusion Module)")]
    for x, fc, ec, judul in kolom:
        ax.add_patch(FB((x, .85), 5.7, 9.65, boxstyle="round,pad=0,rounding_size=0.2", fc=fc, ec="none",
                        zorder=0))
        kotak(x + .1, .3, 5.5, 1.0, judul, fs=15, w_="bold", c=ec, lw=2.2)

    # ConvNeXt
    x = .65
    kotak(x, 1.6, 5.1, .75, "Input Image 224×224×3   (B, 3, 224, 224)", fs=10.5, w_="bold")
    kotak(x, 2.65, 5.1, 1.25, "STEM Conv 4×4, s=4  (B, C₁, 56, 56)\nStage 1–3  [DIBEKUKAN]\n"
                              "Stage 4  [DILATIH]  →  (B, C₄, 7, 7)", fc="#d4efc9", ec=GREEN_D, fs=10)
    kotak(x, 4.2, 5.1, .85, "Peta fitur stage 4 = grid 7×7 = 49 token\n(B, C₄, 7, 7)", fs=10)
    kotak(x, 5.35, 5.1, 2.0, "S-Adapter (Statistical Token)\nLinear C₄→8 → Conv 3×3 central-diff (θ=0.7)\n"
                             "→ histogram lunak exp(−γ²(z−μ)²), jendela 3×3\n→ Linear 8→C₄ → + residual",
          fc="#f9b9b9", ec=RED_D, fs=10, lw=2, ls="--")
    kotak(x, 7.65, 5.1, .85, "LayerNorm akhir → Flatten 49 token\n→ Linear C₄→d → LayerNorm", fs=10)
    kotak(x + .8, 8.85, 3.5, .85, "Local Tokens $T_c$\n(B, 49, d)", fc="#d4efc9", ec=GREEN_D, fs=11, w_="bold")
    for y1, y2 in [(2.35, 2.65), (3.9, 4.2), (5.05, 5.35), (7.35, 7.65), (8.5, 8.85)]:
        panah(x + 2.55, y1, x + 2.55, y2)

    # ViT
    x = 7.05
    kotak(x, 1.6, 5.1, .75, "Input Image 224×224×3   (B, 3, 224, 224)", fs=10.5, w_="bold")
    kotak(x, 2.65, 5.1, .85, "Renormalisasi (mean/std 0.5) → Patch 16×16\n→ Linear Projection  (B, 196, d)", fs=10)
    kotak(x, 3.8, 5.1, .7, "[CLS] + 196 token + Positional Embedding  (B, 197, d)", fs=10)
    kotak(x, 4.8, 5.1, 2.55, "Transformer Encoder Block × 12  [DIBEKUKAN]\n\nLayerNorm → MHSA → + residual\n"
                             "S-Adapter → + residual\nLayerNorm → MLP → + residual\nS-Adapter → + residual",
          fc="#d5e6f8", ec=BLUE_D, fs=10)
    ax.text(x + 4.95, 6.95, "24 S-Adapter\n(grid 14×14)", ha="right", va="center", fontsize=9, color=RED_D,
            fontweight="bold", zorder=5)
    kotak(x, 7.65, 5.1, .85, "LayerNorm akhir → buang [CLS]", fs=10)
    kotak(x + .8, 8.85, 3.5, .85, "Global Tokens $T_v$\n(B, 196, d)", fc="#d5e6f8", ec=BLUE_D, fs=11, w_="bold")
    for y1, y2 in [(2.35, 2.65), (3.5, 3.8), (4.5, 4.8), (7.35, 7.65), (8.5, 8.85)]:
        panah(x + 2.55, y1, x + 2.55, y2)

    # Fusion
    x = 13.45
    kotak(x, 1.6, 2.45, .85, "$T_c$  (B, 49, d)", fc="#d4efc9", ec=GREEN_D, fs=10.5, w_="bold")
    kotak(x + 2.65, 1.6, 2.45, .85, "$T_v$  (B, 196, d)", fc="#d5e6f8", ec=BLUE_D, fs=10.5, w_="bold")
    kotak(x, 2.75, 5.1, 1.35, "Bidirectional Cross-Attention (h heads)\nLocal→Global: Q=$T_c$, K=V=$T_v$ → (B, 49, d)\n"
                              "Global→Local: Q=$T_v$, K=V=$T_c$ → (B, 196, d)", fs=10)
    kotak(x, 4.4, 5.1, .85, "Concat  $T_r=[T'_c\\,;\\,T'_v]$   (B, 245, d)", fs=10.5)
    kotak(x, 5.55, 5.1, .85, "Transformer Refinement Block\n(MHSA + MLP, Add & Norm)  (B, 245, d)", fs=10)
    kotak(x, 6.7, 5.1, .7, "Global Average Pooling 245 token  (B, d)", fs=10)
    kotak(x, 7.7, 5.1, .85, "MLP Classifier\nLinear d→256 → ReLU → Dropout 0.3 → Linear 256→2", fc="#d5e6f8",
          ec=BLUE_D, fs=10)
    kotak(x + .8, 8.85, 3.5, .85, "Output: Real / Spoof", fs=12, w_="bold")
    panah(x + 1.22, 2.45, x + 1.22, 2.75)
    panah(x + 3.87, 2.45, x + 3.87, 2.75)
    for y1, y2 in [(4.1, 4.4), (5.25, 5.55), (6.4, 6.7), (7.4, 7.7), (8.55, 8.85)]:
        panah(x + 2.55, y1, x + 2.55, y2)

    # sambungan antar kolom: T_c -> fusion (kiri), T_v -> fusion (kanan)
    ln(ax, [3.2, 3.2, 13.1, 13.1], [9.7, 10.45, 10.45, 2.02], lw=1.6, c=GREEN_D)
    arr(ax, 13.1, 2.02, 13.43, 2.02, ms=11, c=GREEN_D)
    ln(ax, [11.35, 12.75, 12.75, 17.35], [9.27, 9.27, 1.45, 1.45], lw=1.6, c=BLUE_D)
    arr(ax, 17.35, 1.45, 17.35, 1.58, ms=9, c=BLUE_D)
    ax.text(9.6, 10.68, "d = dimensi ViT (192 / 384 / 768);  C₄ = 768 (ConvNeXt-Tiny/Small) atau 1024 (Base)",
            ha="center", fontsize=10, color=MUTED, style="italic")
    p = OUT / "00_Arsitektur_TA_Baru.png"
    fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    print("Saved:", p)


if __name__ == "__main__":
    gambaran_umum()
    convnext_baru()
    vit_baru()
    fusion(True)
    s_adapter_detail()

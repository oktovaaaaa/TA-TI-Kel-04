"""
Gambar arsitektur BARU (S-Adapter sesuai paper Cai dkk., IEEE TIFS 2024).
Output -> arsitektur_baru/gambar/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).parent / "gambar"
OUT.mkdir(parents=True, exist_ok=True)

W, H, DPI = 20.0, 10.0, 250
FLAT = True   # blok 2D datar (gaya gambar 10-12 lama)
TXT, MUTED = "#1b1b1b", "#555555"

C_CONV = "#9fdc8c"     # blok ConvNeXt
C_DOWN = "#ffe08a"     # downsample / reshape
C_NORM = "#d6d6d6"     # normalisasi
C_ACT = "#ffc58f"      # aktivasi
C_LIN = "#a9cdf2"      # linear / conv 1x1
C_ADP = "#f4a3a3"      # S-Adapter
C_ATT = "#fde9a8"      # attention
C_MISC = "#e6e0f5"     # pooling / dll
C_TOK_C, C_TOK_V, C_CLS, C_POS = "#9fdc8c", "#a9cdf2", "#f28b82", "#cdb4f0"
GREEN_D, BLUE_D, RED_D, PURPLE_D, ORANGE_D = "#2e7d32", "#1f4e8c", "#c62828", "#5b2a86", "#e07b1f"


# ───────────────────────── helpers ─────────────────────────
def canvas():
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def shade(c, f):
    r, g, b = to_rgb(c)
    return (r * f, g * f, b * f)


def t(ax, x, y, s, fs=10, w="normal", c=TXT, ha="center", va="center", rot=0, st="normal", z=8):
    ax.text(x, y, s, fontsize=fs, fontweight=w, color=c, ha=ha, va=va, rotation=rot,
            style=st, zorder=z)


def slab(ax, x, y, w, h, c, label, d=0.1, fs=9, ec="#333333"):
    """Blok 3D vertikal dengan label diputar 90° (atau 2D datar bila FLAT)."""
    if FLAT:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=c, ec=shade(c, 0.5), lw=1.4, zorder=4))
        t(ax, x + w / 2, y + h / 2, label, fs=fs, rot=90)
        return x + w
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec=ec, lw=0.9, zorder=4))
    ax.add_patch(Polygon([(x, y), (x + d, y - d), (x + w + d, y - d), (x + w, y)],
                         fc=shade(c, 0.88), ec=ec, lw=0.9, zorder=4))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y - d), (x + w + d, y + h - d), (x + w, y + h)],
                         fc=shade(c, 0.72), ec=ec, lw=0.9, zorder=4))
    t(ax, x + w / 2, y + h / 2, label, fs=fs, rot=90)
    return x + w + d


def arr(ax, x1, y1, x2, y2, c=TXT, lw=1.4, ms=12, ls="-", z=6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=ms,
                                linestyle=ls, shrinkA=0, shrinkB=0), zorder=z)


def ln(ax, xs, ys, c=TXT, lw=1.3, ls="-", z=5):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


def plus(ax, x, y, r=0.17):
    ax.add_patch(Circle((x, y), r, fc="white", ec=TXT, lw=1.3, zorder=7))
    ln(ax, [x - r * .6, x + r * .6], [y, y], z=8)
    ln(ax, [x, x], [y - r * .6, y + r * .6], z=8)


def skip(ax, x1, x2, y_mid, y_top, r=0.17):
    """Residual: cabang di x1 -> naik -> ke x2 -> turun ke ⊕."""
    ax.add_patch(Circle((x1, y_mid), 0.04, fc=TXT, zorder=7))
    ln(ax, [x1, x1, x2], [y_mid, y_top, y_top])
    arr(ax, x2, y_top, x2, y_mid - r, ms=10)


def frame(ax, x, y, w, h, ec, title=None, fc="none", ls=(0, (5, 3)), lw=1.6, tfs=10.5,
          tpos="bottom"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=1))
    if title:
        ty = y + h - 0.22 if tpos == "bottom" else y + 0.25
        t(ax, x + w / 2, ty, title, fs=tfs, w="bold", c=ec)


def panel(ax, x, y, w, h, fc, ec, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=fc, ec=ec, lw=1.3, zorder=0))
    t(ax, x + 0.25, y + 0.3, title, fs=13, w="bold", c=ec, ha="left")


def vstack(ax, x, yc, n, c, s=0.2, g=0.05, first=None, cross_first=False):
    """Tumpukan token vertikal berpusat di yc. Return x kanan."""
    total = (n + 1) * (s + g) + 0.25
    y = yc - total / 2
    for i in range(n):
        ax.add_patch(Rectangle((x, y), s, s, fc=first if (first and i == 0) else c,
                               ec="#333", lw=0.8, zorder=5))
        if cross_first and i == 0:
            ln(ax, [x - .05, x + s + .05], [y - .05, y + s + .05], c=RED_D, lw=2, z=7)
            ln(ax, [x - .05, x + s + .05], [y + s + .05, y - .05], c=RED_D, lw=2, z=7)
        y += s + g
    t(ax, x + s / 2, y + 0.08, "⋮", fs=10)
    y += 0.25
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec="#333", lw=0.8, zorder=5))
    return x + s


def cube(ax, x, y, s, n, c, ec, d=0.22):
    if FLAT:
        ax.add_patch(Rectangle((x, y), s, s, fc=c, ec=ec, lw=1.2, zorder=5))
        for i in range(1, n):
            ln(ax, [x + s * i / n] * 2, [y, y + s], c=ec, lw=.5, z=6)
            ln(ax, [x, x + s], [y + s * i / n] * 2, c=ec, lw=.5, z=6)
        return x + s
    ax.add_patch(Polygon([(x, y), (x + d, y - d), (x + s + d, y - d), (x + s, y)],
                         fc=shade(c, .88), ec=ec, lw=.9, zorder=4))
    ax.add_patch(Polygon([(x + s, y), (x + s + d, y - d), (x + s + d, y + s - d), (x + s, y + s)],
                         fc=shade(c, .72), ec=ec, lw=.9, zorder=4))
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec=ec, lw=1, zorder=5))
    for i in range(1, n):
        ln(ax, [x + s * i / n] * 2, [y, y + s], c=ec, lw=.5, z=6)
        ln(ax, [x, x + s], [y + s * i / n] * 2, c=ec, lw=.5, z=6)
    return x + s + d


def face(ax, x, y, s, grid_n=0, ec=TXT):
    sq = FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.06",
                        fc="#f5f5f5", ec=ec, lw=1.2, zorder=4)
    ax.add_patch(sq)
    ax.add_patch(Circle((x + s / 2, y + s * .38), s * .19, fc="#222", zorder=5))
    body = Ellipse((x + s / 2, y + s * 1.0), s * .72, s * .62, fc="#222", zorder=5)
    ax.add_patch(body)
    body.set_clip_path(sq)
    if grid_n:
        for i in range(1, grid_n):
            ln(ax, [x + s * i / grid_n] * 2, [y, y + s], c="#4a90d9", lw=.5, z=6)
            ln(ax, [x, x + s], [y + s * i / grid_n] * 2, c="#4a90d9", lw=.5, z=6)
    return x + s


def to_box(ax, x, yc, h, c, label):
    ax.add_patch(FancyBboxPatch((x, yc - h / 2), 0.55, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=shade(c, 1.0), ec=PURPLE_D, lw=1.4, zorder=4))
    t(ax, x + 0.275, yc, label, fs=10, w="bold", rot=90, c=PURPLE_D)


def legend(ax, x, y, items, fs=9.5, step=0.42):
    for i, (c, lab, kind) in enumerate(items):
        yy = y + i * step
        if kind == "box":
            ax.add_patch(Rectangle((x, yy - .13), .35, .26, fc=c, ec="#333", lw=.8, zorder=5))
        elif kind == "line":
            ln(ax, [x, x + .35], [yy, yy], c=c, lw=2, ls=(0, (4, 2)))
        elif kind == "plus":
            plus(ax, x + .17, yy, r=.13)
        t(ax, x + .5, yy, lab, fs=fs, ha="left")


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("Saved:", p)


def chain(ax, x, y, h, blocks, w=0.5, gap=0.42, yc=None, dims=None, dim_y=None):
    """Gambar rangkaian slab horizontal + panah. blocks: list (color,label) atau ('+',None)."""
    yc = y + h / 2 if yc is None else yc
    pos = []
    for i, (c, lab) in enumerate(blocks):
        if c == "+":
            plus(ax, x + .17, yc)
            pos.append((x + .17, "plus"))
            xe = x + .34
        else:
            xe = slab(ax, x, y, w, h, c, lab)
            pos.append((x + w / 2, "slab"))
        if dims and dims[i]:
            t(ax, pos[-1][0], dim_y, dims[i], fs=8, c=MUTED, st="italic")
        if i < len(blocks) - 1:
            arr(ax, xe + .02, yc, xe + gap - .02, yc, ms=10)
        x = xe + gap
    return x - gap, pos



# ═══════════════════════ 3. Fusion ═══════════════════════
def fusion(general=False):
    L = lambda a, b: b if general else a
    fig, ax = canvas()
    t(ax, W / 2, 0.42, "Fusion & Classification Module — Bidirectional Cross-Attention + Token Refinement",
      fs=17, w="bold", c=PURPLE_D)
    panel(ax, 0.2, 0.8, 19.6, 4.9, "#f7f0fd", PURPLE_D, "")
    YA, YB, HL = 2.25, 4.2, 1.25          # pusat lane A / B, tinggi slab
    # inputs
    xe = vstack(ax, .5, YA, 4, C_TOK_C, s=.17, g=.04)
    t(ax, .6, 1.05, L("$T_c$  49×384", "$T_c$  49×d"), fs=9.5, w="bold", ha="left")
    vstack(ax, .5, YB, 4, C_TOK_V, s=.17, g=.04)
    t(ax, .6, 5.35, L("$T_v$  196×384", "$T_v$  196×d"), fs=9.5, w="bold", ha="left")
    for yc, lab, other in [(YA, "Cross-Attention L→G\nQ = $T_c$,  K = V = $T_v$", YB),
                           (YB, "Cross-Attention G→L\nQ = $T_v$,  K = V = $T_c$", YA)]:
        arr(ax, .75, yc, 1.25, yc)
        slab(ax, 1.3, yc - HL / 2, .45, HL, C_NORM, "LN", fs=8.5)
        arr(ax, 1.87, yc, 2.7, yc)
        ax.add_patch(FancyBboxPatch((2.75, yc - .55), 1.8, 1.1, boxstyle="round,pad=0,rounding_size=.1",
                                    fc=C_ATT, ec="#333", lw=1, zorder=5))
        t(ax, 3.65, yc, lab, fs=8.5)
        arr(ax, 4.57, yc, 4.82, yc)
        plus(ax, 4.99, yc)
        arr(ax, 5.16, yc, 5.35, yc)
        slab(ax, 5.4, yc - HL / 2, .45, HL, C_NORM, "LN", fs=8.5)
        arr(ax, 5.97, yc, 6.2, yc)
        # K,V dari lane lain
        sgn = 1 if other > yc else -1
        ax.add_patch(Circle((2.25, other), .04, fc=TXT, zorder=7))
        arr(ax, 2.25, other, 3.2, yc + sgn * .55, ms=10, c=PURPLE_D)
        # residual
        sk = yc - .95 if yc == YA else yc + .95
        ax.add_patch(Circle((1.0, yc), .04, fc=TXT, zorder=7))
        ln(ax, [1.0, 1.0, 4.99], [yc, sk, sk])
        arr(ax, 4.99, sk, 4.99, yc - .17 if sk < yc else yc + .17, ms=10)
    t(ax, 2.2, 3.22, "K, V", fs=8.5, c=PURPLE_D, w="bold")
    vstack(ax, 6.25, YA, 4, C_TOK_C, s=.17, g=.04)
    vstack(ax, 6.25, YB, 4, C_TOK_V, s=.17, g=.04)
    t(ax, 6.33, 1.05, "$T'_c$", fs=10, w="bold")
    t(ax, 6.33, 5.35, "$T'_v$", fs=10, w="bold")
    # concat
    arr(ax, 6.47, YA, 6.75, YA)
    arr(ax, 6.47, YB, 6.75, YB)
    slab(ax, 6.77, YA - .55, .5, YB - YA + 1.1, C_DOWN, "Concat  $[T'_c\\,;\\,T'_v]$")
    YC = (YA + YB) / 2
    arr(ax, 7.39, YC, 7.65, YC)
    xe = vstack(ax, 7.7, YC, 7, "#cfe3c8", s=.18, g=.04)
    t(ax, 7.79, YC + 1.35, L("$T_r$\n245×384", "$T_r$\n245×d"), fs=9.5, w="bold")
    arr(ax, xe + .03, YC, xe + .3, YC)
    # refinement
    r0 = xe + .32
    Y, Hs = YC - 1.05, 2.1
    blocks = [(C_NORM, "LayerNorm"), (C_ATT, L("MHSA (h = 6)", "MHSA (h heads)")), ("+", None),
              (C_NORM, "LayerNorm"), (C_LIN, L("MLP 384→1536→384", "MLP d→4d→d")), ("+", None)]
    xe, pos = chain(ax, r0 + .35, Y, Hs, blocks, w=.5, gap=.32, yc=YC)
    frame(ax, r0, 1.25, xe - r0 + .25, 4.25, PURPLE_D, "Refinement Transformer Block", lw=1.8, tfs=9.5)
    skip(ax, r0 + .18, pos[2][0], YC, 1.65)
    skip(ax, pos[2][0] + .25, pos[5][0], YC, 1.65)
    ee = xe + .25
    arr(ax, ee + .02, YC, ee + .28, YC)
    xe = slab(ax, ee + .3, Y, .5, Hs, C_MISC, "Global Avg Pooling")
    t(ax, xe - .3, Y + Hs + .3, L("384", "d"), fs=8.5, c=MUTED, st="italic")
    arr(ax, xe + .02, YC, xe + .3, YC)
    c0 = xe + .3
    blocks = [(C_LIN, L("Linear 384→256", "Linear d→256")), (C_ACT, "ReLU"), (C_NORM, "Dropout 0.3"),
              (C_LIN, "Linear 256→2"), (C_MISC, "Softmax")]
    xe, _ = chain(ax, c0 + .2, Y, Hs, blocks, w=.42, gap=.26, yc=YC)
    frame(ax, c0, 1.25, xe - c0 + .2, 4.25, BLUE_D, "MLP Classifier", lw=1.8, tfs=9.5)
    oe = xe + .2
    ax.add_patch(Circle((oe + .55, YC - .55), .25, fc="#7ed957", ec="#333", lw=.9, zorder=5))
    t(ax, oe + .55, YC - .1, "Real", fs=9.5, w="bold")
    ax.add_patch(Circle((oe + .55, YC + .5), .25, fc="#ff3b30", ec="#333", lw=.9, zorder=5))
    t(ax, oe + .55, YC + .95, "Spoof", fs=9.5, w="bold")
    arr(ax, oe + .02, YC, oe + .28, YC - .45, ms=9)
    arr(ax, oe + .02, YC, oe + .28, YC + .4, ms=9)

    # ───── row 2: detail cross-attention ─────
    panel(ax, 0.2, 5.95, L(13.6, 19.6), 3.85, "#fffcf0", "#b08a00",
          L("Detail Cross-Attention (contoh Local→Global, h = 6, $d_h$ = 64)",
            "Cross-Attention Detail (Local→Global example, h heads, $d_h$ = d / h)"))
    Y2, H2 = 6.95, 1.95
    YC2 = Y2 + H2 / 2
    t(ax, .75, Y2 + .3, "$T_c$", fs=11)
    t(ax, .75, Y2 + H2 - .3, "$T_v$", fs=11)
    for lab, yy, src in [("Linear Q", Y2 + .05, Y2 + .3), ("Linear K", YC2 - .27, Y2 + H2 - .3),
                         ("Linear V", Y2 + H2 - .6, Y2 + H2 - .3)]:
        ax.add_patch(FancyBboxPatch((1.25, yy), 1.0, .5, boxstyle="round,pad=0,rounding_size=.06",
                                    fc=C_LIN, ec="#333", lw=.9, zorder=5))
        t(ax, 1.75, yy + .25, lab, fs=8.5)
        arr(ax, .98, src, 1.23, yy + .25, ms=8, lw=1)
    x1 = 2.65
    e, p2 = chain(ax, x1, Y2, H2, [(C_ATT, "MatMul $QK^T$"), (C_NORM, L("Scale ÷√64", r"Scale ÷ $\sqrt{d_h}$")),
                                   (C_ACT, "Softmax"), (C_ATT, "MatMul ·V"), (C_DOWN, "Concat heads"),
                                   (C_LIN, "Linear $W_o$"), (C_NORM, "Dropout"), ("+", None),
                                   (C_NORM, "LayerNorm")], w=.45, gap=L(.38, 1.05),
                  dims=["", "", L("49×196", "49×196 (×h)"), "", "", "", "", "", L("", "49×d")], dim_y=Y2 + H2 + .3)
    arr(ax, 2.27, Y2 + .3, x1 - .02, Y2 + .3, ms=8, lw=1)
    arr(ax, 2.27, YC2, x1 - .02, YC2, ms=8, lw=1)
    vx = p2[3][0]
    ln(ax, [2.27, 2.45, 2.45, vx], [Y2 + H2 - .35, Y2 + H2 - .35, Y2 + H2 + .55, Y2 + H2 + .55], lw=1)
    arr(ax, vx, Y2 + H2 + .55, vx, Y2 + H2 + .02, ms=8, lw=1)
    t(ax, (2.45 + vx) / 2, Y2 + H2 + .7, "V", fs=8.5, c=MUTED)
    px_ = p2[7][0]
    ax.add_patch(Circle((1.08, Y2 + .3), .035, fc=TXT, zorder=7))
    ln(ax, [1.08, 1.08, px_], [Y2 + .3, 6.55, 6.55], lw=1)
    arr(ax, px_, 6.55, px_, YC2 - .17, ms=8, lw=1)
    arr(ax, e + .02, YC2, e + .3, YC2, ms=10)
    t(ax, e + .55, YC2, "$T'_c$", fs=11)

    if general:
        save(fig, "12_Fusion_Module_General_2D.png")
        return
    panel(ax, 14.0, 5.95, 5.8, 3.85, "#ffffff", "#444444", "Keterangan")
    legend(ax, 14.3, 6.65, [
        (C_ATT, "Attention", "box"), (C_LIN, "Linear", "box"), (C_NORM, "Norm / Dropout", "box"),
        (C_ACT, "Aktivasi / Softmax", "box"), (C_DOWN, "Concat", "box"),
        (C_TOK_C, "Token lokal (ConvNeXt)", "box")], step=.42)
    legend(ax, 17.1, 6.65, [(C_TOK_V, "Token global (ViT)", "box"), (C_MISC, "Pooling", "box"),
                            (None, "Residual add", "plus")], step=.42)
    save(fig, "06_Fusion_Module_Landscape.png")



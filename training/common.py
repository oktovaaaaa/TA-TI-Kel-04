"""
Komponen bersama untuk eksperimen split resmi:
dataset, transformasi, metrik lengkap, pembuat model, optimizer, dan grafik.

Konvensi label: 1 = live, 0 = spoof. Skor model = probabilitas live.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.io import read_image, ImageReadMode
from sklearn.metrics import roc_auc_score, roc_curve

# Agar folder `models/` di root repo bisa di-import
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hybrid_convnext_vit_s_adapter import FocalLoss  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

# Augmentasi & preprocessing SAMA dengan 15 model sebelumnya
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.1),
])

eval_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ============================================================
# DATASET
# ============================================================
# [1] DATASET LOADER: membaca path & label dari split.csv, memotong area wajah
# menggunakan koordinat bounding box resmi (*_BB.txt), lalu menerapkan augmentasi/resize 224x224.
class SplitDataset(Dataset):
    """
    Membaca citra berdasarkan baris di split.csv (lazy loading: citra dibuka
    hanya saat dibutuhkan per batch), lalu crop wajah memakai *_BB.txt resmi.
    Koordinat BB dinormalisasi pada grid 224 (sesuai README CelebA-Spoof).
    """

    def __init__(self, df: pd.DataFrame, data_dir: str, transform=None, use_bbox: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.use_bbox = use_bbox
        self.n_gagal = 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.data_dir / row.path
        try:
            img = read_image(str(img_path), mode=ImageReadMode.RGB)
            if self.use_bbox:
                bb_path = img_path.with_name(img_path.stem + "_BB.txt")
                if bb_path.exists():
                    parts = bb_path.read_text().strip().split()
                    if len(parts) >= 4:
                        bx, by, bw, bh = [float(p) for p in parts[:4]]
                        real_h, real_w = img.shape[1], img.shape[2]
                        x1 = max(0, int(bx * (real_w / 224.0)))
                        y1 = max(0, int(by * (real_h / 224.0)))
                        x2 = min(real_w, x1 + int(bw * (real_w / 224.0)))
                        y2 = min(real_h, y1 + int(bh * (real_h / 224.0)))
                        if (x2 - x1) > 10 and (y2 - y1) > 10:
                            img = img[:, y1:y2, x1:x2]
        except Exception:
            self.n_gagal += 1
            img = torch.zeros(3, IMG_SIZE, IMG_SIZE, dtype=torch.uint8)

        if self.transform:
            img = self.transform(img.permute(1, 2, 0).numpy())
        return img, int(row.label), idx


def make_weighted_sampler(df: pd.DataFrame, seed: int):
    counts = df.label.value_counts().to_dict()
    weights = torch.tensor([len(df) / counts[l] for l in df.label], dtype=torch.double)
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(weights, len(weights), replacement=True, generator=g)


# ============================================================
# METRIK LENGKAP
# ============================================================
# [2] PERHITUNGAN METRIK EVALUASI (Standar ISO/IEC 30107-3 & Paper CelebA-Spoof ECCV 2020):
# Menghitung Accuracy, APCER (spoof lolos), BPCER (live ditolak), HTER/ACER ((APCER+BPCER)/2),
# serta AUC-ROC dan EER (Equal Error Rate) dari probabilitas asli tiap citra.
def hitung_metrik(y_true, y_score, threshold: float = 0.5) -> dict:
    """
    Seluruh metrik dihitung dari prediksi asli (bukan rekonstruksi).
    y_true : 1 = live, 0 = spoof ; y_score : probabilitas live.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())  # live -> live
    tn = int(((y_pred == 0) & (y_true == 0)).sum())  # spoof -> spoof
    fp = int(((y_pred == 1) & (y_true == 0)).sum())  # spoof -> live (serangan lolos)
    fn = int(((y_pred == 0) & (y_true == 1)).sum())  # live -> spoof (pengguna asli ditolak)

    def bagi(a, b):
        return float(a / b) if b > 0 else 0.0

    n_spoof, n_live = tn + fp, tp + fn
    apcer = bagi(fp, n_spoof)
    bpcer = bagi(fn, n_live)

    prec_live, rec_live = bagi(tp, tp + fp), bagi(tp, tp + fn)
    prec_spoof, rec_spoof = bagi(tn, tn + fn), bagi(tn, tn + fp)
    f1_live = bagi(2 * prec_live * rec_live, prec_live + rec_live)
    f1_spoof = bagi(2 * prec_spoof * rec_spoof, prec_spoof + rec_spoof)

    m = {
        "n": int(len(y_true)), "n_live": n_live, "n_spoof": n_spoof,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": bagi(tp + tn, len(y_true)),
        "balanced_accuracy": (rec_live + rec_spoof) / 2,
        "precision_live": prec_live, "recall_live": rec_live, "f1_live": f1_live,
        "precision_spoof": prec_spoof, "recall_spoof": rec_spoof, "f1_spoof": f1_spoof,
        "precision_macro": (prec_live + prec_spoof) / 2,
        "recall_macro": (rec_live + rec_spoof) / 2,
        "f1_macro": (f1_live + f1_spoof) / 2,
        "apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2, "hter": (apcer + bpcer) / 2,
        "auc": float("nan"), "eer": float("nan"), "eer_threshold": float("nan"),
        "ece": float("nan"), "brier_score": float("nan"),
    }
    if len(y_true) > 0:
        kal = hitung_kalibrasi(y_true, y_score)
        m["ece"] = kal["ece"]
        m["brier_score"] = kal["brier_score"]
    if len(np.unique(y_true)) == 2:
        m["auc"] = float(roc_auc_score(y_true, y_score))
        fpr, tpr, thr = roc_curve(y_true, y_score)
        fnr = 1 - tpr
        i = int(np.nanargmin(np.abs(fnr - fpr)))
        m["eer"] = float((fpr[i] + fnr[i]) / 2)
        m["eer_threshold"] = float(thr[i])
    return m


def hitung_kalibrasi(y_true, y_score, n_bins: int = 15) -> dict:
    """
    Menghitung metrik kalibrasi probabilitas:
      - Expected Calibration Error (ECE) dengan n_bins bin seragam [0, 1]
      - Brier Score: rata-rata kuadrat galat probabilitas (y_score - y_true)^2
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.clip(np.asarray(y_score, dtype=np.float64), 0.0, 1.0)
    if len(y_true) == 0:
        return {"ece": float("nan"), "brier_score": float("nan")}

    brier = float(np.mean((y_score - y_true) ** 2))
    y_pred = (y_score >= 0.5).astype(np.float64)
    conf = np.maximum(y_score, 1.0 - y_score)
    acc = (y_pred == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_low, b_high in zip(bins[:-1], bins[1:]):
        if b_low == 0.0:
            mask = (conf >= b_low) & (conf <= b_high)
        else:
            mask = (conf > b_low) & (conf <= b_high)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))

    return {"ece": float(ece), "brier_score": brier}


# ============================================================
# MODEL & OPTIMIZER
# ============================================================
# MODEL & OPTIMIZER
# [PENGHUBUNG KE FOLDER ABLASI]: Semua nama model (--model h1..h9, c1..c3, v4..v6)
# diambil dari models/ablasi/__init__.py -> memanggil file model masing-masing di models/ablasi/
# -> lalu file ablasi merakit template induk (hybrid_convnext_vit_s_adapter.py / convnext_s_adapter.py / vit_s_adapter.py).
# ============================================================
from models.ablasi import DAFTAR_MODEL, ALIAS, kode_resmi, buat_model as _buat_model_ablasi  # noqa: E402

# Semua nama yang boleh dipakai di --model: kode resmi (h1..h9, c1..c3, v4..v6) + nama lama (alias)
KONFIG_MODEL = {k: f"{m.KODE} - {m.NAMA}" for k, m in DAFTAR_MODEL.items()}
KONFIG_MODEL.update({alias: KONFIG_MODEL[kode] for alias, kode in ALIAS.items()})


def buat_model(jenis: str, mode: str = "freeze", pretrained: bool = True) -> nn.Module:
    """
    jenis : h1..h9 (hybrid), c1..c3 (baseline ConvNeXt), v4..v6 (baseline ViT), atau nama lama (lihat models/ablasi/__init__.py)
    mode  : 'freeze' -> mode penelitian (PEFT). Definisi tiap model ada di models/ablasi/
            'fullft' -> (opsional, tidak dipakai di 15 model) seluruh parameter dilatih
    """
    model = _buat_model_ablasi(jenis, pretrained=pretrained)
    if mode == "fullft":
        for p in model.parameters():
            p.requires_grad = True
    return model


AWALAN_BACKBONE = (
    "vit_branch.vit.",            # backbone ViT (hybrid)
    "convnext_branch.stem", "convnext_branch.stages", "convnext_branch.final_norm",  # backbone ConvNeXt (hybrid)
    "stem", "stages", "final_norm",  # backbone ConvNeXt (baseline)
    "vit.",                        # backbone ViT (baseline)
)


def kelompok_parameter(model: nn.Module) -> dict:
    """
    3 kelompok learning rate:
    - backbone : bobot pretrained (selain ConvNeXt stage 4) -> lr_backbone (hanya terisi saat fullft)
    - adapter  : S-Adapter + ConvNeXt stage 4                -> lr_adapter (sama dengan model lama)
    - head     : cross-attention, refinement, classifier      -> lr_head    (sama dengan model lama)
    """
    grup = {"backbone": [], "adapter": [], "head": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "adapter" in n or "stages.3" in n:
            grup["adapter"].append((n, p))
        elif n.startswith(AWALAN_BACKBONE):
            grup["backbone"].append((n, p))
        else:
            grup["head"].append((n, p))
    return grup


# [3] OPTIMIZER AdamW (Differential Learning Rate - kecepatan belajar dibedakan tiap bagian):
#   - Learning Rate (LR) = besar langkah pembaruan bobot setiap iterasi training.
#   - adapter (S-Adapter + ConvNeXt stage 4) : lr_adapter kecil (1e-4 / 5e-5 / 1e-5) agar adaptasinya
#     halus dan tidak merusak bobot pretrained ImageNet.
#   - head (Cross-Attention, Refinement, Classifier) : lr_head tetap 1e-3 (0.001, lebih besar) karena
#     lapisan fusi & klasifikasi ini baru diinisialisasi dari acak/nol sehingga perlu belajar lebih cepat.
def buat_optimizer(model, lr_backbone, lr_adapter, lr_head):
    grup = kelompok_parameter(model)
    param_groups = []
    if grup["backbone"]:
        param_groups.append({"name": "backbone", "params": [p for _, p in grup["backbone"]],
                             "lr": lr_backbone, "weight_decay": 1e-4})
    param_groups.append({"name": "adapter", "params": [p for _, p in grup["adapter"]],
                         "lr": lr_adapter, "weight_decay": 1e-4})
    param_groups.append({"name": "head", "params": [p for _, p in grup["head"]],
                         "lr": lr_head, "weight_decay": 1e-2})
    jumlah = {k: sum(p.numel() for _, p in v) for k, v in grup.items()}
    return torch.optim.AdamW(param_groups), jumlah


def statistik_parameter(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total_parameters": total,
        "total_params_m": round(total / 1e6, 3),
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "non_trainable_parameters": frozen,
        "trainable_percentage": round(100 * trainable / total, 2),
    }


def _ringkas_param(total: int, trainable: int) -> dict:
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_percentage": round(100 * trainable / total, 2) if total > 0 else 0.0,
    }


def rincian_parameter(model: nn.Module) -> dict:
    """
    Memecah jumlah parameter (total, trainable, frozen, % trainable) secara terpisah untuk:
      - convnext (lengkap per stage: stem, stage_1..4, final_norm, token_proj)
      - vit (backbone ViT)
      - s_adapter (terpisah s_adapter convnext, s_adapter vit, dan total s_adapter)
      - fusi (cross_attention + refinement_block)
      - classifier
      - total keseluruhan
    Berlaku untuk seluruh 15 model (H1..H9, C1..C3, V4..V6) pada mode freeze maupun fullft.
    """
    buckets = {
        "convnext_stem": [0, 0],
        "convnext_stage_1": [0, 0],
        "convnext_stage_2": [0, 0],
        "convnext_stage_3": [0, 0],
        "convnext_stage_4": [0, 0],
        "convnext_final_norm": [0, 0],
        "convnext_token_proj": [0, 0],
        "vit_backbone": [0, 0],
        "s_adapter_convnext": [0, 0],
        "s_adapter_vit": [0, 0],
        "fusi_cross_attention": [0, 0],
        "fusi_refinement_block": [0, 0],
        "classifier": [0, 0],
        "lainnya": [0, 0],
    }

    for n, p in model.named_parameters():
        num = p.numel()
        tr = num if p.requires_grad else 0

        if n.startswith(("convnext_branch.s_adapter.", "s_adapter.")):
            key = "s_adapter_convnext"
        elif n.startswith(("vit_branch.adapters_msa.", "vit_branch.adapters_mlp.", "adapters_msa.", "adapters_mlp.")):
            key = "s_adapter_vit"
        elif n.startswith(("convnext_branch.stem.", "stem.")):
            key = "convnext_stem"
        elif n.startswith(("convnext_branch.stages.0.", "stages.0.")):
            key = "convnext_stage_1"
        elif n.startswith(("convnext_branch.stages.1.", "stages.1.")):
            key = "convnext_stage_2"
        elif n.startswith(("convnext_branch.stages.2.", "stages.2.")):
            key = "convnext_stage_3"
        elif n.startswith(("convnext_branch.stages.3.", "stages.3.")):
            key = "convnext_stage_4"
        elif n.startswith(("convnext_branch.final_norm.", "final_norm.")):
            key = "convnext_final_norm"
        elif n.startswith(("convnext_branch.token_proj.", "convnext_branch.token_norm.")):
            key = "convnext_token_proj"
        elif n.startswith(("vit_branch.vit.", "vit.")):
            key = "vit_backbone"
        elif n.startswith("cross_attention."):
            key = "fusi_cross_attention"
        elif n.startswith("refinement_block."):
            key = "fusi_refinement_block"
        elif n.startswith("classifier."):
            key = "classifier"
        else:
            key = "lainnya"

        buckets[key][0] += num
        buckets[key][1] += tr

    def _sum(*keys):
        return sum(buckets[k][0] for k in keys), sum(buckets[k][1] for k in keys)

    cn_keys = (
        "convnext_stem", "convnext_stage_1", "convnext_stage_2",
        "convnext_stage_3", "convnext_stage_4", "convnext_final_norm", "convnext_token_proj",
    )
    cn_tot, cn_tr = _sum(*cn_keys)
    vit_tot, vit_tr = _sum("vit_backbone")
    sa_tot, sa_tr = _sum("s_adapter_convnext", "s_adapter_vit")
    fusi_tot, fusi_tr = _sum("fusi_cross_attention", "fusi_refinement_block")
    cls_tot, cls_tr = _sum("classifier")
    oth_tot, oth_tr = _sum("lainnya")
    all_tot = cn_tot + vit_tot + sa_tot + fusi_tot + cls_tot + oth_tot
    all_tr = cn_tr + vit_tr + sa_tr + fusi_tr + cls_tr + oth_tr

    return {
        "convnext": {
            **_ringkas_param(cn_tot, cn_tr),
            "per_stage": {
                "stem": _ringkas_param(*buckets["convnext_stem"]),
                "stage_1": _ringkas_param(*buckets["convnext_stage_1"]),
                "stage_2": _ringkas_param(*buckets["convnext_stage_2"]),
                "stage_3": _ringkas_param(*buckets["convnext_stage_3"]),
                "stage_4": _ringkas_param(*buckets["convnext_stage_4"]),
                "final_norm": _ringkas_param(*buckets["convnext_final_norm"]),
                "token_proj": _ringkas_param(*buckets["convnext_token_proj"]),
            },
        },
        "vit": _ringkas_param(vit_tot, vit_tr),
        "s_adapter": {
            **_ringkas_param(sa_tot, sa_tr),
            "convnext": _ringkas_param(*buckets["s_adapter_convnext"]),
            "vit": _ringkas_param(*buckets["s_adapter_vit"]),
        },
        "fusi": {
            **_ringkas_param(fusi_tot, fusi_tr),
            "cross_attention": _ringkas_param(*buckets["fusi_cross_attention"]),
            "refinement_block": _ringkas_param(*buckets["fusi_refinement_block"]),
        },
        "classifier": _ringkas_param(cls_tot, cls_tr),
        "lainnya": _ringkas_param(oth_tot, oth_tr),
        "total": _ringkas_param(all_tot, all_tr),
    }


def cetak_rincian_parameter(rincian: dict):
    """Mencetak tabel rincian parameter (total, trainable, frozen, % trainable) per komponen."""
    print("\n--- RINCIAN PARAMETER PER KOMPONEN ---")
    print(f"  {'Komponen':<28} {'Total':>13} {'Trainable':>13} {'Frozen':>13} {'%Train':>8}")
    print("  " + "-" * 79)

    def _baris(label: str, d: dict):
        print(f"  {label:<28} {d['total']:>13,} {d['trainable']:>13,} {d['frozen']:>13,} {d['trainable_percentage']:>7.2f}%")

    if rincian["convnext"]["total"] > 0:
        _baris("ConvNeXt (Total)", rincian["convnext"])
        for nama_stage, label in (
            ("stem", "  - stem"),
            ("stage_1", "  - stage 1"),
            ("stage_2", "  - stage 2"),
            ("stage_3", "  - stage 3"),
            ("stage_4", "  - stage 4"),
            ("final_norm", "  - final_norm"),
            ("token_proj", "  - token_proj"),
        ):
            st = rincian["convnext"]["per_stage"][nama_stage]
            if st["total"] > 0:
                _baris(label, st)

    if rincian["vit"]["total"] > 0:
        _baris("ViT Backbone", rincian["vit"])

    if rincian["s_adapter"]["total"] > 0:
        _baris("S-Adapter (Total)", rincian["s_adapter"])
        if rincian["s_adapter"]["convnext"]["total"] > 0:
            _baris("  - S-Adapter ConvNeXt", rincian["s_adapter"]["convnext"])
        if rincian["s_adapter"]["vit"]["total"] > 0:
            _baris("  - S-Adapter ViT (24x)", rincian["s_adapter"]["vit"])

    if rincian["fusi"]["total"] > 0:
        _baris("Fusi (Total)", rincian["fusi"])
        _baris("  - cross_attention", rincian["fusi"]["cross_attention"])
        _baris("  - refinement_block", rincian["fusi"]["refinement_block"])

    if rincian["classifier"]["total"] > 0:
        _baris("Classifier", rincian["classifier"])

    if rincian["lainnya"]["total"] > 0:
        _baris("Lainnya", rincian["lainnya"])

    print("  " + "-" * 79)
    _baris("TOTAL KESELURUHAN", rincian["total"])


# Nilai GFLOPs referensi (1 citra 224x224, FlopCounterMode) untuk 15 model
GFLOPS_MODEL = {
    "h1": 11.46, "h2": 18.76, "h3": 47.65,
    "h4": 19.92, "h5": 27.22, "h6": 56.11,
    "h7": 33.26, "h8": 40.57, "h9": 69.47,
    "c1": 8.91,  "c2": 17.37, "c3": 30.71,
    "v4": 2.18,  "v5": 8.55,  "v6": 33.82,
}


def hitung_gflops(model: nn.Module, img_size: int = 224):
    """Mengukur GFLOPs untuk 1 citra (1, 3, img_size, img_size) dengan FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        was_training = model.training
        device = next(model.parameters()).device
        model.eval()
        x = torch.randn(1, 3, img_size, img_size, device=device)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        if was_training:
            model.train()
        return round(fc.get_total_flops() / 1e9, 2)
    except Exception:
        return None


def _tensor_nbytes(obj) -> int:
    """Menghitung total byte tensor keluaran (mendukung Tensor, tuple/list, dict)."""
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_nbytes(v) for v in obj)
    return 0


def hitung_ukuran_memori_model(model: nn.Module, img_size: int = 224) -> dict:
    """
    Menghitung rincian estimasi ukuran memori model (batch=1, 3x224x224):
      - input_size_mb
      - forward_backward_pass_size_mb
      - params_size_mb
      - estimated_total_size_mb
    Menggunakan `torchinfo` jika terpasang, atau hook forward PyTorch sebagai fallback.
    """
    try:
        from torchinfo import summary
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        info = summary(model, input_size=(1, 3, img_size, img_size), device=str(device), verbose=0)
        if was_training:
            model.train()
        inp_mb = round(info.total_input / (1024 ** 2), 2)
        fb_mb = round(info.total_output_bytes / (1024 ** 2), 2)
        par_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        par_mb = round(par_bytes / (1024 ** 2), 2)
        return {
            "input_size_mb": inp_mb,
            "forward_backward_pass_size_mb": fb_mb,
            "params_size_mb": par_mb,
            "estimated_total_size_mb": round(inp_mb + fb_mb + par_mb, 2),
        }
    except Exception:
        pass

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    act_bytes = [0]
    hooks = []

    def _hook(mod, _inp, out):
        if len(list(mod.children())) == 0:
            act_bytes[0] += _tensor_nbytes(out)

    for m in model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(_hook))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    inp_mb = round(x.numel() * x.element_size() / (1024 ** 2), 2)
    fb_mb = round((act_bytes[0] * 2) / (1024 ** 2), 2)
    par_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    par_mb = round(par_bytes / (1024 ** 2), 2)
    return {
        "input_size_mb": inp_mb,
        "forward_backward_pass_size_mb": fb_mb,
        "params_size_mb": par_mb,
        "estimated_total_size_mb": round(inp_mb + fb_mb + par_mb, 2),
    }


def statistik_resource() -> dict:
    """
    Mengukur penggunaan RAM proses saat ini (MB) dan utilisasi CPU (%) tanpa wajib bergantung pada psutil.
    """
    ram_mb = None
    cpu_pct = None
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        ram_mb = round(proc.memory_info().rss / (1024 ** 2), 2)
        cpu_pct = round(psutil.cpu_percent(interval=None), 2)
        return {"ram_process_mb": ram_mb, "cpu_util_pct": cpu_pct}
    except Exception:
        pass

    # Fallback Linux (/proc/self/status & os.getloadavg)
    try:
        status_path = Path("/proc/self/status")
        if status_path.exists():
            for line in status_path.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    ram_mb = round(kb / 1024.0, 2)
                    break
        if hasattr(os, "getloadavg"):
            ncpu = max(os.cpu_count() or 1, 1)
            cpu_pct = round(min(100.0, (os.getloadavg()[0] / ncpu) * 100.0), 2)
    except Exception:
        pass
    return {"ram_process_mb": ram_mb, "cpu_util_pct": cpu_pct}


def benchmark_inferensi_single(model: nn.Module, device: torch.device, amp_dtype,
                               img_size: int = 224, warmup: int = 10, runs: int = 50) -> dict:
    """Mengukur Average Image Latency (ms) dan FPS murni pada batch_size=1."""
    was_training = model.training
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    if was_training:
        model.train()
    lat_ms = (dt / max(runs, 1)) * 1000.0
    fps = runs / dt if dt > 0 else 0.0
    return {
        "single_image_latency_ms": round(lat_ms, 3),
        "single_image_fps": round(fps, 2),
    }


def plot_parameter_breakdown(rincian: dict, judul: str, path: Path):
    """Grafik batang horizontal (Trainable vs Frozen) per komponen: ConvNeXt per stage, ViT, S-Adapter, Fusi, Classifier."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = []
    if rincian["convnext"]["total"] > 0:
        for k_st, lbl in (
            ("stem", "ConvNeXt Stem"),
            ("stage_1", "ConvNeXt Stage 1"),
            ("stage_2", "ConvNeXt Stage 2"),
            ("stage_3", "ConvNeXt Stage 3"),
            ("stage_4", "ConvNeXt Stage 4"),
            ("final_norm", "ConvNeXt Norm"),
            ("token_proj", "ConvNeXt Token Proj"),
        ):
            st = rincian["convnext"]["per_stage"][k_st]
            if st["total"] > 0:
                items.append((lbl, st["trainable"], st["frozen"]))
    if rincian["vit"]["total"] > 0:
        items.append(("ViT Backbone", rincian["vit"]["trainable"], rincian["vit"]["frozen"]))
    if rincian["s_adapter"]["convnext"]["total"] > 0:
        d = rincian["s_adapter"]["convnext"]
        items.append(("S-Adapter ConvNeXt (1x)", d["trainable"], d["frozen"]))
    if rincian["s_adapter"]["vit"]["total"] > 0:
        d = rincian["s_adapter"]["vit"]
        items.append(("S-Adapter ViT (24x)", d["trainable"], d["frozen"]))
    if rincian["fusi"]["total"] > 0:
        d1 = rincian["fusi"]["cross_attention"]
        d2 = rincian["fusi"]["refinement_block"]
        items.append(("Fusi: Cross-Attention", d1["trainable"], d1["frozen"]))
        items.append(("Fusi: Refinement Block", d2["trainable"], d2["frozen"]))
    if rincian["classifier"]["total"] > 0:
        d = rincian["classifier"]
        items.append(("Classifier Head", d["trainable"], d["frozen"]))

    if not items:
        return

    labels = [x[0] for x in items][::-1]
    tr_m = [x[1] / 1e6 for x in items][::-1]
    fr_m = [x[2] / 1e6 for x in items][::-1]
    tot_raw = [x[1] + x[2] for x in items][::-1]

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.48 * len(labels) + 1.5)))
    y = np.arange(len(labels))
    ax.barh(y, tr_m, color="#2563EB", label="Trainable")
    ax.barh(y, fr_m, left=tr_m, color="#94A3B8", label="Frozen")

    max_x = max((t + f) for t, f in zip(tr_m, fr_m)) if tr_m else 1.0
    for idx, (t, f, raw) in enumerate(zip(tr_m, fr_m, tot_raw)):
        pct = 100.0 * t / (t + f) if (t + f) > 0 else 0.0
        status = "Trainable" if pct > 99.9 else ("Frozen" if pct < 0.1 else f"{pct:.1f}% Train")
        ax.text(t + f + max_x * 0.015, idx, f"{raw:,} ({status})", va="center", fontsize=8.5)

    tot_all = rincian["total"]
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlim(0, max_x * 1.38)
    ax.set_xlabel("Jumlah Parameter (Juta / M)")
    ax.set_title(
        f"{judul}\nTotal: {tot_all['total']:,} | Trainable: {tot_all['trainable']:,} "
        f"({tot_all['trainable_percentage']}%) | Frozen: {tot_all['frozen']:,}",
        fontsize=10.5,
    )
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# GRAFIK
# ============================================================
def plot_confusion_matrix(m: dict, judul: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])  # baris: aktual spoof, live
    baris_total = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm = cm / baris_total

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proporsi per kelas aktual")
    label = ["Spoof (0)", "Live (1)"]
    ax.set_xticks([0, 1], [f"Prediksi {l}" for l in label])
    ax.set_yticks([0, 1], [f"Aktual {l}" for l in label])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_norm[i, j] * 100:.2f}%\n({cm[i, j]:,} citra)",
                    ha="center", va="center", fontsize=12,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_title(f"{judul}\nAkurasi {m['accuracy'] * 100:.2f}% | HTER {m['hter'] * 100:.2f}% | "
                 f"n = {m['n']:,}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y_true, y_score, m: dict, judul: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {m['auc']:.4f}, EER = {m['eer'] * 100:.2f}%)")
    ax.plot([0, 1], [0, 1], ls=":", color="gray", label="Tebakan acak (AUC = 0,5)")
    ax.scatter([m["apcer"]], [1 - m["bpcer"]], color="red", zorder=5,
               label=f"Threshold 0,5 (APCER {m['apcer'] * 100:.2f}%, BPCER {m['bpcer'] * 100:.2f}%)")
    ax.set_xlabel("False Positive Rate (spoof lolos sebagai live)")
    ax.set_ylabel("True Positive Rate (live dikenali sebagai live)")
    ax.set_title(f"{judul}\nKurva ROC dari {len(y_true):,} prediksi asli", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    # Inset zoom area FPR rendah (hanya berguna bila model sudah sangat baik)
    if not (m["auc"] >= 0.95):
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return
    ins = ax.inset_axes([0.35, 0.3, 0.4, 0.35])
    ins.plot(fpr, tpr, lw=2)
    ins.set_xlim(0, 0.05)
    ins.set_ylim(0.9, 1.0)
    ins.set_title("Zoom FPR 0–5%", fontsize=8)
    ins.tick_params(labelsize=7)
    ins.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_history(hist: pd.DataFrame, judul: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    e = hist["epoch"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    panel = [
        ("Loss", ["train_loss", "val_loss"]),
        ("Accuracy", ["train_accuracy", "val_accuracy"]),
        ("AUC", ["train_auc", "val_auc"]),
        ("HTER", ["train_hter", "val_hter"]),
        ("APCER & BPCER (train)", ["train_apcer", "train_bpcer"]),
        ("APCER & BPCER (val)", ["val_apcer", "val_bpcer"]),
    ]
    for ax, (t, cols) in zip(axes.flat, panel):
        for c in cols:
            if c in hist and hist[c].notna().any():
                ax.plot(e, hist[c], marker="o", ms=3, label=c)
        best = hist.loc[hist["is_best"] == 1, "epoch"]
        for b in best.tail(1):
            ax.axvline(b, ls="--", color="gray", alpha=0.6, label=f"best epoch {b}")
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(judul, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

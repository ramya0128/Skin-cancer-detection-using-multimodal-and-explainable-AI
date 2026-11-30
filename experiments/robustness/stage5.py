from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiments.external_eval.inference import verify_model_contract
from experiments.phase_f.image_eval import (
    _attention_rollout_map,
    _blur_image,
    _chefer_maps,
    _gradcam_maps,
    _load_model,
    _normalize_numpy_map,
    _normalized_model_inputs,
    spearman_map_similarity,
    ssim_map_similarity,
)
from experiments.phase_f.io import EXPECTED_CLASSES, sha256_file
from experiments.robustness.transforms import PLANNED_MANIPULATIONS


FROZEN_VIT_SHA256 = "601e57558f2968f46c2c43417f5c3139c09edf6abfa358eeba759caeced1639c"
MANIPULATION_CLASSES = ("original",) + PLANNED_MANIPULATIONS
_IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)
_MASK_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ]
)


class _TamperDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, data_root: Path) -> None:
        self.rows = rows.reset_index(drop=True)
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        img_path = self.data_root / str(row["relpath"])
        with Image.open(img_path) as im:
            img_t = _IMAGE_TRANSFORM(im.convert("RGB"))

        mask_rel = str(row["mask_relpath"]) if pd.notna(row["mask_relpath"]) else ""
        if mask_rel:
            with Image.open(self.data_root / mask_rel) as m:
                mask_t = (_MASK_TRANSFORM(m.convert("L")) > 0.5).to(torch.float32)
            has_mask = 1.0
        elif int(row["is_tampered"]) == 0:
            mask_t = torch.zeros((1, 224, 224), dtype=torch.float32)
            has_mask = 1.0
        else:
            mask_t = torch.zeros((1, 224, 224), dtype=torch.float32)
            has_mask = 0.0

        return (
            img_t,
            torch.tensor(float(row["is_tampered"]), dtype=torch.float32),
            torch.tensor(int(row["manip_idx"]), dtype=torch.long),
            mask_t,
            torch.tensor(has_mask, dtype=torch.float32),
        )


class MultiTaskTamperNet(nn.Module):
    """Lightweight U-Net style tamper detector, manipulation classifier, and localizer."""

    def __init__(self, num_manip_classes: int = len(MANIPULATION_CLASSES)) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.binary_head = nn.Linear(128, 1)
        self.manip_head = nn.Linear(128, num_manip_classes)

        self.up3 = nn.ConvTranspose2d(128, 96, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(192, 64, 3, padding=1), nn.ReLU(inplace=True))
        self.up2 = nn.ConvTranspose2d(64, 48, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose2d(32, 24, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(48, 16, 3, padding=1), nn.ReLU(inplace=True))
        self.mask_head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        pooled = self.pool(e4).flatten(1)
        binary_logit = self.binary_head(pooled).squeeze(1)
        manip_logits = self.manip_head(pooled)

        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        mask_logit = self.mask_head(d1)
        return binary_logit, manip_logits, mask_logit


def _iou_and_dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> tuple[float, float]:
    pred_b = pred_mask.astype(bool)
    true_b = true_mask.astype(bool)
    inter = float(np.logical_and(pred_b, true_b).sum())
    union = float(np.logical_or(pred_b, true_b).sum())
    denom = float(pred_b.sum() + true_b.sum())
    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter) / denom if denom > 0 else 1.0
    return iou, dice


def run_tamper_detection_and_localization(
    data_root: Path,
    output_root: Path,
    *,
    epochs: int = 8,
    batch_size: int = 32,
    seed: int = 20261129,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    orig_df = pd.read_csv(data_root / "manifests" / "originals_manifest.csv")
    tamp_df = pd.read_csv(data_root / "manifests" / "tampered_manifest.csv")

    patients = sorted(orig_df["patient_id"].astype(str).unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(patients))
    n_train = max(1, int(round(0.8 * len(patients))))
    train_patients = {patients[i] for i in perm[:n_train]}

    orig_rows = pd.DataFrame(
        {
            "sample_id": orig_df["image_id"],
            "patient_id": orig_df["patient_id"].astype(str),
            "relpath": orig_df["original_relpath"],
            "mask_relpath": "",
            "is_tampered": 0,
            "manipulation": "original",
            "manip_idx": 0,
        }
    )
    patient_lookup = orig_df.set_index("image_id")["patient_id"].astype(str)
    tamp_rows = pd.DataFrame(
        {
            "sample_id": tamp_df["tampered_id"],
            "patient_id": patient_lookup.loc[tamp_df["source_image_id"]].to_numpy(),
            "relpath": tamp_df["tampered_relpath"],
            "mask_relpath": tamp_df["mask_relpath"].fillna(""),
            "is_tampered": 1,
            "manipulation": tamp_df["manipulation"],
            "manip_idx": [MANIPULATION_CLASSES.index(m) for m in tamp_df["manipulation"]],
        }
    )

    all_rows = pd.concat([orig_rows, tamp_rows], ignore_index=True)
    train_df = all_rows[all_rows["patient_id"].isin(train_patients)].reset_index(drop=True)
    test_df = all_rows[~all_rows["patient_id"].isin(train_patients)].reset_index(drop=True)

    # Upweight originals in binary loss for class balance
    pos_weight = torch.tensor(
        [max(1.0, float((train_df["is_tampered"] == 0).sum()) / max(1, (train_df["is_tampered"] == 1).sum()))],
        device=device,
    )

    train_loader = DataLoader(_TamperDataset(train_df, data_root), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(_TamperDataset(test_df, data_root), batch_size=batch_size, shuffle=False)

    model = MultiTaskTamperNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_bin = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce_manip = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for imgs, y_bin, y_manip, y_mask, has_mask in train_loader:
            imgs = imgs.to(device)
            y_bin = y_bin.to(device)
            y_manip = y_manip.to(device)
            y_mask = y_mask.to(device)
            has_mask = has_mask.to(device)

            optimizer.zero_grad()
            b_logit, m_logits, mask_logit = model(imgs)
            loss_bin = bce_bin(b_logit, y_bin)
            loss_manip = ce_manip(m_logits, y_manip)
            mask_bce = F.binary_cross_entropy_with_logits(mask_logit, y_mask, reduction="none").mean(dim=(1, 2, 3))
            loss_mask = (mask_bce * has_mask).sum() / has_mask.sum().clamp_min(1.0)
            loss = loss_bin + loss_manip + 2.0 * loss_mask
            loss.backward()
            optimizer.step()

    model.eval()
    bin_probs_list, manip_preds_list = [], []
    ious, dices = [], []
    occ_idx = 0
    with torch.no_grad():
        for imgs, _y_bin, y_manip, y_mask, _has_mask in test_loader:
            imgs = imgs.to(device)
            b_logit, m_logits, mask_logit = model(imgs)
            bin_probs_list.append(torch.sigmoid(b_logit).cpu().numpy())
            manip_preds_list.append(m_logits.argmax(dim=1).cpu().numpy())
            pred_masks = (torch.sigmoid(mask_logit).cpu().numpy()[:, 0] >= 0.5)
            true_masks = (y_mask.numpy()[:, 0] >= 0.5)
            for i in range(len(y_manip)):
                if MANIPULATION_CLASSES[int(y_manip[i])] == "occlusion":
                    iou, dice = _iou_and_dice(pred_masks[i], true_masks[i])
                    ious.append(iou)
                    dices.append(dice)
                occ_idx += 1

    bin_probs = np.concatenate(bin_probs_list, axis=0)
    manip_preds = np.concatenate(manip_preds_list, axis=0)
    y_bin_true = test_df["is_tampered"].to_numpy()
    y_manip_true = test_df["manip_idx"].to_numpy()

    bin_acc = float(accuracy_score(y_bin_true, bin_probs >= 0.5))
    bin_auroc = float(roc_auc_score(y_bin_true, bin_probs)) if len(np.unique(y_bin_true)) == 2 else float("nan")
    manip_acc = float(accuracy_score(y_manip_true, manip_preds))
    manip_macro_f1 = float(f1_score(y_manip_true, manip_preds, average="macro", zero_division=0))

    det_dir = output_root / "tamper_detection"
    det_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = det_dir / "tamper_detector_v1.pt"
    torch.save(model.state_dict(), ckpt_path)

    test_df = test_df.copy()
    test_df["tamper_prob"] = bin_probs
    test_df["predicted_manipulation"] = [MANIPULATION_CLASSES[i] for i in manip_preds]
    preds_csv = det_dir / "tamper_test_predictions.csv"
    test_df.to_csv(preds_csv, index=False)

    metrics = {
        "detector_present": True,
        "train_patients": len(train_patients),
        "test_patients": len(patients) - len(train_patients),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "binary_detection_accuracy": bin_acc,
        "binary_detection_auroc": bin_auroc,
        "manipulation_classification_accuracy": manip_acc,
        "manipulation_classification_macro_f1": manip_macro_f1,
        "occlusion_localization_count": len(ious),
        "occlusion_mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "occlusion_mean_dice": float(np.mean(dices)) if dices else float("nan"),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }
    metrics_json = det_dir / "tamper_metrics.json"
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"metrics": metrics, "metrics_json": metrics_json, "predictions_csv": preds_csv}


def _occlusion_single_target_maps(
    model: nn.Module,
    images: torch.Tensor,
    probabilities: np.ndarray,
    target_classes: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    patches = [(top, left) for top in range(0, 224 - 16 + 1, 16) for left in range(0, 224 - 16 + 1, 16)]
    out_maps = np.empty((len(images), 14, 14), dtype=np.float32)
    for row, image in enumerate(images):
        baseline = _blur_image(image, 6.0)
        variants = image.unsqueeze(0).repeat(len(patches), 1, 1, 1)
        for p_idx, (top, left) in enumerate(patches):
            variants[p_idx, :, top : top + 16, left : left + 16] = baseline[:, top : top + 16, left : left + 16]
        probs_list = []
        with torch.no_grad():
            for start in range(0, len(variants), batch_size):
                batch = _normalized_model_inputs(variants[start : start + batch_size], device)
                probs_list.append(torch.softmax(model(batch), dim=1).cpu().numpy())
        var_probs = np.concatenate(probs_list, axis=0)
        cls_idx = int(target_classes[row])
        drop = probabilities[row, cls_idx] - var_probs[:, cls_idx]
        out_maps[row] = _normalize_numpy_map(drop.reshape(14, 14))
    return out_maps


def _compute_all_four_maps(
    model: nn.Module,
    raw_images: torch.Tensor,
    target_classes: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    norm_images = _normalized_model_inputs(raw_images, device)
    with torch.no_grad():
        probs = torch.softmax(model(norm_images), dim=1).cpu().numpy()

    gradcam = _gradcam_maps(model, norm_images.clone().detach().requires_grad_(True), target_classes)
    rollout = _attention_rollout_map(model, norm_images)
    chefer = _chefer_maps(model, norm_images.clone().detach().requires_grad_(True), target_classes)
    occlusion = _occlusion_single_target_maps(model, raw_images, probs, target_classes, device)
    return {
        "gradcam": gradcam,
        "attention_rollout": rollout,
        "chefer": chefer,
        "occlusion": occlusion,
    }


def run_tampered_explainability(
    data_root: Path,
    output_root: Path,
    checkpoint: Path,
    *,
    per_class_subset: int = 5,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    verify_model_contract(checkpoint, FROZEN_VIT_SHA256, EXPECTED_CLASSES)
    vit = _load_model(Path(checkpoint), len(EXPECTED_CLASSES), device).eval()

    orig_df = pd.read_csv(data_root / "manifests" / "originals_manifest.csv")
    tamp_df = pd.read_csv(data_root / "manifests" / "tampered_manifest.csv")

    subset_orig = (
        orig_df.sort_values("image_id")
        .groupby("ground_truth_label", sort=True)
        .head(per_class_subset)
        .reset_index(drop=True)
    )
    selected_ids = set(subset_orig["image_id"])
    selected_variants = [
        ("brightness", "severe_increase"),
        ("contrast", "severe_increase"),
        ("gaussian_blur", "severe"),
        ("gaussian_noise", "severe"),
        ("salt_and_pepper", "severe"),
        ("jpeg_compression", "severe"),
        ("crop", "severe"),
        ("rotation", "severe"),
        ("occlusion", "mild"),
        ("occlusion", "severe"),
        ("color_saturation", "severe"),
    ]
    mask_filter = tamp_df["source_image_id"].isin(selected_ids) & tamp_df.apply(
        lambda r: (r["manipulation"], r["severity"]) in selected_variants, axis=1
    )
    subset_tamp = tamp_df[mask_filter].reset_index(drop=True)

    orig_tensors = torch.stack(
        [
            _IMAGE_TRANSFORM(Image.open(data_root / rel).convert("RGB"))
            for rel in subset_orig["original_relpath"]
        ],
        dim=0,
    )
    with torch.no_grad():
        orig_probs = torch.softmax(vit(_normalized_model_inputs(orig_tensors, device)), dim=1).cpu().numpy()
    orig_targets = orig_probs.argmax(axis=1)
    orig_maps = _compute_all_four_maps(vit, orig_tensors, orig_targets, device)

    id_to_idx = {img_id: i for i, img_id in enumerate(subset_orig["image_id"])}

    stability_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []

    batch_size = 16
    for start in range(0, len(subset_tamp), batch_size):
        chunk = subset_tamp.iloc[start : start + batch_size]
        tamp_tensors = torch.stack(
            [
                _IMAGE_TRANSFORM(Image.open(data_root / rel).convert("RGB"))
                for rel in chunk["tampered_relpath"]
            ],
            dim=0,
        )
        targets = np.array([orig_targets[id_to_idx[sid]] for sid in chunk["source_image_id"]], dtype=np.int64)
        tamp_maps = _compute_all_four_maps(vit, tamp_tensors, targets, device)

        for local_i, (_, row) in enumerate(chunk.iterrows()):
            orig_i = id_to_idx[row["source_image_id"]]
            for method in ("gradcam", "attention_rollout", "chefer", "occlusion"):
                m_orig = orig_maps[method][orig_i]
                m_tamp = tamp_maps[method][local_i]
                sp = spearman_map_similarity(m_orig, m_tamp)
                ss = ssim_map_similarity(m_orig, m_tamp)
                stability_rows.append(
                    {
                        "tampered_id": row["tampered_id"],
                        "source_image_id": row["source_image_id"],
                        "manipulation": row["manipulation"],
                        "severity": row["severity"],
                        "method": method,
                        "spearman": sp,
                        "ssim": ss,
                    }
                )
                if row["manipulation"] == "occlusion" and pd.notna(row["mask_relpath"]) and str(row["mask_relpath"]):
                    with Image.open(data_root / str(row["mask_relpath"])) as m_im:
                        m_14 = (
                            np.asarray(m_im.convert("L").resize((14, 14), Image.Resampling.NEAREST)) > 127
                        )
                    thresh = float(np.quantile(m_tamp, 0.75))
                    top_mask = m_tamp >= thresh
                    iou, _ = _iou_and_dice(top_mask, m_14)
                    mass_in_mask = float(m_tamp[m_14].sum() / max(1e-8, float(m_tamp.sum())))
                    overlap_rows.append(
                        {
                            "tampered_id": row["tampered_id"],
                            "severity": row["severity"],
                            "method": method,
                            "top25_iou_with_tamper_mask": iou,
                            "attribution_mass_in_tamper_mask": mass_in_mask,
                        }
                    )

    exp_dir = output_root / "explanations"
    exp_dir.mkdir(parents=True, exist_ok=True)
    stab_df = pd.DataFrame(stability_rows)
    stab_csv = exp_dir / "explanation_stability.csv"
    stab_df.to_csv(stab_csv, index=False)

    overlap_df = pd.DataFrame(overlap_rows)
    overlap_csv = exp_dir / "occlusion_mask_overlap.csv"
    overlap_df.to_csv(overlap_csv, index=False)

    # Save a sample visual grid (first occlusion severe example)
    fig_path = exp_dir / "tampered_explanations_grid.png"
    occ_sample = subset_tamp[subset_tamp["manipulation"] == "occlusion"].iloc[0]
    o_idx = id_to_idx[occ_sample["source_image_id"]]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    axes[0].imshow(Image.open(data_root / str(occ_sample["tampered_relpath"])).convert("RGB").resize((224, 224)))
    axes[0].set_title("Tampered (occlusion)")
    for ax, method in zip(axes[1:], ("gradcam", "attention_rollout", "chefer", "occlusion")):
        t_img = _IMAGE_TRANSFORM(Image.open(data_root / str(occ_sample["tampered_relpath"])).convert("RGB")).unsqueeze(0)
        m_map = _compute_all_four_maps(vit, t_img, np.array([orig_targets[o_idx]]), device)[method][0]
        ax.imshow(m_map, cmap="jet")
        ax.set_title(method)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary_stab = (
        stab_df.groupby(["manipulation", "severity", "method"], as_index=False)[["spearman", "ssim"]]
        .mean()
    )
    summary_stab_csv = exp_dir / "explanation_stability_summary.csv"
    summary_stab.to_csv(summary_stab_csv, index=False)

    return {
        "stability_csv": stab_csv,
        "stability_summary_csv": summary_stab_csv,
        "overlap_csv": overlap_csv,
        "visual_grid": fig_path,
        "subset_originals": len(subset_orig),
        "subset_tampered": len(subset_tamp),
    }


def run_stage5(
    data_root: Path,
    output_root: Path,
    checkpoint: Path,
    *,
    epochs: int = 8,
    per_class_subset: int = 5,
    device: torch.device | None = None,
) -> dict[str, Any]:
    det = run_tamper_detection_and_localization(
        data_root, output_root, epochs=epochs, device=device
    )
    exp = run_tampered_explainability(
        data_root, output_root, checkpoint, per_class_subset=per_class_subset, device=device
    )

    m = det["metrics"]
    report_lines = [
        "# Stage 5 — Tamper Detection, Localization & Tampered Explainability Report",
        "",
        "## 1. Dedicated Tamper Detector & Localizer (Separate from Lesion Classifier)",
        f"- **Patient-disjoint split:** {m['train_patients']} train patients ({m['train_samples']} images) / {m['test_patients']} test patients ({m['test_samples']} images)",
        f"- **Binary tamper detection:** Accuracy `{m['binary_detection_accuracy']:.4f}`, AUROC `{m['binary_detection_auroc']:.4f}`",
        f"- **11-class manipulation classification:** Accuracy `{m['manipulation_classification_accuracy']:.4f}`, Macro-F1 `{m['manipulation_classification_macro_f1']:.4f}`",
        f"- **Localized `occlusion` mask evaluation ({m['occlusion_localization_count']} test masks):** Mean IoU `{m['occlusion_mean_iou']:.4f}`, Mean Dice `{m['occlusion_mean_dice']:.4f}`",
        "",
        "## 2. Explanation Stability on Original vs. Tampered Images",
        f"- **Evaluated subset:** {exp['subset_originals']} originals × 11 severe/occlusion variants = {exp['subset_tampered']} tampered images",
        "- **Methods:** Grad-CAM, Attention Rollout, Chefer-style rollout, Occlusion sensitivity",
        "- **Note:** Attribution overlap with tampering masks does not replace dedicated tamper localization.",
        f"- **Software:** Python `{platform.python_version()}`, PyTorch `{torch.__version__}`",
    ]
    report_path = output_root / "stage5_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {"detection": det, "explainability": exp, "report": report_path}


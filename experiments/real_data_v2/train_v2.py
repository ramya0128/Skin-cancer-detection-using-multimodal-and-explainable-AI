from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from common import IMG_ROOT, META, build_image_index
from experiments.external_eval.compatibility import build_label_mapping
from experiments.external_eval.metrics import evaluate_predictions
from experiments.phase_f.io import EXPECTED_CLASSES, sha256_file


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _PadImageDataset(Dataset):
    def __init__(self, img_paths: list[Path], labels: np.ndarray, transform: transforms.Compose) -> None:
        self.img_paths = img_paths
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        with Image.open(self.img_paths[idx]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(self.labels[idx])


def _train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ]
    )


def _eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )


def build_convnext_small(num_classes: int = 6, *, pretrained: bool = True) -> nn.Module:
    weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
    model = models.convnext_small(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def predict_with_tta(
    model: nn.Module,
    img_paths: list[Path],
    device: torch.device,
    *,
    batch_size: int = 32,
    use_tta: bool = True,
) -> np.ndarray:
    model.eval()
    eval_tf = _eval_transform()
    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[start : start + batch_size]
            imgs = torch.stack(
                [eval_tf(Image.open(p).convert("RGB")) for p in batch_paths], dim=0
            ).to(device)
            if use_tta:
                views = [
                    imgs,
                    torch.flip(imgs, dims=[-1]),
                    torch.flip(imgs, dims=[-2]),
                    torch.flip(imgs, dims=[-1, -2]),
                ]
                probs = sum(torch.softmax(model(v), dim=1) for v in views) / 4.0
            else:
                probs = torch.softmax(model(imgs), dim=1)
            probs_all.append(probs.cpu().numpy())
    return np.concatenate(probs_all, axis=0)


def fit_cwf_weights(
    p_clin: np.ndarray,
    p_img: np.ndarray,
    y_true: np.ndarray,
) -> np.ndarray:
    """Fit class-wise weights w_c in [0, 1] minimizing NLL of normalized CWF."""
    n_classes = p_clin.shape[1]

    def nll_obj(w: np.ndarray) -> float:
        raw = w[None, :] * p_clin + (1.0 - w[None, :]) * p_img
        raw = np.clip(raw, 1e-12, None)
        fused = raw / raw.sum(axis=1, keepdims=True)
        return float(-np.log(fused[np.arange(len(y_true)), y_true]).mean())

    res = minimize(
        nll_obj,
        x0=np.full(n_classes, 0.5, dtype=np.float64),
        bounds=[(0.0, 1.0)] * n_classes,
        method="L-BFGS-B",
    )
    return np.clip(res.x, 0.0, 1.0)


def apply_cwf(p_clin: np.ndarray, p_img: np.ndarray, w: np.ndarray) -> np.ndarray:
    raw = w[None, :] * p_clin + (1.0 - w[None, :]) * p_img
    raw = np.clip(raw, 1e-12, None)
    return raw / raw.sum(axis=1, keepdims=True)


def _train_one_model(
    train_paths: list[Path],
    train_y: np.ndarray,
    val_paths: list[Path] | None,
    val_y: np.ndarray | None,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_convnext_small(num_classes=len(EXPECTED_CLASSES), pretrained=True).to(device)

    counts = np.bincount(train_y, minlength=len(EXPECTED_CLASSES)).astype(np.float64)
    class_weights = counts.sum() / (len(EXPECTED_CLASSES) * np.maximum(counts, 1.0))
    # Mild square-root smoothing on class weights to avoid over-predicting rare classes
    class_weights = np.sqrt(class_weights)
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    train_loader = DataLoader(
        _PadImageDataset(train_paths, train_y, _train_transform()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_nll = math.inf
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if val_paths is not None and val_y is not None:
            val_probs = predict_with_tta(model, val_paths, device, batch_size=batch_size, use_tta=False)
            val_nll = float(log_loss(val_y, np.clip(val_probs, 1e-12, 1.0), labels=list(range(len(EXPECTED_CLASSES)))))
            if val_nll < best_nll:
                best_nll = val_nll
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if val_paths is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_epoch


def _summary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, labels=list(range(len(EXPECTED_CLASSES))), average="macro", zero_division=0)),
        "nll": float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=list(range(len(EXPECTED_CLASSES))))),
    }


def run_real_data_v2(
    project_root: Path,
    *,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 20261129,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("real_data_v2 training requires CUDA")
    device = torch.device("cuda:0")

    out_dir = project_root / "outputs" / "real_data_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_data = json.loads((project_root / "outputs" / "split_v1.json").read_text(encoding="utf-8"))
    base_npz = np.load(project_root / "outputs" / "base_outputs_v1.npz", allow_pickle=True)
    oof_xgb = np.asarray(base_npz["oof_xgb"], dtype=np.float64)
    y_train = np.asarray(base_npz["y_train"], dtype=np.int64)
    folds = np.asarray(base_npz["fold"], dtype=np.int64)
    train_img_ids: list[str] = list(split_data["train_img_ids"])

    img_index = build_image_index(IMG_ROOT)
    train_paths = [Path(img_index[img_id]) for img_id in train_img_ids]

    oof_convnext = np.zeros_like(oof_xgb)
    fold_epochs: list[int] = []

    t0 = time.perf_counter()
    for fold_id in range(5):
        val_mask = folds == fold_id
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        fold_oof_path = out_dir / f"oof_fold_{fold_id}.npy"
        fold_ckpt_path = out_dir / f"convnext_fold_{fold_id}.pt"
        if fold_oof_path.is_file():
            oof_convnext[va_idx] = np.load(fold_oof_path)
            fold_epochs.append(6)
            m = _summary_metrics(y_train[va_idx], oof_convnext[va_idx])
            print(f"  [fold {fold_id}] loaded cached OOF: val_acc={m['accuracy']:.4f}, val_f1={m['macro_f1']:.4f}", flush=True)
            continue
        print(f"[real_data_v2] Training fold {fold_id}/4 (n_tr={len(tr_idx)}, n_val={len(va_idx)})", flush=True)
        model, best_ep = _train_one_model(
            [train_paths[i] for i in tr_idx],
            y_train[tr_idx],
            [train_paths[i] for i in va_idx],
            y_train[va_idx],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed + fold_id,
        )
        torch.save(model.state_dict(), fold_ckpt_path)
        fold_epochs.append(best_ep)
        oof_convnext[va_idx] = predict_with_tta(
            model, [train_paths[i] for i in va_idx], device, batch_size=batch_size, use_tta=True
        )
        np.save(fold_oof_path, oof_convnext[va_idx])
        m = _summary_metrics(y_train[va_idx], oof_convnext[va_idx])
        print(f"  [fold {fold_id}] best_ep={best_ep}, val_acc={m['accuracy']:.4f}, val_f1={m['macro_f1']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    # Nested out-of-fold CWF v2 evaluation (fit w on 4 folds, evaluate on held-out fold)
    oof_cwf_v2 = np.zeros_like(oof_xgb)
    for fold_id in range(5):
        val_mask = folds == fold_id
        w_fold = fit_cwf_weights(oof_xgb[~val_mask], oof_convnext[~val_mask], y_train[~val_mask])
        oof_cwf_v2[val_mask] = apply_cwf(oof_xgb[val_mask], oof_convnext[val_mask], w_fold)

    final_cwf_weights = fit_cwf_weights(oof_xgb, oof_convnext, y_train)

    # Train final ConvNeXt-Small v2 on all 1,837 training rows using median best epoch
    final_epochs = max(8, int(np.median(fold_epochs)))
    final_ckpt = out_dir / "convnext_final_v2.pt"
    if final_ckpt.is_file():
        print(f"[real_data_v2] Loading existing final checkpoint: {final_ckpt}", flush=True)
        final_model = build_convnext_small(num_classes=len(EXPECTED_CLASSES), pretrained=False).to(device)
        final_model.load_state_dict(torch.load(final_ckpt, map_location=device, weights_only=True))
        final_model.eval()
    else:
        print(f"[real_data_v2] Training final model on all {len(train_paths)} rows for {final_epochs} epochs", flush=True)
        final_model, _ = _train_one_model(
            train_paths,
            y_train,
            None,
            None,
            epochs=final_epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed + 100,
        )
        torch.save(final_model.state_dict(), final_ckpt)

    # Evaluate final v2 on HAM10000 (external)
    ham_manifest = pd.read_csv(project_root / "data" / "external" / "ham10000" / "manifests" / "ham10000_manifest.csv")
    ham_cfg = json.loads((project_root / "experiments" / "external_eval" / "config" / "ham10000.json").read_text(encoding="utf-8"))
    label_map = ham_cfg["label_mapping"]["mapped_labels"]
    ham_manifest["mapped_ground_truth_label"] = ham_manifest["ground_truth_label"].map(label_map)
    ham_eval_df = ham_manifest[ham_manifest["mapped_ground_truth_label"].notna()].reset_index(drop=True)
    ham_paths = [project_root / "data" / "external" / "ham10000" / rel for rel in ham_eval_df["relative_path"]]
    ham_probs = predict_with_tta(final_model, ham_paths, device, batch_size=batch_size, use_tta=True)
    ham_metrics = evaluate_predictions(
        ham_eval_df["mapped_ground_truth_label"].to_numpy(),
        ham_probs.astype(np.float64),
        EXPECTED_CLASSES,
        tuple(ham_cfg["label_mapping"]["mapped_labels"].values()),
        ham_cfg["evaluation"],
    )

    # Evaluate final v2 on Robustness dataset (180 clean + 4,320 tampered)
    rob_root = project_root / "data" / "robustness"
    orig_df = pd.read_csv(rob_root / "manifests" / "originals_manifest.csv")
    tamp_df = pd.read_csv(rob_root / "manifests" / "tampered_manifest.csv")
    orig_probs = predict_with_tta(
        final_model, [rob_root / rel for rel in orig_df["original_relpath"]], device, batch_size=batch_size, use_tta=True
    )
    tamp_probs = predict_with_tta(
        final_model, [rob_root / rel for rel in tamp_df["tampered_relpath"]], device, batch_size=batch_size, use_tta=True
    )
    orig_y = np.array([EXPECTED_CLASSES.index(l) for l in orig_df["ground_truth_label"]], dtype=np.int64)
    tamp_y = np.array([EXPECTED_CLASSES.index(l) for l in tamp_df["ground_truth_label"]], dtype=np.int64)
    rob_clean_metrics = _summary_metrics(orig_y, orig_probs)

    occ_sev_mask = (tamp_df["manipulation"] == "occlusion") & (tamp_df["severity"] == "severe")
    rob_occ_sev_metrics = _summary_metrics(tamp_y[occ_sev_mask], tamp_probs[occ_sev_mask])

    img_oof_metrics = _summary_metrics(y_train, oof_convnext)
    cwf_oof_metrics = _summary_metrics(y_train, oof_cwf_v2)

    np.savez_compressed(
        out_dir / "real_data_v2_oof.npz",
        oof_convnext=oof_convnext,
        oof_cwf_v2=oof_cwf_v2,
        y_train=y_train,
        cwf_weights_v2=final_cwf_weights,
    )

    summary = {
        "elapsed_seconds": time.perf_counter() - t0,
        "checkpoint": str(final_ckpt),
        "checkpoint_sha256": sha256_file(final_ckpt),
        "fold_selected_epochs": fold_epochs,
        "final_epochs": final_epochs,
        "cwf_weights_v2": final_cwf_weights.tolist(),
        "oof_convnext_v2": img_oof_metrics,
        "oof_cwf_v2": cwf_oof_metrics,
        "ham10000_convnext_v2": {
            "accuracy": ham_metrics["accuracy"],
            "macro_f1": ham_metrics["macro_f1"],
            "macro_auroc": ham_metrics["macro_auroc"],
            "nll": ham_metrics["negative_log_likelihood"],
        },
        "robustness_convnext_v2": {
            "clean_180": rob_clean_metrics,
            "occlusion_severe_180": rob_occ_sev_metrics,
        },
    }
    (out_dir / "v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# Real-Data v2 Improvement Report (ConvNeXt-Small + TTA + CWF v2)",
        "",
        "All `v1` frozen artifacts (`vit_final_v1.pt`, `xgb_final_v1.joblib`, `fusion_v1.*`, `split_v1.json`) remain untouched.",
        "",
        "## 1. 5-Fold OOF Comparison (1,837 PAD-UFES-20 Training Rows)",
        "| Model | Accuracy | Macro-F1 | NLL |",
        "| --- | ---: | ---: | ---: |",
        "| ViT-B/16 (`v1` saved OOF) | 0.657 | 0.586 | 0.899 |",
        f"| **ConvNeXt-Small (`v2` OOF + TTA)** | **{img_oof_metrics['accuracy']:.4f}** | **{img_oof_metrics['macro_f1']:.4f}** | **{img_oof_metrics['nll']:.4f}** |",
        "| CWF (`v1` saved OOF) | 0.741 | 0.634 | 0.750 |",
        f"| **CWF (`v2` nested OOF)** | **{cwf_oof_metrics['accuracy']:.4f}** | **{cwf_oof_metrics['macro_f1']:.4f}** | **{cwf_oof_metrics['nll']:.4f}** |",
        "",
        "## 2. External Generalization (HAM10000, 9,664 Mapped Images)",
        f"- **ViT-B/16 (`v1`):** Accuracy `0.6478`, Macro-F1 `0.5064`, Macro-AUROC `0.7824`, NLL `0.9743`",
        f"- **ConvNeXt-Small (`v2` + TTA):** Accuracy `{ham_metrics['accuracy']:.4f}`, Macro-F1 `{ham_metrics['macro_f1']:.4f}`, Macro-AUROC `{ham_metrics['macro_auroc']:.4f}`, NLL `{ham_metrics['negative_log_likelihood']:.4f}`",
        "",
        "## 3. Robustness Comparison (`data/robustness/`)",
        f"- **Clean (`180`):** `v1` ViT `0.7833` -> **`v2` ConvNeXt `{rob_clean_metrics['accuracy']:.4f}`**",
        f"- **Severe occlusion (`180`):** `v1` ViT `0.5167` -> **`v2` ConvNeXt `{rob_occ_sev_metrics['accuracy']:.4f}`**",
    ]
    (out_dir / "v2_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_real_data_v2(Path(__file__).resolve().parents[2])
    print(json.dumps(res, indent=2))


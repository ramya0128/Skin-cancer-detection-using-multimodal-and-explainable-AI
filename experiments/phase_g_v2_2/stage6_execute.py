from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiments.phase_g.generate import generate_split, make_patient_splits, render_patient
from experiments.phase_g.model import (
    _ClinicalOnlyModel,
    _ImageOnlyModel,
    _JointModel,
    _build_image_encoder,
    fit_temperature,
)
from experiments.phase_g_v2_2.data import (
    REMAINING_CONDITION_NAMES,
    condition_config,
    generate_condition_split,
    make_condition_assignments,
)
from experiments.phase_g_v2_2.dataset import LazySyntheticPatientDataset
from experiments.phase_g_v2_2.explain import compute_protocol_gradcam_maps
from experiments.phase_g_v2_2.faithfulness import independent_protocol_faithfulness
from experiments.phase_g_v2_2.statistics import (
    PRIMARY_CONTRAST_NAMES,
    paired_stratified_bootstrap,
    summarize_bootstrap,
)


class _InMemoryUint8Dataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, imgs_u8: torch.Tensor, cats: torch.Tensor, lbls: torch.Tensor) -> None:
        self.imgs_u8 = imgs_u8
        self.cats = cats
        self.lbls = lbls

    def __len__(self) -> int:
        return len(self.lbls)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.imgs_u8[index], self.cats[index], self.lbls[index]


def _render_partition_tensors(
    patient_ids: list[str],
    labels: dict[str, int],
    partition: str,
    config: dict[str, Any],
    condition: str,
    master_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assignments = make_condition_assignments(patient_ids, condition, master_seed) if condition == "conflicting" else None
    n = len(patient_ids)
    imgs_u8 = torch.empty((n, 3, 224, 224), dtype=torch.uint8)
    cats = torch.empty((n,), dtype=torch.long)
    lbls = torch.empty((n,), dtype=torch.long)
    for i, pid in enumerate(patient_ids):
        p = render_patient(
            pid,
            int(labels[pid]),
            partition,
            config,
            conflict_orientation=(assignments[pid] if assignments is not None else None),
        )
        imgs_u8[i] = torch.from_numpy(p.image.transpose(2, 0, 1).copy())
        cats[i] = p.clinical_value
        lbls[i] = p.label
    return imgs_u8, cats, lbls


def _build_model(kind: str, config: dict[str, Any]) -> nn.Module:
    mcfg = config["model"]
    if kind == "image_only":
        enc = _build_image_encoder(mcfg)
        return _ImageOnlyModel(enc, int(mcfg["image_encoder"]["hidden_dimension"]))
    if kind == "clinical_only":
        ccfg = mcfg["clinical_encoder"]
        return _ClinicalOnlyModel(int(ccfg["embedding_dimension"]), 32)
    if kind == "joint":
        enc = _build_image_encoder(mcfg)
        return _JointModel(
            enc,
            int(mcfg["image_encoder"]["hidden_dimension"]),
            int(mcfg["clinical_encoder"]["embedding_dimension"]),
            int(mcfg["fusion"]["hidden_dimension"]),
            float(mcfg["fusion"]["dropout"]),
        )
    raise ValueError(f"unknown model kind: {kind}")


def _forward_batch(kind: str, model: nn.Module, imgs: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
    if kind == "image_only":
        return model(imgs.float().div_(255.0))
    if kind == "clinical_only":
        return model(cats)
    return model(imgs.float().div_(255.0), cats)


def _eval_loader(kind: str, model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    logits_list, labels_list = [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for imgs, cats, lbls in loader:
            imgs, cats, lbls = imgs.to(device), cats.to(device), lbls.to(device)
            logits = _forward_batch(kind, model, imgs, cats)
            loss = F.cross_entropy(logits, lbls, reduction="sum")
            total_loss += float(loss.item())
            total_n += len(lbls)
            logits_list.append(logits.cpu().numpy())
            labels_list.append(lbls.cpu().numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0), total_loss / max(1, total_n)


def _train_or_load_model(
    kind: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    ckpt_path: Path,
    device: torch.device,
) -> tuple[nn.Module, int]:
    seed = int(config["model"]["training"]["model_initialization_seeds"][kind])
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _build_model(kind, config).to(device)
    if ckpt_path.is_file():
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, int(payload.get("selected_epoch", -1))

    tcfg = config["model"]["training"]
    lr = float(tcfg["learning_rate"])
    wd = float(tcfg["weight_decay"])
    max_epochs = int(tcfg["maximum_epochs"])
    patience = int(tcfg["early_stopping"]["patience"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val = math.inf
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for imgs, cats, lbls in train_loader:
            imgs, cats, lbls = imgs.to(device), cats.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = _forward_batch(kind, model, imgs, cats)
            loss = F.cross_entropy(logits, lbls)
            loss.backward()
            optimizer.step()

        _, _, val_loss = _eval_loader(kind, model, val_loader, device)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "selected_epoch": best_epoch, "best_val_nll": best_val}, ckpt_path)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_epoch


def _softmax_nll(logits: np.ndarray, labels: np.ndarray, temp: float) -> tuple[float, float]:
    scaled = logits / temp
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    acc = float((probs.argmax(axis=1) == labels).mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    return acc, nll


def run_stage6(project_root: Path) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 6 Phase G v2.2 requires CUDA; CPU fallback is prohibited")
    device = torch.device("cuda:0")

    base_config = json.loads((project_root / "experiments" / "phase_g" / "config.json").read_text(encoding="utf-8"))
    out_root = project_root / "outputs" / "synthetic_phase_g_v2_2"
    out_root.mkdir(parents=True, exist_ok=True)

    splits, labels = make_patient_splits(base_config)
    batch_size = int(base_config["model"]["training"]["batch_size"])
    master_seed = int(base_config["master_seed"])

    all_test_logits: dict[str, dict[str, np.ndarray]] = {}
    all_test_labels: dict[str, np.ndarray] = {}
    all_cal_logits: dict[str, dict[str, np.ndarray]] = {}
    all_cal_labels: dict[str, np.ndarray] = {}
    condition_rows: list[dict[str, Any]] = []
    faithfulness_rows: list[dict[str, Any]] = []

    for condition in REMAINING_CONDITION_NAMES:
        t0 = time.perf_counter()
        print(f"[Stage 6] Starting condition: {condition}", flush=True)
        cond_dir = out_root / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        runtime_cfg = condition_config(base_config, condition)

        ckpts_exist = all(
            (cond_dir / "models" / k / "checkpoints" / f"{k}.pt").is_file()
            for k in ("image_only", "clinical_only", "joint")
        )
        if not ckpts_exist:
            tr_imgs, tr_cats, tr_lbls = _render_partition_tensors(
                splits["train"], labels, "train", runtime_cfg, condition, master_seed
            )
            va_imgs, va_cats, va_lbls = _render_partition_tensors(
                splits["validation_model_selection"],
                labels,
                "validation_model_selection",
                runtime_cfg,
                condition,
                master_seed,
            )
            train_loader = DataLoader(_InMemoryUint8Dataset(tr_imgs, tr_cats, tr_lbls), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(_InMemoryUint8Dataset(va_imgs, va_cats, va_lbls), batch_size=batch_size, shuffle=False)
        else:
            train_loader = None
            val_loader = None

        ca_imgs, ca_cats, ca_lbls = _render_partition_tensors(
            splits["validation_calibration"],
            labels,
            "validation_calibration",
            runtime_cfg,
            condition,
            master_seed,
        )
        cal_loader = DataLoader(_InMemoryUint8Dataset(ca_imgs, ca_cats, ca_lbls), batch_size=batch_size, shuffle=False)

        models: dict[str, nn.Module] = {}
        selected_epochs: dict[str, int] = {}
        temps: dict[str, float] = {}
        cal_logits_map: dict[str, np.ndarray] = {}
        cal_labels_arr: np.ndarray | None = None

        for kind in ("image_only", "clinical_only", "joint"):
            ckpt = cond_dir / "models" / kind / "checkpoints" / f"{kind}.pt"
            model, sel_ep = _train_or_load_model(kind, train_loader, val_loader, runtime_cfg, ckpt, device)
            models[kind] = model
            selected_epochs[kind] = sel_ep
            c_logits, c_labels, _ = _eval_loader(kind, model, cal_loader, device)
            cal_logits_map[kind] = c_logits
            cal_labels_arr = c_labels
            temps[kind] = float(fit_temperature(c_logits, c_labels))
            print(f"  [{condition}] {kind}: epoch={sel_ep}, T={temps[kind]:.4f}", flush=True)

        if not ckpts_exist:
            del tr_imgs, tr_cats, tr_lbls, va_imgs, va_cats, va_lbls, train_loader, val_loader
        del ca_imgs, ca_cats, ca_lbls, cal_loader

        assert cal_labels_arr is not None
        all_cal_logits[condition] = cal_logits_map
        all_cal_labels[condition] = cal_labels_arr

        # Generate test partition ONLY after models & calibrators are frozen
        test_ids = splits["test"]
        assignments = make_condition_assignments(test_ids, condition, master_seed) if condition == "conflicting" else None
        test_patients = [
            render_patient(
                pid,
                int(labels[pid]),
                "test",
                runtime_cfg,
                conflict_orientation=(assignments[pid] if assignments is not None else None),
            )
            for pid in test_ids
        ]

        test_imgs = torch.stack(
            [torch.from_numpy(p.image.transpose(2, 0, 1).copy()) for p in test_patients],
            dim=0,
        )
        test_cats = torch.tensor([p.clinical_value for p in test_patients], dtype=torch.long)
        test_lbls = np.array([p.label for p in test_patients], dtype=np.int64)

        test_logits_map: dict[str, np.ndarray] = {}
        for kind in ("image_only", "clinical_only", "joint"):
            logits_chunks = []
            with torch.no_grad():
                for s in range(0, len(test_patients), batch_size):
                    b_img = test_imgs[s : s + batch_size].to(device)
                    b_cat = test_cats[s : s + batch_size].to(device)
                    logits_chunks.append(_forward_batch(kind, models[kind], b_img, b_cat).cpu().numpy())
            t_logits = np.concatenate(logits_chunks, axis=0)
            test_logits_map[kind] = t_logits
            acc, cal_nll = _softmax_nll(t_logits, test_lbls, temps[kind])
            condition_rows.append(
                {
                    "condition": condition,
                    "model": kind,
                    "selected_epoch": selected_epochs[kind],
                    "temperature": temps[kind],
                    "test_accuracy": acc,
                    "calibrated_nll": cal_nll,
                }
            )
            print(f"  [{condition}] {kind} test: acc={acc:.4f}, cal_nll={cal_nll:.4f}", flush=True)

        all_test_logits[condition] = test_logits_map
        all_test_labels[condition] = test_lbls

        # Stratified 60-patient subset (10/class) for 4 Grad-CAM variants + SLIC faithfulness
        sub_idx: list[int] = []
        for cls_i in range(6):
            cls_pos = np.where(test_lbls == cls_i)[0][:10]
            sub_idx.extend(int(i) for i in cls_pos)
        sub_patients = [test_patients[i] for i in sub_idx]
        sub_imgs_u8 = np.stack([p.image for p in sub_patients], axis=0)
        sub_bgs_u8 = np.stack([p.background_canvas for p in sub_patients], axis=0)
        sub_cats_np = np.array([p.clinical_value for p in sub_patients], dtype=np.int64)
        sub_pids_np = np.array([p.patient_id for p in sub_patients])
        sub_targets_np = np.array([p.label for p in sub_patients], dtype=np.int64)

        sub_imgs_f = torch.from_numpy(sub_imgs_u8.transpose(0, 3, 1, 2).copy()).float().div_(255.0).to(device)
        sub_targets_t = torch.tensor(sub_targets_np, dtype=torch.long, device=device)
        sub_cats_t = torch.tensor(sub_cats_np, dtype=torch.long, device=device)

        for kind in ("image_only", "joint"):
            cam_batches = compute_protocol_gradcam_maps(
                models[kind],
                kind,
                sub_imgs_f,
                sub_targets_t,
                sub_cats_t if kind == "joint" else None,
                device=device,
            )
            attr_maps = {m_id: batch.maps for m_id, batch in cam_batches.items()}
            valid_masks = {m_id: batch.valid for m_id, batch in cam_batches.items()}
            faith = independent_protocol_faithfulness(
                models[kind],
                kind,
                sub_imgs_u8,
                sub_bgs_u8,
                sub_targets_np,
                attr_maps,
                valid_masks,
                sub_pids_np,
                categories=sub_cats_np if kind == "joint" else None,
                temperature=temps[kind],
                device=device,
            )
            rand_mean = np.nanmean(faith["random_auc"], axis=1)  # (N, 2 baselines, 2 dirs)
            for m_id in attr_maps:
                m_auc = faith["auc"][m_id]  # (N, 2 baselines, 2 dirs)
                faithfulness_rows.append(
                    {
                        "condition": condition,
                        "model": kind,
                        "method": m_id,
                        "valid_count": int(valid_masks[m_id].sum()),
                        "total_count": len(sub_patients),
                        "mean_deletion_auc_delta_bg": float(np.nanmean(m_auc[:, 0, 0] - rand_mean[:, 0, 0])),
                        "mean_insertion_auc_delta_bg": float(np.nanmean(m_auc[:, 0, 1] - rand_mean[:, 0, 1])),
                        "mean_deletion_auc_delta_gray": float(np.nanmean(m_auc[:, 1, 0] - rand_mean[:, 1, 0])),
                        "mean_insertion_auc_delta_gray": float(np.nanmean(m_auc[:, 1, 1] - rand_mean[:, 1, 1])),
                    }
                )
        np.savez_compressed(
            cond_dir / "test_and_cal_logits.npz",
            cal_labels=cal_labels_arr,
            test_labels=test_lbls,
            **{f"cal_{k}": v for k, v in cal_logits_map.items()},
            **{f"test_{k}": v for k, v in test_logits_map.items()},
        )
        print(f"[Stage 6] Finished {condition} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Primary family: 10 contrasts across 5 conditions using paired stratified bootstrap (10,000 replicates)
    all_estimates: dict[str, float] = {}
    all_bootstraps: dict[str, np.ndarray] = {}
    cond_nll_lookup = {(r["condition"], r["model"]): float(r["calibrated_nll"]) for r in condition_rows}
    for condition in REMAINING_CONDITION_NAMES:
        cond_contrasts = (f"{condition}.image_minus_joint", f"{condition}.clinical_minus_joint")
        all_estimates[f"{condition}.image_minus_joint"] = cond_nll_lookup[(condition, "image_only")] - cond_nll_lookup[(condition, "joint")]
        all_estimates[f"{condition}.clinical_minus_joint"] = cond_nll_lookup[(condition, "clinical_only")] - cond_nll_lookup[(condition, "joint")]
        boot = paired_stratified_bootstrap(
            {condition: all_test_logits[condition]},
            {condition: all_test_labels[condition]},
            all_cal_logits[condition],
            all_cal_labels[condition],
            contrasts=cond_contrasts,
            replicates=10000,
        )
        for cname in cond_contrasts:
            all_bootstraps[cname] = boot["bootstrap"][cname]

    stat_summary = summarize_bootstrap(all_estimates, all_bootstraps, alpha=0.05)
    contrast_rows: list[dict[str, Any]] = []
    for cname in PRIMARY_CONTRAST_NAMES:
        condition = cname.split(".")[0]
        ci_low, ci_high = stat_summary["marginal_percentile_95"][cname]
        holm_p = float(stat_summary["holm_adjusted_p_values"][cname])
        est = float(all_estimates[cname])
        contrast_rows.append(
            {
                "contrast": cname,
                "condition": condition,
                "point_delta_nll": est,
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "one_sided_p_value": float(stat_summary["raw_one_sided_p_values"][cname]),
                "holm_adjusted_p_value": holm_p,
                "holm_lower_bound": float(stat_summary["holm_adjusted_one_sided_lower_bounds"][cname]),
                "significant_at_0_05": bool(holm_p < 0.05 and est > 0.0),
            }
        )

    cond_df = pd.DataFrame(condition_rows)
    contrast_df = pd.DataFrame(contrast_rows)
    faith_df = pd.DataFrame(faithfulness_rows)

    cond_df.to_csv(out_root / "stage6_condition_metrics.csv", index=False)
    contrast_df.to_csv(out_root / "stage6_contrasts.csv", index=False)
    faith_df.to_csv(out_root / "stage6_faithfulness.csv", index=False)

    summary = {
        "conditions": REMAINING_CONDITION_NAMES,
        "test_patients_per_condition": 1800,
        "faithfulness_subset_per_condition": 60,
        "bootstrap_replicates": 10000,
        "condition_metrics": condition_rows,
        "primary_contrasts": contrast_rows,
    }
    (out_root / "stage6_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 6 — Phase G v2.2 Five-Condition Execution Report",
        "",
        "Executed across all 5 remaining synthetic conditions (`image_dominant`, `clinical_dominant`, `redundant`, `conflicting`, `synergistic`) using `LazySyntheticPatientDataset` on `cuda:0`, temperature-calibrated on `validation_calibration`, and evaluated on the `1,800`-patient test partition (`300`/class).",
        "",
        "## Test Accuracy & Calibrated NLL",
        "",
        "| Condition | Model | Selected Epoch | Temperature | Test Accuracy | Calibrated NLL |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in condition_rows:
        lines.append(
            f"| {r['condition']} | {r['model']} | {r['selected_epoch']} | {r['temperature']:.4f} | {r['test_accuracy']:.4f} | {r['calibrated_nll']:.4f} |"
        )
    lines.extend([
        "",
        "## Primary Contrasts (10,000 Stratified Bootstrap Replicates, Holm-Adjusted)",
        "",
        "| Contrast | Δ NLL (Unimodal − Joint) | 95% CI | One-sided p | Holm-adjusted p |",
        "| --- | ---: | --- | ---: | ---: |",
    ])
    for r in contrast_rows:
        lines.append(
            f"| {r['contrast']} | {r['point_delta_nll']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['one_sided_p_value']:.4g} | {r['holm_adjusted_p_value']:.4g} |"
        )
    (out_root / "stage6_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage6(Path(__file__).resolve().parents[2])

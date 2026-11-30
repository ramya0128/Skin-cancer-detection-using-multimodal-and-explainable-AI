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
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torchvision import transforms

from experiments.external_eval.inference import verify_model_contract
from experiments.image_integrity import paired_before_after, validate_robustness_record
from experiments.phase_f.image_eval import _load_model, _normalized_model_inputs
from experiments.phase_f.io import EXPECTED_CLASSES, sha256_file


FROZEN_VIT_SHA256 = "601e57558f2968f46c2c43417f5c3139c09edf6abfa358eeba759caeced1639c"
_IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


def _predict_image_paths(
    image_paths: list[Path],
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    probs_batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    tensors.append(_IMAGE_TRANSFORM(im.convert("RGB")))
            batch = torch.stack(tensors, dim=0).to(device)
            logits = model(_normalized_model_inputs(batch, device))
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            probs_batches.append(probs)
    return np.concatenate(probs_batches, axis=0)


def _classification_metrics(y_true: np.ndarray, probs: np.ndarray, class_order: tuple[str, ...]) -> dict[str, Any]:
    preds = probs.argmax(axis=1)
    y_idx = np.array([class_order.index(lbl) for lbl in y_true], dtype=np.int64)
    acc = float(accuracy_score(y_idx, preds))
    macro_f1 = float(f1_score(y_idx, preds, labels=list(range(len(class_order))), average="macro", zero_division=0))
    nll = float(log_loss(y_idx, np.clip(probs, 1e-12, 1.0), labels=list(range(len(class_order)))))
    per_class_sens = {}
    for idx, cls_name in enumerate(class_order):
        mask = y_idx == idx
        per_class_sens[cls_name] = float((preds[mask] == idx).mean()) if mask.any() else float("nan")
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "nll": nll,
        "per_class_sensitivity": per_class_sens,
    }


def evaluate_robustness(
    data_root: Path,
    output_root: Path,
    checkpoint: Path,
    *,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Path]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    originals_csv = data_root / "manifests" / "originals_manifest.csv"
    tampered_csv = data_root / "manifests" / "tampered_manifest.csv"
    orig_df = pd.read_csv(originals_csv)
    tamp_df = pd.read_csv(tampered_csv)

    verify_model_contract(checkpoint, FROZEN_VIT_SHA256, EXPECTED_CLASSES)
    model = _load_model(Path(checkpoint), len(EXPECTED_CLASSES), device).eval()

    orig_paths = [data_root / rel for rel in orig_df["original_relpath"].astype(str)]
    tamp_paths = [data_root / rel for rel in tamp_df["tampered_relpath"].astype(str)]

    orig_probs = _predict_image_paths(orig_paths, model, batch_size, device)
    tamp_probs = _predict_image_paths(tamp_paths, model, batch_size, device)

    prob_cols = [f"p_{c}" for c in EXPECTED_CLASSES]
    for i, col in enumerate(prob_cols):
        orig_df[col] = orig_probs[:, i]
        tamp_df[col] = tamp_probs[:, i]
    orig_df["predicted_label"] = [EXPECTED_CLASSES[i] for i in orig_probs.argmax(axis=1)]
    tamp_df["predicted_label"] = [EXPECTED_CLASSES[i] for i in tamp_probs.argmax(axis=1)]

    orig_lookup = orig_df.set_index("image_id")
    paired_before = orig_lookup.loc[tamp_df["source_image_id"], prob_cols].to_numpy(dtype=np.float64)
    paired = paired_before_after(paired_before, tamp_probs)

    tamp_df["predicted_before"] = [EXPECTED_CLASSES[i] for i in paired["predicted_before"]]
    tamp_df["prediction_consistent"] = paired["predicted_before"] == paired["predicted_after"]
    tamp_df["confidence_l1"] = paired["confidence_l1"]
    true_idx = np.array([EXPECTED_CLASSES.index(lbl) for lbl in tamp_df["ground_truth_label"]], dtype=np.int64)
    row_idx = np.arange(len(tamp_df))
    tamp_df["true_class_prob_before"] = paired_before[row_idx, true_idx]
    tamp_df["true_class_prob_after"] = tamp_probs[row_idx, true_idx]
    tamp_df["true_class_prob_delta"] = tamp_df["true_class_prob_after"] - tamp_df["true_class_prob_before"]

    output_root.mkdir(parents=True, exist_ok=True)
    orig_pred_path = output_root / "original_predictions.csv"
    tamp_pred_path = output_root / "tampered_predictions.csv"
    orig_df.to_csv(orig_pred_path, index=False)
    tamp_df.to_csv(tamp_pred_path, index=False)

    orig_metrics = _classification_metrics(
        orig_df["ground_truth_label"].to_numpy(), orig_probs, EXPECTED_CLASSES
    )

    group_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    for (manip, severity), grp in tamp_df.groupby(["manipulation", "severity"], sort=True):
        grp_probs = grp[prob_cols].to_numpy(dtype=np.float64)
        m = _classification_metrics(grp["ground_truth_label"].to_numpy(), grp_probs, EXPECTED_CLASSES)
        group_rows.append(
            {
                "manipulation": manip,
                "severity": severity,
                "n": len(grp),
                "accuracy": m["accuracy"],
                "accuracy_delta": m["accuracy"] - orig_metrics["accuracy"],
                "macro_f1": m["macro_f1"],
                "macro_f1_delta": m["macro_f1"] - orig_metrics["macro_f1"],
                "nll": m["nll"],
                "nll_delta": m["nll"] - orig_metrics["nll"],
                "prediction_consistency": float(grp["prediction_consistent"].mean()),
                "mean_true_class_prob_delta": float(grp["true_class_prob_delta"].mean()),
                "mean_confidence_l1": float(grp["confidence_l1"].mean()),
            }
        )
        for cls_name, sens_val in m["per_class_sensitivity"].items():
            sens_rows.append(
                {
                    "manipulation": manip,
                    "severity": severity,
                    "class": cls_name,
                    "sensitivity": sens_val,
                    "baseline_sensitivity": orig_metrics["per_class_sensitivity"][cls_name],
                    "sensitivity_delta": sens_val - orig_metrics["per_class_sensitivity"][cls_name],
                }
            )

    metrics_df = pd.DataFrame(group_rows)
    sens_df = pd.DataFrame(sens_rows)
    metrics_csv = output_root / "metrics_by_manipulation.csv"
    sens_csv = output_root / "per_class_sensitivity.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    sens_df.to_csv(sens_csv, index=False)

    # Summary plot
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels = [f"{r['manipulation']} ({r['severity']})" for _, r in metrics_df.iterrows()]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, metrics_df["accuracy"], width=0.36, label="Accuracy")
    ax.bar(x + 0.18, metrics_df["prediction_consistency"], width=0.36, label="Prediction consistency")
    ax.axhline(orig_metrics["accuracy"], color="black", linestyle="--", linewidth=1.2, label=f"Original accuracy ({orig_metrics['accuracy']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Frozen PAD-UFES-20 ViT Robustness Across Controlled Manipulations")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig_path = output_root / "robustness_summary.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary_record = validate_robustness_record(
        {
            "task": "classifier_robustness",
            "detector_present": False,
            "ground_truth_tampering_masks": [],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "originals_count": len(orig_df),
            "tampered_count": len(tamp_df),
            "device": str(device),
            "software_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "original_baseline": orig_metrics,
        }
    )
    summary_json = output_root / "robustness_evaluation.json"
    summary_json.write_text(json.dumps(summary_record, indent=2), encoding="utf-8")

    report_lines = [
        "# Stage 4 — Frozen ViT Robustness Evaluation Report",
        "",
        f"- **Source originals:** {len(orig_df)} PAD-UFES-20 training-split images (30/class)",
        f"- **Tampered images evaluated:** {len(tamp_df)} across 10 manipulations",
        f"- **Frozen ViT checkpoint SHA-256:** `{summary_record['checkpoint_sha256']}`",
        f"- **Original baseline:** Accuracy `{orig_metrics['accuracy']:.4f}`, Macro-F1 `{orig_metrics['macro_f1']:.4f}`, NLL `{orig_metrics['nll']:.4f}`",
        "",
        "> Note: These results measure classifier robustness to controlled image alterations only; they do not represent tamper detection.",
        "",
        "## Metrics by manipulation and severity",
        "",
        "| Manipulation | Severity | Accuracy | Δ Acc | Macro-F1 | NLL | Consistency | Mean L1 Shift |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in metrics_df.iterrows():
        report_lines.append(
            f"| {r['manipulation']} | {r['severity']} | {r['accuracy']:.4f} | {r['accuracy_delta']:+.4f} | "
            f"{r['macro_f1']:.4f} | {r['nll']:.4f} | {r['prediction_consistency']:.4f} | {r['mean_confidence_l1']:.4f} |"
        )
    report_path = output_root / "robustness_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "original_predictions": orig_pred_path,
        "tampered_predictions": tamp_pred_path,
        "metrics_by_manipulation": metrics_csv,
        "per_class_sensitivity": sens_csv,
        "robustness_summary_plot": fig_path,
        "robustness_evaluation": summary_json,
        "robustness_report": report_path,
    }

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_integrated_analysis(project_root: Path) -> dict[str, Path]:
    reports_dir = project_root / "outputs" / "reports"
    manifests_dir = project_root / "outputs" / "manifests"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load HAM10000 external evaluation
    ham_eval = json.loads(
        (project_root / "outputs" / "external_eval" / "ham10000" / "evaluation.json").read_text(encoding="utf-8")
    )
    # 2. Load Robustness Stage 4 & Stage 5
    rob_eval = json.loads(
        (project_root / "outputs" / "robustness" / "robustness_evaluation.json").read_text(encoding="utf-8")
    )
    rob_metrics = pd.read_csv(project_root / "outputs" / "robustness" / "metrics_by_manipulation.csv")
    tamper_metrics = json.loads(
        (project_root / "outputs" / "robustness" / "tamper_detection" / "tamper_metrics.json").read_text(encoding="utf-8")
    )
    exp_stab = pd.read_csv(
        project_root / "outputs" / "robustness" / "explanations" / "explanation_stability_summary.csv"
    )

    # 3. Load Phase G v2.2 Stage 6
    pg_dir = project_root / "outputs" / "synthetic_phase_g_v2_2"
    pg_results = json.loads((pg_dir / "stage6_results.json").read_text(encoding="utf-8"))
    pg_cond = pd.read_csv(pg_dir / "stage6_condition_metrics.csv")
    pg_contrasts = pd.read_csv(pg_dir / "stage6_contrasts.csv")
    pg_faith = pd.read_csv(pg_dir / "stage6_faithfulness.csv")

    # Cross-track summary CSV (explicitly tagged by track & estimand)
    cross_rows: list[dict[str, Any]] = [
        {"track": "real_data_oof", "dataset": "PAD-UFES-20 (1,837 OOF)", "model": "XGBoost clinical", "accuracy": 0.663, "macro_f1": 0.549, "nll": 1.184, "notes": "Saved OOF baseline"},
        {"track": "real_data_oof", "dataset": "PAD-UFES-20 (1,837 OOF)", "model": "ViT-B/16 image", "accuracy": 0.657, "macro_f1": 0.586, "nll": 0.899, "notes": "Saved OOF baseline"},
        {"track": "real_data_oof", "dataset": "PAD-UFES-20 (1,837 OOF)", "model": "CWF fusion", "accuracy": 0.741, "macro_f1": 0.634, "nll": 0.750, "notes": "Saved OOF baseline"},
        {"track": "real_data_oof", "dataset": "PAD-UFES-20 (1,837 OOF)", "model": "MFM fusion", "accuracy": 0.724, "macro_f1": 0.646, "nll": 0.971, "notes": "Saved OOF baseline"},
        {
            "track": "external_generalization",
            "dataset": f"HAM10000 ({ham_eval['mapped_image_count']} mapped)",
            "model": "Frozen ViT-B/16",
            "accuracy": ham_eval["metrics"]["accuracy"],
            "macro_f1": ham_eval["metrics"]["macro_f1"],
            "nll": ham_eval["metrics"]["negative_log_likelihood"],
            "notes": "Dermoscopy domain shift; 3 exact mapped classes, 6-way predictions",
        },
        {
            "track": "robustness_baseline",
            "dataset": "PAD-UFES-20 train subset (180)",
            "model": "Frozen ViT-B/16 (clean)",
            "accuracy": rob_eval["original_baseline"]["accuracy"],
            "macro_f1": rob_eval["original_baseline"]["macro_f1"],
            "nll": rob_eval["original_baseline"]["nll"],
            "notes": "Stage 4 clean baseline",
        },
    ]
    worst_rob = rob_metrics.sort_values("accuracy").iloc[0]
    cross_rows.append(
        {
            "track": "robustness_worst_perturbation",
            "dataset": "PAD-UFES-20 tampered (180)",
            "model": f"Frozen ViT-B/16 ({worst_rob['manipulation']}:{worst_rob['severity']})",
            "accuracy": float(worst_rob["accuracy"]),
            "macro_f1": float(worst_rob["macro_f1"]),
            "nll": float(worst_rob["nll"]),
            "notes": f"Consistency={worst_rob['prediction_consistency']:.4f}",
        }
    )
    for _, r in pg_cond.iterrows():
        cross_rows.append(
            {
                "track": f"synthetic_phase_g_v2_2:{r['condition']}",
                "dataset": "Synthetic 1,800-patient test",
                "model": r["model"],
                "accuracy": float(r["test_accuracy"]),
                "macro_f1": np.nan,
                "nll": float(r["calibrated_nll"]),
                "notes": f"epoch={int(r['selected_epoch'])}, T={r['temperature']:.3f}",
            }
        )

    cross_df = pd.DataFrame(cross_rows)
    cross_csv = reports_dir / "cross_track_summary.csv"
    cross_df.to_csv(cross_csv, index=False)

    # Multi-panel publication figure (separate tracks clearly)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel A: Real-data OOF vs HAM10000 External
    ax = axes[0, 0]
    labels_a = ["XGB OOF", "ViT OOF", "CWF OOF", "MFM OOF", "ViT HAM10k"]
    accs_a = [0.663, 0.657, 0.741, 0.724, ham_eval["metrics"]["accuracy"]]
    f1s_a = [0.549, 0.586, 0.634, 0.646, ham_eval["metrics"]["macro_f1"]]
    xa = np.arange(len(labels_a))
    ax.bar(xa - 0.18, accs_a, width=0.36, label="Accuracy")
    ax.bar(xa + 0.18, f1s_a, width=0.36, label="Macro-F1")
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("A. Real-Data OOF & HAM10000 External Shift")
    ax.legend(fontsize=8)

    # Panel B: Robustness severe accuracy drop
    ax = axes[0, 1]
    sev_df = rob_metrics[rob_metrics["severity"].str.contains("severe")].sort_values("accuracy")
    xb = np.arange(len(sev_df))
    ax.barh(xb, sev_df["accuracy"], color="#d95f02")
    ax.axvline(rob_eval["original_baseline"]["accuracy"], color="black", linestyle="--", label="Clean baseline")
    ax.set_yticks(xb)
    ax.set_yticklabels([f"{r['manipulation']} ({r['severity']})" for _, r in sev_df.iterrows()], fontsize=7)
    ax.set_xlim(0, 1.0)
    ax.set_title("B. Frozen ViT Accuracy Under Severe Alterations")
    ax.legend(fontsize=8)

    # Panel C: Tampered explanation stability (Spearman)
    ax = axes[1, 0]
    stab_pivot = exp_stab.groupby("method")["spearman"].mean().sort_values()
    ax.bar(stab_pivot.index, stab_pivot.values, color="#7570b3")
    ax.set_ylim(0, 1.0)
    ax.set_title("C. Mean Explanation Stability (Spearman)")
    ax.tick_params(axis="x", labelsize=8)

    # Panel D: Phase G v2.2 Calibrated Test NLL by condition
    ax = axes[1, 1]
    conds = list(pg_results["conditions"])
    xd = np.arange(len(conds))
    width = 0.25
    for idx, mname in enumerate(("image_only", "clinical_only", "joint")):
        vals = [
            float(pg_cond[(pg_cond["condition"] == c) & (pg_cond["model"] == mname)]["calibrated_nll"].iloc[0])
            for c in conds
        ]
        ax.bar(xd + (idx - 1) * width, vals, width=width, label=mname)
    ax.set_xticks(xd)
    ax.set_xticklabels(conds, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Calibrated Test NLL (lower is better)")
    ax.set_title("D. Synthetic Phase G v2.2 Calibrated NLL")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig_path = reports_dir / "integrated_overview.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Integrated scientific report
    sig_contrasts = pg_contrasts[pg_contrasts["significant_at_0_05"]]
    report_lines = [
        "# Integrated Scientific Analysis Report",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        "",
        "> Tracks use distinct datasets, model configurations, and estimands. Real-data OOF, HAM10000 external dermoscopy evaluation, PAD-UFES-20 robustness/tampering, and synthetic Phase G v2.2 results are reported separately and must not be conflated.",
        "",
        "## 1. Real-Data Multimodal Classification (PAD-UFES-20)",
        "- **Saved OOF (1,837 rows):** CWF fusion (`0.741` acc, `0.634` macro-F1, `0.750` NLL) and MFM fusion (`0.724` acc, `0.646` macro-F1, `0.971` NLL) outperform both unimodal branches (XGBoost `0.663` acc, ViT `0.657` acc).",
        "- **Exploratory Phase F:** Saved under `outputs/phase_f_v1/summary_v3/`; test-set results remain exploratory.",
        "",
        "## 2. External Generalization (HAM10000, ISIC Collection 212)",
        f"- **Evaluated population:** `{ham_eval['mapped_image_count']}` mapped images (`NEV: 7,737`, `MEL: 1,305`, `BCC: 622`); `{ham_eval['unmapped_image_count']}` unmapped excluded.",
        f"- **Frozen ViT-B/16:** Accuracy `{ham_eval['metrics']['accuracy']:.4f}`, Macro-F1 `{ham_eval['metrics']['macro_f1']:.4f}`, Macro-AUROC `{ham_eval['metrics']['macro_auroc']:.4f}`, NLL `{ham_eval['metrics']['negative_log_likelihood']:.4f}`, ECE `{ham_eval['metrics']['top_label_ece']:.4f}`.",
        "- **DDI:** `registration_required` (not acquired or evaluated).",
        "",
        "## 3. Image Tampering, Robustness & Explainability (Stages 3–5)",
        f"- **Dataset:** `180` PAD-UFES-20 training-split originals (`30/class`) -> `4,320` tampered images (`10` manipulations) + `360` occlusion masks.",
        f"- **Classifier robustness:** Clean accuracy `{rob_eval['original_baseline']['accuracy']:.4f}` dropped most under `{worst_rob['manipulation']} ({worst_rob['severity']})` to `{worst_rob['accuracy']:.4f}` (consistency `{worst_rob['prediction_consistency']:.4f}`).",
        f"- **Dedicated tamper detector/localizer (`MultiTaskTamperNet`):** Patient-disjoint binary accuracy `{tamper_metrics['binary_detection_accuracy']:.4f}` (AUROC `{tamper_metrics['binary_detection_auroc']:.4f}`), 11-class manipulation accuracy `{tamper_metrics['manipulation_classification_accuracy']:.4f}`, `occlusion` localization mean IoU `{tamper_metrics['occlusion_mean_iou']:.4f}` / Dice `{tamper_metrics['occlusion_mean_dice']:.4f}`.",
        "- **Explanation stability:** Geometric alterations (`crop`, `rotation`) and severe `occlusion` caused the largest Spearman/SSIM shifts across all four explainers.",
        "",
        "## 4. Synthetic Phase G v2.2 (Stage 6)",
        f"- **Conditions executed:** `5` conditions × `3` branches (`15` models), calibrated on `validation_calibration`, evaluated on `1,800` test patients (`300/class`).",
        f"- **Primary NLL contrasts (Holm-adjusted α=0.05, 10,000 bootstrap replicates):** `{len(sig_contrasts)}/10` contrasts showed statistically significant joint NLL improvement over unimodal baselines.",
        "",
        f"- **Environment:** Python `{platform.python_version()}`",
    ]
    report_path = reports_dir / "integrated_scientific_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Phase A-J tracking document (Section 11)
    tracking_lines = [
        "# Phase A–J Master Tracking Table",
        "",
        "| Phase | Original objective | Implementation status | Evidence | Remaining work |",
        "|---|---|---|---|---|",
        "| A | Repository and artifact audit | Complete | `ARTIFACT_AUDIT.md`, `DATA_AUDIT.md`, `artifact_manifest.json` | Reconcile `Updated_Master_Agent_Instructions_Skin_Lesion_Research.docx` if added to workspace |",
        "| B | Validate existing explanation artifacts | Partial | `ARTIFACT_AUDIT.md`, `treeshap_v1.npz` | Optional 50-vs-200 TreeSHAP sensitivity & 20-row raw grouped check |",
        "| C | Image-explainer validation | Partial | `image_explainers_v1.npz`, `NOTEBOOK_04_05_AUDIT.md` | Timestamp provenance caveat remains documented |",
        "| D | Honest explanation-method inventory | Complete | `NOTEBOOK_04_05_AUDIT.md` | None |",
        "| E | Pre-register evaluation plan | Complete (exploratory) | `ANALYSIS_PLAN.md` | None |",
        "| F | Faithfulness and stability tests | Complete (exploratory) | `outputs/phase_f_v1/summary_v3/report.md` | Frozen test set remains exploratory only |",
        "| G | Planted-cue benchmark (v1 + v2.2) | Complete (Stage 6 executed) | `outputs/synthetic_phase_g_v2_2/stage6_report.md` | Review & publish condition findings |",
        "| H | External dataset generalization | HAM10000 Complete; DDI Blocked | `outputs/external_eval/ham10000/reports/ham10000_report.md`, `docs/external_eval/DDI_ACCESS.md` | Obtain individual DDI access if desired |",
        "| I | Literature and novelty audit | Partial | `LITERATURE_NOVELTY_AUDIT.md` | Resolve remaining unresolved citations / full-text review |",
        "| J | Reproducibility, robustness & handoff | Complete (Stages 3–8) | `outputs/robustness/`, `outputs/reports/integrated_scientific_report.md`, `research_demo/` | Commit/push only when explicitly authorized |",
    ]
    tracking_path = reports_dir / "phase_a_j_tracking.md"
    tracking_path.write_text("\n".join(tracking_lines) + "\n", encoding="utf-8")

    manifest_path = manifests_dir / "integrated_outputs_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "cross_track_summary": str(cross_csv),
                "integrated_overview_figure": str(fig_path),
                "integrated_scientific_report": str(report_path),
                "phase_a_j_tracking": str(tracking_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "cross_track_summary": cross_csv,
        "integrated_overview_figure": fig_path,
        "integrated_scientific_report": report_path,
        "phase_a_j_tracking": tracking_path,
        "manifest": manifest_path,
    }


if __name__ == "__main__":
    out = run_integrated_analysis(Path(__file__).resolve().parents[1])
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))


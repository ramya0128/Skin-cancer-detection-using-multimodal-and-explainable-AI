from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        return list(csv.DictReader(input_file))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as input_file:
        value = json.load(input_file)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _format_metric(
    label: str,
    value: Any,
    confidence_interval: dict[str, Any] | None,
    reason: str = "",
) -> str:
    if value is None:
        return f"- {label}: not reported ({reason or 'unsupported for this sample'})."
    if confidence_interval and confidence_interval.get("lower") is not None:
        return (
            f"- {label}: {float(value):.4f} "
            f"(95% cluster-bootstrap CI "
            f"{float(confidence_interval['lower']):.4f}–"
            f"{float(confidence_interval['upper']):.4f}; "
            f"{confidence_interval['valid_resamples']} valid resamples)."
        )
    return f"- {label}: {float(value):.4f} (confidence interval unavailable)."


def _format_class_metric(value: Any, interval: dict[str, Any] | None) -> str:
    if value is None:
        return "not supported"
    if interval and interval.get("lower") is not None:
        return (
            f"{float(value):.4f} "
            f"({float(interval['lower']):.4f}–{float(interval['upper']):.4f})"
        )
    return f"{float(value):.4f} (CI unavailable)"


def _write_class_plot(
    rows: list[dict[str, str]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    labels = [row["label"] or "(missing label)" for row in rows]
    counts = [int(row["count"]) for row in rows]
    figure_width = max(8, min(18, len(labels) * 0.8))
    figure, axis = plt.subplots(figsize=(figure_width, 5))
    axis.bar(labels, counts, color="#3B82F6")
    axis.set_title("HAM10000 raw diagnosis_3 distribution")
    axis.set_xlabel("Raw source diagnosis")
    axis.set_ylabel("Image count")
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_confusion_plot(metrics: dict[str, Any], path: Path) -> bool:
    matrix = metrics.get("confusion_matrix")
    if not isinstance(matrix, dict):
        return False
    values = matrix.get("values")
    rows = matrix.get("rows")
    columns = matrix.get("columns")
    if not values or not rows or not columns:
        return False
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(
        figsize=(max(8, len(columns) * 0.9), max(4, len(rows) * 0.8))
    )
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks(range(len(columns)), labels=columns, rotation=35, ha="right")
    axis.set_yticks(range(len(rows)), labels=rows)
    axis.set_xlabel("Predicted PAD-UFES-20 class")
    axis.set_ylabel("Mapped HAM10000 ground truth")
    axis.set_title("HAM10000 external-evaluation confusion matrix")
    for row_index, row_values in enumerate(values):
        for column_index, value in enumerate(row_values):
            axis.text(column_index, row_index, str(value), ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Image count")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def write_dataset_report(
    dataset_root: Path,
    output_root: Path,
    *,
    ddi_status_path: Path | None = None,
) -> list[Path]:
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    audit_root = dataset_root / "audit"
    source_summary_path = dataset_root / "metadata" / "isic_collection_summary.json"
    required = (
        audit_root / "summary.csv",
        audit_root / "class_distribution.csv",
        audit_root / "metadata_missingness.csv",
        source_summary_path,
        output_root / "evaluation.json",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"required external-evaluation artifact is missing: {path}")
    if ddi_status_path is None:
        ddi_status_path = dataset_root.parent / "ddi" / "audit" / "access_status.json"
    ddi_status_path = Path(ddi_status_path)
    if not ddi_status_path.is_file():
        raise FileNotFoundError(f"DDI access status is missing: {ddi_status_path}")

    audit_summary = _read_csv(audit_root / "summary.csv")
    if len(audit_summary) != 1:
        raise ValueError("HAM10000 audit summary must contain exactly one row")
    summary = audit_summary[0]
    class_distribution = _read_csv(audit_root / "class_distribution.csv")
    missingness = _read_csv(audit_root / "metadata_missingness.csv")
    source = _read_json(source_summary_path)
    evaluation = _read_json(output_root / "evaluation.json")
    ddi = _read_json(ddi_status_path)
    metrics = evaluation.get("metrics")
    confidence_intervals = evaluation.get("confidence_intervals") or {}

    figures_dir = output_root / "figures"
    class_plot = figures_dir / "ham10000_class_distribution.png"
    _write_class_plot(class_distribution, class_plot)
    paths = [class_plot]
    confusion_plot = figures_dir / "ham10000_confusion_matrix.png"
    if isinstance(metrics, dict) and _write_confusion_plot(metrics, confusion_plot):
        paths.append(confusion_plot)

    lines = [
        "# HAM10000 external-generalization report",
        "",
        "This is a research evaluation of the frozen PAD-UFES-20 image-only ViT. "
        "It is not a clinical validation or diagnostic tool.",
        "",
        "## Acquisition, version, and license",
        "",
        f"- Source: [official ISIC collection 212]({source.get('source', 'https://api.isic-archive.com/collections/212/')}).",
        f"- Dataset version: {source.get('dataset_version', 'ISIC collection 212 snapshot')}.",
        f"- Retrieved (UTC): {source.get('retrieved_at_utc', 'not recorded')}.",
        f"- API images: {source.get('api_records', 'not recorded')}; observed unique lesions: "
        f"{source.get('unique_lesion_ids', 'not recorded')}.",
        f"- Per-image source license: {source.get('licenses', {})}; collection terms: "
        "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).",
        "- Required attribution: Tschandl, Rosendahl, and Kittler, *The HAM10000 dataset*, "
        "Scientific Data 5, 180161 (2018), doi:10.1038/sdata.2018.161.",
        "",
        "## Dataset audit",
        "",
        f"- Manifest images: {summary.get('image_count', 'not recorded')}; unique image IDs: "
        f"{summary.get('unique_image_count', 'not recorded')}.",
        f"- Patient IDs: {summary.get('unique_patient_count', 'not recorded')} unique; "
        f"{summary.get('missing_patient_id_count', 'not recorded')} rows lack patient IDs.",
        f"- Lesion IDs: {summary.get('unique_lesion_count', 'not recorded')} unique; "
        f"{summary.get('missing_lesion_id_count', 'not recorded')} rows lack lesion IDs.",
        f"- Unreadable/missing images: {summary.get('invalid_image_count', 'not recorded')}.",
        f"- Exact duplicate pairs: {summary.get('exact_duplicate_pair_count', 'not recorded')}.",
        f"- Near-duplicate candidates (not confirmed duplicates): "
        f"{summary.get('near_duplicate_candidate_pair_count', 'not recorded')}.",
        f"- API-advertised byte-size mismatches: "
        f"{summary.get('source_size_mismatch_count', 'not recorded')}; see `image_quality.csv` "
        "for per-image advertised and downloaded byte counts.",
        f"- Skin-tone metadata available: {summary.get('skin_tone_metadata_available', 'not recorded')}.",
        "",
        "### Raw diagnosis distribution",
        "",
        "| HAM10000 diagnosis_3 | Images |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| {row['label'] or '(missing)'} | {row['count']} |"
        for row in class_distribution
    )
    lines.extend(
        [
            "",
            "![HAM10000 raw diagnosis distribution](../figures/ham10000_class_distribution.png)",
            "",
            "### Metadata missingness",
            "",
            "| Field | Missing | Rows |",
            "| --- | ---: | ---: |",
        ]
    )
    lines.extend(
        f"| {row['field']} | {row['missing_count']} | {row['row_count']} |"
        for row in missingness
    )
    lines.extend(
        [
            "",
            "## PAD-UFES-20 compatibility and label mapping",
            "",
            "HAM10000 contains dermoscopic images; PAD-UFES-20 contains clinical "
            "smartphone photographs. The only mapped HAM diagnoses are exact "
            "`Basal cell carcinoma` → `BCC`, `Melanoma, NOS` → `MEL`, and "
            "`Nevus` → `NEV`. Ambiguous or broader diagnoses remain unmapped. "
            "See the separate "
            "[compatibility report](../../../../docs/external_eval/PAD_UFES20_COMPATIBILITY.md).",
            "",
            "## Frozen-model evaluation",
            "",
            f"- Status: {evaluation.get('status', 'not recorded')}.",
            f"- Metric population: {evaluation.get('mapped_image_count', 0)} mapped images; "
            f"{evaluation.get('unmapped_image_count', 0)} unmapped images excluded from "
            "classification metrics.",
            f"- Mapped counts: {evaluation.get('mapped_label_counts', {})}.",
            f"- Unmapped raw labels and counts: {evaluation.get('unmapped_label_counts', {})}.",
            f"- Checkpoint SHA-256: `{evaluation.get('checkpoint_sha256', 'not recorded')}`.",
            f"- CWF fusion evaluated: {evaluation.get('cwf_evaluated', False)}.",
            "",
        ]
    )
    if isinstance(metrics, dict):
        for key, label in (
            ("accuracy", "Accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_recall", "Macro recall"),
            ("macro_f1", "Macro-F1"),
            ("macro_auroc", "Macro AUROC"),
            ("negative_log_likelihood", "Negative log-likelihood"),
            ("multiclass_brier_score", "Six-way Brier score"),
            ("top_label_ece", "Top-label ECE"),
        ):
            lines.append(
                _format_metric(
                    label,
                    metrics.get(key),
                    confidence_intervals.get(key),
                    metrics.get(f"{key}_reason", ""),
                )
            )
        lines.extend(
            [
                "",
                "### Per-class sensitivity, specificity, and AUROC",
                "",
                "| Class | Support | Precision | Sensitivity | Specificity | F1 | AUROC |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for class_name, class_metrics in metrics.get("per_class", {}).items():
            lines.append(
                f"| {class_name} | {class_metrics.get('support', 0)} | "
                f"{_format_class_metric(class_metrics.get('precision'), None)} | "
                f"{_format_class_metric(class_metrics.get('sensitivity'), confidence_intervals.get(f'sensitivity:{class_name}'))} | "
                f"{_format_class_metric(class_metrics.get('specificity'), confidence_intervals.get(f'specificity:{class_name}'))} | "
                f"{_format_class_metric(class_metrics.get('f1'), None)} | "
                f"{_format_class_metric(class_metrics.get('auroc'), confidence_intervals.get(f'auroc:{class_name}'))} |"
            )
        if confusion_plot in paths:
            lines.extend(
                [
                    "",
                    "![Mapped-truth by six-way prediction confusion matrix]"
                    "(../figures/ham10000_confusion_matrix.png)",
                ]
            )
    else:
        lines.append(
            f"No classification metrics were calculated: {evaluation.get('reason', 'no valid mapped label population')}."
        )
    lines.extend(
        [
            "",
            f"Additional limitation: {evaluation.get('reason') or 'patient-level clustering is unavailable because HAM10000 supplies no patient IDs; confidence intervals use lesion clusters.'}",
            "",
            "## DDI access status",
            "",
            f"- Status: `{ddi.get('status', 'not recorded')}`; images acquired: "
            f"{ddi.get('images_acquired', False)}.",
            "- DDI is reported separately and is not included in any combined score. "
            "See [DDI access and terms](../../../../docs/external_eval/DDI_ACCESS.md).",
            "",
            "## Limitations and next stage",
            "",
            "This is a cross-modality external evaluation: dermoscopy differs from the "
            "clinical-photo source domain in acquisition, image appearance, label "
            "granularity, and available metadata. It does not establish prospective "
            "clinical performance. Next, independently review label-mapping decisions "
            "with dermatology expertise, investigate confirmed near-duplicate candidates "
            "without changing source images, and seek an authorized DDI agreement before "
            "any DDI inference or derived-output use.",
            "",
        ]
    )

    report_path = output_root / "reports" / "ham10000_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = report_path.with_name(report_path.name + ".tmp")
    temporary_report.write_text("\n".join(lines), encoding="utf-8")
    temporary_report.replace(report_path)
    paths.append(report_path)
    return paths

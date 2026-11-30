from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import PIL
import sklearn
import torch
import torchvision

from common import IMG_ROOT as PAD_IMAGE_ROOT
from common import META as PAD_METADATA_PATH
from experiments.external_eval.acquire import download_ham10000
from experiments.external_eval.audit import audit_dataset
from experiments.external_eval.audit import compare_cross_dataset_duplicates
from experiments.external_eval.compatibility import build_label_mapping
from experiments.external_eval.inference import (
    predict_external_images,
    verify_model_contract,
)
from experiments.external_eval.isic_api import list_ham10000_records
from experiments.external_eval.metrics import (
    cluster_bootstrap_ci,
    evaluate_predictions,
)


_DEFAULT_ROOT = Path("data/external/ham10000")
_DEFAULT_OUTPUT_ROOT = Path("outputs/external_eval/ham10000")
_API_SOURCE = "https://api.isic-archive.com/api/v2/images/search/?collections=212"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = Path(__file__).parent / "config" / "ham10000.json"
_PROTOCOL_PATH = _PROJECT_ROOT / "docs" / "external_eval" / "EXTERNAL_EVALUATION_PROTOCOL.md"


def _fetch_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "SkinCancerResearchExternalEval/1.0"})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def _collection_summary(
    records: list[dict[str, Any]], retrieved_at_utc: str
) -> dict[str, Any]:
    lesion_ids: set[str] = set()
    patient_ids: set[str] = set()
    diagnosis_counts: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    total_bytes = 0
    records_with_lesion_id = 0
    for record in records:
        clinical = (record.get("metadata") or {}).get("clinical") or {}
        lesion_id = clinical.get("lesion_id")
        if lesion_id:
            lesion_ids.add(str(lesion_id))
            records_with_lesion_id += 1
        patient_id = clinical.get("patient_id")
        if patient_id:
            patient_ids.add(str(patient_id))
        for field in ("diagnosis_1", "diagnosis_2", "diagnosis_3"):
            label = clinical.get(field)
            if label is not None:
                diagnosis_counts[f"{field}:{label}"] += 1
        licenses[record.get("copyright_license", "")] += 1
        total_bytes += record["files"]["full"]["size"]
    return {
        "dataset": "HAM10000",
        "dataset_version": "ISIC Archive collection 212 snapshot",
        "collection_id": 212,
        "source": _API_SOURCE,
        "retrieved_at_utc": retrieved_at_utc,
        "advertised_record_count": len(records),
        "api_records": len(records),
        "unique_image_ids": len({record["isic_id"] for record in records}),
        "unique_lesion_ids": len(lesion_ids),
        "records_with_lesion_id": records_with_lesion_id,
        "records_with_patient_id": len(patient_ids),
        "advertised_full_image_bytes": total_bytes,
        "licenses": dict(licenses),
        "license_reference": "https://creativecommons.org/licenses/by-nc/4.0/",
        "diagnosis_metadata_fields": dict(sorted(diagnosis_counts.items())),
        "records_file": "isic_collection_records.json",
    }


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(value, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    temporary_path.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_frame_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False, encoding="utf-8")
    temporary_path.replace(path)


def _finalize_acquisition_summary(
    root: Path,
    manifest_path: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    with manifest_path.open(encoding="utf-8-sig", newline="") as manifest_file:
        manifest_rows = list(csv.DictReader(manifest_file))
    summary.update(
        {
            "acquisition_completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "verified_downloaded_image_count": len(manifest_rows),
            "verified_downloaded_bytes": sum(
                int(row["byte_count"]) for row in manifest_rows
            ),
            "source_size_mismatch_count": sum(
                row["size_matches_source_metadata"].lower() == "false"
                for row in manifest_rows
            ),
            "manifest_sha256": _sha256_file(manifest_path),
            "all_manifest_rows_have_sha256": all(
                bool(row.get("sha256")) for row in manifest_rows
            ),
        }
    )
    _write_json_atomic(root / "metadata" / "isic_collection_summary.json", summary)
    return summary


def _run_audit(args: argparse.Namespace) -> int:
    manifest_path = args.root / "manifests" / "ham10000_manifest.csv"
    outputs = audit_dataset(manifest_path, args.root)
    result: dict[str, Any] = {key: str(path) for key, path in outputs.items()}
    pad_metadata = Path(PAD_METADATA_PATH)
    pad_image_root = Path(PAD_IMAGE_ROOT)
    if pad_metadata.is_file() and pad_image_root.is_dir():
        result["cross_dataset_duplicates"] = compare_cross_dataset_duplicates(
            manifest_path,
            args.root,
            pad_metadata,
            pad_image_root,
        )
    else:
        result["cross_dataset_duplicates"] = {
            "comparison_available": False,
            "reason": "authorized local PAD-UFES-20 images or metadata are unavailable",
        }
    print(json.dumps(result, indent=2, default=str))
    return 0


def _resolve_image_paths(manifest: pd.DataFrame, dataset_root: Path) -> pd.DataFrame:
    dataset_root = dataset_root.resolve()
    image_paths: list[str] = []
    for relative_path in manifest["relative_path"].astype(str):
        image_path = (dataset_root / relative_path).resolve()
        try:
            image_path.relative_to(dataset_root)
        except ValueError as error:
            raise ValueError(f"manifest image path escapes dataset root: {relative_path}") from error
        image_paths.append(str(image_path))
    return manifest.assign(image_path=image_paths)


def _run_evaluation(args: argparse.Namespace) -> int:
    with _CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    manifest_path = args.root / "manifests" / "ham10000_manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    source_labels = manifest["ground_truth_label"].tolist()
    class_order = tuple(config["class_order"])
    mappings = build_label_mapping(source_labels, class_order)
    mapping_by_label = {row["source_label"]: row["target_class"] for row in mappings}
    mapped_manifest = manifest.assign(
        mapped_ground_truth_label=[
            mapping_by_label.get(label, "") for label in source_labels
        ]
    )
    checkpoint = Path(args.checkpoint)
    verify_model_contract(
        checkpoint,
        config["checkpoint_sha256"],
        class_order,
    )
    requested_device = args.device
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    else:
        device = torch.device(requested_device)
    seed = int(config["evaluation"]["random_seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    predictions = predict_external_images(
        _resolve_image_paths(mapped_manifest, args.root),
        checkpoint,
        batch_size=int(config["evaluation"]["batch_size"]),
        device=device,
    )
    if predictions["image_id"].astype(str).tolist() != manifest["image_id"].astype(str).tolist():
        raise ValueError("inference results do not preserve manifest image order")

    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_frame_atomic(
        args.output_root / "label_mapping.csv",
        pd.DataFrame(mappings),
    )
    _write_frame_atomic(
        args.output_root / "predictions.csv",
        pd.concat(
            [
                mapped_manifest.reset_index(drop=True),
                predictions.drop(columns=["image_id"]).reset_index(drop=True),
            ],
            axis=1,
        ),
    )

    mapped_mask = mapped_manifest["mapped_ground_truth_label"].isin(
        config["label_mapping"]["mapped_labels"].values()
    )
    mapped_rows = mapped_manifest.loc[mapped_mask].reset_index(drop=True)
    mapped_predictions = predictions.loc[mapped_mask.to_numpy()].reset_index(drop=True)
    evaluation_metrics: dict[str, Any] | None = None
    confidence_intervals: dict[str, Any] = {}
    evaluation_status = "evaluated"
    evaluation_reason = ""
    if mapped_rows.empty:
        evaluation_status = "not_evaluated"
        evaluation_reason = "no external diagnoses have an approved PAD-UFES-20 mapping"
    else:
        mapped_classes = tuple(config["label_mapping"]["mapped_labels"].values())
        probability_columns = [f"p_{name}" for name in class_order]
        evaluation_metrics = evaluate_predictions(
            mapped_rows["mapped_ground_truth_label"].to_numpy(),
            mapped_predictions[probability_columns].to_numpy(dtype=np.float64),
            class_order,
            mapped_classes,
            config["evaluation"],
        )
        lesion_ids = mapped_rows["lesion_id"].astype(str)
        if lesion_ids.str.strip().eq("").any():
            evaluation_reason = (
                "point metrics are available, but lesion-cluster confidence intervals "
                "are omitted because one or more mapped rows lack lesion IDs"
            )
        else:
            metric_names = [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "negative_log_likelihood",
                "multiclass_brier_score",
                "top_label_ece",
            ]
            for class_name in mapped_classes:
                metric_names.extend(
                    (
                        f"sensitivity:{class_name}",
                        f"specificity:{class_name}",
                        f"auroc:{class_name}",
                    )
                )
            for metric_name in metric_names:
                confidence_intervals[metric_name] = cluster_bootstrap_ci(
                    mapped_rows["mapped_ground_truth_label"].to_numpy(),
                    mapped_predictions[probability_columns].to_numpy(dtype=np.float64),
                    lesion_ids.to_numpy(),
                    metric_name,
                    n_resamples=int(config["evaluation"]["bootstrap_resamples"]),
                    seed=seed,
                )

    checkpoint_hash = _sha256_file(checkpoint)
    evaluation_record = {
        "status": evaluation_status,
        "dataset": "HAM10000",
        "dataset_version": config["dataset_version"],
        "source": config["source_endpoint"],
        "acquired_image_count": len(manifest),
        "mapped_image_count": int(mapped_mask.sum()),
        "unmapped_image_count": int((~mapped_mask).sum()),
        "mapping_version": config["label_mapping"]["version"],
        "mapped_label_counts": mapped_rows["mapped_ground_truth_label"].value_counts().to_dict(),
        "unmapped_label_counts": mapped_manifest.loc[
            ~mapped_mask, "ground_truth_label"
        ].value_counts(dropna=False).to_dict(),
        "checkpoint_sha256": checkpoint_hash,
        "class_order": list(class_order),
        "preprocessing": config["preprocessing"],
        "cwf_evaluated": False,
        "device": str(device),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": PIL.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "manifest_sha256": _sha256_file(manifest_path),
        "config_sha256": _sha256_file(_CONFIG_PATH),
        "protocol_sha256": _sha256_file(_PROTOCOL_PATH),
        "metrics": evaluation_metrics,
        "confidence_intervals": confidence_intervals,
        "reason": evaluation_reason,
        "random_seed": seed,
        "bootstrap_unit": config["evaluation"]["bootstrap_unit"],
        "calibration_bins": config["evaluation"]["calibration_bins"],
    }
    _write_json_atomic(args.output_root / "evaluation.json", evaluation_record)
    print(
        json.dumps(
            {
                "status": evaluation_status,
                "mapped_image_count": evaluation_record["mapped_image_count"],
                "unmapped_image_count": evaluation_record["unmapped_image_count"],
                "evaluation": str(args.output_root / "evaluation.json"),
            },
            indent=2,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="external_eval")
    subparsers = parser.add_subparsers(dest="command", required=True)
    acquire_parser = subparsers.add_parser("acquire")
    acquire_parser.add_argument("--dataset", choices=("ham10000",), required=True)
    acquire_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    acquire_parser.add_argument("--page-size", type=int, default=100)
    acquire_parser.add_argument("--dry-run", action="store_true")
    for command in ("audit", "evaluate", "report"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--dataset", choices=("ham10000",), required=True)
        command_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
        command_parser.add_argument(
            "--output-root",
            type=Path,
            default=_DEFAULT_OUTPUT_ROOT,
        )
        if command == "evaluate":
            command_parser.add_argument(
                "--checkpoint",
                type=Path,
                default=_PROJECT_ROOT / "outputs" / "vit_final_v1.pt",
            )
            command_parser.add_argument(
                "--device",
                choices=("auto", "cpu", "cuda"),
                default="auto",
            )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "audit":
        return _run_audit(args)
    if args.command == "evaluate":
        return _run_evaluation(args)
    if args.command == "report":
        from experiments.external_eval.report import write_dataset_report

        paths = write_dataset_report(args.root, args.output_root)
        print(json.dumps([str(path) for path in paths], indent=2))
        return 0

    records = list_ham10000_records(_fetch_json, page_size=args.page_size)
    retrieved_at_utc = datetime.now(timezone.utc).isoformat()
    summary = _collection_summary(records, retrieved_at_utc)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "records": summary["api_records"],
                    "advertised_bytes": summary["advertised_full_image_bytes"],
                    "unique_lesion_ids": summary["unique_lesion_ids"],
                    "dry_run": True,
                },
                indent=2,
            )
        )
        return 0

    metadata_dir = args.root / "metadata"
    _write_json_atomic(metadata_dir / "isic_collection_records.json", records)
    _write_json_atomic(metadata_dir / "isic_collection_summary.json", summary)
    manifest_path = download_ham10000(records, args.root, urlopen)
    summary = _finalize_acquisition_summary(args.root, manifest_path, summary)
    print(
        json.dumps(
            {
                **summary,
                "manifest": str(manifest_path),
                "dry_run": False,
            },
            indent=2,
        )
    )
    return 0

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from common import IMG_ROOT as DEFAULT_PAD_IMG_ROOT
from common import META as DEFAULT_PAD_META
from common import build_image_index
from experiments.robustness.dataset import SourceImageRecord, generate_robustness_dataset
from experiments.robustness.transforms import PLANNED_MANIPULATIONS


def _normalize_label(label: str) -> str:
    cleaned = label.strip()
    return "SCC" if cleaned == "BOD" else cleaned


def _load_records_from_csv(
    csv_path: Path,
    image_root: Path,
    dataset_name: str,
    *,
    split_json: Path | None = None,
    split_partition: str | None = None,
    per_class: int | None = None,
    limit: int | None = None,
    seed: int = 20261128,
) -> list[SourceImageRecord]:
    allowed_patients: set[str] | None = None
    if split_json is not None:
        split_data = json.loads(split_json.read_text(encoding="utf-8"))
        if split_partition == "train":
            allowed_patients = set(split_data["train_patients"])
        elif split_partition == "test":
            allowed_patients = set(split_data["test_patients"])
        elif split_partition is not None:
            raise ValueError(f"unsupported split_partition: {split_partition}")

    image_index = build_image_index(str(image_root))
    all_records: list[SourceImageRecord] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            img_id = (row.get("img_id") or row.get("image_id") or "").strip()
            if not img_id:
                continue
            patient_id = (row.get("patient_id") or "").strip()
            if allowed_patients is not None and patient_id not in allowed_patients:
                continue
            label = _normalize_label(row.get("diagnostic") or row.get("ground_truth_label") or "")
            resolved = image_index.get(img_id)
            if resolved is None:
                candidate = image_root / img_id
                if candidate.is_file():
                    resolved = str(candidate)
            if resolved is None:
                continue
            all_records.append(
                SourceImageRecord(
                    image_id=Path(img_id).stem,
                    source_path=Path(resolved),
                    source_dataset=dataset_name,
                    ground_truth_label=label,
                    patient_id=patient_id,
                    lesion_id=(row.get("lesion_id") or "").strip(),
                )
            )

    if per_class is not None:
        by_class: dict[str, list[SourceImageRecord]] = defaultdict(list)
        for rec in all_records:
            by_class[rec.ground_truth_label].append(rec)
        rng = np.random.default_rng(seed)
        sampled: list[SourceImageRecord] = []
        for cls_name in sorted(by_class.keys()):
            cls_records = sorted(by_class[cls_name], key=lambda r: r.image_id)
            if len(cls_records) < per_class:
                raise ValueError(
                    f"class {cls_name!r} has only {len(cls_records)} records, fewer than per_class={per_class}"
                )
            indices = rng.choice(len(cls_records), size=per_class, replace=False)
            for idx in sorted(int(i) for i in indices):
                sampled.append(cls_records[idx])
        all_records = sampled

    if limit is not None:
        all_records = all_records[:limit]
    return all_records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robustness")
    subparsers = parser.add_subparsers(dest="command", required=True)
    gen = subparsers.add_parser("generate")
    gen.add_argument("--source-csv", type=Path, default=Path(DEFAULT_PAD_META))
    gen.add_argument("--image-root", type=Path, default=Path(DEFAULT_PAD_IMG_ROOT))
    gen.add_argument("--dataset-name", type=str, default="PAD-UFES-20")
    gen.add_argument("--split-json", type=Path, default=None)
    gen.add_argument("--split-partition", choices=("train", "test"), default=None)
    gen.add_argument("--per-class", type=int, default=None)
    gen.add_argument("--output-root", type=Path, default=Path("data/robustness"))
    gen.add_argument("--base-seed", type=int, default=20261128)
    gen.add_argument("--limit", type=int, default=None)
    gen.add_argument("--manipulations", nargs="+", default=list(PLANNED_MANIPULATIONS))

    ev = subparsers.add_parser("evaluate")
    ev.add_argument("--data-root", type=Path, default=Path("data/robustness"))
    ev.add_argument("--output-root", type=Path, default=Path("outputs/robustness"))
    ev.add_argument("--checkpoint", type=Path, default=Path("outputs/vit_final_v1.pt"))
    ev.add_argument("--batch-size", type=int, default=32)

    s5 = subparsers.add_parser("stage5")
    s5.add_argument("--data-root", type=Path, default=Path("data/robustness"))
    s5.add_argument("--output-root", type=Path, default=Path("outputs/robustness"))
    s5.add_argument("--checkpoint", type=Path, default=Path("outputs/vit_final_v1.pt"))
    s5.add_argument("--epochs", type=int, default=8)
    s5.add_argument("--per-class-subset", type=int, default=5)
    args = parser.parse_args(argv)

    if args.command == "stage5":
        from experiments.robustness.stage5 import run_stage5

        res = run_stage5(
            args.data_root,
            args.output_root,
            args.checkpoint,
            epochs=args.epochs,
            per_class_subset=args.per_class_subset,
        )
        print(json.dumps({"report": str(res["report"]), "detection": res["detection"]["metrics"]}, indent=2))
        return 0

    if args.command == "evaluate":
        from experiments.robustness.evaluate import evaluate_robustness

        outputs = evaluate_robustness(
            args.data_root,
            args.output_root,
            args.checkpoint,
            batch_size=args.batch_size,
        )
        print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
        return 0

    records = _load_records_from_csv(
        args.source_csv,
        args.image_root,
        args.dataset_name,
        split_json=args.split_json,
        split_partition=args.split_partition,
        per_class=args.per_class,
        limit=args.limit,
        seed=args.base_seed,
    )
    outputs = generate_robustness_dataset(
        records,
        args.output_root,
        base_seed=args.base_seed,
        manipulations=args.manipulations,
    )
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
    return 0

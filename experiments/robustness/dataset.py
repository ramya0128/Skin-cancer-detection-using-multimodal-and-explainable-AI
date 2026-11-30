from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from experiments.robustness.transforms import (
    DEFAULT_SEVERITY_SPECS,
    PLANNED_MANIPULATIONS,
    apply_manipulation,
)


@dataclass(frozen=True)
class SourceImageRecord:
    image_id: str
    source_path: Path
    source_dataset: str
    ground_truth_label: str
    patient_id: str = ""
    lesion_id: str = ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _derive_seed(base_seed: int, image_id: str, manipulation: str, severity: str) -> int:
    token = f"{base_seed}:{image_id}:{manipulation}:{severity}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _create_contact_sheet(
    original_img: Image.Image,
    tampered_img: Image.Image,
    mask_img: Image.Image | None,
    title: str,
    out_path: Path,
) -> None:
    thumb_size = (224, 224)
    orig_thumb = original_img.convert("RGB").resize(thumb_size, Image.Resampling.BILINEAR)
    tamp_thumb = tampered_img.convert("RGB").resize(thumb_size, Image.Resampling.BILINEAR)
    if mask_img is not None:
        mask_thumb = mask_img.convert("RGB").resize(thumb_size, Image.Resampling.NEAREST)
    else:
        mask_thumb = Image.new("RGB", thumb_size, (32, 32, 32))
        draw_m = ImageDraw.Draw(mask_thumb)
        draw_m.text((20, 102), "No mask (global)", fill=(200, 200, 200))

    header_h = 28
    canvas = Image.new("RGB", (thumb_size[0] * 3 + 16, thumb_size[1] + header_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title[:95], fill=(20, 20, 20))
    canvas.paste(orig_thumb, (0, header_h))
    canvas.paste(tamp_thumb, (thumb_size[0] + 8, header_h))
    canvas.paste(mask_thumb, (thumb_size[0] * 2 + 16, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def generate_robustness_dataset(
    records: Sequence[SourceImageRecord],
    output_root: Path,
    *,
    base_seed: int = 20261128,
    manipulations: Sequence[str] = PLANNED_MANIPULATIONS,
    severity_specs: dict[str, dict[str, dict[str, Any]]] = DEFAULT_SEVERITY_SPECS,
    max_visualizations_per_manipulation: int = 2,
) -> dict[str, Path]:
    if not records:
        raise ValueError("at least one source image record is required")
    for manip in manipulations:
        if manip not in PLANNED_MANIPULATIONS:
            raise ValueError(f"unsupported manipulation: {manip}")
        if manip not in severity_specs or not severity_specs[manip]:
            raise ValueError(f"missing severity specs for manipulation: {manip}")

    seen_ids: set[str] = set()
    for rec in records:
        if not rec.image_id.strip():
            raise ValueError("image_id must be non-empty")
        if rec.image_id in seen_ids:
            raise ValueError(f"duplicate source image_id: {rec.image_id}")
        seen_ids.add(rec.image_id)
        if not rec.source_path.is_file():
            raise FileNotFoundError(f"source image not found: {rec.source_path}")

    dirs = {
        name: output_root / name
        for name in ("original", "tampered", "masks", "metadata", "manifests", "visualizations")
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    originals_rows: list[dict[str, Any]] = []
    tampered_rows: list[dict[str, Any]] = []
    viz_counts: dict[str, int] = {m: 0 for m in manipulations}

    for rec in records:
        safe_id = Path(rec.image_id).name
        suffix = rec.source_path.suffix.lower() or ".png"
        dest_orig = dirs["original"] / f"{safe_id}{suffix}"
        if rec.source_path.resolve() == dest_orig.resolve():
            raise ValueError("source_path must not be inside output_root/original")
        shutil.copy2(rec.source_path, dest_orig)

        with Image.open(dest_orig) as im:
            rgb = im.convert("RGB")
            width, height = rgb.size

        orig_sha = _sha256_file(dest_orig)
        originals_rows.append(
            {
                "image_id": rec.image_id,
                "source_dataset": rec.source_dataset,
                "ground_truth_label": rec.ground_truth_label,
                "patient_id": rec.patient_id,
                "lesion_id": rec.lesion_id,
                "original_relpath": str(dest_orig.relative_to(output_root)).replace("\\", "/"),
                "original_sha256": orig_sha,
                "width": width,
                "height": height,
            }
        )

        for manip in manipulations:
            for severity, params in severity_specs[manip].items():
                seed = _derive_seed(base_seed, rec.image_id, manip, severity)
                result = apply_manipulation(rgb, manip, params, seed=seed)

                tampered_id = f"{safe_id}__{manip}__{severity}"
                tampered_path = dirs["tampered"] / manip / severity / f"{tampered_id}.png"
                tampered_path.parent.mkdir(parents=True, exist_ok=True)
                result.image.save(tampered_path, format="PNG")
                tampered_sha = _sha256_file(tampered_path)

                mask_relpath = ""
                mask_sha = ""
                mask_applicable = result.mask is not None
                if result.mask is not None:
                    mask_path = dirs["masks"] / manip / severity / f"{tampered_id}_mask.png"
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    result.mask.save(mask_path, format="PNG")
                    mask_relpath = str(mask_path.relative_to(output_root)).replace("\\", "/")
                    mask_sha = _sha256_file(mask_path)

                if viz_counts[manip] < max_visualizations_per_manipulation:
                    viz_path = dirs["visualizations"] / f"{tampered_id}_grid.png"
                    _create_contact_sheet(
                        rgb,
                        result.image,
                        result.mask,
                        f"{rec.image_id} | {manip} ({severity})",
                        viz_path,
                    )
                    viz_counts[manip] += 1

                tampered_rows.append(
                    {
                        "tampered_id": tampered_id,
                        "source_image_id": rec.image_id,
                        "source_dataset": rec.source_dataset,
                        "ground_truth_label": rec.ground_truth_label,
                        "manipulation": manip,
                        "severity": severity,
                        "scope": result.scope,
                        "category": result.category,
                        "parameters_json": json.dumps(result.parameters, sort_keys=True),
                        "seed": seed,
                        "tampered_relpath": str(tampered_path.relative_to(output_root)).replace("\\", "/"),
                        "tampered_sha256": tampered_sha,
                        "mask_applicable": mask_applicable,
                        "mask_relpath": mask_relpath,
                        "mask_sha256": mask_sha,
                        "original_sha256": orig_sha,
                    }
                )

    originals_manifest = dirs["manifests"] / "originals_manifest.csv"
    with originals_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(originals_rows[0].keys()))
        writer.writeheader()
        writer.writerows(originals_rows)

    tampered_manifest = dirs["manifests"] / "tampered_manifest.csv"
    with tampered_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tampered_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tampered_rows)

    config_path = dirs["metadata"] / "dataset_config.json"
    _write_json_atomic(
        config_path,
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "base_seed": base_seed,
            "manipulations": list(manipulations),
            "severity_specs": {m: severity_specs[m] for m in manipulations},
            "software_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
        },
    )

    summary_path = dirs["manifests"] / "manifest_summary.json"
    _write_json_atomic(
        summary_path,
        {
            "source_image_count": len(originals_rows),
            "tampered_image_count": len(tampered_rows),
            "originals_manifest_sha256": _sha256_file(originals_manifest),
            "tampered_manifest_sha256": _sha256_file(tampered_manifest),
            "config_sha256": _sha256_file(config_path),
        },
    )

    return {
        "originals_manifest": originals_manifest,
        "tampered_manifest": tampered_manifest,
        "dataset_config": config_path,
        "manifest_summary": summary_path,
    }


from __future__ import annotations

import csv
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


_METADATA_FIELDS = (
    "diagnosis_1",
    "diagnosis_2",
    "diagnosis_3",
    "patient_id",
    "lesion_id",
    "skin_tone",
)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as manifest_file:
        return list(csv.DictReader(manifest_file))


def _safe_image_path(image_root: Path, relative_path: str) -> Path:
    root = image_root.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"manifest image path escapes image root: {relative_path}") from error
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _difference_hash(image: Image.Image) -> int:
    pixels = image.convert("L").resize((9, 8)).tobytes()
    difference_hash = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            difference_hash = (difference_hash << 1) | int(left > right)
    return difference_hash


def _write_csv(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _near_duplicate_candidates(
    perceptual_hashes: dict[str, int],
    actual_checksums: dict[str, str],
    threshold: int = 4,
) -> list[dict[str, Any]]:
    widths = (13, 13, 13, 13, 12)
    shifts: list[tuple[int, int]] = []
    shift = 0
    for width in widths:
        shifts.append((shift, width))
        shift += width

    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    candidate_pairs: set[tuple[str, str]] = set()
    for image_id, value in perceptual_hashes.items():
        for band_index, (band_shift, band_width) in enumerate(shifts):
            mask = (1 << band_width) - 1
            bucket_key = (band_index, (value >> band_shift) & mask)
            for other_id in buckets[bucket_key]:
                candidate_pairs.add((other_id, image_id))
            buckets[bucket_key].append(image_id)

    candidates: list[dict[str, Any]] = []
    for first_id, second_id in sorted(candidate_pairs):
        if actual_checksums.get(first_id) == actual_checksums.get(second_id):
            continue
        distance = (
            perceptual_hashes[first_id] ^ perceptual_hashes[second_id]
        ).bit_count()
        if distance <= threshold:
            candidates.append(
                {
                    "image_id_1": first_id,
                    "image_id_2": second_id,
                    "hamming_distance": distance,
                    "candidate_only": True,
                }
            )
    return candidates


def audit_dataset(manifest_path: Path, image_root: Path) -> dict[str, Path]:
    manifest_path = Path(manifest_path)
    image_root = Path(image_root)
    manifest_rows = _read_manifest(manifest_path)
    audit_dir = manifest_path.parent.parent / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    image_quality: list[dict[str, Any]] = []
    invalid_images: list[dict[str, Any]] = []
    label_inconsistencies: list[dict[str, Any]] = []
    id_counts = Counter(row.get("image_id", "") for row in manifest_rows)
    actual_checksums: dict[str, str] = {}
    perceptual_hashes: dict[str, int] = {}
    unique_patients = {row["patient_id"] for row in manifest_rows if row.get("patient_id")}
    unique_lesions = {row["lesion_id"] for row in manifest_rows if row.get("lesion_id")}

    for row in manifest_rows:
        image_id = row.get("image_id", "")
        relative_path = row.get("relative_path", "")
        source_hash = ""
        actual_hash = ""
        actual_size: int | None = None
        width: int | None = None
        height: int | None = None
        image_format = ""
        decode_status = "ok"
        image_path: Path | None = None
        perceptual_hash: int | None = None

        try:
            image_path = _safe_image_path(image_root, relative_path)
            if not image_path.is_file():
                raise OSError("image file does not exist")
            actual_size = image_path.stat().st_size
            actual_hash = _sha256(image_path)
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                image_format = image.format or ""
                perceptual_hash = _difference_hash(image)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            decode_status = f"invalid: {error}"
            invalid_images.append(
                {
                    "image_id": image_id,
                    "relative_path": relative_path,
                    "error": str(error),
                }
            )

        source_hash = row.get("sha256", "")
        if actual_hash:
            actual_checksums[image_id] = actual_hash
        if perceptual_hash is not None:
            perceptual_hashes[image_id] = perceptual_hash
        advertised_size = row.get("source_advertised_byte_count", "")
        size_matches_source = (
            str(actual_size == int(advertised_size)).lower()
            if actual_size is not None and advertised_size.isdigit()
            else ""
        )
        checksum_matches = (
            str(actual_hash == source_hash).lower()
            if source_hash and actual_hash
            else ""
        )
        image_quality.append(
            {
                "image_id": image_id,
                "relative_path": relative_path,
                "decode_status": decode_status,
                "width": width if width is not None else "",
                "height": height if height is not None else "",
                "format": image_format,
                "actual_byte_count": actual_size if actual_size is not None else "",
                "source_advertised_byte_count": advertised_size,
                "size_matches_source_metadata": size_matches_source,
                "manifest_sha256": source_hash,
                "actual_sha256": actual_hash,
                "checksum_matches_manifest": checksum_matches,
            }
        )

        diagnosis_3 = row.get("diagnosis_3", "")
        ground_truth = row.get("ground_truth_label", "")
        if diagnosis_3 != ground_truth:
            label_inconsistencies.append(
                {
                    "image_id": image_id,
                    "field": "ground_truth_label",
                    "value": ground_truth,
                    "expected_from_diagnosis_3": diagnosis_3,
                    "reason": "ground_truth_label differs from raw diagnosis_3",
                }
            )

    checksum_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, checksum in actual_checksums.items():
        checksum_groups[checksum].append(image_id)
    exact_duplicates = [
        {
            "sha256": checksum,
            "image_id_1": first_id,
            "image_id_2": second_id,
        }
        for checksum, image_ids in checksum_groups.items()
        if len(image_ids) > 1
        for first_id, second_id in itertools.combinations(sorted(image_ids), 2)
    ]
    near_duplicates = _near_duplicate_candidates(perceptual_hashes, actual_checksums)

    class_counts = Counter(row.get("ground_truth_label", "") for row in manifest_rows)
    class_distribution = [
        {"label": label, "count": count}
        for label, count in sorted(class_counts.items())
    ]
    missingness = [
        {
            "field": field,
            "row_count": len(manifest_rows),
            "missing_count": sum(not row.get(field, "").strip() for row in manifest_rows),
        }
        for field in _METADATA_FIELDS
    ]
    skin_tone_counts = Counter(
        row.get("skin_tone", "").strip()
        for row in manifest_rows
        if row.get("skin_tone", "").strip()
    )
    skin_tone_distribution = [
        {"skin_tone": skin_tone, "count": count}
        for skin_tone, count in sorted(skin_tone_counts.items())
    ]

    summary = {
        "image_count": len(manifest_rows),
        "unique_image_count": len(id_counts),
        "duplicate_image_id_count": sum(count - 1 for count in id_counts.values() if count > 1),
        "unique_patient_count": len(unique_patients),
        "unique_lesion_count": len(unique_lesions),
        "invalid_image_count": len(invalid_images),
        "exact_duplicate_pair_count": len(exact_duplicates),
        "near_duplicate_candidate_pair_count": len(near_duplicates),
        "missing_patient_id_count": sum(not row.get("patient_id") for row in manifest_rows),
        "missing_lesion_id_count": sum(not row.get("lesion_id") for row in manifest_rows),
        "source_size_mismatch_count": sum(
            row["size_matches_source_metadata"] == "false" for row in image_quality
        ),
        "checksum_mismatch_count": sum(
            row["checksum_matches_manifest"] == "false" for row in image_quality
        ),
        "skin_tone_metadata_available": bool(skin_tone_counts),
        "raw_diagnosis_labels": len(
            {row.get("ground_truth_label", "") for row in manifest_rows}
        ),
    }

    files = {
        "summary": ("summary.csv", tuple(summary), [summary]),
        "class_distribution": (
            "class_distribution.csv",
            ("label", "count"),
            class_distribution,
        ),
        "metadata_missingness": (
            "metadata_missingness.csv",
            ("field", "row_count", "missing_count"),
            missingness,
        ),
        "skin_tone_distribution": (
            "skin_tone_distribution.csv",
            ("skin_tone", "count"),
            skin_tone_distribution,
        ),
        "image_quality": (
            "image_quality.csv",
            (
                "image_id",
                "relative_path",
                "decode_status",
                "width",
                "height",
                "format",
                "actual_byte_count",
                "source_advertised_byte_count",
                "size_matches_source_metadata",
                "manifest_sha256",
                "actual_sha256",
                "checksum_matches_manifest",
            ),
            image_quality,
        ),
        "invalid_images": (
            "invalid_images.csv",
            ("image_id", "relative_path", "error"),
            invalid_images,
        ),
        "exact_duplicates": (
            "exact_duplicates.csv",
            ("sha256", "image_id_1", "image_id_2"),
            exact_duplicates,
        ),
        "near_duplicate_candidates": (
            "near_duplicate_candidates.csv",
            ("image_id_1", "image_id_2", "hamming_distance", "candidate_only"),
            near_duplicates,
        ),
        "label_inconsistencies": (
            "label_inconsistencies.csv",
            ("image_id", "field", "value", "expected_from_diagnosis_3", "reason"),
            label_inconsistencies,
        ),
    }
    outputs: dict[str, Path] = {}
    for key, (filename, fields, rows) in files.items():
        output_path = audit_dir / filename
        _write_csv(output_path, fields, rows)
        outputs[key] = output_path
    return outputs


def compare_cross_dataset_duplicates(
    external_manifest_path: Path,
    external_dataset_root: Path,
    pad_metadata_path: Path,
    pad_image_root: Path,
    *,
    max_hamming_distance: int = 4,
) -> dict[str, Any]:
    if (
        isinstance(max_hamming_distance, bool)
        or not isinstance(max_hamming_distance, int)
        or not 0 <= max_hamming_distance <= 64
    ):
        raise ValueError("max_hamming_distance must be an integer from 0 to 64")
    external_dataset_root = Path(external_dataset_root)
    pad_image_root = Path(pad_image_root)
    external_rows = _read_manifest(Path(external_manifest_path))
    with Path(pad_metadata_path).open(encoding="utf-8-sig", newline="") as metadata_file:
        pad_rows = list(csv.DictReader(metadata_file))
    if not pad_rows or "img_id" not in pad_rows[0]:
        raise ValueError("PAD metadata must contain img_id values")

    pad_index: dict[str, Path] = {}
    for path in pad_image_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.name in pad_index:
            raise ValueError(f"duplicate PAD image filename is ambiguous: {path.name}")
        pad_index[path.name] = path

    checksum_by_id: dict[str, str] = {}
    hash_by_id: dict[str, int] = {}
    audited_ids: dict[str, set[str]] = {"HAM10000": set(), "PAD-UFES-20": set()}
    missing_pad_ids: list[dict[str, str]] = []
    for row in external_rows:
        image_id = row.get("image_id", "")
        image_path = _safe_image_path(
            external_dataset_root,
            row.get("relative_path", ""),
        )
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                perceptual_hash = _difference_hash(image)
            prefixed_id = f"HAM10000:{image_id}"
            checksum_by_id[prefixed_id] = _sha256(image_path)
            hash_by_id[prefixed_id] = perceptual_hash
            audited_ids["HAM10000"].add(image_id)
        except (OSError, UnidentifiedImageError, ValueError):
            continue

    pad_image_ids = [str(row.get("img_id", "")).strip() for row in pad_rows]
    if any(not image_id for image_id in pad_image_ids):
        raise ValueError("PAD metadata contains an empty img_id")
    if len(set(pad_image_ids)) != len(pad_image_ids):
        raise ValueError("PAD metadata contains duplicate img_id values")
    for image_id in pad_image_ids:
        image_path = pad_index.get(Path(image_id).name)
        if image_path is None:
            missing_pad_ids.append({"image_id": image_id, "reason": "image file not found"})
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                perceptual_hash = _difference_hash(image)
            prefixed_id = f"PAD-UFES-20:{image_id}"
            checksum_by_id[prefixed_id] = _sha256(image_path)
            hash_by_id[prefixed_id] = perceptual_hash
            audited_ids["PAD-UFES-20"].add(image_id)
        except (OSError, UnidentifiedImageError, ValueError):
            missing_pad_ids.append({"image_id": image_id, "reason": "unreadable image"})

    ham_checksums: dict[str, list[str]] = defaultdict(list)
    pad_checksums: dict[str, list[str]] = defaultdict(list)
    for prefixed_id, checksum in checksum_by_id.items():
        dataset, image_id = prefixed_id.split(":", 1)
        if dataset == "HAM10000":
            ham_checksums[checksum].append(image_id)
        else:
            pad_checksums[checksum].append(image_id)
    pairs: list[dict[str, Any]] = [
        {
            "duplicate_type": "exact",
            "image_id_1": f"HAM10000:{ham_id}",
            "image_id_2": f"PAD-UFES-20:{pad_id}",
            "sha256": checksum,
            "hamming_distance": "",
            "candidate_only": "false",
        }
        for checksum, ham_ids in ham_checksums.items()
        for ham_id in ham_ids
        for pad_id in pad_checksums.get(checksum, [])
    ]
    for candidate in _near_duplicate_candidates(
        hash_by_id,
        checksum_by_id,
        threshold=max_hamming_distance,
    ):
        first_dataset = candidate["image_id_1"].split(":", 1)[0]
        second_dataset = candidate["image_id_2"].split(":", 1)[0]
        if first_dataset == second_dataset:
            continue
        pairs.append(
            {
                "duplicate_type": "near_candidate",
                "image_id_1": candidate["image_id_1"],
                "image_id_2": candidate["image_id_2"],
                "sha256": "",
                "hamming_distance": candidate["hamming_distance"],
                "candidate_only": "true",
            }
        )

    audit_dir = external_dataset_root / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = audit_dir / "cross_dataset_duplicates.csv"
    _write_csv(
        pairs_path,
        (
            "duplicate_type",
            "image_id_1",
            "image_id_2",
            "sha256",
            "hamming_distance",
            "candidate_only",
        ),
        pairs,
    )
    missing_path = audit_dir / "pad_image_coverage.csv"
    _write_csv(missing_path, ("image_id", "reason"), missing_pad_ids)
    return {
        "pairs": pairs_path,
        "pad_image_coverage": missing_path,
        "ham_images_audited": len(audited_ids["HAM10000"]),
        "pad_images_audited": len(audited_ids["PAD-UFES-20"]),
        "pad_images_missing_or_unreadable": len(missing_pad_ids),
        "exact_duplicate_pairs": sum(
            row["duplicate_type"] == "exact" for row in pairs
        ),
        "near_duplicate_candidate_pairs": sum(
            row["duplicate_type"] == "near_candidate" for row in pairs
        ),
        "comparison_available": True,
        "near_duplicate_hamming_distance_max": max_hamming_distance,
    }

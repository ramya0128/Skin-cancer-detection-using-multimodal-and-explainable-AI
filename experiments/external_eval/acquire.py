from __future__ import annotations

import csv
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request
from typing import Any, Callable

from PIL import Image, UnidentifiedImageError


_ALLOWED_IMAGE_HOSTS = {
    "isic-archive.s3.amazonaws.com",
    "isic-archive.s3.us-east-1.amazonaws.com",
}
_IMAGE_ID_PATTERN = re.compile(r"ISIC_[A-Za-z0-9]+\Z")
_CONTENT_RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)\Z")
_MANIFEST_FIELDS = (
    "image_id",
    "relative_path",
    "ground_truth_label",
    "diagnosis_1",
    "diagnosis_2",
    "diagnosis_3",
    "patient_id",
    "lesion_id",
    "sha256",
    "width",
    "height",
    "format",
    "byte_count",
    "source_advertised_byte_count",
    "size_matches_source_metadata",
    "source_url",
    "dataset_source",
    "license",
    "attribution",
    "downloaded_at_utc",
)


def _validate_record(record: Any) -> tuple[str, str, int]:
    if not isinstance(record, dict):
        raise ValueError("ISIC image record must be an object")
    image_id = record.get("isic_id")
    if not isinstance(image_id, str) or not _IMAGE_ID_PATTERN.fullmatch(image_id):
        raise ValueError("unsafe ISIC ID for an image filename")
    if record.get("public") is not True:
        raise ValueError(f"{image_id} is not publicly downloadable")
    for field in ("copyright_license", "attribution"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{image_id} has invalid {field}")

    files = record.get("files")
    full_image = files.get("full") if isinstance(files, dict) else None
    if not isinstance(full_image, dict):
        raise ValueError(f"{image_id} has no full image file")
    image_url = full_image.get("url")
    parsed_url = urlsplit(image_url) if isinstance(image_url, str) else None
    if (
        parsed_url is None
        or parsed_url.scheme != "https"
        or parsed_url.hostname not in _ALLOWED_IMAGE_HOSTS
        or not parsed_url.path.startswith("/images/")
    ):
        raise ValueError(f"{image_id} has a non-official image URL")
    advertised_size = full_image.get("size")
    if (
        isinstance(advertised_size, bool)
        or not isinstance(advertised_size, int)
        or advertised_size <= 0
    ):
        raise ValueError(f"{image_id} has an invalid advertised byte count")
    suffix = Path(parsed_url.path).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"{image_id} has an unsupported image filename extension")
    return image_id, image_url, advertised_size


def _verify_image(path: Path, image_id: str) -> tuple[int, int, str]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ValueError(f"{image_id} has an unreadable image payload") from error
    if width <= 0 or height <= 0 or not image_format:
        raise ValueError(f"{image_id} has invalid image dimensions or format")
    return width, height, image_format


def _download_image(
    record: dict[str, Any],
    original_dir: Path,
    opener: Callable[[Request], Any],
    downloaded_at_utc: str,
) -> dict[str, str]:
    image_id, image_url, advertised_size = _validate_record(record)
    suffix = Path(urlsplit(image_url).path).suffix.lower()
    target_path = original_dir / f"{image_id}{suffix}"
    partial_path = target_path.with_name(target_path.name + ".part")

    if target_path.exists():
        width, height, image_format = _verify_image(target_path, image_id)
    else:
        offset = partial_path.stat().st_size if partial_path.exists() else 0
        request = Request(
            image_url,
            headers={
                "User-Agent": "SkinCancerResearchExternalEval/1.0",
                **({"Range": f"bytes={offset}-"} if offset else {}),
            },
        )
        promoted_existing_partial = False
        try:
            response_context = opener(request)
        except HTTPError as error:
            if error.code != 416:
                raise
            head_request = Request(
                image_url,
                method="HEAD",
                headers={"User-Agent": "SkinCancerResearchExternalEval/1.0"},
            )
            with opener(head_request) as head_response:
                head_status = (
                    head_response.status
                    if head_response.status is not None
                    else head_response.getcode()
                )
                head_content_length = head_response.headers.get("Content-Length")
                if head_status != 200 or head_content_length is None:
                    raise ValueError(f"{image_id} could not verify completed partial size")
                try:
                    source_size = int(head_content_length)
                except (TypeError, ValueError) as head_error:
                    raise ValueError(f"{image_id} has an invalid HEAD Content-Length") from head_error
            actual_size = partial_path.stat().st_size if partial_path.exists() else 0
            if actual_size != source_size:
                raise ValueError(f"{image_id} received an inconsistent range response") from error
            width, height, image_format = _verify_image(partial_path, image_id)
            os.replace(partial_path, target_path)
            promoted_existing_partial = True

        if not promoted_existing_partial:
            with response_context as response:
                status = response.status if response.status is not None else response.getcode()
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        expected_response_bytes = int(content_length)
                    except (TypeError, ValueError) as error:
                        raise ValueError(f"{image_id} has an invalid Content-Length") from error
                    if expected_response_bytes < 0:
                        raise ValueError(f"{image_id} has an invalid Content-Length")
                else:
                    expected_response_bytes = None

                if status == 206:
                    match = _CONTENT_RANGE_PATTERN.fullmatch(
                        response.headers.get("Content-Range") or ""
                    )
                    if offset == 0 or match is None:
                        raise ValueError(f"{image_id} received an invalid partial response")
                    start, end, total = map(int, match.groups())
                    if (
                        start != offset
                        or end < start
                        or end >= total
                        or (
                            expected_response_bytes is not None
                            and expected_response_bytes != end - start + 1
                        )
                    ):
                        raise ValueError(f"{image_id} received an inconsistent Content-Range")
                    mode = "ab"
                    expected_total_bytes = total
                elif status == 200:
                    mode = "wb"
                    expected_total_bytes = expected_response_bytes
                else:
                    raise OSError(f"{image_id} download returned HTTP status {status}")
                with partial_path.open(mode) as destination:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        destination.write(chunk)

            actual_size = partial_path.stat().st_size
            if expected_total_bytes is not None and actual_size != expected_total_bytes:
                raise ValueError(
                    f"{image_id} downloaded byte count {actual_size} "
                    f"does not match HTTP response size {expected_total_bytes}"
                )
            width, height, image_format = _verify_image(partial_path, image_id)
            os.replace(partial_path, target_path)

    digest = hashlib.sha256()
    with target_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)

    metadata = record.get("metadata")
    clinical = metadata.get("clinical") if isinstance(metadata, dict) else None
    clinical = clinical if isinstance(clinical, dict) else {}
    return {
        "image_id": image_id,
        "relative_path": target_path.relative_to(original_dir.parent).as_posix(),
        "ground_truth_label": str(clinical.get("diagnosis_3") or ""),
        "diagnosis_1": str(clinical.get("diagnosis_1") or ""),
        "diagnosis_2": str(clinical.get("diagnosis_2") or ""),
        "diagnosis_3": str(clinical.get("diagnosis_3") or ""),
        "patient_id": str(clinical.get("patient_id") or ""),
        "lesion_id": str(clinical.get("lesion_id") or ""),
        "sha256": digest.hexdigest(),
        "width": str(width),
        "height": str(height),
        "format": image_format,
        "byte_count": str(target_path.stat().st_size),
        "source_advertised_byte_count": str(advertised_size),
        "size_matches_source_metadata": str(
            target_path.stat().st_size == advertised_size
        ).lower(),
        "source_url": image_url,
        "dataset_source": "ISIC collection 212",
        "license": record["copyright_license"],
        "attribution": record["attribution"],
        "downloaded_at_utc": downloaded_at_utc,
    }


def download_ham10000(
    records: list[dict[str, Any]],
    root: Path,
    opener: Callable[[Request], Any],
) -> Path:
    if not callable(opener):
        raise TypeError("opener must be callable")
    records = list(records)
    seen_ids: set[str] = set()
    for record in records:
        image_id, _, _ = _validate_record(record)
        if image_id in seen_ids:
            raise ValueError(f"duplicate ISIC ID in acquisition records: {image_id}")
        seen_ids.add(image_id)

    root = Path(root)
    original_dir = root / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    downloaded_at_utc = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(records)))) as executor:
        manifest_rows = list(
            executor.map(
                lambda record: _download_image(
                    record, original_dir, opener, downloaded_at_utc
                ),
                records,
            )
        )

    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "ham10000_manifest.csv"
    temporary_path = manifest_path.with_name(manifest_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)
    os.replace(temporary_path, manifest_path)
    return manifest_path

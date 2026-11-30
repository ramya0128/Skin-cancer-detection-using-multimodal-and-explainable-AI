from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit


_API_ROOT = "https://api.isic-archive.com"
_SEARCH_PATH = "/api/v2/images/search/"
_COLLECTION_ID = "212"


def _validate_search_url(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "api.isic-archive.com"
        or parsed.path != _SEARCH_PATH
    ):
        raise ValueError("next link must remain on the official ISIC API search endpoint")
    if parse_qs(parsed.query).get("collections") != [_COLLECTION_ID]:
        raise ValueError("next link must retain the HAM10000 collection filter")


def _validate_image_record(record: Any) -> None:
    if not isinstance(record, dict):
        raise ValueError("ISIC image record must be an object")
    if record.get("public") is not True:
        raise ValueError("HAM10000 image record must be public")
    for field in ("isic_id", "copyright_license", "attribution"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"ISIC image record has invalid {field}")

    files = record.get("files")
    full_image = files.get("full") if isinstance(files, dict) else None
    if not isinstance(full_image, dict):
        raise ValueError("ISIC image record has no full image file")
    if not isinstance(full_image.get("url"), str) or not full_image["url"].strip():
        raise ValueError("ISIC image record has no full image URL")
    size = full_image.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("ISIC image record has invalid full image size")
    if not isinstance(record.get("metadata"), dict):
        raise ValueError("ISIC image record has invalid metadata")


def list_ham10000_records(
    fetch_json: Callable[[str], dict[str, Any]],
    page_size: int = 100,
) -> list[dict[str, Any]]:
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if not callable(fetch_json):
        raise TypeError("fetch_json must be callable")

    initial_query = urlencode({"collections": _COLLECTION_ID, "limit": page_size})
    next_url: str | None = f"{_API_ROOT}{_SEARCH_PATH}?{initial_query}"
    expected_count: int | None = None
    visited_urls: set[str] = set()
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []

    while next_url is not None:
        next_url = urljoin(f"{_API_ROOT}{_SEARCH_PATH}", next_url)
        _validate_search_url(next_url)
        if next_url in visited_urls:
            raise ValueError("ISIC pagination cycle detected")
        visited_urls.add(next_url)

        page = fetch_json(next_url)
        if not isinstance(page, dict):
            raise ValueError("ISIC search response must be an object")
        page_count = page.get("count")
        if expected_count is None:
            if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 0:
                raise ValueError("first ISIC search page must include a non-negative count")
            expected_count = page_count
        elif page_count is not None and page_count != expected_count:
            raise ValueError("ISIC search count changed between pages")

        page_records = page.get("results")
        if not isinstance(page_records, list):
            raise ValueError("ISIC search results must be a list")
        for record in page_records:
            _validate_image_record(record)
            image_id = record["isic_id"]
            if image_id in seen_ids:
                raise ValueError(f"duplicate ISIC ID in paginated results: {image_id}")
            seen_ids.add(image_id)
            records.append(record)

        page_next = page.get("next")
        if page_next is not None and (not isinstance(page_next, str) or not page_next):
            raise ValueError("ISIC next page link must be a non-empty URL or null")
        next_url = page_next
        if next_url is not None:
            next_url = urljoin(f"{_API_ROOT}{_SEARCH_PATH}", next_url)
            _validate_search_url(next_url)

    if expected_count is None or len(records) != expected_count:
        raise ValueError(
            f"ISIC pagination returned {len(records)} records; "
            f"expected {expected_count} records"
        )
    return records

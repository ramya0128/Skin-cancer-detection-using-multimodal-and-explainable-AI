from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit


_ACCESS_STATES = {
    "available_without_registration",
    "registration_required",
    "blocked",
}
_OFFICIAL_HOSTS = {
    "ddi-dataset.github.io",
    "aimi.stanford.edu",
    "stanford.redivis.com",
    "stanfordaimi.azurewebsites.net",
}


def assess_ddi_access(
    official_pages: Sequence[str],
    observed_access: str,
) -> dict[str, Any]:
    if observed_access not in _ACCESS_STATES:
        raise ValueError(f"unrecognized observed_access state: {observed_access}")
    pages = list(official_pages)
    if not pages:
        raise ValueError("official_pages must include at least one source")
    for page in pages:
        parsed = urlsplit(page)
        if parsed.scheme != "https" or parsed.hostname not in _OFFICIAL_HOSTS:
            raise ValueError(f"non-official DDI source URL: {page}")

    return {
        "dataset": "DDI - Diverse Dermatology Images",
        "status": observed_access,
        "assessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_pages": pages,
        "access_portal": "https://stanford.redivis.com/datasets/3r16-5mby7gfer",
        "image_count": 656,
        "unique_patient_count": 570,
        "skin_tone_counts": {
            "FST I-II": 208,
            "FST III-IV": 241,
            "FST V-VI": 207,
        },
        "download_permitted": observed_access == "available_without_registration",
        "images_acquired": False,
        "access_requires_individual_registration": observed_access
        == "registration_required",
        "research_use_terms": {
            "noncommercial_personal_research_only": True,
            "redistribution_or_publication_of_images_prohibited_without_permission": True,
            "individual_registration_required_for_each_user": True,
            "reidentification_prohibited": True,
            "derived_evaluation_outputs_require_terms_review": True,
        },
        "restriction_note": (
            "The official access portal requires individual registration and acceptance "
            "of the Stanford research-use agreement. No registration was submitted, no "
            "download link was accessed, and no data or credentials were used."
            if observed_access == "registration_required"
            else ""
        ),
    }


def write_ddi_access_status(
    path: Path,
    official_pages: Sequence[str],
    observed_access: str,
) -> dict[str, Any]:
    status = assess_ddi_access(official_pages, observed_access)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(status, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    temporary_path.replace(path)
    return status

from __future__ import annotations

from collections.abc import Sequence


_HAM_TO_PAD_CLASSES = {
    "basal cell carcinoma": ("BCC", "Exact diagnosis-name match."),
    "melanoma, nos": ("MEL", "Exact melanoma diagnosis; PAD class is melanoma."),
    "nevus": ("NEV", "Exact diagnosis-name match."),
}
_MAPPING_VERSION = "ham10000-padufes-v1"


def build_label_mapping(
    source_labels: Sequence[str],
    target_classes: Sequence[str],
) -> list[dict[str, str]]:
    if not target_classes or any(
        not isinstance(target_class, str) or not target_class.strip()
        for target_class in target_classes
    ):
        raise ValueError("target_classes must contain non-empty class names")
    if len(set(target_classes)) != len(target_classes):
        raise ValueError("target_classes must be unique")
    if any(not isinstance(source_label, str) for source_label in source_labels):
        raise TypeError("source_labels must contain strings")

    mappings: list[dict[str, str]] = []
    for source_label in sorted(set(source_labels)):
        normalized_label = " ".join(source_label.split()).casefold()
        candidate = _HAM_TO_PAD_CLASSES.get(normalized_label)
        if candidate is None:
            target_class = ""
            decision = "unmapped"
            rationale = (
                "No unambiguous exact diagnosis match is authorized by the "
                "external-evaluation protocol."
            )
        else:
            candidate_class, rationale = candidate
            if candidate_class in target_classes:
                target_class = candidate_class
                decision = "mapped"
            else:
                target_class = ""
                decision = "unmapped"
                rationale = (
                    f"Diagnosis can map to {candidate_class}, but that class is "
                    "absent from the model outputs."
                )
        mappings.append(
            {
                "mapping_version": _MAPPING_VERSION,
                "source_label": source_label,
                "target_class": target_class,
                "decision": decision,
                "rationale": rationale,
            }
        )
    return mappings

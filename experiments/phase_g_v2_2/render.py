from __future__ import annotations

from experiments.phase_g.generate import SyntheticPatient, render_patient
from experiments.phase_g_v2_2.generator import make_conflicting_condition_assignments
import numpy as np


def make_conflicting_split_assignments(
    patient_ids: list[str],
    *,
    master_seed: int,
) -> dict[str, str]:
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ValueError("master_seed must be an integer")
    if master_seed < 0 or master_seed > 2**32 - 1:
        raise ValueError("master_seed must lie in the supported uint32 range")
    return make_conflicting_condition_assignments(
        list(patient_ids),
        np.random.default_rng(master_seed),
    )


def render_conflicting_patient(
    patient_id: str,
    label: int,
    partition: str,
    config: dict,
    orientation: str,
) -> SyntheticPatient:
    if orientation not in {"image_correct", "clinical_correct", "none"}:
        raise ValueError(f"invalid conflicting orientation: {orientation}")
    if partition == "test":
        raise ValueError("test rendering is forbidden by the v2.2 condition generator")
    if config.get("pilot_condition") != "conflicting":
        raise ValueError("conflicting rendering requires the conflicting condition config")
    return render_patient(
        patient_id,
        label,
        partition,
        config,
        conflict_orientation=orientation,
    )

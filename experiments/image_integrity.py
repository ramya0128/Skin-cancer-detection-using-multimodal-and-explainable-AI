from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
import torch

from experiments.robustness.transforms import apply_manipulation


SUPPORTED_PERTURBATIONS = {
    "blur",
    "noise",
    "brightness",
    "contrast",
    "color_shift",
    "crop",
    "occlusion",
    "patch_replacement",
    "compression",
}

_PERTURBATION_TO_MANIPULATION = {
    "blur": "gaussian_blur",
    "noise": "gaussian_noise",
    "brightness": "brightness",
    "contrast": "contrast",
    "color_shift": "color_saturation",
    "crop": "crop",
    "occlusion": "occlusion",
    "patch_replacement": "occlusion",
    "compression": "jpeg_compression",
}


def _tensor_chw_to_pil(chw: torch.Tensor) -> Image.Image:
    if chw.shape[0] != 3:
        raise ValueError("image must have 3 channels (RGB)")
    arr = chw.permute(1, 2, 0).detach().cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


def _pil_to_tensor_chw(pil_img: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)


def apply_classifier_perturbation(
    image: torch.Tensor,
    perturbation: str,
    parameters: dict[str, Any],
    *,
    seed: int,
) -> torch.Tensor:
    if perturbation not in SUPPORTED_PERTURBATIONS:
        raise ValueError(f"unknown perturbation: {perturbation}")
    if image.dtype != torch.uint8:
        raise TypeError("classifier perturbations require uint8 NCHW or CHW images")
    if image.ndim not in {3, 4}:
        raise ValueError("image must be CHW or NCHW")

    if perturbation == "brightness":
        factor = parameters.get("factor")
        if isinstance(factor, bool) or not isinstance(factor, (float, int)):
            raise ValueError("brightness factor must be a positive finite number")
        factor = float(factor)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("brightness factor must be a positive finite number")
        del seed
        raw = image.to(torch.float32).mul(factor).clamp(0.0, 255.0)
        return raw.round().clamp(0, 255).to(torch.uint8)

    manipulation = _PERTURBATION_TO_MANIPULATION[perturbation]
    params = dict(parameters)
    if perturbation == "patch_replacement":
        params.setdefault("fill_mode", "patch")

    is_batch = image.ndim == 4
    batch = image if is_batch else image.unsqueeze(0)
    outputs = []
    for idx in range(batch.shape[0]):
        pil_img = _tensor_chw_to_pil(batch[idx])
        res = apply_manipulation(pil_img, manipulation, params, seed=seed + idx)
        outputs.append(_pil_to_tensor_chw(res.image))
    stacked = torch.stack(outputs, dim=0)
    return stacked if is_batch else stacked.squeeze(0)


def paired_before_after(
    before_probabilities: np.ndarray,
    after_probabilities: np.ndarray,
) -> dict[str, np.ndarray]:
    before = np.asarray(before_probabilities, dtype=np.float64)
    after = np.asarray(after_probabilities, dtype=np.float64)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("before/after probability matrices must align")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("before/after probabilities must be finite")
    return {
        "predicted_before": before.argmax(axis=1),
        "predicted_after": after.argmax(axis=1),
        "confidence_delta": after - before,
        "confidence_l1": np.abs(after - before).sum(axis=1),
    }


def validate_robustness_record(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("robustness record must be a mapping")
    if record.get("task") != "classifier_robustness":
        raise ValueError("task must be classifier_robustness")
    if record.get("detector_present") is not False:
        raise ValueError("detector_present must be false for this robustness-only record")
    return record

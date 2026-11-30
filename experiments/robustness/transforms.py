from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


PLANNED_MANIPULATIONS = (
    "brightness",
    "contrast",
    "gaussian_blur",
    "gaussian_noise",
    "salt_and_pepper",
    "jpeg_compression",
    "crop",
    "rotation",
    "occlusion",
    "color_saturation",
)

LOCALIZED_MANIPULATIONS = frozenset({"occlusion"})

DEFAULT_SEVERITY_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "brightness": {
        "mild_increase": {"factor": 1.25},
        "severe_increase": {"factor": 1.60},
        "mild_decrease": {"factor": 0.78},
        "severe_decrease": {"factor": 0.50},
    },
    "contrast": {
        "mild_increase": {"factor": 1.30},
        "severe_increase": {"factor": 1.75},
        "mild_decrease": {"factor": 0.75},
        "severe_decrease": {"factor": 0.45},
    },
    "gaussian_blur": {
        "mild": {"radius": 1.2},
        "severe": {"radius": 3.0},
    },
    "gaussian_noise": {
        "mild": {"std": 10.0},
        "severe": {"std": 28.0},
    },
    "salt_and_pepper": {
        "mild": {"amount": 0.02},
        "severe": {"amount": 0.08},
    },
    "jpeg_compression": {
        "mild": {"quality": 55},
        "severe": {"quality": 18},
    },
    "crop": {
        "mild": {"scale": 0.85},
        "severe": {"scale": 0.60},
    },
    "rotation": {
        "mild": {"angle": 15.0},
        "severe": {"angle": 45.0},
    },
    "occlusion": {
        "mild": {"area_fraction": 0.10, "fill_mode": "constant"},
        "severe": {"area_fraction": 0.25, "fill_mode": "constant"},
    },
    "color_saturation": {
        "mild": {"saturation_factor": 1.35, "hue_shift": 0.03},
        "severe": {"saturation_factor": 1.85, "hue_shift": 0.08},
    },
}


@dataclass(frozen=True)
class ManipulationResult:
    image: Image.Image
    mask: Image.Image | None
    manipulation: str
    parameters: dict[str, Any]
    seed: int
    scope: str  # "global" or "localized"
    category: str  # "benign_corruption" or "localized_manipulation"


def _require_finite_float(value: Any, name: str, *, min_val: float | None = None, max_val: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return out


def _require_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return value


def _shift_hue(rgb_image: Image.Image, hue_shift: float) -> Image.Image:
    if abs(hue_shift) < 1e-12:
        return rgb_image
    hsv = np.asarray(rgb_image.convert("HSV"), dtype=np.int16)
    delta = int(round(hue_shift * 255.0))
    hsv[..., 0] = (hsv[..., 0] + delta) % 256
    return Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")


def apply_manipulation(
    image: Image.Image,
    manipulation: str,
    parameters: dict[str, Any],
    *,
    seed: int,
) -> ManipulationResult:
    if manipulation not in PLANNED_MANIPULATIONS:
        raise ValueError(f"unknown manipulation: {manipulation}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")

    rgb = image.convert("RGB")
    width, height = rgb.size
    rng = np.random.default_rng(seed)
    params_copy = dict(parameters)
    mask: Image.Image | None = None
    scope = "global"
    category = "benign_corruption"

    if manipulation == "brightness":
        factor = _require_finite_float(params_copy.get("factor"), "factor", strictly_positive=True)
        out = ImageEnhance.Brightness(rgb).enhance(factor)
    elif manipulation == "contrast":
        factor = _require_finite_float(params_copy.get("factor"), "factor", strictly_positive=True)
        out = ImageEnhance.Contrast(rgb).enhance(factor)
    elif manipulation == "gaussian_blur":
        radius = _require_finite_float(params_copy.get("radius"), "radius", min_val=0.0)
        out = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
    elif manipulation == "gaussian_noise":
        std = _require_finite_float(params_copy.get("std"), "std", min_val=0.0)
        arr = np.asarray(rgb, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=std, size=arr.shape).astype(np.float32)
        noisy = np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8)
        out = Image.fromarray(noisy, mode="RGB")
    elif manipulation == "salt_and_pepper":
        amount = _require_finite_float(params_copy.get("amount"), "amount", min_val=0.0, max_val=1.0)
        arr = np.asarray(rgb, dtype=np.uint8).copy()
        probs = rng.random((height, width))
        salt_mask = probs < (amount / 2.0)
        pepper_mask = (probs >= (amount / 2.0)) & (probs < amount)
        arr[salt_mask] = 255
        arr[pepper_mask] = 0
        out = Image.fromarray(arr, mode="RGB")
    elif manipulation == "jpeg_compression":
        quality = _require_int(params_copy.get("quality"), "quality", min_val=1, max_val=95)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    elif manipulation == "crop":
        scale = _require_finite_float(params_copy.get("scale"), "scale", strictly_positive=True, max_val=1.0)
        crop_w = max(1, int(round(width * scale)))
        crop_h = max(1, int(round(height * scale)))
        max_x = max(0, width - crop_w)
        max_y = max(0, height - crop_h)
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        cropped = rgb.crop((x0, y0, x0 + crop_w, y0 + crop_h))
        out = cropped.resize((width, height), resample=Image.Resampling.BILINEAR)
    elif manipulation == "rotation":
        angle = _require_finite_float(params_copy.get("angle"), "angle", min_val=-360.0, max_val=360.0)
        out = rgb.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0))
    elif manipulation == "occlusion":
        area_fraction = _require_finite_float(
            params_copy.get("area_fraction"), "area_fraction", strictly_positive=True, max_val=0.95
        )
        fill_mode = params_copy.get("fill_mode", "constant")
        if fill_mode not in {"constant", "blur", "patch"}:
            raise ValueError("fill_mode must be 'constant', 'blur', or 'patch'")
        side_scale = float(np.sqrt(area_fraction))
        box_w = max(1, min(width, int(round(width * side_scale))))
        box_h = max(1, min(height, int(round(height * side_scale))))
        x0 = int(rng.integers(0, max(1, width - box_w + 1)))
        y0 = int(rng.integers(0, max(1, height - box_h + 1)))
        x1 = x0 + box_w
        y1 = y0 + box_h

        arr = np.asarray(rgb, dtype=np.uint8).copy()
        if fill_mode == "constant":
            fill_value = params_copy.get("fill_value", 0)
            fill_int = _require_int(fill_value, "fill_value", min_val=0, max_val=255)
            arr[y0:y1, x0:x1] = fill_int
        elif fill_mode == "blur":
            blurred = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=8.0)), dtype=np.uint8)
            arr[y0:y1, x0:x1] = blurred[y0:y1, x0:x1]
        else:  # patch replacement from another region in the same image
            src_x0 = int(rng.integers(0, max(1, width - box_w + 1)))
            src_y0 = int(rng.integers(0, max(1, height - box_h + 1)))
            arr[y0:y1, x0:x1] = np.asarray(rgb, dtype=np.uint8)[
                src_y0 : src_y0 + box_h, src_x0 : src_x0 + box_w
            ]

        mask_arr = np.zeros((height, width), dtype=np.uint8)
        mask_arr[y0:y1, x0:x1] = 255
        out = Image.fromarray(arr, mode="RGB")
        mask = Image.fromarray(mask_arr, mode="L")
        scope = "localized"
        category = "localized_manipulation"
    elif manipulation == "color_saturation":
        sat_factor = _require_finite_float(
            params_copy.get("saturation_factor", 1.0), "saturation_factor", min_val=0.0
        )
        hue_shift = _require_finite_float(
            params_copy.get("hue_shift", 0.0), "hue_shift", min_val=-0.5, max_val=0.5
        )
        saturated = ImageEnhance.Color(rgb).enhance(sat_factor)
        out = _shift_hue(saturated, hue_shift)
    else:  # pragma: no cover
        raise ValueError(f"unknown manipulation: {manipulation}")

    return ManipulationResult(
        image=out,
        mask=mask,
        manipulation=manipulation,
        parameters=params_copy,
        seed=seed,
        scope=scope,
        category=category,
    )


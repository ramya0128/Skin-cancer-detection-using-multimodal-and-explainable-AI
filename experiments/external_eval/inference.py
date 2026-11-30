from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from experiments.phase_f.image_eval import _load_model, _normalized_model_inputs
from experiments.phase_f.io import EXPECTED_CLASSES, sha256_file


_CONFIG_PATH = Path(__file__).parent / "config" / "ham10000.json"
_IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


def verify_model_contract(
    checkpoint: Path,
    expected_sha256: str,
    class_order: Sequence[str],
) -> None:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ViT checkpoint does not exist: {checkpoint}")
    if len(class_order) != len(EXPECTED_CLASSES):
        raise ValueError("class order must contain the six frozen model classes")
    if tuple(class_order) != tuple(EXPECTED_CLASSES):
        raise ValueError("class order differs from the frozen PAD-UFES-20 class order")
    actual_sha256 = sha256_file(checkpoint)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"ViT checkpoint SHA-256 mismatch: expected {expected_sha256}, "
            f"received {actual_sha256}"
        )

    class_order_path = checkpoint.parent / "fusion_v1.json"
    with class_order_path.open(encoding="utf-8") as class_file:
        saved = json.load(class_file)
    saved_classes = saved.get("classes") if isinstance(saved, dict) else None
    if saved_classes != list(class_order):
        raise ValueError("saved fusion_v1.json class order does not match the model")


def _raw_rgb_tensor(image_path: Path, image_id: str) -> torch.Tensor:
    try:
        with Image.open(image_path) as source:
            source.load()
            image = source.convert("RGB")
            return _IMAGE_TRANSFORM(image)
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ValueError(f"{image_id} is not a readable image: {image_path}") from error


def _validate_probabilities(probabilities: torch.Tensor, row_count: int) -> None:
    if probabilities.shape != (row_count, len(EXPECTED_CLASSES)):
        raise ValueError("model must return six finite class probabilities per image")
    if (
        not torch.isfinite(probabilities).all()
        or torch.any(probabilities < 0)
        or torch.any(probabilities > 1)
        or not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(row_count, device=probabilities.device),
            atol=1e-6,
            rtol=0.0,
        )
    ):
        raise ValueError("model must return six finite class probabilities per image")


def predict_external_images(
    manifest: pd.DataFrame,
    checkpoint: Path,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    required_columns = {"image_id", "image_path"}
    if not required_columns.issubset(manifest.columns):
        raise ValueError("manifest must contain image_id and resolved image_path columns")
    image_ids = manifest["image_id"].astype(str)
    if image_ids.empty or image_ids.str.strip().eq("").any() or image_ids.duplicated().any():
        raise ValueError("manifest image IDs must be non-empty and unique")

    with _CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    class_order = tuple(config["class_order"])
    verify_model_contract(
        checkpoint,
        config["checkpoint_sha256"],
        class_order,
    )
    model = _load_model(Path(checkpoint), len(class_order), device).eval()

    output_rows: list[dict[str, object]] = []
    records = manifest.to_dict(orient="records")
    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        raw_images = torch.stack(
            [
                _raw_rgb_tensor(Path(record["image_path"]), str(record["image_id"]))
                for record in batch_records
            ]
        )
        normalized_images = _normalized_model_inputs(raw_images, device)
        with torch.inference_mode():
            logits = model(normalized_images)
            if logits.shape != (len(batch_records), len(class_order)):
                raise ValueError("ViT model must return six logits per image")
            probabilities = torch.softmax(logits, dim=1)
        _validate_probabilities(probabilities, len(batch_records))
        batch_probabilities = probabilities.cpu().numpy()
        predictions = batch_probabilities.argmax(axis=1)
        for record, row_probabilities, predicted_index in zip(
            batch_records, batch_probabilities, predictions
        ):
            output_rows.append(
                {
                    "image_id": str(record["image_id"]),
                    **{
                        f"p_{class_name}": float(probability)
                        for class_name, probability in zip(
                            class_order, row_probabilities
                        )
                    },
                    "argmax_index": int(predicted_index),
                    "argmax_class": class_order[int(predicted_index)],
                }
            )
    return pd.DataFrame(output_rows)

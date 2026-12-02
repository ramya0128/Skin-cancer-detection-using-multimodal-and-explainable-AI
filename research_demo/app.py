from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import META as PROJECT_METADATA_PATH
from data_utils import (
    classification_metrics,
    environment_report,
    load_npz_safely,
    verify_artifact_hash,
)
from research_demo.inference import (
    CasePrediction,
    CaseRuntime,
    ClinicalInputs,
    ClinicalPrediction,
    ClinicalRuntime,
    ImageOnlyPrediction,
    load_case_runtime,
    load_case_runtime_v2,
    load_clinical_runtime,
    predict_clinical,
    predict_image_only,
    predict_uploaded_case,
    predict_uploaded_case_v2,
    prepare_uploaded_image,
)


st.set_page_config(
    page_title="Skin Research Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUTPUTS = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / "cache"
DEFAULT_METADATA_PATH = Path(
    os.environ.get("SKIN_RESEARCH_METADATA", PROJECT_METADATA_PATH)
)
PHASE_G_CONFIG = PROJECT_ROOT / "experiments" / "phase_g_v2_2" / "config.json"
PILOT_REPORT = (
    OUTPUTS
    / "synthetic_phase_g_v1"
    / "pilot_balanced_085_085_v1"
    / "pilot_report.json"
)

REAL_ARTIFACTS = {
    "Frozen split": ("outputs/split_v1.json", "Real-data data"),
    "Base predictions": ("outputs/base_outputs_v1.npz", "Real-data models"),
    "Fusion predictions": ("outputs/fusion_v1.npz", "Real-data fusion"),
    "ViT checkpoint": ("outputs/vit_final_v1.pt", "Real-data models"),
    "XGBoost checkpoint": ("outputs/xgb_final_v1.joblib", "Real-data models"),
    "CWF modality Shapley v1": (
        "outputs/modality_shapley_v1.npz",
        "CWF explanation",
    ),
    "CWF modality Shapley v2": (
        "outputs/modality_shapley_v2.npz",
        "CWF explanation",
    ),
    "XGBoost TreeSHAP": ("outputs/treeshap_v1.npz", "XGBoost explanation"),
    "ViT image maps": ("outputs/image_explainers_v1.npz", "ViT explanation"),
    "Matched image cache": ("cache/images_uint8_224.pt", "Image gallery"),
    "Historical balanced pilot": (
        "outputs/synthetic_phase_g_v1/pilot_balanced_085_085_v1/pilot_report.json",
        "Synthetic Phase G v1",
    ),
    "Phase G v2.2 configuration": (
        "experiments/phase_g_v2_2/config.json",
        "Synthetic Phase G v2.2",
    ),
}


@st.cache_data(show_spinner=False)
def _cached_npz(path_string: str, modified_ns: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    del modified_ns
    return load_npz_safely(Path(path_string))


def load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required saved artifact is missing: {path}")
    return _cached_npz(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_json(path_string: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON artifact is missing: {path}")
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _clinical_runtime_signature() -> tuple[Path, tuple[tuple[str, int], ...]]:
    metadata_path = DEFAULT_METADATA_PATH
    artifact_paths = (
        metadata_path,
        OUTPUTS / "xgb_final_v1.joblib",
        OUTPUTS / "split_v1.json",
        OUTPUTS / "treeshap_v1.npz",
    )
    signature = []
    for path in artifact_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required clinical inference artifact is missing: {path}")
        signature.append((str(path.resolve()), path.stat().st_mtime_ns))
    return metadata_path, tuple(signature)


@st.cache_resource(show_spinner="Loading the saved XGBoost clinical model...")
def _cached_clinical_runtime(
    project_root: str,
    metadata_path: str,
    artifact_signature: tuple[tuple[str, int], ...],
) -> ClinicalRuntime:
    del artifact_signature
    return load_clinical_runtime(Path(project_root), Path(metadata_path))


def _case_runtime_signature() -> tuple[Path, tuple[tuple[str, int], ...]]:
    metadata_path = DEFAULT_METADATA_PATH
    artifact_paths = (
        metadata_path,
        OUTPUTS / "xgb_final_v1.joblib",
        OUTPUTS / "split_v1.json",
        OUTPUTS / "treeshap_v1.npz",
        OUTPUTS / "vit_final_v1.pt",
        OUTPUTS / "fusion_v1.json",
    )
    signature = []
    for path in artifact_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required upload inference artifact is missing: {path}")
        signature.append((str(path.resolve()), path.stat().st_mtime_ns))
    return metadata_path, tuple(signature)


@st.cache_resource(show_spinner="Loading the saved ViT and XGBoost checkpoints...")
def _cached_case_runtime(
    project_root: str,
    metadata_path: str,
    artifact_signature: tuple[tuple[str, int], ...],
) -> CaseRuntime:
    del artifact_signature
    return load_case_runtime(Path(project_root), Path(metadata_path))


@st.cache_resource(show_spinner=False)
def _cached_case_runtime_v2(
    project_root: str,
    metadata_path: str,
    artifact_signature: tuple[tuple[str, int], ...],
) -> CaseRuntime:
    del artifact_signature
    return load_case_runtime_v2(Path(project_root), Path(metadata_path))


def required_array(
    arrays: dict[str, np.ndarray], key: str, artifact_name: str
) -> np.ndarray:
    if key not in arrays:
        raise KeyError(f"{artifact_name} does not contain required array {key!r}")
    return arrays[key]


def load_real_bundle() -> dict[str, Any]:
    base, base_skipped = load_npz(OUTPUTS / "base_outputs_v1.npz")
    fusion, fusion_skipped = load_npz(OUTPUTS / "fusion_v1.npz")
    fusion_meta = load_json(
        str(OUTPUTS / "fusion_v1.json"),
        (OUTPUTS / "fusion_v1.json").stat().st_mtime_ns,
    )
    classes = required_array(fusion, "classes", "fusion_v1.npz")
    class_names = [str(value) for value in classes.tolist()]
    selected = str(fusion_meta.get("selected", "unspecified"))
    return {
        "base": base,
        "fusion": fusion,
        "base_skipped": base_skipped,
        "fusion_skipped": fusion_skipped,
        "classes": class_names,
        "selected_fusion": selected,
    }


def _partition_arrays(bundle: dict[str, Any], partition: str) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, str]]]:
    base = bundle["base"]
    fusion = bundle["fusion"]
    if partition == "OOF":
        labels_key = "y_train"
        keys = {
            "XGBoost clinical": ("oof_xgb", "base_outputs_v1.npz"),
            "ViT image": ("oof_vit", "base_outputs_v1.npz"),
            "CWF fusion": ("cwf_oof", "fusion_v1.npz"),
            "MFM fusion": ("mfm_oof", "fusion_v1.npz"),
        }
    else:
        labels_key = "y_test"
        keys = {
            "XGBoost clinical": ("test_xgb", "base_outputs_v1.npz"),
            "ViT image": ("test_vit", "base_outputs_v1.npz"),
            "CWF fusion": ("cwf_test", "fusion_v1.npz"),
            "MFM fusion": ("mfm_test", "fusion_v1.npz"),
        }

    labels = required_array(base, labels_key, "base_outputs_v1.npz")
    result: dict[str, tuple[np.ndarray, str]] = {}
    for model_name, (key, source) in keys.items():
        source_arrays = base if source == "base_outputs_v1.npz" else fusion
        result[model_name] = (
            required_array(source_arrays, key, source),
            f"{source}:{key}",
        )
    return labels, result


def _per_class_table(
    metrics: dict[str, Any], classes: list[str]
) -> pd.DataFrame:
    matrix = metrics["confusion_matrix"].astype(np.float64)
    true_positive = np.diag(matrix)
    predicted_count = matrix.sum(axis=0)
    support = matrix.sum(axis=1)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    return pd.DataFrame(
        {
            "Class": classes,
            "Support": support.astype(int),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }
    )


def _plot_confusion(
    matrix: np.ndarray, classes: list[str], title: str
) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(7.2, 5.6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted class",
        ylabel="True class",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{int(matrix[row, column])}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "#24324a",
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _plot_signed_bars(
    values: np.ndarray, labels: list[str], title: str
) -> plt.Figure:
    order = np.argsort(np.abs(values))
    fig, axis = plt.subplots(figsize=(8, 4.8))
    colors = ["#d46a5f" if value < 0 else "#378d83" for value in values[order]]
    axis.barh(np.asarray(labels)[order], values[order], color=colors)
    axis.axvline(0, color="#526174", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel("Saved contribution value")
    fig.tight_layout()
    return fig


def _display_provenance(path: str, key: str, detail: str) -> None:
    st.caption(f"Source: `{path}` · array: `{key}` · {detail}")


@st.cache_resource(show_spinner="Loading the saved test-image cache...")
def load_matched_test_images(
    cache_path: str,
    cache_modified_ns: int,
    split_path: str,
    split_modified_ns: int,
    explanation_path: str,
    explanation_modified_ns: int,
) -> np.ndarray:
    del cache_modified_ns, split_modified_ns, explanation_modified_ns
    import torch

    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or "te" not in cache:
        raise ValueError("The image cache does not contain a test tensor named 'te'.")
    images = cache["te"]
    if tuple(images.shape) != (461, 3, 224, 224) or images.dtype != torch.uint8:
        raise ValueError(f"Unexpected test-image cache shape or dtype: {images.shape}, {images.dtype}")

    split = load_json(split_path, Path(split_path).stat().st_mtime_ns)
    explanation, _ = load_npz(Path(explanation_path))
    row_keys = required_array(explanation, "test_row_keys", "image_explainers_v1.npz")
    split_keys = [str(value) for value in split["test_img_ids"]]
    if row_keys.tolist() != split_keys:
        raise ValueError("Image maps and test-image cache do not share the frozen row order.")
    return images.numpy()


def _section_header(kicker: str, title: str, subtitle: str) -> None:
    st.caption(kicker.upper())
    st.title(title)
    st.write(subtitle)


def render_overview() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">RESEARCH DEMONSTRATION · READ-ONLY</div>
          <h1>Skin-lesion Multimodal Explainability Lab</h1>
          <p>Two research tracks. Three explanation targets. One evidence-first view.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    try:
        bundle = load_real_bundle()
        train_rows = len(required_array(bundle["base"], "y_train", "base_outputs_v1.npz"))
        test_rows = len(required_array(bundle["base"], "y_test", "base_outputs_v1.npz"))
        class_count = len(bundle["classes"])
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"Could not load the frozen real-data summary: {exc}")
        train_rows = test_rows = class_count = None

    model_count = sum(
        (OUTPUTS / name).is_file()
        for name in ("vit_final_v1.pt", "xgb_final_v1.joblib")
    )
    explanation_count = sum(
        (OUTPUTS / name).is_file()
        for name in (
            "modality_shapley_v1.npz",
            "modality_shapley_v2.npz",
            "treeshap_v1.npz",
            "image_explainers_v1.npz",
        )
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Saved OOF rows", f"{train_rows:,}" if train_rows is not None else "N/A")
    metric_columns[1].metric("Frozen test rows", f"{test_rows:,}" if test_rows is not None else "N/A")
    metric_columns[2].metric("Classes", f"{class_count}" if class_count is not None else "N/A")
    metric_columns[3].metric("Frozen branch checkpoints", f"{model_count}/2")

    st.markdown("### Artifact integrity")
    manifest_path = PROJECT_ROOT / "artifact_manifest.json"
    manifest = load_json(
        str(manifest_path),
        manifest_path.stat().st_mtime_ns,
    ) if manifest_path.is_file() else None
    artifact_checks = []
    if manifest is not None:
        for record in manifest.get("output_files", []):
            expected = record.get("sha256")
            if not expected:
                continue
            relative_path = record.get("label", "")
            if relative_path.startswith("outputs\\"):
                relative_path = relative_path.replace("\\", "/")
            artifact_path = PROJECT_ROOT / relative_path
            if artifact_path.is_file():
                result = verify_artifact_hash(artifact_path, expected)
                artifact_checks.append(result["valid"])
    if artifact_checks:
        valid_count = sum(artifact_checks)
        st.caption(
            f"Manifest hash checks: {valid_count}/{len(artifact_checks)} "
            f"saved artifacts match their recorded SHA-256 values."
        )
        if valid_count != len(artifact_checks):
            st.warning("One or more saved artifacts differ from the manifest. Displayed results are not reauthorized.")
    else:
        st.caption("Manifest hash status unavailable.")

    st.markdown("## Two separate research tracks")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="track-card real">
              <div class="eyebrow">REAL DATA · PAD-UFES-20</div>
              <h3>Image + clinical classification</h3>
              <p>Smartphone clinical photographs paired with patient-level metadata.</p>
              <div class="flow">ViT image branch <span>+</span> XGBoost clinical branch <span>→</span> CWF fusion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.success(f"{explanation_count}/4 saved explanation artifacts are available.")
        st.caption("Frozen test metrics are descriptive/exploratory; this is not a clean confirmatory holdout.")
    with right:
        st.markdown(
            """
            <div class="track-card synthetic">
              <div class="eyebrow">CONTROLLED SYNTHETIC · PHASE G</div>
              <h3>Planted image and clinical cues</h3>
              <p>A historical balanced pilot is saved. The remaining v2.2 conditions are still blocked.</p>
              <div class="flow">Image cue <span>+</span> clinical cue <span>→</span> model behavior</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if (OUTPUTS / "synthetic_phase_g_v2_2" / "stage6_condition_metrics.csv").is_file():
            st.success("Phase G v2.2: 5 conditions executed (Stage 6)")
        else:
            st.info("Phase G v2.2: Pending execution")

    st.markdown("## Keep the explanation targets distinct")
    targets = st.columns(3)
    targets[0].markdown("**CWF modality Shapley**  \nExplains the specified two-player fused prediction game.")
    targets[1].markdown("**XGBoost TreeSHAP**  \nExplains the clinical/tabular branch, not the fused model.")
    targets[2].markdown("**ViT image maps**  \nExplain the image branch; a CWF-selected class is only the map target.")
    st.info("Research software only—not a diagnostic tool or clinical decision-support system.")


def render_real_results() -> None:
    _section_header(
        "01 · Real-data results",
        "Saved predictions, not a new model run",
        "Compare out-of-fold predictions with the already observed frozen test outputs. Every metric below is calculated from aligned saved labels and probabilities.",
    )
    st.warning(
        "The 461-row frozen test set has already been used for reporting and exploratory analyses. "
        "Treat these results as descriptive, not confirmatory."
    )

    try:
        v2_summary_path = OUTPUTS / "real_data_v2" / "v2_summary.json"
        if v2_summary_path.is_file():
            v2_data = json.loads(v2_summary_path.read_text(encoding="utf-8"))
            img_v2 = v2_data["oof_convnext_v2"]
            cwf_v2 = v2_data["oof_cwf_v2"]
            st.markdown("### Model upgrade comparison (`v1` vs `v2` 5-fold OOF)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Model": "v1 · ViT-B/16 (image)", "Accuracy": 0.6570, "Macro-F1": 0.5860, "NLL": 0.8990},
                        {"Model": "v2 · ConvNeXt-Small + TTA (image)", "Accuracy": img_v2["accuracy"], "Macro-F1": img_v2["macro_f1"], "NLL": img_v2["nll"]},
                        {"Model": "v1 · CWF fusion", "Accuracy": 0.7410, "Macro-F1": 0.6340, "NLL": 0.7500},
                        {"Model": "v2 · CWF fusion (nested OOF)", "Accuracy": cwf_v2["accuracy"], "Macro-F1": cwf_v2["macro_f1"], "NLL": cwf_v2["nll"]},
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.divider()

        bundle = load_real_bundle()
        classes = bundle["classes"]
        partition = st.radio(
            "Saved prediction partition",
            ["OOF", "Frozen test"],
            horizontal=True,
            help="OOF = cross-fitted predictions for training rows. Frozen test = saved final-model outputs; no inference is run here.",
        )
        labels, predictions = _partition_arrays(bundle, partition)
        metrics_by_model: dict[str, dict[str, Any]] = {}
        rows = []
        for model_name, (probabilities, source) in predictions.items():
            metrics = classification_metrics(labels, probabilities, classes)
            metrics_by_model[model_name] = metrics
            rows.append(
                {
                    "Model branch/function": model_name,
                    "Accuracy": metrics["accuracy"],
                    "Macro-F1": metrics["macro_f1"],
                    "NLL (lower is better)": metrics["nll"],
                    "Rows": len(labels),
                    "Saved source": source,
                }
            )

        st.markdown(f"### {partition} summary")
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {
                    "Accuracy": "{:.3f}",
                    "Macro-F1": "{:.3f}",
                    "NLL (lower is better)": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Metrics are computed from the saved probabilities only. No model is loaded, trained, calibrated, or run by this page."
        )

        selected_model = st.selectbox(
            "Inspect per-class results",
            list(metrics_by_model),
            index=list(metrics_by_model).index("CWF fusion"),
        )
        metrics = metrics_by_model[selected_model]
        detail_left, detail_right = st.columns([1.2, 1], gap="large")
        with detail_left:
            st.markdown("#### Class support and per-class scores")
            st.dataframe(
                _per_class_table(metrics, classes).style.format(
                    {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}
                ),
                hide_index=True,
                width="stretch",
            )
        with detail_right:
            fig = _plot_confusion(
                metrics["confusion_matrix"],
                classes,
                f"{selected_model} · {partition}",
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        st.markdown("#### Frozen split context")
        split_path = OUTPUTS / "split_v1.json"
        split = load_json(str(split_path), split_path.stat().st_mtime_ns)
        frozen_test_labels = required_array(
            bundle["base"], "y_test", "base_outputs_v1.npz"
        )
        frozen_test_support = {
            class_name: int(np.count_nonzero(frozen_test_labels == index))
            for index, class_name in enumerate(classes)
        }
        split_columns = st.columns(3)
        split_columns[0].metric("Train patients", f"{len(split['train_patients']):,}")
        split_columns[1].metric("Test patients", f"{len(split['test_patients']):,}")
        split_columns[2].metric(
            "MEL frozen-test support",
            f"{frozen_test_support.get('MEL', 0):,}",
        )
        st.caption(
            "Patient-level split is disjoint. The audit also flags 79 lesion IDs across partitions and one perceptual-hash collision."
        )
        st.caption(
            "Source files: `outputs/base_outputs_v1.npz`, `outputs/fusion_v1.npz`, "
            "and `outputs/fusion_v1.json`. Class labels are six-way; no binary regrouping is applied."
        )
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"Saved result could not be displayed: {exc}")


def _render_cwf_explanation(sample_index: int, version: str) -> None:
    filename = "modality_shapley_v1.npz" if version == "v1 · probability-level" else "modality_shapley_v2.npz"
    path = OUTPUTS / filename
    try:
        arrays, skipped = load_npz(path)
        if version.startswith("v1"):
            tabular_key, image_key = "test_phiT", "test_phiI"
            explanation_name = "probability-level two-player Shapley"
        else:
            tabular_key, image_key = "test_input_phiT", "test_input_phiI"
            explanation_name = "input-level two-player Shapley"
        tabular = float(required_array(arrays, tabular_key, filename)[sample_index])
        image = float(required_array(arrays, image_key, filename)[sample_index])
        payoff_key = "test_f" if version.startswith("v1") else "test_input_f"
        payoff = float(required_array(arrays, payoff_key, filename)[sample_index])
        fig = _plot_signed_bars(
            np.asarray([tabular, image]),
            ["Clinical modality", "Image modality"],
            f"CWF modality contributions · {version}",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.metric("Saved CWF payoff", f"{payoff:.4f}")
        _display_provenance(
            f"outputs/{filename}",
            f"{tabular_key}, {image_key}, {payoff_key}",
            explanation_name,
        )
        st.caption("These are modality-level contributions to the specified CWF game—not feature-level or pixel-level attributions.")
        if skipped:
            st.caption(f"Safely skipped object arrays: {', '.join(sorted(skipped))}")
    except (FileNotFoundError, KeyError, ValueError, OSError, IndexError) as exc:
        st.error(f"CWF explanation unavailable: {exc}")


def _render_treeshap(sample_index: int, classes: list[str]) -> None:
    filename = "treeshap_v1.npz"
    try:
        arrays, _ = load_npz(OUTPUTS / filename)
        variables = [str(value) for value in required_array(arrays, "variables", filename).tolist()]
        contributions = required_array(
            arrays, "test_grouped_probability_predicted", filename
        )[sample_index]
        predicted = int(
            required_array(arrays, "test_predicted_class", filename)[sample_index]
        )
        true_label = int(required_array(arrays, "test_true_y", filename)[sample_index])
        fig = _plot_signed_bars(
            contributions,
            variables,
            f"XGBoost grouped probability Shapley · predicted {classes[predicted]}",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.write(
            f"True class: **{classes[true_label]}** · predicted class: **{classes[predicted]}**"
        )
        _display_provenance(
            f"outputs/{filename}",
            "test_grouped_probability_predicted",
            "Final clinical XGBoost branch · 8 grouped variables",
        )
        st.caption("This explains the XGBoost branch, not the CWF fused function.")
    except (FileNotFoundError, KeyError, ValueError, OSError, IndexError) as exc:
        st.error(f"TreeSHAP explanation unavailable: {exc}")


def _render_vit_map(sample_index: int, classes: list[str]) -> None:
    filename = "image_explainers_v1.npz"
    try:
        arrays, _ = load_npz(OUTPUTS / filename)
        method = st.selectbox(
            "ViT explanation method",
            ["Grad-CAM", "Attention rollout", "Chefer-style rollout", "Occlusion"],
        )
        target = st.radio(
            "Map target class",
            ["CWF-selected class", "ViT top class"],
            horizontal=True,
        )
        suffix = "fused" if target == "CWF-selected class" else "vit_top"
        map_key = {
            "Grad-CAM": f"gradcam_{suffix}",
            "Attention rollout": f"attention_rollout_{suffix}",
            "Chefer-style rollout": f"chefer_{suffix}",
            "Occlusion": f"occlusion_{suffix}",
        }[method]
        heatmap = np.asarray(required_array(arrays, map_key, filename)[sample_index], dtype=np.float32)
        if heatmap.shape != (14, 14) or not np.isfinite(heatmap).all():
            raise ValueError(f"Expected a finite 14x14 map; got shape {heatmap.shape}")
        target_key = (
            "target_fused_class"
            if target == "CWF-selected class"
            else "target_vit_top_class"
        )
        target_class = int(required_array(arrays, target_key, filename)[sample_index])
        true_class = int(required_array(arrays, "test_true_y", filename)[sample_index])

        map_left, map_right = st.columns(2, gap="large")
        map_left.markdown("#### Matched frozen test photograph")
        map_right.markdown("#### Saved 14 × 14 map")
        cache_path = CACHE_DIR / "images_uint8_224.pt"
        split_path = OUTPUTS / "split_v1.json"
        image = None
        try:
            cache = load_matched_test_images(
                str(cache_path),
                cache_path.stat().st_mtime_ns,
                str(split_path),
                split_path.stat().st_mtime_ns,
                str(OUTPUTS / filename),
                (OUTPUTS / filename).stat().st_mtime_ns,
            )
            image = np.transpose(cache[sample_index], (1, 2, 0))
        except (FileNotFoundError, KeyError, ValueError, OSError, RuntimeError, ImportError) as exc:
            map_left.info(f"Image pairing unavailable: {exc}")

        if image is not None:
            fig, axis = plt.subplots(figsize=(5.4, 5.2))
            axis.imshow(image)
            axis.imshow(heatmap, cmap="magma", alpha=0.48, interpolation="bilinear")
            axis.set_title(f"{method} overlay")
            axis.axis("off")
            fig.tight_layout()
            map_left.pyplot(fig, width="stretch")
            plt.close(fig)
        fig, axis = plt.subplots(figsize=(5.4, 5.2))
        artist = axis.imshow(heatmap, cmap="magma", interpolation="nearest")
        axis.set_title(f"{method} · {target}")
        axis.axis("off")
        fig.colorbar(artist, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        map_right.pyplot(fig, width="stretch")
        plt.close(fig)

        st.write(
            f"True class: **{classes[true_class]}** · target class: **{classes[target_class]}** · "
            f"test row: **{sample_index + 1} of 461**"
        )
        _display_provenance(
            f"outputs/{filename}",
            map_key,
            "Final ViT image branch · CWF class only selects the target",
        )
        if method == "Attention rollout":
            st.caption("Attention rollout is class-independent; target naming does not make it class-specific.")
        if method == "Chefer-style rollout":
            st.caption("Saved method is described as Chefer-style gradient-weighted attention rollout.")
    except (FileNotFoundError, KeyError, ValueError, OSError, IndexError) as exc:
        st.error(f"ViT explanation unavailable: {exc}")


def render_explanation_gallery() -> None:
    _section_header(
        "02 · Explainability gallery",
        "Three targets, shown separately",
        "Choose a saved explanation artifact and test-row index. The page never runs an explainer or model inference.",
    )
    selection = st.selectbox(
        "Explanation target",
        [
            "CWF modality Shapley",
            "Clinical XGBoost TreeSHAP",
            "ViT image maps",
        ],
    )
    sample_index = st.number_input(
        "Frozen test row (1-based index)",
        min_value=1,
        max_value=461,
        value=1,
        step=1,
    ) - 1

    try:
        classes = load_real_bundle()["classes"]
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"Could not load class order: {exc}")
        return

    if selection == "CWF modality Shapley":
        version = st.radio(
            "Saved CWF explanation",
            ["v1 · probability-level", "v2 · input-level"],
            horizontal=True,
        )
        _render_cwf_explanation(sample_index, version)
    elif selection == "Clinical XGBoost TreeSHAP":
        _render_treeshap(sample_index, classes)
    else:
        _render_vit_map(sample_index, classes)

    st.info(
        "The frozen test maps are descriptive/exploratory. Their use does not authorize further test-set method development."
    )


def _condition_rows(config: dict[str, Any]) -> pd.DataFrame:
    definitions = config.get("condition_definitions")
    if not isinstance(definitions, dict):
        raise ValueError("v2.2 config has no condition_definitions object")

    rows = []
    for name in (
        "image_dominant",
        "clinical_dominant",
        "redundant",
        "conflicting",
        "synergistic",
    ):
        if name not in definitions:
            raise KeyError(f"v2.2 config is missing condition {name!r}")
        details = definitions[name]
        phase = details.get("phase_g_condition", {})
        if name == "image_dominant":
            design = (
                f"Image {phase['image_reliability']:.2f}; "
                f"clinical {phase['clinical_reliability']:.2f}"
            )
        elif name == "clinical_dominant":
            design = (
                f"Image {phase['image_reliability']:.2f}; "
                f"clinical {phase['clinical_reliability']:.2f}"
            )
        elif name == "redundant":
            design = f"Shared noisy cue · reliability {phase['shared_latent_noisy_class_reliability']:.2f}"
        elif name == "conflicting":
            design = (
                f"{details['image_correct_fraction']:.0%} image-correct/clinical-decoy; "
                f"{details['clinical_correct_fraction']:.0%} clinical-correct/image-decoy; "
                f"{details['independent_fraction']:.0%} independent 0.85/0.85"
            )
        else:
            design = "Complementary U and (Y − U) mod 6; each share retained with probability 0.85"
        rows.append({"Condition": name.replace("_", " "), "Configured cue design": design})
    return pd.DataFrame(rows)


def render_synthetic_status() -> None:
    _section_header(
        "03 · Synthetic benchmark",
        "Controlled synthetic benchmark (v1 pilot & v2.2 five-condition study)",
        "The synthetic benchmark is a controlled research track; its outcomes must not be mixed with clinical PAD-UFES-20 results.",
    )
    try:
        config = load_json(str(PHASE_G_CONFIG), PHASE_G_CONFIG.stat().st_mtime_ns)
        stage6_done = (OUTPUTS / "synthetic_phase_g_v2_2" / "stage6_condition_metrics.csv").is_file()
        if stage6_done:
            st.success("PHASE G v2.2 · 5 CONDITIONS EXECUTED & CALIBRATED (1,800 TEST PATIENTS / CONDITION)")
        else:
            st.info(f"PHASE G v2.2 · {config.get('protocol_status', 'status unavailable').upper()}")
        st.dataframe(
            _condition_rows(config),
            hide_index=True,
            width="stretch",
        )
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"Could not load v2.2 status: {exc}")

    st.divider()
    st.markdown("### Historical Phase G v1 · balanced 0.85 / 0.85 pilot")
    try:
        report = load_json(str(PILOT_REPORT), PILOT_REPORT.stat().st_mtime_ns)
        primary = report["primary"]
        accuracy = primary["accuracy"]
        nll = primary["calibrated_nll"]
        effect = primary["nll_effects"]
        lower = primary["holm_adjusted_lower_bounds"]
        p_values = primary["holm_adjusted_p_values_at_0_10"]
        st.caption(
            f"Saved experiment: `{report['experiment_id']}` · "
            f"{primary['n_test_patients']:,} synthetic test patients · "
            f"{primary['bootstrap_replicates']:,} bootstrap replicates"
        )
        model_columns = st.columns(3)
        for column, model, label in zip(
            model_columns,
            ("image_only", "clinical_only", "joint"),
            ("Image-only", "Clinical-only", "Joint"),
            strict=True,
        ):
            column.metric(f"{label} accuracy", f"{accuracy[model]:.3f}")
            column.metric(f"{label} calibrated NLL", f"{nll[model]:.3f}")

        contrast_table = pd.DataFrame(
            [
                {
                    "Contrast (NLL difference)": "Image-only − joint",
                    "Saved difference": effect["image_only_minus_joint"],
                    "Adjusted lower bound": lower["image_only_minus_joint"],
                    "Saved adjusted p": p_values["image_only_minus_joint"],
                },
                {
                    "Contrast (NLL difference)": "Clinical-only − joint",
                    "Saved difference": effect["clinical_only_minus_joint"],
                    "Adjusted lower bound": lower["clinical_only_minus_joint"],
                    "Saved adjusted p": p_values["clinical_only_minus_joint"],
                },
            ]
        )
        st.dataframe(
            contrast_table.style.format(
                {
                    "Saved difference": "{:.3f}",
                    "Adjusted lower bound": "{:.3f}",
                    "Saved adjusted p": "{:.5f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Source: `outputs/synthetic_phase_g_v1/pilot_balanced_085_085_v1/pilot_report.json`")
        deviation = report.get("methodological_deviation", {})
        if deviation:
            st.warning(
                f"Historical pilot limitation — {deviation.get('title', 'methodological deviation')}: "
                f"{deviation.get('implication', 'See the saved pilot report.')}"
            )
        if report.get("not_a_phase_g_completion"):
            st.info("The saved report explicitly says this balanced pilot is not a Phase G completion.")
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.warning(f"Historical pilot result is not available: {exc}")

    stage6_dir = PROJECT_ROOT / "outputs" / "synthetic_phase_g_v2_2"
    stage6_cond_csv = stage6_dir / "stage6_condition_metrics.csv"
    stage6_contrasts_csv = stage6_dir / "stage6_contrasts.csv"
    if stage6_cond_csv.is_file():
        st.divider()
        st.markdown("#### Phase G v2.2 five-condition results (Stage 6)")
        st.dataframe(pd.read_csv(stage6_cond_csv), hide_index=True, width="stretch")
        if stage6_contrasts_csv.is_file():
            st.markdown("#### Primary NLL contrasts (10,000 bootstrap replicates, Holm-adjusted)")
            st.dataframe(pd.read_csv(stage6_contrasts_csv), hide_index=True, width="stretch")


def render_external_eval() -> None:
    _section_header(
        "06 · External evaluation",
        "HAM10000 dermoscopy generalization & DDI access status",
        "Evaluates the frozen PAD-UFES-20 ViT-B/16 checkpoint without retraining or clinical-variable imputation.",
    )
    eval_path = PROJECT_ROOT / "outputs" / "external_eval" / "ham10000" / "evaluation.json"
    if not eval_path.is_file():
        st.info("HAM10000 external evaluation has not been generated yet.")
        return
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    m = data["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mapped images", f"{data['mapped_image_count']:,}")
    c2.metric("Accuracy", f"{m['accuracy']:.4f}")
    c3.metric("Macro-F1", f"{m['macro_f1']:.4f}")
    c4.metric("Macro AUROC", f"{m['macro_auroc']:.4f}")
    st.caption(f"Checkpoint SHA-256: `{data['checkpoint_sha256']}` · CWF fusion evaluated: `{data['cwf_evaluated']}`")

    v2_summary_path = OUTPUTS / "real_data_v2" / "v2_summary.json"
    if v2_summary_path.is_file():
        v2_ham = json.loads(v2_summary_path.read_text(encoding="utf-8")).get("ham10000_convnext_v2")
        if v2_ham:
            st.markdown("#### `v1` vs `v2` on HAM10000 (`9,664` mapped images)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": "v1 · ViT-B/16 (baseline)",
                            "Accuracy": m["accuracy"],
                            "Macro-F1": m["macro_f1"],
                            "Macro AUROC": m["macro_auroc"],
                            "NLL": m["negative_log_likelihood"],
                        },
                        {
                            "Model": "v2 · ConvNeXt-Small + TTA",
                            "Accuracy": v2_ham["accuracy"],
                            "Macro-F1": v2_ham["macro_f1"],
                            "Macro AUROC": v2_ham["macro_auroc"],
                            "NLL": v2_ham["nll"],
                        },
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    fig_cm = PROJECT_ROOT / "outputs" / "external_eval" / "ham10000" / "figures" / "ham10000_confusion_matrix.png"
    fig_dist = PROJECT_ROOT / "outputs" / "external_eval" / "ham10000" / "figures" / "ham10000_class_distribution.png"
    col_a, col_b = st.columns(2)
    if fig_dist.is_file():
        col_a.image(str(fig_dist), caption="HAM10000 raw diagnosis distribution", width="stretch")
    if fig_cm.is_file():
        col_b.image(str(fig_cm), caption="Mapped-truth (3) by 6-way prediction confusion matrix", width="stretch")
    st.info("DDI status: `registration_required` (not acquired or evaluated; kept separate from HAM10000).")


def render_robustness_lab() -> None:
    _section_header(
        "07 · Robustness laboratory",
        "Controlled manipulations, tamper detection, and explanation stability",
        "Measures frozen ViT robustness on 180 PAD-UFES-20 originals (4,320 tampered images), separate tamper detection/localization, and explanation stability.",
    )
    rob_dir = PROJECT_ROOT / "outputs" / "robustness"
    eval_json = rob_dir / "robustness_evaluation.json"
    if not eval_json.is_file():
        st.info("Robustness evaluation outputs are not available yet.")
        return
    rob_data = json.loads(eval_json.read_text(encoding="utf-8"))
    base = rob_data["original_baseline"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Originals", f"{rob_data['originals_count']}")
    c2.metric("Tampered images", f"{rob_data['tampered_count']:,}")
    c3.metric("v1 Clean accuracy", f"{base['accuracy']:.4f}")
    c4.metric("v1 Clean NLL", f"{base['nll']:.4f}")

    v2_summary_path = OUTPUTS / "real_data_v2" / "v2_summary.json"
    if v2_summary_path.is_file():
        v2_rob = json.loads(v2_summary_path.read_text(encoding="utf-8")).get("robustness_convnext_v2", {})
        if v2_rob:
            st.divider()
            st.markdown("#### `v2` ConvNeXt-Small robustness summary")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("v2 Clean accuracy", f"{v2_rob['clean_180']['accuracy']:.4f}")
            r2.metric("v2 Clean NLL", f"{v2_rob['clean_180']['nll']:.4f}")
            r3.metric("v2 Severe occlusion acc", f"{v2_rob['occlusion_severe_180']['accuracy']:.4f}")
            r4.metric("v2 Severe occlusion NLL", f"{v2_rob['occlusion_severe_180']['nll']:.4f}")

    tamper_json = rob_dir / "tamper_detection" / "tamper_metrics.json"
    if tamper_json.is_file():
        tm = json.loads(tamper_json.read_text(encoding="utf-8"))
        st.divider()
        st.markdown("#### Dedicated tamper detector & localizer (separate from lesion classifier)")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Binary detection acc", f"{tm['binary_detection_accuracy']:.4f}")
        t2.metric("Binary AUROC", f"{tm['binary_detection_auroc']:.4f}")
        t3.metric("Occlusion mean IoU", f"{tm['occlusion_mean_iou']:.4f}")
        t4.metric("Occlusion mean Dice", f"{tm['occlusion_mean_dice']:.4f}")


def render_research_reporting() -> None:
    _section_header(
        "08 · Research reporting",
        "Integrated cross-track summary, Phase A–J tracking, and downloads",
        "Keeps real-data, external, robustness, and synthetic estimands separated while surfacing reproducible artifacts.",
    )
    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    overview_png = reports_dir / "integrated_overview.png"
    cross_csv = reports_dir / "cross_track_summary.csv"
    report_md = reports_dir / "integrated_scientific_report.md"
    tracking_md = reports_dir / "phase_a_j_tracking.md"
    if not cross_csv.is_file():
        st.info("Integrated Stage 7 reports have not been generated yet.")
        return
    if overview_png.is_file():
        st.image(str(overview_png), caption="Integrated cross-track overview", width="stretch")
    st.markdown("#### Cross-track summary table")
    st.dataframe(pd.read_csv(cross_csv), hide_index=True, width="stretch")
    for label, path in (
        ("Download integrated_scientific_report.md", report_md),
        ("Download phase_a_j_tracking.md", tracking_md),
        ("Download cross_track_summary.csv", cross_csv),
    ):
        if path.is_file():
            st.download_button(label, data=path.read_bytes(), file_name=path.name)


def render_limitations() -> None:
    _section_header(
        "04 · Interpretation",
        "What these results can—and cannot—say",
        "This page keeps the scientific boundaries visible during the evaluator walkthrough.",
    )
    items = [
        (
            "Exploratory test-set reuse",
            "The frozen 461-row PAD-UFES-20 test set has already been used for final reporting and exploratory explanation work. It is not a clean confirmatory holdout.",
        ),
        (
            "MEL support is small",
            "Only seven MEL cases occur in the frozen test partition. Avoid strong class-specific conclusions and show support alongside metrics.",
        ),
        (
            "Split caveats",
            "Patients are disjoint between train and test, while 79 lesion IDs cross partitions and one perceptual-hash collision is flagged in the audit.",
        ),
        (
            "Explanations have different targets",
            "TreeSHAP explains the clinical XGBoost branch; image maps explain the ViT branch; modality Shapley explains the specified CWF game. They are not interchangeable.",
        ),
        (
            "Synthetic work is separate",
            "The historical balanced Phase G v1 pilot is saved. The five remaining v2.2 conditions and fresh evaluation cohort are blocked pending approval and authorization.",
        ),
        (
            "Not a clinical system",
            "This research prototype is not a diagnostic tool, a clinical decision-support system, or a general image-tampering detector.",
        ),
        (
            "Follow-on plan",
            "The one-month research backlog is intentionally outside this presentation sprint and has not been started.",
        ),
    ]
    for title, body in items:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(body)

    st.markdown("### Provenance and safeguards")
    st.write(
        "The dashboard reads frozen outputs under `outputs/` and the existing image cache. "
        "It does not train models, run held-out inference, generate patients, or change authorization settings."
    )
    report = environment_report()
    st.markdown("### Runtime environment")
    st.json(
        {
            "platform": report["platform"],
            "python": report["python"],
            "executable": report["executable"],
            "packages": report["packages"],
            "SKIN_RESEARCH_METADATA": report["skin_research_metadata"],
        },
        expanded=False,
    )
    st.caption("For exact artifact status and hashes, see the repository's existing `artifact_manifest.json` and `ARTIFACT_AUDIT.md`.")


def _render_case_prediction(
    prediction: CasePrediction,
    image_rgb: np.ndarray,
    inputs: ClinicalInputs,
    class_names: tuple[str, ...],
    feature_names: tuple[str, ...],
) -> None:
    cwf_index = prediction.cwf_predicted_class_index
    vit_index = prediction.vit_predicted_class_index
    xgb_index = prediction.clinical.predicted_class_index
    model_label = str(st.session_state.get("upload_case_model_label", ""))
    is_v2 = model_label.startswith("v2")
    img_short = "ConvNeXt" if is_v2 else "ViT"
    img_branch_title = f"{img_short} image branch ({'v2' if is_v2 else 'v1'})"
    img_col_name = f"{img_short} image ({'v2' if is_v2 else 'v1'})"
    st.divider()
    st.markdown("## Latest submitted case")
    st.caption(
        "Single-case model outputs from this upload. They are not cohort performance metrics "
        "and are not a diagnosis."
    )
    prediction_columns = st.columns(3)
    prediction_columns[0].metric(
        "CWF fused prediction",
        class_names[cwf_index],
        help=f"Model probability: {prediction.cwf_probabilities[cwf_index]:.1%}",
    )
    prediction_columns[0].caption(
        f"Model probability: {prediction.cwf_probabilities[cwf_index]:.1%}"
    )
    prediction_columns[1].metric(
        "XGBoost clinical branch",
        class_names[xgb_index],
        help=f"Model probability: {prediction.clinical.probabilities[xgb_index]:.1%}",
    )
    prediction_columns[1].caption(
        f"Model probability: {prediction.clinical.probabilities[xgb_index]:.1%}"
    )
    prediction_columns[2].metric(
        img_branch_title,
        class_names[vit_index],
        help=f"Model probability: {prediction.vit_probabilities[vit_index]:.1%}",
    )
    prediction_columns[2].caption(
        f"Model probability: {prediction.vit_probabilities[vit_index]:.1%}"
    )

    st.markdown("### Six-class model probabilities")
    probability_table = pd.DataFrame(
        {
            "Class": class_names,
            "CWF fused": prediction.cwf_probabilities,
            "XGBoost clinical": prediction.clinical.probabilities,
            img_col_name: prediction.vit_probabilities,
        }
    )
    st.dataframe(
        probability_table.style.format(
            {
                "CWF fused": "{:.1%}",
                "XGBoost clinical": "{:.1%}",
                img_col_name: "{:.1%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "These are model probability outputs for this submitted case, not validated clinical confidence."
    )

    st.markdown("### Explanations — keep the model branches distinct")
    image_column, clinical_column = st.columns(2, gap="large")
    with image_column:
        st.markdown(f"#### {img_short} image explanation · Grad-CAM")
        fig, axis = plt.subplots(figsize=(6, 5))
        axis.imshow(image_rgb)
        axis.imshow(
            prediction.gradcam_map,
            cmap="magma",
            alpha=0.43,
            interpolation="bilinear",
        )
        axis.axis("off")
        axis.set_title(f"Grad-CAM target: CWF class {class_names[cwf_index]}")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"Grad-CAM is computed from the {img_short} branch for the CWF-predicted class "
            f"{class_names[cwf_index]}; the {img_short} branch argmax is {class_names[vit_index]}."
        )

    with clinical_column:
        st.markdown("#### XGBoost clinical explanation · grouped probability-SHAP")
        if len(feature_names) != len(prediction.clinical.grouped_shapley_values):
            raise ValueError("clinical explanation feature names do not match its values")
        submitted_values = {
            "grew": inputs.grew if inputs.is_field_provided("grew") else "N/A (background-marginalized)",
            "itch": inputs.itch if inputs.is_field_provided("itch") else "N/A (background-marginalized)",
            "changed": inputs.changed if inputs.is_field_provided("changed") else "N/A (background-marginalized)",
            "elevation": inputs.elevation if inputs.is_field_provided("elevation") else "N/A (background-marginalized)",
            "bleed": inputs.bleed if inputs.is_field_provided("bleed") else "N/A (background-marginalized)",
            "hurt": inputs.hurt if inputs.is_field_provided("hurt") else "N/A (background-marginalized)",
            "region": inputs.region if inputs.is_field_provided("region") else "N/A (background-marginalized)",
            "age": str(inputs.age) if inputs.is_field_provided("age") else "N/A (background-marginalized)",
        }
        explanation_table = pd.DataFrame(
            {
                "Clinical variable": [name.replace("_", " ").title() for name in feature_names],
                "Submitted value": [submitted_values[name] for name in feature_names],
                "Grouped probability contribution": prediction.clinical.grouped_shapley_values,
            }
        )
        st.dataframe(
            explanation_table.style.format(
                {"Grouped probability contribution": "{:+.4f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"These eight grouped Shapley values explain the XGBoost branch's predicted class "
            f"{class_names[xgb_index]}, not the ViT or CWF prediction. Positive values raise "
            "that class probability relative to the background; negative values lower it."
        )

    with st.expander("CWF class-weighted fusion breakdown", expanded=True):
        xgb_probability = float(prediction.clinical.probabilities[cwf_index])
        vit_probability = float(prediction.vit_probabilities[cwf_index])
        fusion_terms = pd.DataFrame(
            [
                {
                    "Branch": "XGBoost clinical",
                    "Class-specific weight": prediction.xgb_weight,
                    "Branch probability": xgb_probability,
                    "Weighted pre-normalization term": prediction.xgb_weighted_term,
                },
                {
                    "Branch": img_col_name,
                    "Class-specific weight": 1.0 - prediction.xgb_weight,
                    "Branch probability": vit_probability,
                    "Weighted pre-normalization term": prediction.vit_weighted_term,
                },
            ]
        )
        st.dataframe(
            fusion_terms.style.format(
                {
                    "Class-specific weight": "{:.3f}",
                    "Branch probability": "{:.3%}",
                    "Weighted pre-normalization term": "{:.5f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"For class {class_names[cwf_index]}, the two weighted terms are divided by "
            f"the six-class normalization constant {prediction.cwf_normalization_constant:.5f} "
            f"to produce CWF probability {prediction.cwf_probabilities[cwf_index]:.3%}. "
            "This is a fusion breakdown, not a feature-level CWF explanation."
        )

    st.markdown("#### Cohort-level context — separate from this upload")
    st.info(
        "Per-upload accuracy or F1 is not available without verified ground truth. "
        "Saved real-data cohort metrics are on **Real-data results** and do not measure this case."
    )
    st.caption(
        "The image and clinical inputs are held only in this Streamlit session; the dashboard does not save them."
    )


def _render_image_only_prediction(
    prediction: ImageOnlyPrediction,
    image_rgb: np.ndarray,
    class_names: tuple[str, ...],
    model_label: str,
) -> None:
    pred_index = prediction.predicted_class_index
    st.divider()
    st.markdown("## Latest submitted case (Image-only)")
    st.caption(
        "Single-case image-only output. Clinical details were marked N/A, so XGBoost and CWF fusion were omitted."
    )
    prediction_columns = st.columns(3)
    prediction_columns[0].metric(
        "Image-only prediction",
        class_names[pred_index],
        help=f"Model probability: {prediction.image_probabilities[pred_index]:.1%}",
    )
    prediction_columns[0].caption(
        f"{model_label} · Model probability: {prediction.image_probabilities[pred_index]:.1%}"
    )
    prediction_columns[1].metric("XGBoost clinical branch", "N/A")
    prediction_columns[1].caption("Clinical details omitted (image-only mode)")
    prediction_columns[2].metric("CWF fused prediction", "N/A")
    prediction_columns[2].caption("Skipped without clinical inputs")

    st.markdown("### Six-class image model probabilities")
    probability_table = pd.DataFrame(
        {
            "Class": class_names,
            "Image branch": prediction.image_probabilities,
        }
    )
    st.dataframe(
        probability_table.style.format({"Image branch": "{:.1%}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "These are model probability outputs for this submitted image, not validated clinical confidence."
    )

    st.markdown("### Image explanation · Grad-CAM")
    fig, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(image_rgb)
    axis.imshow(
        prediction.gradcam_map,
        cmap="magma",
        alpha=0.43,
        interpolation="bilinear",
    )
    axis.axis("off")
    axis.set_title(f"Grad-CAM target: Image predicted class {class_names[pred_index]}")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        f"Grad-CAM highlights image regions driving the image branch's prediction "
        f"({class_names[pred_index]})."
    )

    st.markdown("#### Cohort-level context — separate from this upload")
    st.info(
        "Per-upload accuracy or F1 is not available without verified ground truth. "
        "Saved real-data cohort metrics are on **Real-data results** and do not measure this case."
    )
    st.caption(
        "The uploaded image is held only in this Streamlit session; the dashboard does not save it."
    )


def _render_clinical_only_prediction(
    prediction: ClinicalPrediction,
    inputs: ClinicalInputs,
    class_names: tuple[str, ...],
    feature_names: tuple[str, ...],
) -> None:
    xgb_index = prediction.predicted_class_index
    st.divider()
    st.markdown("## Latest submitted case (Text / Clinical-only)")
    st.caption(
        "Single-case clinical-only output. No image was uploaded, so the image model and CWF fusion were omitted."
    )
    prediction_columns = st.columns(3)
    prediction_columns[0].metric(
        "Clinical-only prediction",
        class_names[xgb_index],
        help=f"Model probability: {prediction.probabilities[xgb_index]:.1%}",
    )
    prediction_columns[0].caption(
        f"XGBoost clinical branch · Model probability: {prediction.probabilities[xgb_index]:.1%}"
    )
    prediction_columns[1].metric("Image branch", "N/A")
    prediction_columns[1].caption("No lesion image uploaded")
    prediction_columns[2].metric("CWF fused prediction", "N/A")
    prediction_columns[2].caption("Skipped without lesion image")

    st.markdown("### Six-class clinical model probabilities")
    probability_table = pd.DataFrame(
        {
            "Class": class_names,
            "XGBoost clinical": prediction.probabilities,
        }
    )
    st.dataframe(
        probability_table.style.format({"XGBoost clinical": "{:.1%}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "These are model probability outputs for the provided clinical parameters (any N/A parameters are marginalized over the training background), not validated clinical confidence."
    )

    st.markdown("### XGBoost clinical explanation · grouped probability-SHAP")
    if len(feature_names) != len(prediction.grouped_shapley_values):
        raise ValueError("clinical explanation feature names do not match its values")
    submitted_values = {
        "grew": inputs.grew if inputs.is_field_provided("grew") else "N/A (background-marginalized)",
        "itch": inputs.itch if inputs.is_field_provided("itch") else "N/A (background-marginalized)",
        "changed": inputs.changed if inputs.is_field_provided("changed") else "N/A (background-marginalized)",
        "elevation": inputs.elevation if inputs.is_field_provided("elevation") else "N/A (background-marginalized)",
        "bleed": inputs.bleed if inputs.is_field_provided("bleed") else "N/A (background-marginalized)",
        "hurt": inputs.hurt if inputs.is_field_provided("hurt") else "N/A (background-marginalized)",
        "region": inputs.region if inputs.is_field_provided("region") else "N/A (background-marginalized)",
        "age": str(inputs.age) if inputs.is_field_provided("age") else "N/A (background-marginalized)",
    }
    explanation_table = pd.DataFrame(
        {
            "Clinical variable": [name.replace("_", " ").title() for name in feature_names],
            "Submitted value": [submitted_values[name] for name in feature_names],
            "Grouped probability contribution": prediction.grouped_shapley_values,
        }
    )
    st.dataframe(
        explanation_table.style.format({"Grouped probability contribution": "{:+.4f}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"These eight grouped Shapley values explain the XGBoost branch's predicted class "
        f"{class_names[xgb_index]}. Parameters set to N/A have 0.0000 attribution."
    )

    st.markdown("#### Cohort-level context — separate from this upload")
    st.info(
        "Per-upload accuracy or F1 is not available without verified ground truth. "
        "Saved real-data cohort metrics are on **Real-data results** and do not measure this case."
    )
    st.caption(
        "The clinical inputs are held only in this Streamlit session; the dashboard does not save them."
    )


def render_upload_case() -> None:
    _section_header(
        "05 · Single-case inference",
        "Upload a lesion image and/or clinical details",
        "Image + all clinical N/A runs image-only · Image + any clinical parameter runs CWF fusion · Clinical only (no image) runs XGBoost text-only.",
    )
    st.warning(
        "Research demonstration only—not a diagnosis or clinical decision-support tool. "
        "Probability outputs are not validated clinical confidence."
    )
    st.caption(
        "The uploaded image and clinical values are processed in memory for this session. "
        "No model is trained and no research artifact is changed."
    )
    model_choice = st.radio(
        "Model version",
        ["v2 · ConvNeXt-Small + TTA (Recommended)", "v1 · ViT-B/16 (Baseline)"],
        horizontal=True,
    )
    with st.form("upload_case_form"):
        image_column, clinical_column = st.columns([1, 2], gap="large")
        with image_column:
            uploaded_image = st.file_uploader(
                "Lesion image (PNG or JPEG)",
                type=["png", "jpg", "jpeg"],
                key="upload_case_image",
            )
            st.caption("Leave empty for clinical/text-only prediction.")
        with clinical_column:
            st.caption("Leave any unknown field as **N/A**. Leave all clinical fields as **N/A** for pure image-only prediction; fill one or more for multimodal CWF fusion.")
            first_row = st.columns(3)
            grew = first_row[0].selectbox("Grew", ["N/A", "True", "False", "UNK"])
            itch = first_row[1].selectbox("Itches", ["N/A", "True", "False", "UNK"])
            changed = first_row[2].selectbox("Changed", ["N/A", "True", "False", "UNK"])
            second_row = st.columns(3)
            elevation = second_row[0].selectbox("Elevated", ["N/A", "True", "False", "UNK"])
            bleed = second_row[1].selectbox("Bleeds", ["N/A", "True", "False", "UNK"])
            hurt = second_row[2].selectbox("Hurts", ["N/A", "True", "False", "UNK"])
            last_row = st.columns(2)
            region = last_row[0].selectbox(
                "Body region",
                [
                    "N/A",
                    "ABDOMEN",
                    "ARM",
                    "BACK",
                    "CHEST",
                    "EAR",
                    "FACE",
                    "FOOT",
                    "FOREARM",
                    "HAND",
                    "LIP",
                    "NECK",
                    "NOSE",
                    "SCALP",
                    "THIGH",
                ],
            )
            age = last_row[1].number_input(
                "Age (years)",
                min_value=0,
                max_value=120,
                value=None,
                step=1,
                placeholder="N/A",
                help="Leave blank (N/A) if unknown. Values outside the observed 6–94 year range are flagged, not clamped.",
            )
        submitted = st.form_submit_button("Predict and explain", type="primary")

    if submitted:
        for key in (
            "upload_case_result",
            "upload_case_rgb",
            "upload_case_inputs",
            "upload_case_classes",
            "upload_case_features",
            "upload_case_model_label",
        ):
            st.session_state.pop(key, None)

        try:
            case_inputs = ClinicalInputs(
                grew=grew,
                itch=itch,
                changed=changed,
                elevation=elevation,
                bleed=bleed,
                hurt=hurt,
                region=region,
                age=int(age) if age is not None else None,
            )
            has_image = uploaded_image is not None
            has_clinical = case_inputs.has_any_clinical

            if not has_image and not has_clinical:
                st.error(
                    "Choose a PNG or JPEG image or enter at least one clinical parameter before requesting a prediction."
                )
            elif has_image and not has_clinical:
                image_tensor = prepare_uploaded_image(uploaded_image.getvalue())
                metadata_path, signature = _case_runtime_signature()
                is_v2 = model_choice.startswith("v2")
                runtime = (
                    _cached_case_runtime_v2(str(PROJECT_ROOT), str(metadata_path), signature)
                    if is_v2
                    else _cached_case_runtime(str(PROJECT_ROOT), str(metadata_path), signature)
                )
                prediction = predict_image_only(image_tensor, runtime, is_v2=is_v2)
                image_rgb = (
                    image_tensor[0]
                    .permute(1, 2, 0)
                    .mul(255.0)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                st.session_state["upload_case_result"] = prediction
                st.session_state["upload_case_rgb"] = image_rgb
                st.session_state["upload_case_inputs"] = None
                st.session_state["upload_case_classes"] = runtime.clinical.class_names
                st.session_state["upload_case_features"] = tuple(runtime.clinical.groups)
                st.session_state["upload_case_model_label"] = model_choice
                st.success("Image-only prediction and Grad-CAM explanation are ready.")
            elif has_image and has_clinical:
                image_tensor = prepare_uploaded_image(uploaded_image.getvalue())
                metadata_path, signature = _case_runtime_signature()
                is_v2 = model_choice.startswith("v2")
                runtime = (
                    _cached_case_runtime_v2(str(PROJECT_ROOT), str(metadata_path), signature)
                    if is_v2
                    else _cached_case_runtime(str(PROJECT_ROOT), str(metadata_path), signature)
                )
                prediction = (
                    predict_uploaded_case_v2(image_tensor, case_inputs, runtime)
                    if is_v2
                    else predict_uploaded_case(image_tensor, case_inputs, runtime)
                )
                image_rgb = (
                    image_tensor[0]
                    .permute(1, 2, 0)
                    .mul(255.0)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                st.session_state["upload_case_result"] = prediction
                st.session_state["upload_case_rgb"] = image_rgb
                st.session_state["upload_case_inputs"] = case_inputs
                st.session_state["upload_case_classes"] = runtime.clinical.class_names
                st.session_state["upload_case_features"] = tuple(runtime.clinical.groups)
                st.session_state["upload_case_model_label"] = model_choice
                if case_inputs.age_out_of_range:
                    st.warning(
                        "This age is outside the 6–94 year training range; it was not clamped."
                    )
                st.success("Multimodal CWF fusion prediction and branch explanations are ready.")
            else:
                metadata_path, signature = _clinical_runtime_signature()
                clinical_runtime = _cached_clinical_runtime(
                    str(PROJECT_ROOT),
                    str(metadata_path),
                    signature,
                )
                clinical_prediction = predict_clinical(case_inputs, clinical_runtime)
                st.session_state["upload_case_result"] = clinical_prediction
                st.session_state["upload_case_rgb"] = None
                st.session_state["upload_case_inputs"] = case_inputs
                st.session_state["upload_case_classes"] = clinical_runtime.class_names
                st.session_state["upload_case_features"] = tuple(clinical_runtime.groups)
                if case_inputs.age_out_of_range:
                    st.warning(
                        "This age is outside the 6–94 year training range; it was not clamped."
                    )
                st.success("Clinical/text-only prediction and grouped probability-SHAP explanation are ready.")
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
            st.error(f"Could not predict this submitted case: {error}")

    if "upload_case_result" in st.session_state:
        if st.button("Clear submitted case", key="clear_upload_case"):
            for key in (
                "upload_case_result",
                "upload_case_rgb",
                "upload_case_inputs",
                "upload_case_classes",
                "upload_case_features",
                "upload_case_model_label",
            ):
                st.session_state.pop(key, None)
            st.rerun()
        stored_result = st.session_state["upload_case_result"]
        if isinstance(stored_result, ImageOnlyPrediction):
            _render_image_only_prediction(
                stored_result,
                st.session_state["upload_case_rgb"],
                st.session_state["upload_case_classes"],
                st.session_state.get("upload_case_model_label", "Image branch"),
            )
        elif isinstance(stored_result, ClinicalPrediction):
            _render_clinical_only_prediction(
                stored_result,
                st.session_state["upload_case_inputs"],
                st.session_state["upload_case_classes"],
                st.session_state["upload_case_features"],
            )
        else:
            _render_case_prediction(
                stored_result,
                st.session_state["upload_case_rgb"],
                st.session_state["upload_case_inputs"],
                st.session_state["upload_case_classes"],
                st.session_state["upload_case_features"],
            )


def main() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fb; color: #17243b; }
        .block-container { max-width: 1440px; padding-top: 1.25rem; padding-bottom: 3rem; }
        [data-testid="stSidebar"] { background: #111d31; }
        [data-testid="stSidebar"] * { color: #eef4fb; }
        .hero {
          padding: 1.8rem 2rem; border-radius: 20px; color: #f8fbff;
          background: linear-gradient(118deg, #10243b 0%, #174e5a 58%, #398679 100%);
          box-shadow: 0 16px 38px rgba(18, 40, 61, .14);
        }
        .hero h1 { font-size: 2.35rem; margin: .45rem 0; color: #fff; }
        .hero p { color: #d7e8ee; font-size: 1.05rem; margin: .2rem 0; }
        .eyebrow { letter-spacing: .13em; font-weight: 700; font-size: .73rem; opacity: .8; }
        .track-card {
          min-height: 205px; padding: 1.35rem 1.5rem; border-radius: 16px;
          border: 1px solid #dbe3ec; background: #fff;
        }
        .track-card h3 { margin: .35rem 0 .45rem; color: #1b2b42; }
        .track-card p { color: #53647a; }
        .track-card .flow { margin-top: 1.15rem; font-weight: 650; color: #1c4656; }
        .track-card .flow span { color: #2e9887; padding: 0 .35rem; }
        div[data-testid="stMetric"] {
          background: white; border: 1px solid #e0e6ee; padding: .8rem 1rem;
          border-radius: 14px; box-shadow: 0 5px 15px rgba(25, 45, 70, .04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("## SKIN RESEARCH LAB")
    st.sidebar.caption("PRESENTATION DEMO · READ-ONLY")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Real-data results",
            "Explainability gallery",
            "Upload case",
            "External evaluation",
            "Robustness laboratory",
            "Research reporting",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption("Local only · saved models · ephemeral upload inference")

    if page == "Overview":
        render_overview()
    elif page == "Real-data results":
        render_real_results()
    elif page == "Explainability gallery":
        render_explanation_gallery()
    elif page == "Upload case":
        render_upload_case()
    elif page == "External evaluation":
        render_external_eval()
    elif page == "Robustness laboratory":
        render_robustness_lab()
    else:
        render_research_reporting()


main()

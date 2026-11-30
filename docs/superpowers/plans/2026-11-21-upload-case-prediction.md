# Uploaded Case Prediction and Explanation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-case dashboard flow that predicts from an uploaded image and eight clinical values, then explains the saved model branches for that same input.

**Architecture:** Add typed upload inputs, exact training-compatible preprocessing, model loading, CWF fusion, ViT Grad-CAM, and grouped probability-Shapley in `research_demo/inference.py`. Add a separate **Upload case** page to the existing Streamlit app; keep saved cohort metrics and the existing pages unchanged.

**Tech Stack:** Python 3.11; Streamlit 1.67; PyTorch/torchvision; pandas/NumPy; saved XGBoost 3.2.0 model; existing Phase F grouped-Shapley and ViT helpers.

**Spec:** `docs/superpowers/specs/2026-11-21-upload-case-prediction-design.md`

## Global Constraints

- Process uploaded pixels and clinical inputs in memory only; do not save or log them.
- Do not train, calibrate, tune thresholds, or modify saved research outputs.
- Do not evaluate on the frozen test set or generate a synthetic cohort.
- Do not reuse frozen-row explanation values for a new upload.
- Explain the ViT and XGBoost branches separately; do not call either a CWF Shapley explanation.
- Do not calculate per-upload accuracy/F1 without a verified ground-truth diagnosis.
- Display saved cohort metrics as exploratory context, separate from uploaded-case outputs.
- Preserve the saved model's XGBoost 3.2.0 runtime; do not upgrade or retrain it.

## Review Focus

- Corrupt or unsupported image upload: reject explicitly and do not produce a prediction; test in Task 1.
- Missing, invalid, or unseen clinical categories and age outside 6–94: validate inputs and warn without silently clamping; test in Task 1.
- Missing training metadata, mismatched 40-column schema, or invalid background indices: fail explicitly before predicting; test in Task 2.
- Invalid branch probabilities or class-specific CWF weights: reject rather than normalize invalid values into a success-shaped result; test in Tasks 1 and 3.
- Stale frozen-row explanations accidentally shown for an uploaded image: assert the upload result is computed from its current input and the UI labels branch targets; test in Tasks 2–3.

---

### Task 1: Add upload input and preprocessing helpers

**Files:**
- Create: `research_demo/inference.py`
- Create: `research_demo/tests/test_case_inference.py`

**Interfaces:**
- Produces `ClinicalInputs` with `grew`, `itch`, `changed`, `elevation`, `bleed`, `hurt`, and `region` as strings and `age` as an integer.
- Produces `prepare_uploaded_image(image_bytes: bytes) -> torch.Tensor`, returning one raw RGB float tensor in `[0, 1]` with shape `(1, 3, 224, 224)`.
- Produces `encode_clinical_inputs(inputs: ClinicalInputs, columns: Sequence[str]) -> pd.DataFrame`, with exactly one row and the supplied saved column order.
- Produces `fuse_cwf(xgb_probabilities: np.ndarray, vit_probabilities: np.ndarray, xgb_weights: np.ndarray) -> np.ndarray`, with six output probabilities.

- [ ] **Step 1: Write failing tests** for corrupt/non-image bytes, RGB conversion and 224×224 shape, valid/invalid categorical inputs, age warning range, one-hot alignment to a 40-column schema, the saved class-specific CWF weighted-normalization formula, and rejection of malformed probabilities or weights.
- [ ] **Step 2: Run the focused tests and verify they fail** because the input/helper interfaces do not yet exist.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Expected: FAIL with missing `research_demo.inference` interfaces.

- [ ] **Step 3: Implement the typed inputs, image transform, clinical encoder, and validated CWF helper** in `research_demo/inference.py`. Use only the observed binary levels `True`, `False`, `UNK` and regions `ABDOMEN`, `ARM`, `BACK`, `CHEST`, `EAR`, `FACE`, `FOOT`, `FOREARM`, `HAND`, `LIP`, `NECK`, `NOSE`, `SCALP`, `THIGH`. Resize exactly to `(224, 224)` and preserve RGB/ImageNet normalization equivalence with `common.test_transform`; warn when integer age is outside 6–94 without clamping it.
- [ ] **Step 4: Run the focused tests and verify they pass.**

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Expected: PASS for image validation, field encoding, age warning, and CWF math.

- [ ] **Step 5: Commit the helper and tests** with `feat: add upload input preprocessing`.

### Task 2: Compute clinical-branch probabilities and grouped explanations

**Files:**
- Modify: `research_demo/inference.py`
- Modify: `research_demo/tests/test_case_inference.py`
- Modify: `research_demo/requirements.txt`
- Create: `experiments/phase_f/shapley.py`
- Modify: `experiments/phase_f/tabular_eval.py`
- Create: `experiments/phase_f/tests/test_shapley.py`

**Interfaces:**
- Produces `ClinicalRuntime` containing the saved XGBoost model, ordered model columns, class names, and 200-row training background.
- Produces `ClinicalPrediction` containing a six-class probability vector, predicted class index, and eight grouped probability-Shapley values for that predicted class.
- Produces `load_clinical_runtime(project_root: Path, metadata_path: Path) -> ClinicalRuntime`.
- Produces `predict_clinical(inputs: ClinicalInputs, runtime: ClinicalRuntime) -> ClinicalPrediction`.

- [ ] **Step 1: Write failing tests** using synthetic clinical rows and a deterministic toy classifier. Assert saved-column alignment, training-only background selection and class-stratified counts `[34, 34, 33, 33, 33, 33]`, six finite probabilities, eight grouped contributions, and probability-space efficiency at `1e-5`. Add negative cases for missing metadata/checkpoints, wrong model columns, and out-of-range background indices.
- [ ] **Step 2: Run the focused tests and verify they fail** on the absent runtime and prediction interfaces.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Expected: FAIL with missing clinical runtime/prediction behavior.

- [ ] **Step 3: Extract the exact grouped-Shapley helpers** (`build_feature_groups`, `construct_coalition_batch`, and `exact_group_shapley`) into `experiments/phase_f/shapley.py`; update `tabular_eval.py` to import them from there without changing its call behavior.
- [ ] **Step 4: Add exact model-runtime dependencies** to `research_demo/requirements.txt`: `joblib==1.5.2`, `scikit-learn==1.6.1`, and `xgboost==3.2.0`. These match the saved model's recorded Phase F environment; preserve the existing PyTorch/CUDA and NumPy versions. Do not add a SHAP runtime dependency.
- [ ] **Step 5: Implement `load_clinical_runtime` and `predict_clinical`**. Load only the saved XGBoost model and column order. Reconstruct training rows/background from `split_v1.json`, the configured local metadata, and the saved 200 indices; do not load test images or test labels. Reuse `experiments.phase_f.shapley`, explain the XGBoost branch's argmax, and assert the eight-value efficiency identity before returning.
- [ ] **Step 6: Run the focused tests and verify they pass**, including the synthetic toy-model efficiency, failure cases, and extracted-helper tests.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest discover -s experiments\phase_f\tests -p test_shapley.py -v`

Expected: PASS; clinical background rows come only from the training split and the shared grouped-Shapley helper passes its behavior tests.

- [ ] **Step 7: Commit the clinical runtime, helper extraction, dependency pins, and tests** with `feat: add upload clinical explanations`.

### Task 3: Add ViT prediction, Grad-CAM, and CWF fusion

**Files:**
- Modify: `research_demo/inference.py`
- Modify: `research_demo/tests/test_case_inference.py`

**Interfaces:**
- Produces `CaseRuntime` containing a `ClinicalRuntime`, loaded ViT model/device, and six saved CWF weights.
- Produces `CasePrediction` containing the nested `ClinicalPrediction`, six-class ViT and CWF probabilities, ViT/CWF predicted class indices, a finite `(14, 14)` Grad-CAM map, and the predicted-class CWF weight/weighted branch terms.
- Produces `load_case_runtime(project_root: Path, metadata_path: Path, device: torch.device | None = None) -> CaseRuntime`.
- Produces `predict_uploaded_case(image: torch.Tensor, inputs: ClinicalInputs, runtime: CaseRuntime) -> CasePrediction`.

- [ ] **Step 1: Write failing tests** with a lightweight fake ViT and the Task 2 clinical fixture. Assert six finite probability values per branch, CWF argmax, the saved class-specific weighted-normalization formula, Grad-CAM target equal to the CWF argmax and map shape for the supplied synthetic image, a fresh map calculation for a second synthetic input, rejection of invalid model probabilities, and failure on malformed checkpoints or CWF weights.
- [ ] **Step 2: Run the focused tests and verify they fail** on the missing ViT/CWF interfaces.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Expected: FAIL on missing ViT/CWF behavior.

- [ ] **Step 3: Implement `load_case_runtime` and `predict_uploaded_case`**. Load the strict ViT checkpoint using the established architecture/preprocessing/Grad-CAM helpers without calling the full Phase F data loader. Use the Task 2 clinical output and saved `fusion_v1.json` weights to compute CWF probabilities; target Grad-CAM at the CWF argmax. Keep branch and CWF class indices explicit and retain the weighted terms as pre-normalization fusion context.
- [ ] **Step 4: Run the focused tests and verify they pass** for the fake-model predictions, CWF math, and Grad-CAM target alignment.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_case_inference -v`

Expected: PASS; no frozen-test images or saved test-row explanations are used.

- [ ] **Step 5: Commit the ViT/CWF runtime and tests** with `feat: add upload image explanation and fusion`.

### Task 4: Add the Upload case dashboard page

**Files:**
- Modify: `research_demo/app.py`
- Modify: `research_demo/tests/test_dashboard_app.py`

**Interfaces:**
- Adds `render_upload_case() -> None` and a sidebar navigation option named `Upload case`.
- Uses `load_case_runtime` through a `st.cache_resource` wrapper keyed by project/data/model file paths and modification times.
- Calls `predict_uploaded_case` only after the user activates **Predict and explain**.

- [ ] **Step 1: Write failing AppTest cases** asserting that the page exposes an image uploader, the six tri-state controls, the 14-option region selector, age input, and explicit run button; no prediction appears before submission; and existing pages still render.
- [ ] **Step 2: Run the focused AppTest cases and verify they fail** because the upload page and controls do not yet exist.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_dashboard_app -v`

Expected: FAIL on missing Upload case page/controls.

- [ ] **Step 3: Add the form and result panels**. Keep uploads and form values in session memory only. Display CWF and branch probabilities, a Grad-CAM overlay labelled as a ViT explanation, eight clinical SHAP rows labelled as an XGBoost explanation, and the weighted CWF branch terms labelled as a fusion breakdown. Keep saved accuracy/macro-F1/NLL in a separate cohort-context area, and state that they do not measure the uploaded case.
- [ ] **Step 4: Run AppTest and verify all page assertions pass**, including the existing real-data support regression and unchanged existing navigation.

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest research_demo.tests.test_dashboard_app -v`

Expected: PASS with no uncaught app exceptions.

- [ ] **Step 5: Commit the page and tests** with `feat: add upload prediction dashboard`.

### Task 5: Document and smoke-test the complete flow

**Files:**
- Modify: `research_demo/README_DEMO.md`
- Modify: `research_demo/logs/dashboard_smoke_test.txt`
- Create: `research_demo/screenshots/06_upload_case.png`

**Interfaces:**
- Documents the launch command, required local metadata path configuration, privacy behavior, input fields, explanation scopes, and cohort-metric caveat.
- Records the smoke-test command, outcomes, runtime package versions, and confirmation that no research outputs changed.

- [ ] **Step 1: Run the full dashboard test suite and compile checks.**

Run: `D:\vit_gpu_env\Scripts\python.exe -m unittest discover -s research_demo\tests -v`

Expected: PASS for helper and app tests.

Run: `D:\vit_gpu_env\Scripts\python.exe -m py_compile research_demo\app.py research_demo\inference.py research_demo\data_utils.py`

Expected: exit code 0.

- [ ] **Step 2: Submit one generated, non-dataset RGB image and synthetic clinical inputs through the actual upload page and saved checkpoints.** Verify six-class output shapes, finite values, CWF normalization, finite Grad-CAM, eight SHAP values, efficiency, and the distinct ViT/XGBoost/CWF/cohort labels. Do not use any frozen train/test image or report this smoke input as a research result.
- [ ] **Step 3: Open every dashboard page, capture the blank upload form screenshot, and verify the app health endpoint.** Confirm uploaded bytes/clinical inputs are not written to disk and check the git diff/status for changes to outputs, checkpoints, data, or Phase G configs.
- [ ] **Step 4: Update the README and smoke log** with exact commands, package versions, verified behavior, limitations, and screenshot path.
- [ ] **Step 5: Run the full test suite once more and commit the documentation/evidence** with `docs: document upload prediction demo`.

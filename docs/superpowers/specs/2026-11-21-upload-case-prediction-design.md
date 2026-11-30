# Uploaded Case Prediction and Explanation

## Intent

Add an evaluator-facing, single-case workflow to the existing Streamlit
dashboard. A user supplies a lesion photograph and the eight clinical inputs;
the dashboard runs the already-saved ViT and XGBoost checkpoints, displays the
CWF prediction, and explains each branch for that uploaded case.

The workflow is a research demonstration, not a diagnostic or clinical
decision-support tool. The current cohort metrics remain separate from the
uploaded case.

## Goals

- Accept one PNG or JPEG image and eight clinical inputs:
  `grew`, `itch`, `changed`, `elevation`, `bleed`, `hurt`, `region`, and `age`.
- Show the XGBoost, ViT, and CWF predicted classes and six-class model
  probability outputs.
- Show an image Grad-CAM map for the ViT branch and exact grouped probability
  Shapley values for the eight clinical variables in the XGBoost branch.
- Show a labeled CWF branch-weight breakdown without presenting it as a CWF
  Shapley explanation.
- Keep saved cohort accuracy, macro-F1, and NLL visibly separate from
  upload-specific outputs.
- Keep uploaded pixels and clinical inputs in memory only; do not save or log
  them.

## Non-goals and anti-goals

- No model training, calibration, threshold selection, or changes to saved
  research outputs.
- No evaluation on the frozen test set and no synthetic-cohort generation.
- No reusing frozen-row explanation values for a new upload.
- No claim that an uploaded-case probability is diagnostic risk or that a
  branch explanation explains the fused CWF function.
- No per-upload accuracy/F1 calculation without a verified ground-truth
  diagnosis.

## Current project facts and constraints

- The final ViT checkpoint is `outputs/vit_final_v1.pt`; its established
  preprocessing is RGB resize to 224×224 and ImageNet mean/std normalization.
- The final XGBoost checkpoint is `outputs/xgb_final_v1.joblib`; the saved
  model expects its existing 40-column one-hot schema. The eight source
  variables are encoded into that schema in the order saved with the model.
- CWF is selected in `outputs/fusion_v1.json`; it blends the two branch
  probability vectors with a saved class-specific XGBoost weight, then
  normalizes the result.
- The existing exact clinical explanation method groups model columns into
  the eight source variables and enumerates 256 coalitions against 200
  class-stratified training-background rows in probability space. The
  background indices are saved in `outputs/treeshap_v1.npz`; training
  metadata is available locally at the project's configured data path.
- The six binary-like inputs use the dataset's `True`, `False`, or `UNK`
  levels. `region` uses the 14 observed categorical levels. `age` is an
  integer; the audited training range is 6–94.
- The dashboard must remain local-only. Checkpoints are loaded safely where
  supported, missing dependencies or artifacts must be reported explicitly,
  and no uploaded input is written to disk.

## Approaches considered

1. **Image-only prediction.** Reuse the ViT checkpoint and show a Grad-CAM
   map. This is simpler, but it does not demonstrate the multimodal model or
   its clinical feature contribution.
2. **Saved frozen-row lookup.** Show an existing prediction and explanations
   for a known test row. This avoids new inference, but cannot explain a new
   uploaded case and risks implying that old explanations belong to it.
3. **Multimodal uploaded-case prediction — selected.** Take an image and the
   eight clinical inputs, run the saved branch checkpoints locally, combine
   their probabilities with the saved CWF weights, and compute branch-specific
   explanations for that same input. This is the closest match to the
   project's actual system and to the requested evaluator demonstration.

The user selected approach 3 and selected branch explanations plus a labeled
CWF breakdown; a new CWF modality-Shapley reference game is out of scope.

## Proposed experience

```text
Upload image  +  enter 8 clinical values
                   │
            [Predict and explain]
                   │
      XGBoost probability ───┐
      ViT probability ──────┼──> CWF probability vector
                             │
      XGBoost: 8 grouped Shapley values
      ViT: Grad-CAM overlay
                             │
      Show prior cohort metrics separately
```

The uploaded image and clinical fields are collected together. The user
explicitly clicks **Predict and explain**; changing form fields alone does not
run the checkpoints.

The result view contains:

1. **Prediction:** CWF predicted class and all six class probabilities, with
   XGBoost and ViT branch predictions shown separately.
2. **Image explanation:** uploaded image with a Grad-CAM overlay targeted at
   the CWF-predicted class. Label it as a ViT-branch explanation.
3. **Clinical explanation:** the eight input values and signed grouped
   probability-Shapley contributions for the XGBoost branch's predicted class.
   Positive/negative contributions are described relative to that branch and
   its declared training background.
4. **Fusion context:** show the saved per-class CWF weight and the two
   weighted branch terms for the predicted class, labeled as a fusion
   breakdown rather than a Shapley attribution.
5. **Cohort context:** link or expander for the saved exploratory test metrics;
   state these are prior cohort results, not validation of the uploaded case.

The six binary-like controls use `True` / `False` / `UNK`; `region` uses the
14 categories observed in the training metadata; `age` is a whole number.
Values outside the audited training age range are allowed only with a
prominent out-of-range warning. The image is resized exactly as in the
existing image pipeline.

## Implementation boundaries

- Put upload inference and preprocessing in a focused helper module under
  `research_demo/`; keep the current saved-results pages unchanged.
- Reuse the saved model column order and CWF weights. Do not fit encoders,
  change model artifacts, or infer schema from the uploaded input alone.
- Reconstruct the existing 200-row training background from the saved
  training split, metadata, and background indices. Explain only the clinical
  branch's predicted class; assert grouped-Shapley efficiency at the existing
  tolerance before displaying values.
- Generate Grad-CAM for the uploaded input only. Do not load the frozen test
  images or invoke the Phase F full-dataset evaluation entry point.
- Prefer the available CUDA device and fall back to CPU with a visible
  progress indicator. Load model resources once per app process; keep each
  uploaded image and its computed result session-scoped and non-persistent.
- Validate file type, image decode, field values, checkpoint/schema alignment,
  probability shapes and finiteness. Display explicit errors rather than
  fallback predictions.
- Leave all existing output artifacts and Phase G authorization files
  untouched.

## Acceptance criteria

- A valid image plus all eight inputs produces aligned six-class XGBoost,
  ViT, and CWF probability vectors, and the CWF vector matches the saved
  weighted-fusion formula within numerical tolerance.
- The displayed CWF class is the CWF argmax; branch argmaxes are labeled
  independently.
- Grad-CAM is generated for the uploaded image, is finite, and has shape
  14×14 before overlay.
- Clinical grouped contributions cover all eight input variables and pass
  the exact grouped-Shapley efficiency check for the displayed XGBoost target.
- The UI labels branch explanations, fusion breakdown, and saved cohort
  metrics distinctly. No stored test-row explanation is presented as an
  upload explanation.
- Invalid image, missing checkpoint/background metadata, and invalid clinical
  values produce explicit errors and no prediction.
- Tests use synthetic/local fixtures and do not load or evaluate the frozen
  test images.
- A smoke test confirms no uploaded image or clinical value is persisted.
- The existing dashboard pages and saved metrics remain unchanged.

## Builder decisions

- Use the exact input categories found in the local training metadata rather
  than introducing new categories.
- Keep the feature explanation focused on the XGBoost branch's predicted
  class, matching the existing grouped probability-explanation convention.
- Warn on age outside 6–94 but do not silently clamp or transform it.
- Render saved cohort metrics as exploratory context, not as upload-level
  performance.

# External evaluation protocol

**Status:** Frozen before external-model inference  
**Dataset:** HAM10000, ISIC Archive collection 212  
**Model:** Existing PAD-UFES-20 ViT checkpoint only

## Dataset and model population

Use the complete verified HAM10000 collection manifest. Preserve downloaded
image bytes. The external evaluation uses no PAD-UFES-20 test rows, and no
external data is used for model selection, training, fine-tuning, threshold
selection, or other method development.

The checkpoint must match SHA-256
`601E57558F2968F46C2C43417F5C3139C09EDF6ABFA358EEBA759CAECED1639C`. Verify
the saved six-class order (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`) against
`outputs/fusion_v1.json` before loading. Do not evaluate the CWF fusion model:
HAM10000 does not provide the required eight PAD-UFES-20 clinical variables.

## Preprocessing

Decode each source image, convert it to RGB, resize to 224 x 224 using the
existing torchvision resize behavior, convert to `[0, 1]` tensor values, then
normalize with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation
`(0.229, 0.224, 0.225)`. Verify parity with the repository's existing
preprocessing implementation. Record the checkpoint, source-manifest, config,
protocol, and output hashes.

## Label mapping and metric population

Use the most-specific raw HAM field `diagnosis_3`. Only these exact diagnoses
map to model classes:

| HAM10000 `diagnosis_3` | PAD-UFES-20 class | Decision |
| --- | --- | --- |
| `Basal cell carcinoma` | `BCC` | Exact match |
| `Melanoma, NOS` | `MEL` | Exact melanoma diagnosis |
| `Nevus` | `NEV` | Exact match |

Keep all other diagnoses unmapped. In particular, do not map solar/actinic
keratosis to `ACK`, pigmented benign keratosis to `SEK`, dermatofibroma to any
PAD class, or squamous cell carcinoma to `SCC` without expert adjudication.
Report mapped and unmapped counts separately. Metrics use only images with one
of the three exact mapped ground-truth labels; model predictions remain
six-way, so predictions into the other PAD classes are incorrect.

## Metrics and uncertainty

On the mapped population, report overall accuracy, per-class precision,
recall/sensitivity, specificity, F1, macro-F1, a confusion matrix with the
three mapped truth rows and all six prediction columns, and one-vs-rest AUROC
for mapped classes when both positive and negative examples are present.
Calculate multiclass negative log-likelihood, six-way Brier score, and
15-bin equal-width top-label expected calibration error only on the same
mapped population. Omit unsupported metrics with an explicit reason; never
substitute zero for an undefined value.

Use 2,000 percentile cluster-bootstrap resamples, 95% confidence intervals,
and seed `20261124`. Resample lesion IDs as clusters, preserving all images of
a selected lesion together. HAM10000 does not provide patient identifiers, so
these intervals do not account for dependence across lesions from the same
patient.

## Interpretation and separation

Treat PAD-UFES-20-to-HAM10000 as a dermoscopy domain-shift evaluation distinct
from the clinical-photograph PAD-UFES-20 source domain. Discuss acquisition,
resolution, label granularity, class balance, and unsupported diagnoses
alongside the results. A decrease in performance alone is not proof of model
failure. Do not combine HAM10000 and DDI into a single score; DDI remains
blocked unless individual access and the intended use of derived inference
outputs are authorized.

The machine-readable settings are in
[`experiments/external_eval/config/ham10000.json`](../../experiments/external_eval/config/ham10000.json).

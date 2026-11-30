# External Dataset Evaluation Design

## Intent

Assess how the frozen PAD-UFES-20 ViT image classifier behaves on independent
dermatology image datasets, and prepare traceable evidence for a future
publication. This is a research evaluation, not a diagnostic tool. The
dashboard is out of scope.

## Goals

- Acquire HAM10000 only through a verified official ISIC source and preserve
  original files and source metadata.
- Investigate DDI availability and terms. Acquire/use it only when access and
  research-use terms permit; do not bypass registration or manual access.
- Audit images, labels, identifiers, quality, duplicates, and missing metadata.
- Compare imaging modality, diagnoses, identifiers, and preprocessing with
  PAD-UFES-20 without forcing incompatible categories into its six classes.
- Evaluate the existing ViT checkpoint without retraining or fine-tuning, only
  for defensibly mapped labels and with the exact saved preprocessing.
- Keep each dataset's evidence separate and produce provenance, metrics,
  uncertainty, tables, graphs, limitations, and a next-stage recommendation.

## Non-goals and anti-goals

- No model retraining, fine-tuning, threshold optimization, or test-guided
  method selection.
- No evaluation of CWF on external data without the required eight clinical
  features; no invented metadata.
- No merging dataset scores into one result or interpreting a performance drop
  as model failure without considering domain shift.
- No changes to frozen PAD-UFES-20 files, model checkpoints, prior result
  artifacts, or Phase G authorization.
- No publication or redistribution of restricted images or metadata.
- No dashboard redesign and no image-tampering experiment.
- No external validation claim until the evaluation has actually run and its
  protocol and outputs have been checked.

## Approaches considered

1. **Official-source-first (selected):** Resolve the official ISIC collection
   API/download path, acquire and verify HAM10000, and investigate DDI without
   bypassing its research-use portal. This prioritizes independent evidence
   while keeping provenance and license boundaries explicit.
2. **Challenge-archive-first:** Download official challenge archives before
   reconciling collection metadata. This may simplify bulk transfer but risks
   version and metadata mismatch and duplicate downloads.
3. **Audit-first:** Build audit tooling before transferring images. This
   reduces storage risk but delays the user's stated HAM10000 acquisition
   priority.

The user selected approach 1. If direct official access, version identity, or
permitted use cannot be verified, stop that acquisition path and report the
blocker rather than substituting an unofficial mirror.

## Current evidence and constraints

- The saved PAD-UFES-20 ViT checkpoint is
  `outputs/vit_final_v1.pt`; its observed SHA-256 is
  `601E57558F2968F46C2C43417F5C3139C09EDF6ABFA358EEBA759CAECED1639C`.
- The existing inference path loads a strict `vit_b_16` state dict and expects
  six ordered outputs: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`.
- Existing preprocessing is RGB, resize to 224x224, tensor conversion, and
  ImageNet mean/std normalization. External evaluation must use this unchanged.
- The ISIC HAM10000 collection page reports 11,720 dermoscopic images,
  8,838 specified lesions, zero specified patients, and CC BY-NC 4.0 with
  attribution requirements.
- The official ISIC API v2 schema documents
  `GET /api/v2/images/search/` with `collections`, `limit`, and `cursor`
  parameters. An anonymous probe of
  `https://api.isic-archive.com/api/v2/images/search/?collections=212&limit=5`
  returned count 11,720 and HAM IDs beginning `ISIC_0024306`; its `next` URL
  returned the next page. A sample record includes an image URL, byte size,
  per-image `CC-BY-NC` license/attribution, nested diagnosis metadata, and a
  lesion ID. The complete listing and unique lesion count still require
  verification before inference. The general `/api/v2/images/` endpoint does
  not apply a collection filter.
- DDI's official pages report 656 images from 570 patients and skin-tone
  metadata. Access is through a research-use portal with individual
  registration and restrictive terms. No credentials or access are available
  in this workspace; if direct public download is not available, record DDI as
  access-blocked and continue with HAM10000.
- No external dataset directory or acquired external images are present in the
  repository at design time.
- The working tree already contains unrelated local changes. Preserve them;
  do not commit or push.

## Acquisition and audit design

Store source datasets separately and never alter downloaded image bytes:

```text
data/external/
  ham10000/
    original/
    metadata/
    audit/
    manifests/
  ddi/
    original/
    metadata/
    audit/
    manifests/
outputs/external_eval/
  ham10000/
  ddi/
```

For each source, record source URL, collection/dataset version, retrieval date,
license/terms, attribution, archive names and checksums, and the frozen model
hash. Verify archive integrity before safe extraction; reject unsafe paths and
preserve the original archive when permitted. Do not copy dataset images into
Git or distribute them.

Create one manifest row per image with dataset image ID, relative original
path, raw and mapped diagnosis, patient and lesion IDs when supplied, file
format/dimensions, SHA-256, source, and license. Never fabricate missing
identifiers. Audit counts and missingness directly from the downloaded
metadata, including any discrepancy with the source's advertised counts.

Produce CSV audit tables and a written report covering class distributions,
available skin-tone values, dimensions/formats, unreadable files, duplicate
IDs, exact hashes, candidate near-duplicates, and label/metadata inconsistencies.
Near-duplicate detection is candidate generation only; it must not delete or
rewrite source images. Cross-dataset matching against PAD-UFES-20 is read-only
and only possible if its authorized local images are available.

## Label compatibility and evaluation protocol

Use explicit, versioned label-mapping tables with the source diagnosis,
target PAD-UFES-20 class (if any), decision, and rationale. Initial possible
direct matches for HAM10000 are BCC, melanoma, and nevus; each must be checked
against the actual metadata semantics. Do not automatically map `akiec` to
`ACK`, `bkl` to `SEK`, or any other clinically broader/narrower category.
Unmatched or ambiguous diagnoses remain unmapped and are excluded from mapped
classification metrics, with their counts reported.

Mapping decisions are limited to unambiguous nomenclature/ontology matches.
Any broader clinical equivalence requires dermatology expert adjudication; if
that review is unavailable, leave the diagnosis unmapped rather than guessing.

Use the frozen six-output model as-is. On mapped examples, preserve the
original six-way argmax: predictions in unsupported PAD classes count as
incorrect rather than being silently re-labeled. Use only directly mapped
class probabilities for class-wise discrimination metrics. Report the exact
metric population and denominator for every result. Do not report metrics when
the mapping or class support is inadequate.

For each dataset independently, calculate only supported metrics from the
requested set: accuracy, precision, recall, macro-F1, per-class sensitivity
and specificity, confusion matrix, AUROC, NLL/Brier/ECE, and confidence
intervals. Where patient IDs exist, resample by patient; for HAM10000, where
the collection reports no patient identifiers, resample by lesion and clearly
state that patient-level dependence cannot be addressed. Fix and record all
bootstrap, class-support, and calibration-bin settings before evaluation.

Treat PAD-UFES-20-to-HAM10000 as a dermoscopy domain-shift evaluation distinct
from PAD-UFES-20-to-DDI, which uses clinical photographs. Report each dataset
separately. Do not use the frozen PAD-UFES-20 test set for additional method
development or as external evaluation data.

## Reproducibility and deliverables

Record checkpoint SHA-256, source and dataset version, acquisition timestamp,
license/attribution, software versions, exact preprocessing, class order and
mapping, evaluation configuration, seeds, and manifest hashes. Save predictions
and derived metrics only under `outputs/external_eval/<dataset>/`; keep source
images under `data/external/<dataset>/`.

Deliver an acquisition/integrity report, DDI access report, CSV audits,
class-distribution graphs, duplicate/image-quality audit, PAD-UFES-20
compatibility report, frozen-model/preprocessing verification, external
evaluation protocol and results where valid, limitations/risks, and a
recommendation for the next stage. Clearly distinguish completed dataset
evidence from blocked access, engineering checks, and unevaluated plans.

## Decisions left to the implementer

- Select concrete duplicate-candidate thresholds and fixed statistical
  settings in a versioned config before examining external model results.
- DDI inference and derived outputs remain gated on the current research-use
  agreement permitting those actions; if unclear, do not use DDI until terms
  are confirmed.

## Governance note

Institutional ethics/IRB and data-use approval requirements have not been
verified. Do not claim such approval. The project owner is responsible for
confirming any institution-specific requirements before publication or
restricted-data use.

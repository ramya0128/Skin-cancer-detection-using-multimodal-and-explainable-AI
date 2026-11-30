# PAD-UFES-20 compatibility and external-dataset comparison

**Assessment date:** 2026-11-24  
**Scope:** Read-only comparison for external generalization; not a model result

## Dataset characteristics

| Dataset | Images | Modality | Diagnostic labels | Group identifiers | Skin-tone information |
| --- | ---: | --- | --- | --- | --- |
| PAD-UFES-20 | 2,298 local metadata/image rows | Clinical smartphone photographs; local source files are PNG with varied resolutions | ACK 730, BCC 845, MEL 52, NEV 244, SCC 192, SEK 235 | 1,373 patients and 1,641 lesions; image IDs are unique | `fitspatrick` is present but missing for 804/2,298 rows |
| HAM10000 / ISIC collection 212 | 11,720 official API records; acquisition reconciliation is pending | Dermoscopic images, source-record dimensions reported as 600 x 450; downloaded originals are JPEG | See mapping table and source-label counts below | 8,838 specified lesions; no specified patient IDs | No skin-tone variable was found in the collection records inspected |
| DDI | 656 official-site images from 570 patients | Clinical photographs | Pathology-confirmed diagnoses; no local label inventory because the data were not acquired | Patient grouping reported by the site; no image-level IDs were accessed here | Fitzpatrick groups I-II: 208; III-IV: 241; V-VI: 207 |

PAD-UFES-20 inventory values were computed from the available local metadata
and image directory. Its 2,298 image files were readable PNGs; image
dimensions vary. The HAM counts and labels below are from the complete official
ISIC collection listing. HAM image transfer and file-level audit remain
separate gates; this report does not imply they are complete.

## HAM10000 diagnosis mapping

Only exact, unambiguous diagnoses are mapped to the six PAD-UFES-20 model
outputs. Mapping uses the most-specific source field, `diagnosis_3`.

| HAM10000 `diagnosis_3` | Source count | PAD class | Decision and rationale |
| --- | ---: | --- | --- |
| Basal cell carcinoma | 622 | BCC | Exact diagnosis-name match |
| Melanoma, NOS | 1,305 | MEL | Exact melanoma diagnosis; PAD class is melanoma |
| Nevus | 7,737 | NEV | Exact diagnosis-name match |
| Solar or actinic keratosis | 149 | — | Unmapped; do not assume equivalence to PAD `ACK` |
| Pigmented benign keratosis | 1,338 | — | Unmapped; broader label than PAD `SEK` |
| Dermatofibroma | 160 | — | No compatible PAD class |
| Squamous cell carcinoma, NOS | 229 | — | Not mapped without expert adjudication |

The three exact mappings cover 9,664 of 11,720 source records. Preserve all
other diagnoses as unmapped and report their counts. Do not relabel or
renormalize the six-way model output: predictions in any unsupported PAD class
count as incorrect for mapped examples. These counts do not substitute for
the post-acquisition manifest audit.

## Preprocessing and evaluation compatibility

The existing ViT preprocessing is RGB conversion, resize to 224 x 224, tensor
conversion, and ImageNet mean/std normalization. It is reused unchanged for
external images. PAD's clinical smartphone photos and DDI clinical photos are
not the same acquisition domain; HAM10000 is dermoscopy and must be treated as
a distinct modality. Image resizing does not remove this domain difference.

HAM10000 provides lesion IDs but no patient IDs. Confidence intervals therefore
resample lesions and cannot account for within-patient dependence across
lesions. PAD-UFES-20 has patient and lesion IDs, but its frozen test set is not
used for external evaluation or method development. The CWF model requires
eight clinical variables and is not evaluated on HAM10000 or DDI; absent
variables are not imputed or invented.

## Duplicate checks and remaining evidence

The PAD source images and their metadata are available locally. Cross-dataset
exact- and near-duplicate comparisons are to be run read-only after HAM
acquisition is complete. DDI cannot be compared because access requires
registration and no data were acquired. Until those checks run, no claim of
cross-dataset image independence beyond the collection provenance is made.

Resolution distributions, source-size discrepancies, unreadable-file counts,
and duplicate candidates will be updated from the final verified manifests and
audit CSVs. Near-duplicate matches are candidates only; they do not justify
modifying source files.

## Interpretation limits

Differences in class composition, label ontology, imaging modality, resolution,
and acquisition conditions can affect external performance. A lower score on
HAM10000 cannot automatically be interpreted as model failure. The evaluation
is a frozen-model, retrospective external-domain assessment and is not
prospective clinical validation. No DDI metric or combined external score is
reported.

## Sources

- [Official HAM10000 ISIC collection](https://api.isic-archive.com/collections/212/)
- [HAM10000 dataset descriptor](https://doi.org/10.1038/sdata.2018.161)
- [DDI dataset description and terms](https://ddi-dataset.github.io/)
- [Stanford AIMI DDI dataset page](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images)

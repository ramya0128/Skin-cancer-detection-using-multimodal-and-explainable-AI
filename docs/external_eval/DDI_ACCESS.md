# DDI acquisition and access status

**Assessment date:** 2026-11-24  
**Status:** Registration required; not acquired or evaluated

## Official-source findings

- The [DDI dataset site](https://ddi-dataset.github.io/) describes 656
  pathology-confirmed clinical images from 570 unique patients. It reports
  Fitzpatrick skin-tone strata of 208 images in I-II, 241 in III-IV, and 207
  in V-VI.
- The [Stanford AIMI dataset page](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images)
  currently links to the [Redivis dataset portal](https://stanford.redivis.com/datasets/3r16-5mby7gfer).
- The DDI site states that download access is through the Stanford AIMI shared
  datasets portal and requires individual registration and acceptance of the
  research-use agreement. No public direct-download URL was documented by the
  official pages reviewed for this assessment.

## Terms and handling decision

The published agreement limits use to personal, non-commercial research. It
prohibits redistribution or publication of any portion of the dataset without
prior written permission, sharing the download link, re-identification, and
clinical use. Its restriction on creating derivative works also makes
permission for model inference and derived prediction files unclear.

No registration was submitted, no gated link was accessed, and no credentials
were used. DDI images and metadata were not downloaded, copied, audited, or
evaluated. The acquisition status is therefore `registration_required`; the
dataset is unavailable to this workspace under the current no-registration
scope. No DDI performance, skin-tone audit, or PAD-UFES-20 comparison is
claimed.

Before any later DDI use, obtain individual access and confirm that the
agreement permits frozen-model inference, storage of derived predictions, and
the intended publication. Do not redistribute DDI data or derived materials
without permission. HAM10000 work proceeds independently.

## Sources

- [DDI dataset description and research-use agreement](https://ddi-dataset.github.io/)
- [Stanford AIMI DDI dataset page](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images)
- [Stanford Redivis access portal](https://stanford.redivis.com/datasets/3r16-5mby7gfer)

# External Dataset Generalization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Acquire and audit HAM10000, document DDI access, and evaluate the frozen PAD-UFES-20 ViT on independent images only where direct diagnosis mapping is defensible.

**Architecture:** Add an isolated `experiments/external_eval` package for official-source acquisition, manifests, audits, mapping, frozen-model inference, and metrics. Keep source images under `data/external/` and derived evaluation outputs under `outputs/external_eval/`; do not modify the existing dashboard or frozen research artifacts.

**Tech Stack:** Python 3.11-compatible code, standard-library HTTP/JSON/hash support, existing NumPy/pandas/Pillow/PyTorch/scikit-learn/SciPy/Matplotlib environment, `unittest`; reuse the existing strict ViT loader and preprocessing.

**Spec:** `docs/superpowers/specs/2026-11-24-external-generalization-design.md`

## Global Constraints

- HAM10000 must come from a verified official ISIC source; do not substitute an unofficial mirror.
- Do not bypass DDI registration or research-use terms; skip DDI use if inference or derived results are not clearly permitted.
- Do not retrain or fine-tune the saved ViT; verify checkpoint SHA-256 `601E57558F2968F46C2C43417F5C3139C09EDF6ABFA358EEBA759CAECED1639C`.
- Preserve the output order `ACK, BCC, MEL, NEV, SCC, SEK` and RGB/224x224/ImageNet preprocessing.
- Map only unambiguous diagnoses; never infer or synthesize missing clinical data.
- Keep each external dataset's metrics separate; do not use the frozen PAD-UFES-20 test set for new method development.
- Do not alter existing checkpoints, outputs, split data, cache files, or Phase G authorization.
- Preserve existing uncommitted changes. Do not commit or push.
- Keep downloaded data out of Git and do not distribute images or restricted metadata.

## Review Focus

- Incorrect ISIC collection filtering or incomplete pagination: fixture tests must prove every page is collected and every record belongs to collection 212 (Task 1).
- Interrupted, corrupt, or mismatched image downloads: tests must prove resume/retry behavior does not bless partial files and manifests record verified bytes (Task 2).
- Invalid, ambiguous, or absent diagnoses/IDs: tests must preserve raw labels and mark unknown mappings/identifiers as missing rather than inventing values (Task 4).
- Preprocessing or checkpoint drift: tests must verify the exact checkpoint hash, six-class order, RGB conversion, resize, normalization, and deterministic output shape (Task 5).
- Metrics on unsupported labels or absent classes: tests must reject invalid AUROC/calibration requests and count predictions outside mapped classes as errors (Task 6).

## File Structure

- Create `experiments/external_eval/isic_api.py` for documented ISIC collection pagination and image-record retrieval.
- Create `experiments/external_eval/acquire.py` for safe, resumable downloads and source manifests.
- Create `experiments/external_eval/audit.py` for metadata/image audits and duplicate-candidate reports.
- Create `experiments/external_eval/compatibility.py` for diagnosis mapping and comparison to PAD-UFES-20 metadata.
- Create `experiments/external_eval/inference.py` for frozen ViT predictions using the established checkpoint loader and preprocessing.
- Create `experiments/external_eval/metrics.py` for supported metrics and cluster bootstrap intervals.
- Create `experiments/external_eval/report.py` and `__main__.py` for report generation and a non-interactive CLI.
- Create `experiments/external_eval/cli.py` for shared command parsing; acquisition is available before the later audit/evaluation subcommands.
- Create focused tests under `experiments/external_eval/tests/`; all network access in tests must be mocked.
- Create `experiments/external_eval/tests/__init__.py` so focused unittest module commands work.
- Create `experiments/external_eval/config/ham10000.json` for version, source, mapping, duplicate-candidate and statistical settings.
- Modify `.gitignore` to exclude `data/external/` and `outputs/external_eval/` from accidental commits.
- Write source data only under `data/external/{ham10000,ddi}/`; write metrics, predictions, reports, and plots only under `outputs/external_eval/{ham10000,ddi}/`.
- Create `docs/external_eval/` for the external-evaluation protocol, compatibility report, and DDI access report; update `CONTEXT.md` and `ARCHITECTURE.md` only after verified deliverables exist.

---

### Task 1: Resolve and implement official ISIC collection listing

**Files:**
- Create: `experiments/external_eval/__init__.py`
- Create: `experiments/external_eval/isic_api.py`
- Test: `experiments/external_eval/tests/test_isic_api.py`

**Interfaces:**
- Produces `list_ham10000_records(fetch_json: Callable[[str], dict], page_size: int = 100) -> list[dict]`.
- Consumes the documented ISIC API collection ID `212`.
- Uses the documented search endpoint `GET /api/v2/images/search/`; follows its `next` URL, reads `count` from the first page, and validates final record count against it. Later-page `count: null` is valid.
- Uses an injected JSON fetch function so unit tests never contact the network.

- [ ] **Step 1: Verify the official endpoint contract** for collection filtering, pagination, image IDs, per-image source/license metadata, and full-image URLs. The verified source is `https://api.isic-archive.com/api/v2/images/search/?collections=212&limit=5`; it returned count 11,720 and first ID `ISIC_0024306`. Record a representative response fixture; do not begin bulk download.
- [ ] **Step 2: Write failing tests** for next-page traversal, the initial URL's collection filter, first-page count reconciliation, valid later-page `count: null`, repeated-page/cursor rejection, empty results, HTTP errors, malformed records, and preservation of per-image license/attribution fields.
- [ ] **Step 3: Run the focused tests and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_isic_api -v`

Expected: FAIL because the API-listing function is not implemented.

- [ ] **Step 4: Implement `list_ham10000_records`** using only the verified official API contract. Follow documented `next` links, retain the collection filter, read the expected count from page one, allow later-page null counts, reject any contradictory non-null count and repeated IDs/cursors, and fail if the final number of records differs from the first-page count.
- [ ] **Step 5: Run the focused tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_isic_api -v`

Expected: PASS with no network calls.

### Task 2: Acquire HAM10000 and create verified manifests

**Files:**
- Create: `experiments/external_eval/acquire.py`
- Create: `experiments/external_eval/cli.py`
- Create: `experiments/external_eval/__main__.py`
- Create: `experiments/external_eval/tests/test_acquire.py`
- Create at runtime: `data/external/ham10000/original/`
- Create at runtime: `data/external/ham10000/metadata/`
- Create at runtime: `data/external/ham10000/manifests/`

**Interfaces:**
- Produces `download_ham10000(records, root: Path, opener) -> Path` for verified manifest output.
- Produces `main(argv: Sequence[str] | None = None) -> int` with `acquire --dataset ham10000 [--dry-run]`.
- Produces one manifest row per source image with ISIC ID, relative path, source diagnosis fields, lesion/patient IDs if provided, dimensions, format, byte count, SHA-256, source URL, and license/attribution.

- [ ] **Step 1: Write failing tests** for image IDs that require safe filenames, resumable partial downloads, wrong byte counts, corrupt image payloads, duplicate IDs, missing metadata, and license recording.
- [ ] **Step 2: Run the focused tests and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_acquire -v`

Expected: FAIL because acquisition and manifest behavior are not implemented.

- [ ] **Step 3: Implement verified download and manifest writing.** Download only records returned by Task 1; stream bytes to a temporary file, validate advertised size when supplied, verify Pillow decoding, compute SHA-256, then atomically move to `original/`. Preserve source bytes exactly; never resize or rewrite downloaded files.
- [ ] **Step 4: Run the focused tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_acquire -v`

Expected: PASS; bad/partial records fail explicitly and are not represented as valid downloads.

- [ ] **Step 5: Check available storage and estimate total bytes from the official listing before acquisition.** Stop and report if space is inadequate.
- [ ] **Step 6: Add ignore rules for external source data and generated evaluation outputs** before downloading, then verify Git does not report those paths as untracked.
- [ ] **Step 7: Download the complete collection, source metadata, and required label records** with bounded concurrency and the official server's rate limits. Record UTC acquisition time, source/version, collection terms, per-image license data, transfer errors, and totals. Validate that the record count and unique lesion count reconcile with the official collection description; explain any discrepancy.
- [ ] **Step 8: Verify the final manifest** by rehashing every downloaded file and checking all records are complete before proceeding.

### Task 3: Record DDI availability and access restrictions

**Files:**
- Create: `docs/external_eval/DDI_ACCESS.md`
- Create at runtime: `data/external/ddi/audit/access_status.json`
- Test: `experiments/external_eval/tests/test_ddi_access.py`

**Interfaces:**
- Produces `assess_ddi_access(official_pages: Sequence[str], observed_access: str) -> dict`.
- Records public dataset facts, official portal, retrieval date, RUA restrictions, and status (`available_without_registration`, `registration_required`, or `blocked`).

- [ ] **Step 1: Write a test** that a registration-only portal is recorded as blocked for this workspace and cannot trigger an unauthenticated download attempt.
- [ ] **Step 2: Run the focused test and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_ddi_access -v`

Expected: FAIL because DDI access-state recording is not implemented.

- [ ] **Step 3: Implement access-status recording** from the official DDI/AIMI pages. Do not register, submit personal information, scrape gated links, or use another user's credentials.
- [ ] **Step 4: Run the focused test and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_ddi_access -v`

Expected: PASS; registration-required access is reported and no download begins.

- [ ] **Step 5: Write the DDI access report.** If the official portal requires individual registration, state that acquisition/evaluation is blocked here and continue the HAM10000 work without waiting.

### Task 4: Audit images, metadata, labels, and duplicates

**Files:**
- Create: `experiments/external_eval/audit.py`
- Create: `experiments/external_eval/compatibility.py`
- Create: `experiments/external_eval/tests/test_audit.py`
- Create: `experiments/external_eval/tests/test_compatibility.py`
- Create at runtime: `data/external/ham10000/audit/`
- Create at runtime: `outputs/external_eval/ham10000/`

**Interfaces:**
- Produces `audit_dataset(manifest_path: Path, image_root: Path) -> dict[str, Path]`.
- Produces `build_label_mapping(source_labels: Sequence[str], target_classes: Sequence[str]) -> pd.DataFrame`.
- Produces CSVs for class counts, metadata missingness, image dimensions/formats, decode failures, exact duplicates, and near-duplicate candidates.

- [ ] **Step 1: Write failing tests** for correct image/lesion/patient counts, null identifiers, class distributions, invalid images, exact duplicate hashes, candidate-only perceptual duplicates, and unknown labels remaining unmapped.
- [ ] **Step 2: Run focused tests and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_audit experiments.external_eval.tests.test_compatibility -v`

Expected: FAIL because audit and compatibility functions are not implemented.

- [ ] **Step 3: Implement the audit.** Inspect original images read-only; record dimensions, encoding, readability, exact SHA-256 duplicates, and dHash candidates at Hamming distance `<= 4`. Candidate pairs are not declared duplicates without review and never cause deletion.
- [ ] **Step 4: Implement a versioned label table.** Preserve raw labels; only unambiguous exact diagnosis matches map to `BCC`, `MEL`, or `NEV`. Leave `akiec`, `bkl`, `df`, `vasc`, and all ambiguous/unrecognized labels unmapped unless expert adjudication supplies a documented decision.
- [ ] **Step 5: Compare all accessible datasets pairwise and compare each with PAD-UFES-20 read-only.** Report six model classes, class counts, image modality, metadata availability, preprocessing, patient/lesion identifiers, and duplicate candidates. If DDI or authorized PAD-UFES-20 source images are unavailable, record the corresponding duplicate comparison as unavailable rather than silently skipping it.
- [ ] **Step 6: Run focused tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_audit experiments.external_eval.tests.test_compatibility -v`

Expected: PASS; all counts derive from actual manifest rows and all ambiguous labels remain unmapped.

- [ ] **Step 7: Generate audit CSVs and a written report** under `data/external/ham10000/audit/`. Include advertised-versus-observed count differences, unavailable patient IDs, class counts, image quality, duplicates, and label limitations.

### Task 5: Verify the frozen model and preprocessing contract

**Files:**
- Create: `experiments/external_eval/inference.py`
- Create: `experiments/external_eval/tests/test_inference.py`
- Modify only if required: `experiments/external_eval/config/ham10000.json`

**Interfaces:**
- Produces `verify_model_contract(checkpoint: Path, expected_sha256: str, class_order: Sequence[str]) -> None`.
- Produces `predict_external_images(manifest: pd.DataFrame, checkpoint: Path, batch_size: int, device: torch.device) -> pd.DataFrame`.
- Returns rows keyed by image ID, preserving manifest order, with six probability columns in saved class order and an integer argmax column.

- [ ] **Step 1: Write failing tests** for checkpoint-hash mismatch, class-order mismatch, non-RGB images, resize/normalization parity with `common.test_transform`, corrupt image handling, and probability shape/finiteness.
- [ ] **Step 2: Run focused tests and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_inference -v`

Expected: FAIL because the external-inference contract is not implemented.

- [ ] **Step 3: Implement the contract and batched inference** by reusing `experiments.phase_f.image_eval._load_model` and `_normalized_model_inputs`; do not duplicate or alter the saved transform. Check checkpoint hash before loading and verify output class order against `outputs/fusion_v1.json`.
- [ ] **Step 4: Run focused tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_inference -v`

Expected: PASS; no training call or output mutation occurs.

### Task 6: Calculate external metrics and uncertainty

**Files:**
- Create: `experiments/external_eval/metrics.py`
- Create: `experiments/external_eval/config/ham10000.json`
- Create: `experiments/external_eval/tests/test_metrics.py`
- Create before inference: `docs/external_eval/EXTERNAL_EVALUATION_PROTOCOL.md`
- Modify: `experiments/external_eval/inference.py` only if a tested metric-output interface requires it.

**Interfaces:**
- Produces `evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, class_order: Sequence[str], mapped_classes: Sequence[str], config: dict) -> dict[str, object]`.
- Produces `cluster_bootstrap_ci(y_true, probabilities, cluster_ids, metric, *, n_resamples: int, seed: int) -> dict[str, object]`.

- [ ] **Step 1: Write failing tests** using hand-calculable three-class probabilities for accuracy, precision, recall, macro-F1, sensitivity, specificity, 3x6 confusion matrix, one-vs-rest AUROC, multiclass NLL/Brier, top-label ECE, and cluster bootstrap reproducibility.
- [ ] **Step 2: Add negative tests** for unknown labels, non-finite/non-normalized probabilities, absent-class AUROC, and mismatched cluster IDs; unsupported metrics must be omitted with a reason, not returned as zero.
- [ ] **Step 3: Run focused tests and verify failure.**

Run: `python -m unittest experiments.external_eval.tests.test_metrics -v`

Expected: FAIL because metric evaluation is not implemented.

- [ ] **Step 4: Fix and document evaluation settings before inference.** Use 2,000 cluster-bootstrap resamples, 95% percentile intervals, seed `20261124`, and 15 equal-width top-label ECE bins, all recorded in the versioned config and protocol. Hash the protocol/config before running external inference.
- [ ] **Step 5: Implement metrics on the original six-way output.** A prediction into an unmapped PAD class counts as incorrect. The confusion table has mapped true classes as rows and all six predicted classes as columns. AUROC is calculated only for mapped class probabilities where both positive and negative examples exist. Calibration metrics use the six-way probabilities and mapped six-way targets.
- [ ] **Step 6: Implement cluster resampling** by lesion ID for HAM10000. Report that patient-level dependence cannot be addressed because patient IDs are not supplied. Reject missing/duplicate cluster metadata where a cluster CI is requested.
- [ ] **Step 7: Run focused tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_metrics -v`

Expected: PASS; results and confidence intervals are deterministic for the configured seed.

- [ ] **Step 8: Run a non-evidentiary one-image compatibility smoke test** after the protocol/config are frozen. Confirm six finite probabilities and preprocessing compatibility; do not change settings based on its prediction.
- [ ] **Step 9: Run frozen inference once on all verified HAM10000 images** to assess processing compatibility. Calculate metrics only on the defensibly mapped subset. Do not evaluate CWF or use PAD-UFES-20 test rows.
- [ ] **Step 10: Compute HAM10000 metrics** only after label mapping and class support are audited; save predictions, metrics, and confidence intervals to `outputs/external_eval/ham10000/`.
- [ ] **Step 11: If DDI data is directly available under its terms, evaluate it independently** with patient-cluster resampling and a separate mapping/config/output directory. If access or mapping is insufficient, report the reason and do not compute metrics.

### Task 7: Produce plots, compatibility/protocol reports, and recommendation

**Files:**
- Create: `experiments/external_eval/report.py`
- Modify: `experiments/external_eval/cli.py`
- Modify: `experiments/external_eval/__main__.py`
- Create: `experiments/external_eval/tests/test_report.py`
- Create: `docs/external_eval/PAD_UFES20_COMPATIBILITY.md`
- Create at runtime: `outputs/external_eval/ham10000/figures/`
- Modify after verification: `CONTEXT.md`
- Modify after verification: `ARCHITECTURE.md`

**Interfaces:**
- Produces `write_dataset_report(dataset_root: Path, output_root: Path) -> list[Path]`.
- CLI supports `python -m experiments.external_eval acquire --dataset ham10000`, `audit --dataset ham10000`, `evaluate --dataset ham10000`, and `report --dataset ham10000`; every command is read-only against frozen project artifacts.

- [ ] **Step 1: Write failing report tests** for missing-artifact handling, source attribution, explicit unmapped-label counts, separate dataset sections, deterministic CSV/figure paths, and no fabricated result rows.
- [ ] **Step 2: Implement report generation and charts** for class counts, metric intervals, and confusion matrices. Do not include source images in reports or plots.
- [ ] **Step 3: Write the PAD-UFES-20 compatibility report** with modality, mapping, preprocessing, patient/lesion grouping, duplicate-method, metric, and interpretation decisions. The external evaluation protocol is frozen in Task 6 before inference.
- [ ] **Step 4: Run focused report tests and verify pass.**

Run: `python -m unittest experiments.external_eval.tests.test_report -v`

Expected: PASS; reports link every numerical result to a manifest/config/model hash.

- [ ] **Step 5: Add a final recommendation** based on observed access, class support, uncertainty, and modality shift. State explicitly if any requested metric could not be calculated.
- [ ] **Step 6: Update `CONTEXT.md` and `ARCHITECTURE.md`** only with verified acquisition/evaluation status; preserve the existing user changes while integrating.

### Task 8: Final verification and protection check

**Files:**
- Test: all new `experiments/external_eval/tests/`
- Read-only verification: existing project artifacts and git status

- [ ] **Step 1: Run the new external-evaluation test suite.**

Run: `python -m unittest discover -s experiments\external_eval\tests -v`

Expected: PASS.

- [ ] **Step 2: Run the existing relevant suites** without changing their outputs.

Run: `python -m unittest discover -s research_demo\tests -v`
Run: `python -m unittest discover -s experiments\phase_g_v2_2\tests -v`
Run: `python -m unittest discover -s experiments\phase_f\tests -v`
Run: `python -m unittest discover -s experiments\tests -v`

Expected: all suites pass; report any pre-existing environment-dependent failures without altering unrelated code.

- [ ] **Step 3: Verify the ViT checkpoint hash** remains `601E57558F2968F46C2C43417F5C3139C09EDF6ABFA358EEBA759CAECED1639C`; verify existing split, cache, checkpoints, and saved outputs are unchanged.
- [ ] **Step 4: Review `git status` and `git diff --check`.** Confirm no downloaded data is staged/tracked and all existing uncommitted changes remain intact.
- [ ] **Step 5: Report completed, blocked, and unavailable deliverables.** Do not commit or push.

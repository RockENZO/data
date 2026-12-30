# Fraud detection corpus

A research corpus combining email, SMS, job advertisements, popups and real/synthetic dialogues. The validated final artifact contains **194,913 rows: 93,196 fraud and 101,717 legitimate**, with nine categories (eight fraud categories plus legitimate). These are corpus counts, not model accuracy or independently verified annotation quality.

## Files and schema

| File | Purpose |
| --- | --- |
| `final_fraud_detection_dataset.csv` | Published training content: `text`, `binary_label`, `detailed_category`, `data_type` |
| `corrected_fraud_detection_dataset.csv` | Historical corrected corpus with source metadata; 194,914 rows including one empty text |
| `build_dataset.py` | Deterministic validated finalization and audit using the Python standard library |
| `reports/published_data_audit.json` | Counts and SHA-256 computed from the actual published CSV |
| `reports/verified_build.json` | Input/output hashes, cleaning counts and source counts from a real rebuild |
| `corrected_fraud_detection_processor.py` | Legacy raw-source ingestion, configurable paths, post-deduplication statistics |

CSV files use Git LFS. Requires Python 3.10+ and Git LFS. The final artifact has no source columns; rebuild below to obtain a matching provenance sidecar.

```bash
git lfs install
git lfs pull --include='corrected_fraud_detection_dataset.csv,final_fraud_detection_dataset.csv'
python build_dataset.py --output-dir artifacts/verified
python tests/verify_published.py
python -m unittest discover -s tests -v
```

Output: `final_fraud_detection_dataset.csv`, `provenance.jsonl`, `manifest.json`. Every accepted text has a SHA-256 sample ID and zero-based row index in the sidecar, retained dataset/source path and original label fields. The manifest hashes both output files. Existing output directories containing files are refused. The input hash is checked against the reviewed manifest by `verify_published.py`; CI verifies actual LFS contents as well as synthetic failure fixtures.

The builder removes empty texts and identical duplicate records, fails on contradictory duplicate labels/types, unknown categories, malformed CSV (including rows with the wrong number of fields, bare quotes in unquoted fields, unterminated quoted fields and trailing characters after a closing quote) and missing provenance on any non-empty record, including duplicate records that the builder discards. The rebuilt CSV is byte-identical to the published artifact and has the same SHA-256. Embedded carriage returns and line feeds stay inside quoted fields, with LF record endings. Source paths are normalized to repository-relative paths: the machine-specific prefix up to the first `/data/` is stripped only from absolute paths, so already-relative paths from `--data-dir .` (including `Synthetic-Data-...-main/data/...`) are kept intact.

```bash
python build_dataset.py --input final_fraud_detection_dataset.csv --audit-only
# Optional raw-source ingestion (all source LFS files and pandas/pyarrow required):
pip install -r requirements.txt
git lfs pull
python corrected_fraud_detection_processor.py --data-dir . --output artifacts/corrected.csv
python build_dataset.py --input artifacts/corrected.csv --output-dir artifacts/new-final
```

Raw ingestion writes the requested CSV plus sibling `<stem>_metadata.json` and `<stem>_category_samples.csv` files, even when the requested filename has no extension or an uppercase extension. All three destinations must be unused, including dangling symlinks. Exclusive creation also refuses a file that appears after preflight; completed files may remain if a later sidecar fails. This legacy recipe is not an atomic multi-file transaction: inspect partial outputs and retry with a fresh basename. The deterministic builder has its separate manifest-last publication protocol.

Raw ingestion is a separate recipe: upstream source files, processors and dependencies can change its result. The SMS spam source is read from `spam data/spam.csv`, where this repository keeps it, or from `spam.csv` at the data root (the historical layout); a missing file is logged. Previously only the root was checked, so `--data-dir .` silently omitted the whole `spam_main` source (5,572 raw rows). Numeric labels such as `1.0` or NumPy integers are read as fraud/legitimate. A missing or unrecognized label still defaults to legitimate, but each one is logged and counted as `unrecognized_label_defaulted_legitimate` in the metadata `correction_stats`. Phishing email exports with both `subject` and `body` columns (CEAS_08, Enron, Ling, Nazario, Nigerian_Fraud, SpamAssasin) are read as the subject followed by the body; files with one full-text column (`phishing_email.csv`'s `text_combined`) are unchanged. The historical processor took the first matching column, `subject`, so the checked-in corrected and final CSVs hold **subject lines only** for those six sources (49,320 rows of the corrected input; rows with a blank subject were dropped). They have not been regenerated: a new published corpus needs a full raw rebuild, review and new reports. The checked-in corrected CSV is the reviewed input for the reproducible finalization above. The historical corrected metadata recorded counts BEFORE deduplication (238,233), so it must not be used as final corpus statistics. The old README mixed pre/post-deduplication counts; the reviewed reports supersede those claims.

## Categories

| Category | Rows |
| --- | ---: |
| legitimate | 101,717 |
| phishing | 71,857 |
| popup_scam | 11,333 |
| sms_spam | 6,988 |
| reward_scam | 606 |
| tech_support_scam | 605 |
| refund_scam | 604 |
| ssn_scam | 604 |
| job_scam | 599 |

## Audit a proposed source holdout

After the verified rebuild above, run this read-only check before choosing a split:

```bash
python audit_holdout.py --holdout phishing_Enron
```

The [Enron audit](reports/enron_holdout.json) on the reviewed rebuild found
332 shared normalized texts affecting 332 of 23,485 holdout rows and 368 of
171,428 candidate training rows. The holdout covers only legitimate and
phishing examples. Review or group shared texts before using this split.
CI compares the complete report on Python 3.12 (Unicode 15.0.0).

Use exact keys from `source_datasets` in [the reviewed manifest](reports/verified_build.json).
Repeat `--holdout` for related sources. All other datasets form the proposed training
partition. The tool verifies both artifact hashes against that checked-in reference,
aligns each sidecar record by index and text digest, and checks source totals.
Use `--directory` to select another copy of the same build.

The JSON report shows category support on each side and any holdout categories
absent from training. It counts distinct shared text keys and affected rows on
each side separately. Keys use Unicode NFKC, case folding and collapsed whitespace
in that order. Multiple rows may share one key. No message text or individual
keys are exported. Record the reported Unicode version for comparisons.

Exit 0 means the report was produced. Add `--fail-on-overlap` to return 1 after
printing a report with shared keys. Invalid inputs return 2. Inspect overlaps
before training. Normalization may conflate different messages or miss related
templates. This diagnostic neither changes the corpus nor establishes split
independence or model performance.

### Freeze a source split

After rebuilding, use Python 3.12 for the same Unicode tables as the Enron audit:

```sh
python audit_holdout.py --holdout phishing_Enron --freeze > artifacts/enron-split.json
```

Use the file only after exit 0. Check both SHA-256 values against your CSV and
sidecar before applying `split.row_indices`. Indices count parsed CSV records
from zero after the header, including multiline messages as one record.
Use only `train` for fitting and `holdout` for evaluation. Keep `excluded` out
of both. The policy preserves every held-out row and excludes all matching
training rows regardless of label. An empty resulting partition fails with exit 2.

Top-level counts still describe the original proposal. Read `split.counts`,
`split.categories` and `split.holdout_categories_unseen_in_train` for effective
support. Save the manifest with the experiment. Freezing adds linear storage
for row assignments and one linear pass over them. It does not remove duplicates
within a partition or detect paraphrases. Use `--fail-on-overlap` separately
to enforce zero overlap in the original proposal.

### Score a frozen holdout

Use the original manifest from the command above. Run the training-majority
control first, then supply your own UTF-8 CSV for comparison:

```sh
python score_holdout.py --holdout phishing_Enron --manifest artifacts/enron-split.json --train-majority
python score_holdout.py --holdout phishing_Enron --manifest artifacts/enron-split.json --predictions artifacts/predictions.csv
```

Use the exact header `row_index,sample_id,prediction`. Copy the zero-based
index and lowercase text SHA-256 from the corresponding provenance record.
Supply one exact detailed category per held-out row in any order. Never feed
identifiers or provenance into the classifier. Keep predictions local.

The scorer regenerates the split from the reviewed artifacts and requested
sources (repeat `--holdout` as needed). The manifest must match the CLI output
including formatting and Unicode version, allowing CRLF. Missing, duplicated,
misaligned or non-holdout predictions and unknown categories fail with exit 2.
This cannot detect training on leaked data or verify how predictions were made.

The control always predicts the largest remaining training category, breaking
ties by order in `build_dataset.CATEGORIES`. Compare reports on the same
`manifest_sha256_lf`. The matrix uses actual rows and predicted columns.
Per-class F1 is twice the true positives divided by support plus predicted
count. Undefined ratios are null. Macro F1 averages only labels present in
the ground truth, including zero F1 for completely missed classes. Enron
supports just two categories. Its score cannot summarize all nine classes.

## Evaluation and limitations

- Keep provenance out of model features; retain it for audits and split design. The corrected input already dropped duplicate records, so alternate source attribution cannot be reconstructed from this input.
- An identical-text hash prevents exact leakage, but related templates and dialogue fragments may still leak. Group by original conversation/template/source and document held-out domains before reporting model performance.
- Existing source train/test exports were combined in the historical processor. The final CSV is **not** an untouched official benchmark test set. Do not reuse an upstream test split after training on this combined corpus.
- The six subject/body phishing email sources above contribute subject lines, not message bodies, to the published corpus. Do not report results on them as email-body classification.
- Labels inherit upstream definitions and heuristic mappings. Spam is treated as fraud in parts of this corpus; that definition is broader than financial fraud. Inspect source mappings and perform human review before deployment.
- Synthetic dialogues are not evidence of real-world scam detection performance. Report results by source/category with macro F1, per-class support, confusion matrix and false-positive rate on legitimate samples.
- Messages may contain personal data. Avoid reproducing sample content in public demos without reviewing it.

## Source attribution and rights

Source documents are retained in `difraud/README.md`, `spam dataset/README.md`, `scam dialogue/README.md`, `PopupDB-Data-main/README.md` and `Synthetic-Data-for-Scam-Detection-Leveraging-LLMs-to-Train-Deep-Learning-Models-main/README.md`.

| Source family | Evidence in repository | Status |
| --- | --- | --- |
| DIFrauD | Dataset card declares MIT | Preserve upstream attribution; check individual bundled domains |
| Spam parquet | Dataset card declares Apache-2.0 | Preserve notices and verify dataset identity |
| Synthetic scam dialogues | Upstream LICENSE and README | Read license before redistribution |
| PopupDB | Upstream LICENSE and README | Read license and underlying content conditions |
| Aggregated phishing/SMS/other dialogues | Mixed files and incomplete per-file licensing | Per-source rights review outstanding |

A repository/code license does not grant a blanket license to all messages. This corpus is a research artifact; unrestricted redistribution or commercial rights for every source have not been established. The builder preserves traceability so these reviews can be completed rather than obscured.

### Output publication safety

Build outputs use atomic, exclusive hard links from a staging directory on the output filesystem. A file that appears after the initial empty-directory check is never overwritten. All builders claim the CSV first; the manifest is published last and signals a complete bundle. On publication failure, published paths are never unlinked: a check-then-unlink rollback could delete a concurrent replacement. Partial outputs are preserved, with no final manifest; inspect them and retry in a fresh empty directory. Readers should wait for the manifest. The output filesystem must support hard links; failures preserve existing files instead of falling back to overwrite. This is no-clobber publication, not a transaction spanning arbitrary external writers.

### Exact input fingerprints

Build and audit hashes identify the exact byte snapshot passed to the CSV parser. Later edits or replacement of the input path cannot change the report fingerprint. The snapshot is decoded as UTF-8 with optional BOM and retains normal CSV newline handling. This requires memory proportional to the raw CSV in addition to validation records. Existing published data and reports are not regenerated.

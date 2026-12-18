# PLOS ONE R2 — Minimal Anonymized Evaluation Data and Replication Code

**Manuscript:** PONE-D-26-29062R2, *Financial fraud detection through multi-dimensional feature fusion: a machine learning approach incorporating financial, non-financial, and MD&A tone indicators*.

This repository provides the minimal anonymized evaluation data and accompanying replication code for the revised manuscript. The materials support reproduction of the numerical evaluation of saved model predictions and the associated statistical analyses.

## Scope and data provenance

The dataset consists of model-derived calibrated probabilities, binary classification decisions, retrospectively assigned labels, per-firm opaque cluster identifiers, year indicators, and aggregate/bootstrap analysis data. It does NOT contain original CSMAR financial ratios, source annual-report text, company names, securities codes, raw regulatory tables, firm-to-ID crosswalk, full training features, original fitted estimators, Optuna trial histories, or an end-to-end feature reconstruction pipeline. Thus it reproduces the numerical *evaluation of saved models* but NOT end-to-end training from CSMAR.

The underlying 2015–2024 CSMAR source records are third-party commercial data. This repository shares derived evaluation data rather than the original commercial database records. Firm identifiers have been randomly remapped and row order has been shuffled to reduce record-linkage risk; these measures do not guarantee that linkage is impossible. The original CSMAR records are not redistributed through this repository.

## Data files

- `data/OOT_2023_2024_Anonymized_Model_Predictions.csv`: 11,237 evaluation firm-years, 5,658 opaque firm clusters, 916 retrospective positive labels. Contains 5 calibrated classifier probabilities and saved classification decisions plus MD&A Base calibration and decision. The `Firm_ID` values are randomly remapped consistently across public-facing evaluation files; they do not encode original securities codes. Rows are shuffled; no original sort-order information is released.
- `data/Validation_2022_Anonymized_Calibrated_Probabilities.csv`: 5,538 evaluation records with calibration/threshold-selection roles. The two groups (2,769 each) are firm-disjoint. Calibrated 2022 probabilities make the five model-specific validation F1 thresholds independently computable. Does not contain fitted calibration objects.
- `data/S3_Paired_Firm_Bootstrap_Replications.csv`: 12,000 saved model-difference values (4 model comparisons x 3 metrics x 1,000 draws).
- `data/S3_Paired_Firm_Bootstrap_Summary.csv`: percentile 95% confidence intervals and point differences.
- `data/S9_MDA_Ablation_Bootstrap_Replications.csv`: 1,000 MD&A Full-minus-Base replicated AUC/AP/Brier differences.
- `data/Validation_2022_Selected_Thresholds.csv`: author-selected 2022 F1 thresholds.
- `data/OOT_Five_Model_Reported_Metrics_And_Confusion.csv`: final five-model metric and boundary-tolerant confusion results.
- Additional aggregate CSVs provide values underlying the sample-split, cost-ratio and announcement-timing plots.

## Reproduce the reported analyses

```bash
pip install -r code/requirements.txt
python code/verify_saved_predictions_and_statistics.py
```

S3 percentile intervals are reproduced exactly from the archived S3 difference values. An independent firm-cluster bootstrap from this **privacy-reordered** OOT file will generate different individual draws even at the same seed, because firm ordering was intentionally randomized; equivalent inference should be assessed statistically, not by demanding identical per-draw random integer-to-firm mappings. The archived S3 record was originally generated using a fixed-prediction dataset sorted differently. There is no change to the underlying predictions or statistical conclusions.

Threshold decisions: isotonic outputs may be a few units in the last place below a serialized threshold even where the original classification decision included equality. The audit uses saved decisions and an `np.isclose(..., atol=1e-12, rtol=0)` boundary check for reconstructed classes.

## Limitations

Labels were assembled retrospectively; these data do not demonstrate contemporaneous knowledge of labels or feature release dates in 2022–2024. Most test firms have earlier training representation; this is chronological but not strictly firm-disjoint OOT testing. Results using these data condition on fixed fitted predictions. No information in this archive warrants a claim of prospectively validated real-time fraud detection.

## Data availability and citation

The anonymized evaluation data and accompanying replication code are available in the `data/` and `code/` directories of this repository, respectively.

Repository: https://github.com/poxiaowanwan/financial-fraud-detection-plos-one

When using these materials, please cite the associated article and the specific archived repository version used in your analysis. The corresponding Zenodo release provides the version-specific DOI once the release has been archived.

**Dataset title:** Anonymized evaluation predictions and bootstrap data for multidimensional financial fraud classification.

**Associated manuscript:** PONE-D-26-29062R2.

The underlying third-party CSMAR source records remain subject to their applicable access and licensing terms.

# V10 result verification

Use a checkout of the repository from the root directory. Software version 2026.12.11 corresponds to the V10 submission assets. Record its commit with any reproduced results.

## Public aggregate verification

Python 3.12 or later is sufficient for this command.

    python reproduction/verify_v10.py

The checker verifies [the result file hashes](../results/v10/sha256.csv), [the result index](../results/v10/index.csv), and all rows in [the 114-comparison index](../results/v10/All_114_Comparisons.csv) against the four source tables. It recomputes the Bonferroni-adjusted interval endpoints from the reported variances. The first 110 comparisons retain their original order and values. This is an aggregate verification; use the [replay instructions](../docs/REPRODUCIBILITY.md#replay-results-and-statistical-comparisons) for the prediction-level workflow.

The public tables match their namesakes in Online Resource 2 (ESM_2.zip, SHA-256 `28df2dad09b92c9f85e82957ea23be351188a82e1386658958f4f21625d79ad3`). Its full archive verifier is `python v93/verify_package.py`, run from the extracted attachment.

## Two industrial cases

Use Python 3.12 and the [pinned NumPy dependency](../requirements.txt). Obtain the case records from `cases/case_records.json` in Online Resource 2 and the benchmark, fold-1 predictions and fitted evidence cache through the [data access guide](../DATA_ACCESS.md). The [retained G split manifest](../manifests/G_retained_roles_splits.csv) is in this repository. Run from the repository root:

    python reproduction/verify_cases.py --records PATH_TO_CASE_RECORDS_JSON --benchmark PATH_TO_BENCHMARK_ZIP --manifest manifests/G_retained_roles_splits.csv --predictions PATH_TO_FOLD1_PREDICTIONS --evidence PATH_TO_G_O1_EVIDENCE_NPZ

The script checks the input identities and the two selected fold-1 records, including the reference labels, paired predictions, and scoped Q/S entries. The five-fold selection audit uses ten predictions; independent neighborhood enumeration uses the G reference RDF and fit manifest. These are separate checks documented in the case supplement.

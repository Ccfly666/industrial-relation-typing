# Q-MERT V13.3 reproduction entry points

Run commands from the repository root. The public checks use Python 3.11+ and saved aggregate data.

| Study | Executable public check | Inputs for further replay |
|---|---|---|
| Industrial four-stage comparison | `python reproduction/verify_qmert.py --experiment industrial` | Authorized standardized five-outer / three-inner fold scopes and matching common LR probabilities |
| ModernBERT | `python reproduction/verify_qmert.py --experiment modernbert` | [Fixed model/protocol](../results/v13.3/V11/modernbert/protocol.json), authorized fit inputs and saved fold-level encoder outputs |
| Qwen3-8B | `python reproduction/verify_qmert.py --experiment qwen` | [Protocol](../results/v13.3/V11/qwen/protocol.json), [templates](../results/v13.3/V11/qwen/prompt_templates.txt), [sample strata](../results/v13.3/V11/qwen/strata.csv). Exact response replay requires the retained per-query audit |
| CPC–SITC | `python reproduction/verify_qmert.py --experiment cpc` | [Official source and audit](../DATA_ACCESS.md#cpcsitc-external-correspondence), [locked protocol](../results/v13.3/V11/cpc_sitc/protocol.json). Full training replay also requires compatible split membership and retained inputs |

To fit the portable AB+S4 head using authorized prepared scopes, run the following command. This launches a nested training run and is separate from verification.

~~~sh
python scripts/train_classifier.py --suite work/scopes --task E --suite-arm AB+S4 --out work/E_AB_S4 --budget 160 --device cuda
~~~

The eight additional type proportions for ABR sit at [75,83). All four arms use independent model selection and the same fit-specific double-empty LR probabilities. The portable choice of a freshly fitted LR can produce numeric differences from the original runs. See [the protocol and usage guide](../docs/REPRODUCIBILITY.md).

## Public aggregate verification

| Level | Available evidence |
|---|---|
| File integrity | SHA-256 manifests for the public files and selected OR2 sources |
| Component behavior | Synthetic method checks, coordinate masks, and the existing unit tests |
| Scores | Aggregate confusion-matrix replay, including Qwen's optional invalid-prediction column |
| Intervals | Family identity and endpoints from stored variances for 127 comparisons across 14 families |
| Query-level two-way variance | Requires ordered predictions and both endpoint assignments |
| End-to-end training | Requires compatible input data, vectors, fitted projections, model assets and the matching environment as appropriate to each experiment |

An authorized local OR2 file can be checked with `python reproduction/verify_qmert.py --or2 PATH_TO_ESM_2.zip`. The check confirms the V13.3 archive hash and all 154 listed payloads. V10 remains separately verifiable with `python reproduction/verify_v10.py`.

## Two industrial cases

The OR2 `cases/case_records.json` file records the two G cases. To replay them, supply the authorized archive, saved fold-1 predictions and fitted evidence cache.

~~~sh
python reproduction/verify_cases.py --records PATH_TO_CASE_RECORDS_JSON --benchmark PATH_TO_BENCHMARK_ZIP --manifest manifests/G_retained_roles_splits.csv --predictions PATH_TO_FOLD1_PREDICTIONS --evidence PATH_TO_G_O1_EVIDENCE_NPZ
~~~

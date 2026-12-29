# Q-MERT: Query-Conditioned Mapping Evidence for Relation Typing across Industrial Taxonomies

Q-MERT classifies ordered pairs of industrial categories already known to share products. It predicts equal scopes, strict source inclusion in either direction, or strict overlap. The input pairs are given by the correspondence scenario. Candidate retrieval and disjointness detection are outside the evaluation.

## Method

Full combines four feature blocks in a 146-coordinate MLP input.

| Block | Dimensions | Contents |
|---|---:|---|
| A64 | 64 | Fit-scoped supervised projection of category text |
| B7 | 7 | Name, hierarchy and semantic similarity features |
| R1 | 12 | S4 counts and availability, followed by T8 endpoint-local type proportions |
| Q63 | 63 | Query-conditioned statistics over admissible labelled mappings |

The industrial comparison activates 71, 75, 83 and 146 coordinates for AB, AB+S4, ABR and Full, respectively. The mask is applied after fit-only standardization. AB+S4 and ABR share the first 75 coordinates. ABR adds the eight coordinates in zero-based slots [75,83). The shared concept-only logistic regression supplies probabilities when both endpoints lack admissible mappings.

Inner-fold mean raw macro-F1 selects each arm's learning rate and checkpoint. Outer evaluation reports the selected models with the shared fallback, using the fixed splits and three head seeds. See the [release protocol](configs/qmert-v13.3.json) and [reproduction guide](docs/REPRODUCIBILITY.md).

## Installation and quick verification

Python 3.11 or newer is sufficient for aggregate verification. Run from the repository root.

~~~sh
python reproduction/verify_qmert.py
python reproduction/verify_v10.py
~~~

For the method kernels, use the historical pinned dependencies with Python 3.12. Choose the CPU wheel below or the historical CUDA 11.8 wheel from the corresponding PyTorch index. Source assets and optional encoder tools are listed in [Data and model access](DATA_ACCESS.md).

~~~sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/method.py smoke
python -m unittest discover -s tests -v
~~~

## Reproduction

| Entry point | Contents |
|---|---|
| [Reproduction entry points](reproduction/README.md) | Aggregate checks, AB+S4, ModernBERT, Qwen3-8B and CPC–SITC |
| [Method and data workflow](docs/REPRODUCIBILITY.md) | Prepared scope format, feature construction, training and statistical replay |
| [Results index](results/README.md) | Current results, negative findings and historical comparisons |
| [Provenance](PROVENANCE.md) | Repository tags, OR2 identity, exact historical snapshot and patches |

## Main industrial results

Pooled operational macro-F1 in percent, averaged across three heads at the 160-epoch candidate ceiling. The full precision values and standard deviations are in the [main results CSV](results/v13.3/V11/main/AB_S4_MAIN_RESULTS.csv).

| Task | AB | AB+S4 | ABR | Full |
|---|---:|---:|---:|---:|
| ETIM–ECLASS | 83.95 | 87.63 | 91.50 | 92.37 |
| ECLASS–GPC | 67.29 | 69.84 | 74.47 | 75.94 |
| ECLASS–UNSPSC | 75.73 | 80.73 | 84.45 | 86.10 |
| GPC–UNSPSC | 68.94 | 71.12 | 74.26 | 76.62 |

The [127-comparison index](results/v13.3/All_127_Comparisons.csv) keeps the 114 historical comparisons and the three additional families separate. In the CPC–SITC source, the direct structural rule reached 90.70% compared with 85.72% for operational Full. Full's gain over the rule with the same fallback was 1.38 percentage points, with a simultaneous interval spanning zero. See the [external contrast table](results/v13.3/V11/cpc_sitc/paired_contrasts.csv).

## Citation and license

Cite the code using [CITATION.cff](CITATION.cff) and record the release tag or commit. Project-owned code is distributed under the [MIT License](LICENSE). Taxonomy, benchmark and model assets are covered by their [source terms](docs/THIRD_PARTY_LICENSES.md).

# Industrial Relation Typing

Research implementation accompanying **Relation Typing across Industrial Taxonomies with Query-Conditioned Mapping Evidence**.

Given a related, ordered concept pair `(source, target)`, predict its semantic scope relation. Disjoint pairs are outside this four-class task.

| Index | Label | Meaning in source-to-target direction |
| --- | --- | --- |
| 0 | `=` | Equal scopes |
| 1 | `>` | Source strictly contains target |
| 2 | `<` | Source is strictly contained in target |
| 3 | `~` | Nonempty intersection, with neither scope containing the other |

## Method and implementation

| Component | Coordinates | Information | Entry point |
| --- | ---: | --- | --- |
| A64 | 64 | Supervised low-rank text representation | `method.text_matrices`, `method.fit_a64`, `projection.solve` |
| B7 | 7 | Catalogue depths, depth differences and name similarities | `method.name_and_depth` |
| R1 | 12 | Admissible mapping degrees, availability and endpoint type proportions | `r1.relation_features` |
| Q63 | 63 | Query-conditioned type composition, mean similarity strength and supporting summaries | `q63_kernel.summarize`, `method.q63` |

AB has 71 active coordinates, ABR 83, and Full 146. The common MLP input always has 146 coordinates: removed channels are zeroed **after fit-only scaling**. R1 uses endpoint-local types (target types are inverted); Q63 uses the original source-to-target relation types on both sides. Feature construction uses the scoped mapping graph and excludes each training query's registered block.

| Task | Standards | Formal pairs |
| --- | --- | ---: |
| E | ETIM–ECLASS | 3,272 |
| C | ECLASS–GPC | 10,818 |
| U | ECLASS–UNSPSC | 100,320 |
| G | GPC–UNSPSC | 17,088 |

## Repository structure

| Directory | Contents |
| --- | --- |
| `scripts/` | Data preparation, features, training, evaluation, statistics and plotting |
| `configs/` | Method, 80/160-epoch and expanded comparison recipes |
| `manifests/` | Source hashes, retained splits and replay specifications |
| `results/` | Aggregate scores, ablations, intervals and costs |
| `reproduction/` | V10 aggregate and industrial-case verification |
| `tests/` | Synthetic component and orchestration tests |
| `docs/REPRODUCIBILITY.md` | Commands, schemas and tested reproduction scope |

## Environment and dependencies

```sh
git clone https://github.com/Ccfly666/industrial-relation-typing.git
cd industrial-relation-typing
git rev-parse HEAD
python -m venv .venv
```

Record the printed commit with your results. The earlier public workflow is available at commit `d9603fff488830b0e9309c73b6dbed0ec57b8f0a`. Activate with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS. Use **Python 3.12** and choose one PyTorch build before installing the remaining dependencies:

```sh
# CPU (component checks and table generation)
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

```sh
# CUDA 11.8 reference build (Windows/Linux with a compatible NVIDIA driver)
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Check the installed build with `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`. The exact `torch==2.5.1` requirement accepts the selected `+cpu` or `+cu118` build. [Official version-specific instructions](https://pytorch.org/get-started/previous-versions/#v251) cover supported platforms. `requirements-lock.txt` records the historical CUDA environment; optional name encoding uses `requirements-features.txt`. Exact packages from the fresh CPU check are recorded in [requirements-cpu-tested.txt](requirements-cpu-tested.txt). See the [reproduction guide](docs/REPRODUCIBILITY.md) for tested environments and input schemas.

## Reproduction instructions

```sh
python reproduction/verify_v10.py
python scripts/method.py smoke
python -m unittest discover -s tests -v
python scripts/generate_tables.py --input results/main_seed_summary.csv --out work/tables
python scripts/build_scope_suite.py --help
```

The V10 verifier checks the published aggregate tables and 114 comparison records. The method smoke check uses synthetic inputs. See the [V10 verification guide](reproduction/README.md) for the industrial-case check and retained prediction replay.

## Data and asset preparation

Benchmark RDF and encoder weights are obtained separately from their author sources. [DATA_ACCESS.md](DATA_ACCESS.md) lists public and retained inputs, source identities and access routes. The [reproduction guide](docs/REPRODUCIBILITY.md) separates rebuilding a benchmark run from verifying the reported retained predictions.

```sh
python scripts/fetch_sources.py --out work/benchmark.zip --sha256 04cc6dd2a2f8d173ddcc19822428fa9f505e3855840f06b19072306233d240eb --url https://zenodo.org/api/records/17091043/files/benchmark.zip/content --extract
python scripts/audit.py --input work/benchmark/etim-eclass --task E --out work/audit_E
```

## Running the experiments

After restoring the scoped labels and preparing endpoint name vectors, build five outer and fifteen inner feature files per task:

```sh
python scripts/build_scope_suite.py --task E --pool work/E/E__pool_public.npz --labels-dir work/E --name-vectors work/name_vectors.npz --out work/scopes --device cuda --dry-run
```

Inspect the commands, then remove `--dry-run` to execute. The wrapper calls `build_features.py` without changing feature calculations or data permissions. Train the desired family explicitly:

```sh
python scripts/train_classifier.py --suite work/scopes --task E --out work/E_budget80 --budget 80 --device cuda
python scripts/train_classifier.py --suite work/scopes --task E --out work/E_budget160 --budget 160 --device cuda
```

Repeat with C/U/G. Selection averages three inner raw Macro-F1 scores; final fitting uses three seeds. Outer-test labels enter only evaluation. Config JSON files document the recipes. CLI arguments select the executable settings.

For the V10 statistical-summary comparisons, build the same scopes with `--include-t6` for `Q24T6`. Add `--include-top32` for the matched-event arms. Use a separate scope output directory when adding feature arrays.

```sh
python scripts/train_classifier.py --suite work/scopes_t6 --task E --suite-arm Q24T6 --out work/E_Q24T6 --budget 160 --device cuda
python scripts/train_classifier.py --suite work/scopes --task E --suite-arm S24 --out work/E_S24 --budget 160 --device cuda
```

`Q24`, `QS48`, `Top32`, `SetTop32` and `AttentionTop32` are also available through `--suite-arm`. [The reproduction guide](docs/REPRODUCIBILITY.md#v10-comparison-arms) gives the asset requirements and scoring commands.

## Expected outputs

Operational pooled OOF Macro-F1 (%), averaged over three seeds. Each epoch ceiling defines a separate experiment family.

| Task | Ceiling | AB | ABR | Full |
| --- | ---: | ---: | ---: | ---: |
| E | 80 | 78.03 | 89.70 | 91.69 |
| E | 160 | 83.95 | 91.50 | 92.37 |
| C | 80 | 57.78 | 74.03 | 75.67 |
| C | 160 | 67.29 | 74.47 | 75.94 |
| U | 80 | 75.39 | 84.44 | 86.10 |
| U | 160 | 75.73 | 84.45 | 86.10 |
| G | 80 | 62.19 | 73.99 | 76.68 |
| G | 160 | 68.94 | 74.26 | 76.62 |

Suite outputs are organized by task, outer fold and arm, with a selection record and seed-specific predictions, weights and learning curves. The [results index](results/README.md) maps them to V10 tables and to Online Resource 2. The [V10 result files](results/v10/index.csv) include the 114-comparison index, the S24 and expanded-160 scores, and the selected configurations. The [data access guide](DATA_ACCESS.md) lists inputs for prediction replay and the industrial cases.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software and record the immutable commit used. Manuscript bibliographic details will be added when available.

Project-owned code is released under the [MIT License](LICENSE). Benchmark and model terms are described in [DATA_ACCESS.md](DATA_ACCESS.md) and [third-party notices](docs/THIRD_PARTY_LICENSES.md).

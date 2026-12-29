# Reproducing the experiments

## Current Q-MERT companion

Start with `python reproduction/verify_qmert.py` and the [experiment-specific entries](../reproduction/README.md). This uses the V13.3 [OR2 identity](../PROVENANCE.md) and selected byte-identical aggregate files. Section commands below retain the industrial portable workflow and the historical V10 comparison paths.

### AB+S4

The portable input uses the original 146-column layout. The scope builder's R1 code standardizes its 12 coordinates using fit rows. The AB+S4 CLI masks [75,146) after that scaling. S4 is formed from log1p of both admissible counts, followed by both availability indicators. ABR adds both four-class proportions in local direction. Read the [release configuration](../configs/qmert-v13.3.json) and the [original control protocol](../results/v13.3/V11/main/protocol.json). Retained-cache verification compared the portable mask to the 80 original fit-scope input hashes. Freshly built scopes have their own provenance.

### Encoders and prompts

ModernBERT uses [answerdotai/ModernBERT-base at the pinned revision](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) with Transformers 4.51.3 and the historical Torch 2.5.1 CUDA 11.8 build. Each of the 20 outer fits uses seed 2026111601, three epochs, SDPA and BF16 autocast. Sequence length is at most 256. The original model uses a native four-way classification head. T is LR on the same final-layer first-token vector and B7. TR adds R1 and TFull also adds Q63. The common T probabilities supply the double-empty fallback for the evidence heads. Report single-seed results, with no across-seed SD. The pinned [protocol](../results/v13.3/V11/modernbert/protocol.json) records the base weight hash.

Qwen uses [Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974), Q4_K_M, llama.cpp build b13435 with Vulkan, a 2,048-token context, thinking disabled, temperature zero and seed 20261218. The protocol samples ten queries per task, fold and class. L0 classifies directly. H0 asks first about equivalence and then resolves related pairs. H1 adds admissible mapping history to the same procedure. The equal-allocation score uses the 800 sampled queries. For the population-weighted score, multiply each stratum's counts by its original size divided by ten, then compute macro-F1 on the resulting matrix. The fifth column counts invalid predictions toward false negatives. The templates and settings support inspection of the locked recipe. The aggregate entry is the public verification path for the saved calls.

The ModernBERT and Qwen dependencies are optional for these studies and separate from core installation. The public commands verify stored scores without downloading model files.

### CPC–SITC

Use the [CPC–SITC source check](../DATA_ACCESS.md#cpcsitc-external-correspondence) to reproduce the reference counts and read the [protocol](../results/v13.3/V11/cpc_sitc/protocol.json) for the 20 domains. Group by the ordered namespaced category pair. The outer stratified grouped split uses seed 20261010 and each three-way inner split uses seed 20261020 plus the zero-based outer fold. Each fit graph sorts fact groups by the SHA-256 of `MS15|16|` followed by the group ID, then blocks eight at a time. Training rows exclude their complete block. Evaluation rows see only the relevant fit graph. The shared LR, rule and model predictions use fit-visible evidence only. The CPC section 4 evaluation is a slice of the original pooled outer-fold predictions. HS-based range checking shares upstream data with the correspondence. Assertion authorship and additional dependency metadata are unavailable.

## Environment and inputs

The tested environment uses Python 3.12.14, PyTorch 2.5.1+cu118, NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1 and Matplotlib 3.10.0. The reference classifier runs in CUDA float32 with TF32 and AMP disabled. Package versions are recorded in `requirements-lock.txt`. Install the CPU or CUDA 11.8 build using the explicit commands in the README. A fresh Python 3.12 CPU environment is used for component/CLI/table checks; the CUDA environment above is the historical experiment reference. CPU component checks do not reproduce CUDA training scores.

Obtain the RDF snapshots and encoder files as described in [DATA_ACCESS.md](../DATA_ACCESS.md). The workflow below uses task E; replace the task code, source directory and split CSV for C/U/G.

## Choose a reproduction path

1. **Quick check:** run the README synthetic smoke checks, unit tests and table generation using only this repository.
2. **Rebuild a benchmark experiment:** obtain the RDF and name-encoder files, restore the retained roles/splits, and build all scoped features below. A64 is newly fitted unless a matching retained projector is supplied.
3. **Verify reported assets:** obtain the hash-identified prediction/dependency files, then use the score/statistical replay commands. The separately tested E-fold recipe also requires its retained name vectors and fit-specific A64 projector.

## Restore rows and splits

First build the pool and scoped fit-label files:

```sh
python scripts/verify_dataset.py --input work/benchmark/etim-eclass --manifest manifests/E_retained_roles_splits.csv --task E --out work/E
```

The pool stores row/group identities, outer/inner assignments, endpoint keys and text fields. The endpoint keys are sorted snapshot-SHA-plus-URI identities. Prepare names in that exact order, encode each side and assemble the vector cache:

```sh
python scripts/prepare_name_vectors.py prepare --pool work/E/E__pool_public.npz --source-rdf work/benchmark/etim-eclass/source.rdf --target-rdf work/benchmark/etim-eclass/target.rdf --out work/names
python scripts/encode_names.py --names work/names/source_names.json --model MODEL.onnx --tokenizer TOKENIZER.json --out work/source_vectors.npz
python scripts/encode_names.py --names work/names/target_names.json --model MODEL.onnx --tokenizer TOKENIZER.json --out work/target_vectors.npz
python scripts/prepare_name_vectors.py pack --pool work/E/E__pool_public.npz --names-dir work/names --source-vectors work/source_vectors.npz --target-vectors work/target_vectors.npz --out work/name_vectors.npz
```

The preparation step checks the RDF snapshot identities; assembly checks encoded-name order and vector shapes. `work/name_vectors.npz` contains the two 384-dimensional endpoint arrays and their keys. Exact retained-vector replay also uses the original quantized batch grouping. The following feature commands use the assembled `work/name_vectors.npz`; a retained cache can be substituted if its endpoint and snapshot identities match.

Re-run pool construction with the vector cache to include B7's name cosine:

```sh
python scripts/verify_dataset.py --input work/benchmark/etim-eclass --manifest manifests/E_retained_roles_splits.csv --task E --name-vectors work/name_vectors.npz --out work/E
```

`E__outer_truth.npz` is the sealed evaluation file. Per-scope fit labels and inner validation labels are emitted separately. Retained split/role choices are inputs to this reconstruction, including the corrected E proof grouping and historical data-development exposure.

## Build A64, B7, R1 and Q63

```sh
python scripts/build_features.py --pool work/E/E__pool_public.npz --fit-labels work/E/E__o0__fit_labels.npz --name-vectors work/name_vectors.npz --outer 0 --out work/scopes/E_o0.npz --device cuda
python scripts/build_features.py --pool work/E/E__pool_public.npz --fit-labels work/E/E__o0i0__fit_labels.npz --validation-labels work/E/E__o0i0__validation_labels.npz --name-vectors work/name_vectors.npz --outer 0 --inner 0 --out work/scopes/E_o0i0.npz --device cuda
```

For all 20 scopes, the thin wrapper plans these same commands and checks inputs/output collisions before execution:

```sh
python scripts/build_scope_suite.py --task E --pool work/E/E__pool_public.npz --labels-dir work/E --name-vectors work/name_vectors.npz --out work/scopes --device cuda --dry-run
```

Remove `--dry-run` to build the suite. If retaining projectors, add `--projectors-dir work/projectors`, containing `E_o0_projector.npz`, `E_o0i0_projector.npz`, and the corresponding files for every scope. The wrapper binds validation labels only to inner scopes and never passes the sealed outer truth file. An explicit `--projector PROJECTOR.npz` reuses a retained fit-specific A64 projection; otherwise a new projection is fitted using only that scope's fit labels. Projectors contain `fit_rows`, `L` and `mean`. Vocabulary/text transforms, scalers and the common LR fallback are fitted on the matching fit range. Relation features use the admissible mapping graph and exclude the query dependency block. The fixed hash prefix in the method settings is retained to reproduce the original block ordering.

Each prepared scope contains `x_fit`/`x_eval` with 146 standardized coordinates, `y_fit`, `fit_rows`, `eval_rows`, `degree_eval` and `fallback_probability`. Inner files additionally bind their validation `y_eval`. Outer-test labels stay outside feature building and model selection.

## Train and evaluate

The suite evaluates both learning rates at every five-epoch checkpoint through the selected budget, averages three inner raw Macro-F1 scores and breaks ties by lower learning rate then earlier epoch. It fits AB/ABR/Full with final seeds 2026111601/02/03. Configuration JSON files document the settings; see [which records are read at runtime](../configs/README.md). The suite executable uses the explicit `--budget` option.

```sh
python scripts/train_classifier.py --suite work/scopes --task E --out work/E_budget80 --budget 80 --device cuda
python scripts/train_classifier.py --suite work/scopes --task E --out work/E_budget160 --budget 160 --device cuda
```

The independently tested **E outer-fold-0, Full, seed 2026111601** recipe uses the retained projector and name-vector cache for that scope. First build its feature file using those matched inputs (replace the two retained-input paths with the obtained files):

```sh
python scripts/build_features.py --pool work/E/E__pool_public.npz --fit-labels work/E/E__o0__fit_labels.npz --name-vectors RETAINED_E_NAME_VECTORS.npz --projector RETAINED_E_O0_PROJECTOR.npz --outer 0 --out work/retained_scopes/E_o0.npz --device cuda
```

Then run its selected 140-epoch recipe:

```sh
python scripts/train_classifier.py --input work/retained_scopes/E_o0.npz --out work/E_o0_Full --arm Full --lr 0.001 --epochs 140 --seed 2026111601 --device cuda
```

After each seed's five outer predictions exist, supply them together to evaluation:

```sh
python scripts/evaluate_oof.py --truth work/E/E__outer_truth.npz --predictions work/E_budget80/E_o0_Full/seed2026111601/prediction.npz work/E_budget80/E_o1_Full/seed2026111601/prediction.npz work/E_budget80/E_o2_Full/seed2026111601/prediction.npz work/E_budget80/E_o3_Full/seed2026111601/prediction.npz work/E_budget80/E_o4_Full/seed2026111601/prediction.npz --out work/E_full_seed1_metrics.json
```

The evaluation requires exactly one prediction per row and reports both raw and operational probabilities. Operational output uses the common fit-specific LR-AB probability for both-endpoint-zero evidence. Main scores are four-class pooled OOF metrics per seed, then a three-seed summary; per-fold scores and seed standard deviations are separate summaries.

## V10 comparison arms

Generate the same fit-scoped features with these optional arrays for the 160-epoch comparison family:

| Arm | Scoped feature input |
| --- | --- |
| `Q24`, `QS48`, `S24` | Standard 146-column scope. S24 retains ABR and S columns 108–131 (one-based). |
| `Q24T6` | Scope with `--include-t6`. Fit-standardized T6 occupies columns 132–137, alongside ABR and Q24. |
| `Top32`, `SetTop32`, `AttentionTop32` | Scope with `--include-top32`. The three methods share the selected event identities and R1 still uses all admissible events. |

```sh
python scripts/build_scope_suite.py --task E --pool work/E/E__pool_public.npz --labels-dir work/E --name-vectors work/name_vectors.npz --out work/scopes_v10 --device cuda --include-t6 --include-top32 --dry-run
python scripts/train_classifier.py --suite work/scopes_v10 --task E --suite-arm Q24T6 --out work/E_Q24T6 --budget 160 --device cuda
```

Run the scope builder without `--dry-run` to create its feature files before training. Reuse the scope and change the arm and output directory for a matched comparison. The suite uses the retained selection grid and seeds in [expanded160.json](../configs/expanded160.json) and the original common AB fallback. [Online Resource 2](../results/README.md#v10-results) records the historical continuation and reuse and the S24 experiment recipe.

## Replay results and statistical comparisons

With the hash-identified retained inputs:

```sh
python scripts/method.py check-scores AUTHORIZED_PREDICTIONS
python scripts/verify_reported_results.py --stat-assets AUTHORIZED_BLOBS --out work/intervals54.csv
```

The first command checks 72 score records from 12 pooled prediction files. The second replays the 54 original comparisons specified by `manifests/original54_replay.json`. Statistical blobs use the filename `<sha256>.npz`; the manifest binds dependency arrays, probability keys, seed weights, comparison signs and family sizes. Obtain these retained inputs under the access conditions in DATA_ACCESS.

For new output files, `scripts/statistical_analysis.py` takes a dependency NPZ (`rows`, `y`, integer-coded `fact`, `source`, `target`, `pair` groups) and a JSON list of signed prediction terms. Each term contains `key`, `sign`, `file` and optional `probability_key`/`seed`. Prediction files contain `rows` and a four-column probability array; paths are resolved relative to the term file.

```sh
python scripts/statistical_analysis.py --dependency-data DEPENDENCIES.npz --terms TERMS.json --family-size 12 --out work/contrast.json
python scripts/generate_tables.py --input results/main_seed_summary.csv --out work/tables
```

With authorized retained expanded-160 predictions and dependency NPZs, replay 8 contrasts per task and check each original prediction against [the saved hashes](../manifests/expanded160_prediction_hashes.csv):

```sh
python scripts/replay_expanded160.py --tasks E --predictions AUTHORIZED_E_PREDICTIONS --dependencies AUTHORIZED_DEPENDENCIES --archived --out work/replay160_E
```

The dependency directory contains `E.npz` for this command. Use [the dependency hashes](../manifests/expanded160_dependency_hashes.csv) to identify the retained source arrays. For new runs, `verify_dataset.py --dependencies-out work/dependencies` can export dependency arrays with the restored pool. Omit `--archived` when replaying newly computed predictions.

The original 78 comparisons comprise 54 earlier comparisons and two 12-comparison budget families. The [complete V10 comparison index](../results/v10/All_114_Comparisons.csv), also supplied in Online Resource 2, includes those 78, 32 expanded-160 and four S24 comparisons, for 114 across 11 families. Follow the [V10 verification guide](../reproduction/README.md) to check the public aggregates or verify the two G cases with authorized inputs. Each family retains its own Bonferroni adjustment. Intervals condition on saved predictions and the declared dependence assumptions; two-way clustering combines source and target components minus the pair component. The 160-minus-80 contrasts retain same-query and same-seed pairing. Aggregate interval files retain zero/negative-variance and low-support statuses where applicable. Protocol/source hashes in the family and implementation registries identify the original reference versions; the release manifest identifies the current public files.

## Tested scope and numerical conditions

Data parsing/identity restoration, feature/classifier components, result replay, statistics and plotting entries have been exercised. In a separate environment, E outer fold 0, seed 2026111601, Full was rebuilt from RDF with declared retained role/split metadata, a scoped projection and name vectors. The 650 prediction labels agreed; raw/operational probability differences were `2.1219253540039062e-5` and `3.306195219654473e-5`, with equal Macro-F1 (`0.9324948413357547`).

OpenBLAS versus MKL produced a maximum standardized-Q63 difference of `8.392333984375e-5`; the same-input MKL control was exact. B7 differed by `1.0728836059570312e-6`, and refitted common-LR probabilities by `5.149706329810044e-5`. The Q63/common-LR intermediate differences exceed the earlier `2e-5`/`1e-5` checks, while the final E prediction differences meet `1e-4` and preserve labels. The measurements are retained in [reproduction_measurements.json](../verification/reproduction_measurements.json).

This reproduction establishes agreement of all 650 prediction labels for the specified E scope and replay of the retained result checks. It does not cover fresh four-task retraining. Timing files measure their specified component/cache conditions; the timed inputs already contain ABR features and endpoint name vectors.

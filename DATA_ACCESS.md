# Data and model access

## Benchmark

The four standard pairs come from [Zenodo record 17091043](https://doi.org/10.5281/zenodo.17091043). The archive is `benchmark.zip`, SHA-256 `04cc6dd2a2f8d173ddcc19822428fa9f505e3855840f06b19072306233d240eb`. Individual RDF checksums appear in [data_hashes.csv](manifests/data_hashes.csv) and [dataset_sources.csv](manifests/dataset_sources.csv).

## Download and parse

```sh
python scripts/fetch_sources.py --out work/benchmark.zip --sha256 04cc6dd2a2f8d173ddcc19822428fa9f505e3855840f06b19072306233d240eb --url https://zenodo.org/api/records/17091043/files/benchmark.zip/content --extract
python scripts/audit.py --input work/benchmark/etim-eclass --task E --out work/audit_E
```

Use `--local PATH` instead of `--url URL` for an existing authorized archive. Extraction creates `work/benchmark`; adjust the dataset directory if the archive has another enclosing directory. `verify_dataset.py` checks the three RDF hashes before restoring the retained rows and splits.

## Models

The name encoder is [all-MiniLM-L6-v2, revision 1110a243](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), using `onnx/model_quint8_avx2.onnx` and `tokenizer.json`. The optional text comparisons use [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) at revision `86b5e0934494bd15c9632b12f734a8a67f723594` and the [TaSeR author archive](https://doi.org/10.6084/m9.figshare.21750338.v1), including `TaSeR/pytorch_model.bin`.

Download model files from these author sources. [model_sources.csv](manifests/model_sources.csv) records checkpoint hashes and the corresponding source terms. `scripts/encode_names.py` encodes an ordered JSON list of names with explicitly supplied ONNX/tokenizer files. The guide describes how its outputs map to source/target vector arrays.

## Input availability at a glance

| Input | Included here? | Source or access route | Use |
| --- | --- | --- | --- |
| RDF/text/reference mapping snapshots | No | Zenodo archive and source terms above | Rebuild benchmark pool |
| Row roles, split and dependency-group metadata | Yes, `manifests/*_retained_roles_splits.csv` | Repository | Restore formal evaluation identities |
| MiniLM ONNX/tokenizer | No | Pinned author model above | Encode ordered endpoint names |
| Name-vector cache | No | Retained research input; source terms apply | Exact retained-vector comparison |
| Fit-specific A64 projectors | No | Retained research input; scope identity must match | Exact retained-projection comparison |
| Individual predictions and dependency NPZs | No | Hash manifest and retained-input access | Score/interval replay |
| V10 aggregate tables and comparison index | Yes | [Public result index](results/v10/index.csv) | Inspect and check 114 comparisons |
| Industrial case records | Online Resource 2 | `cases/case_records.json` in the extracted attachment | Verify the two G cases with authorized retained inputs |
| Measured reproduction differences | Yes | [Reproduction measurements](verification/reproduction_measurements.json) | Inspect previous reproduction checks |

Request availability of retained inputs through a [repository issue](https://github.com/Ccfly666/industrial-relation-typing/issues), identifying the task, scope and manifest entries needed. Source licenses govern what can be shared; do not attach restricted source data to a public issue.

## Reproduction inputs

The split CSVs contain reference-cell indices, row identifiers, dependency-group hashes and fold assignments. Join them against the matching RDF snapshot to obtain names and labels. Historical role/Guard and cross-source screening decisions are retained metadata.

For expanded-160 replay, use [the prediction hashes](manifests/expanded160_prediction_hashes.csv) and [the dependency hashes](manifests/expanded160_dependency_hashes.csv). Online Resource 2 records the S24 hashes under `v92/s24/`. See the [case verification guide](reproduction/README.md#two-industrial-cases) for the fold-1 predictions and fitted evidence cache used by the two G cases.

Name vectors, fit-specific projectors, individual prediction files and statistical dependency arrays are additional inputs for exact retained-asset replay. Their schemas and hash conventions are in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Where rights permit, availability can be discussed through the repository issue tracker; retained input access is subject to the source terms. Newly rebuilt features can be evaluated with their own provenance and numerical environment.

## License

The MIT License covers project-owned code. Aggregate results and split metadata are distributed for research verification subject to applicable source terms. Taxonomy RDF/text/reference mappings and model weights are obtained separately under their applicable benchmark, ETIM/ECLASS/GPC/UNSPSC and model-source terms. Check these terms before downloading or redistributing the corresponding assets; the code license covers project-owned materials.

## CPC–SITC external correspondence

Obtain CPC Version 2 to SITC Revision 4 from the [UN Statistics Division classification correspondence directory](https://unstats.un.org/unsd/classifications/Econ/CPC.cshtml). The [exact source table](https://unsdsna.azure-api.net/files/static/classification_docs/Econ/tables/CPC/CPCv2_SITC4/CPCv2_SITCr4.txt) used by the audited batch has SHA-256 `1f114ab025c3b708df2858d6dfd4db05f3850710b2b4f3936e476782eafb6514`. The audited CPC English structure file has SHA-256 `e3f719e27f01bcc654c748d6631906d0e33ac185b9dbcb14d4c341bf7ef7d8ba`, and the SITC workbook (sheet SITC4) has SHA-256 `1aec80603098cda2215df35014bcd65ac8b0ae6acf77b815173dce071411279d`. Obtain them from the corresponding UN classification pages under their source terms.

~~~sh
python reproduction/verify_cpc_source.py PATH_TO_CPCv2_SITCr4.txt
~~~

Treat codes as strings. Remove the four rows attached to CPC codes 41320 and 38250 from the 3,324 official rows. For the 3,320 retained ordered CPC→SITC pairs with nonempty reference overlap, the source/target partial flags 00, 10, 01 and 11 encode equals, broader source, narrower source and strict overlap, with supports 598, 2,177, 253 and 292. Full-pool endpoint degree cross-checks flag consistency. HS concordances audit scope. Flags, full-pool degrees, HS codes and raw identifiers are audit, lookup or split metadata. Prediction features use authorized names, hierarchy and fold-admissible mapping events. The source checker prints aggregate counts and writes no exported labels.

Aggregate results are available in [the CPC–SITC tables](results/v13.3/V11/cpc_sitc/main_results.csv). Use [the reproduction guide](docs/REPRODUCIBILITY.md) for the scope of the fitting recipe and required inputs.
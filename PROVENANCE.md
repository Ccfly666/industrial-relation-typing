# Code and experiment provenance

The implementation combines supervised low-rank text projection, catalogue/name features, typed relation-neighbourhood profiles and query-conditioned summaries. [code_origins.csv](manifests/code_origins.csv) identifies the original research kernels and their reference hashes. Source names in that file and the implementation registry identify development versions rather than downloadable repository paths.

The acquisition and RDF parsing tools were reconstructed for the released snapshots. Row roles, dependency groups and splits are retained research metadata; E uses the corrected proof-group split. Their schemas and source checksums are supplied in `manifests/`.

V10 uses the 160-epoch common-MLP ceiling for its main results and retains the 80-epoch results for the historical budget comparison. Both use the same 146-coordinate layout and fit-scoped inputs. [The results index](results/README.md) identifies the aggregate files in this repository and in Online Resource 2. The V10 comparison tools follow the fixed implementation snapshot `9ff03737d387eea722144867f15f53b6978cb51c` and its portable S24 patch distributed in that resource.

[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) documents the tested environment, the E-fold reproduction and numerical conditions. [CHANGELOG.md](CHANGELOG.md) records software revisions; [release_file_manifest.csv](manifests/release_file_manifest.csv) identifies the current public files. Current Python file hashes are listed in [code_hashes.csv](manifests/code_hashes.csv).

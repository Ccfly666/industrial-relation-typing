# Q-MERT source and results provenance

The submission companion targets manuscript V13.3. The previous public V10 state is tagged `v10-public` at `c47e5ddf556871ec5ea951bf553550dead4a7cb9`. The current companion is tagged `q-mert-v13.3`, with the public repository history and existing result files preserved.

The manuscript identifies historical source commit `9ff03737d387eea722144867f15f53b6978cb51c`. The original author-side Git object was recovered and is a child of `d9603fff488830b0e9309c73b6dbed0ec57b8f0a`. The historical object and the V10 public line diverge from that shared parent. All 132 tracked file payloads match the OR2 `reference_implementation.zip` byte for byte. The snapshot ZIP has SHA-256 `5b014c87d8f9f62fb1e0dbe036ebc32e8582b295ba2fd35e5c231a0079055a83`. The frozen snapshot includes a historical editable figure and supporting material. Its distribution follows OR2. The GitHub companion is a separate descendant of public V10 with its own commit and tag.

- [Snapshot identity](results/v13.3/reference_implementation_identity.json) and [132-file SHA-256 list](manifests/or2_snapshot_files.csv).
- The [T6 patch](results/v13.3/expanded160/portable_t6.patch) applies to `d9603fff488830b0e9309c73b6dbed0ec57b8f0a`. The OR2 snapshot already incorporates T6.
- The [S24 patch](results/v13.3/v92/portable_s24.patch) applies to `9ff03737d387eea722144867f15f53b6978cb51c`. The current GitHub training CLI already supports both T6 and S24.
- [Kernel origins](manifests/code_origins.csv) and [current Python hashes](manifests/code_hashes.csv) identify the released implementation.

V13.3's OR2 file `ESM_2.zip` has SHA-256 `3450fc3be1669cce5e0eea804b0a364ece8deac7a31fb3b63953d63a8dd65ff0`. The [OR2 source index](results/v13.3/or2_sources.csv) binds the selected GitHub aggregate extracts to that archive. The [public file manifest](manifests/release_file_manifest.csv) covers all tracked files other than the manifest itself, sorted by repository-relative path.

The AB+S4 CLI is a portable entry to the archived post-standardization mask and shared 146-dimensional head. The real run reused cached A64/B7/R1 inputs and the historical common logistic-regression probabilities. The portable name/feature tools reconstruct features from authorized sources. Their fold LR seed is 2026111601, whereas the retained industrial LR used 2026111303. Exact retained-input replay requires the original compatible arrays and probabilities. See the [reproduction guide](docs/REPRODUCIBILITY.md).

# Results and manuscript locations

## Q-MERT V13.3

| Evidence | Entry |
|---|---|
| Four industrial tasks and structural control | [Four-stage results](v13.3/V11/main/AB_S4_MAIN_RESULTS.csv), [seed-level metrics](v13.3/V11/main/AB_S4_SEED_RESULTS.csv), [type proportions](v13.3/V11/main/AB_S4_PAIRED_CONTRASTS.csv) |
| Q/S and T6, fixed-budget and other aggregation comparisons | [160-epoch summaries](v13.3/expanded160/summary.csv), [intervals](v13.3/expanded160/intervals.csv), [T6](v13.3/expanded160/T6_summary.csv), [S24](v13.3/v92/s24/summary.csv), [other aggregators](v13.3/auxiliary_aggregation_seed_results.csv) |
| LR, CatBoost and supervised encoders | [Extended model results](v13.3/extended_model_results.csv), [Native/T/TR/TFull](v13.3/V11/main/native_seed.csv), [ModernBERT](v13.3/V11/modernbert/modernbert_results.csv) |
| Qwen3-8B | [Same-sample metrics](v13.3/V11/qwen/same_sample_metrics.csv), [responses](v13.3/V11/qwen/response_counts.csv), [reweighting](v13.3/V11/qwen/same_sample_bias.csv) |
| CPC–SITC | [Main table](v13.3/V11/cpc_sitc/main_results.csv), [coverage](v13.3/V11/cpc_sitc/coverage_diagnostics.csv), [paired contrasts](v13.3/V11/cpc_sitc/paired_contrasts.csv) |
| Classes, cases and coverage | [Per class](v13.3/V11/main/classwise_metrics.csv), [coverage replay](v13.3/V11/main/coverage160_rescored.csv), [authorized case replay](../reproduction/README.md#two-industrial-cases) |
| Comparison identities | [All 127 comparisons](v13.3/All_127_Comparisons.csv), [source checksums](v13.3/or2_sources.csv) |

The 127 rows comprise the 114 historical rows, four industrial type-proportion contrasts, four external main contrasts and five external mechanism contrasts. The 14 adjustment families are retained individually. Across the four industrial tasks, Full − AB is 7.68–10.37 pp, ABR − AB is 5.32–8.72 pp, ABR − (AB+S4) is 3.14–4.63 pp and Full − ABR is 0.87–2.36 pp. With the same ABR base, QS48 − (Q24+T6) is 0.30–1.26 pp. Check the per-task intervals before interpreting support.

CPC–SITC is evaluation after within-source fitting. Full trails the direct rule. The simultaneous interval for Full against the shared-fallback rule contains zero. Qwen's three prompts miss the direction on all 400 directional pairs in the 800-pair sample. Only ETIM–ECLASS retains a positive H1 − H0 mean difference after population weighting.

Run `python reproduction/verify_qmert.py` to check the public records. The [reproduction entry points](../reproduction/README.md) describe the boundary between aggregate arithmetic and query-level reproduction.

## V10 results

The files linked here are byte-identical copies of the corresponding Online Resource 2 result tables. The [file index](v10/index.csv) describes their versions and units. Run [the V10 verifier](../reproduction/README.md#public-aggregate-verification) to check the local copy.

| V10 table or section | Result files |
| --- | --- |
| Table 4, main 160-epoch MLP stages | [Main results](v10/main_summary.csv), [controlled budget intervals](v10/controlled_budget_intervals.csv), [selected configurations](v10/selected_training_configurations.csv) |
| Table 5, statistical summaries | [Expanded results](v10/expanded160/summary.csv), [expanded intervals](v10/expanded160/intervals.csv), [S24 results](v10/v92/s24/summary.csv), [S24 intervals](v10/v92/s24/intervals.csv) |
| Table 6, class-wise F1 | [Class metrics](v10/per_class_metrics.csv), [Q24 and QS48 class summary](v10/v92/class_summary.csv) |
| Tables 7–8, cross-model results | [Original table cells](v10/original_table_cells.csv), [configuration descriptions](v10/extended_model_configurations.csv) |
| Section 4.6, paired cases and neighborhood groups | [Neighborhood group summary](v10/v92/neighborhood_summary.csv), [industrial case verification](../reproduction/README.md#two-industrial-cases) |
| Supplement E.3, full comparison index | [114 comparisons across 11 families](v10/All_114_Comparisons.csv) |

## Historical repository tables

The following V5 table numbers identify the original repository tables. Existing `table_id` values in `paper_tables.csv` are stable research keys.

| V5 table | Stable key | Files | Experimental scope |
| --- | --- | --- | --- |
| 5 | `main` | [budget_main_results.csv](budget_main_results.csv), [main_seed_summary.csv](main_seed_summary.csv) | Common MLP; 80 and 160 ceilings |
| 6 | `AB` | [paper_tables.csv](paper_tables.csv) | Separate Tanh MLP and fixed LR |
| 7 | `R1` | [paper_tables.csv](paper_tables.csv), [r1_six_intervals.csv](r1_six_intervals.csv) | Fixed LR; E/C/U |
| 8 | `MLP` | [paper_tables.csv](paper_tables.csv), [mechanism_intervals.csv](mechanism_intervals.csv) | Original 80-epoch MLP mechanisms |
| 9 | `direct` | [paper_tables.csv](paper_tables.csv), [mechanism_intervals.csv](mechanism_intervals.csv) | Matched Top32 events; three seeds |
| 10 | `baselines` | [paper_tables.csv](paper_tables.csv) | Overall models with respective training recipes |
| 11 | `strong` | [paper_tables.csv](paper_tables.csv) | Supervised BERT/TaSeR and fixed-LR readouts |
| E.1 | `supplement:seeds` | [budget_summary.csv](budget_summary.csv), [paper_tables.csv](paper_tables.csv) | Three seeds; both common ceilings |
| E.2 | `supplement:raw` | [budget_main_results.csv](budget_main_results.csv), [paper_tables.csv](paper_tables.csv) | Raw and operational; both ceilings |
| E.3 | `supplement:mainCI` | [main_intervals.csv](main_intervals.csv), [budget_statistical_intervals.csv](budget_statistical_intervals.csv) | 80/160 stage families separately adjusted |
| E.4 | `supplement:R1CI` | [r1_six_intervals.csv](r1_six_intervals.csv) | Six fixed-LR comparisons |
| E.5 | `supplement:LRCI` | [mechanism_intervals.csv](mechanism_intervals.csv), [paper_tables.csv](paper_tables.csv) | Twelve LR mechanism comparisons |
| E.6 | `supplement:MLPCI` | [mechanism_intervals.csv](mechanism_intervals.csv), [paper_tables.csv](paper_tables.csv) | Twelve original MLP mechanism comparisons |
| E.7 | `supplement:AGGCI` | [mechanism_intervals.csv](mechanism_intervals.csv), [paper_tables.csv](paper_tables.csv) | Twelve matched-event aggregation comparisons |
| E.8 | `concentration` | [cluster_concentration_localization.csv](cluster_concentration_localization.csv) | Maximum paired-IF concentration; 36 mechanism comparisons |
| E.9 | `classes` | [paper_tables.csv](paper_tables.csv) | Full class F1; full precision/recall/support in Online Resource 2 |
| E.10 | `coverage` | [paper_tables.csv](paper_tables.csv) | Original 80-epoch coverage-specific gains |
| E.12 | `sensitivity` | [cluster_sensitivity_results.csv](cluster_sensitivity_results.csv) | Fourteen descriptive endpoint deletions |
| E.13 | `budget_change` | [budget_statistical_intervals.csv](budget_statistical_intervals.csv) | Twelve paired 160-minus-80 gain changes |
| E.14 | `timing` | [inference_timing_summary.csv](inference_timing_summary.csv) | Cached ABR/name vectors; ms/query |
| D.2 | `Q28` | [compact_q28_displayed.csv](compact_q28_displayed.csv) | E/C/U LR; displayed precision only |

Main Tables 1–3 define the B7/Q63 layouts and dataset supports; Table 4 is the experimental-settings index. They are protocol descriptions rather than performance comparisons. SI Tables A.1–B.8 contain dataset/configuration/parameter details. SI Tables C.1–C.6 and D.1–D.2 contain the auxiliary representation, aggregation, LR and coordinate-recovery results. Full class metrics, coverage supports (E.11), the original auxiliary table rows and all 78 interval rows are supplied with the paper in **Online Resource 2 (`ESM_2.zip`)**, whose `index.csv` specifies every file's scope and units. The supplement uses 34 numbered tables; the front question/evidence guide is unnumbered.

`paper_tables.csv` contains 601 preserved cells with the original stable identifiers. For example, `supplement:extraSeeds` contains 72 original mechanism seed scores distributed with Online Resource 2, rather than a new printed table. Its `main` key records the original 80-epoch table; use `budget_main_results.csv` and `budget_summary.csv` for both ceilings. The historical `table_E9_maximum` field in concentration files refers to the current **E.8** concentration table, not E.9 class F1. `compact_q28_displayed.csv` transcribes the retained SI D.2 display; rounded score subtraction need not equal its gain computed from unrounded scores.

## Units and identities

| File/fields | Meaning |
| --- | --- |
| `main_seed_summary`: `mean`, `sd`, `values`, `mean_f1` | Fractions; `sd` is sample seed SD, not a confidence interval |
| `budget_main_results`, `budget_summary` | Fraction scores; 80/160 denote candidate ceilings; `values` follows the three head seeds |
| `main_intervals`: `delta`, `lo`, `hi`, `se`, `halfwidth` | Fraction differences; multiply by 100 for pp; `variance` is squared fraction units |
| `mechanism_intervals`, `budget_statistical_intervals`, `r1_six_intervals` | Same fraction/variance convention; `family_size` binds its own adjustment |
| `paper_tables`: `original_value`, `displayed_value`, `metric` | Units are explicit in `metric`; score/SD `%` and gain `pp` differ from fraction-valued aggregates |
| `experiment_family_registry`: `family`, `size`, `tasks`, `definition`, `training_budget`, `adjustment` | Frozen comparison family identity, number of comparisons, scope and multiplicity rule |
| `experiment_family_registry`: `source_config_sha256`, `recipe_file` | Historical configuration identity and its recipe file; not the hash of a rewritten current document |
| `implementation_identity_registry`: `source_name`, `source_sha256` | Original development source identities, not repository-relative download paths |
| `cluster_concentration_localization` | `cluster_N`, `N`, supports are counts; shares are fractions; `cluster_index` is encoded, not a URI |
| `cluster_sensitivity_results`: `*_pp`, `*_support`, `seed_*` | Percentage-point effects, class counts and JSON seed arrays; fixed-prediction descriptive deletions |
| `inference_timing_summary` | `*_ms` milliseconds per query; batch elapsed time is divided by batch size before percentiles |
| `memory_summary` | Bytes; sampled CPU RSS is not a true peak; GPU allocation/reservation includes the stated co-resident models |
| `runtime_parameter_counts` | Integer scalar-parameter counts; registered and effective path are distinct |
| `training_cost_by_task_arm` | Wall-clock seconds and update counts, with new/continued/reused work distinguished |
| `training_fold_selection`, `training_budget_diagnostics` | Actual selected recipes, checkpoint/update diagnostics and provenance; JSON-valued cells remain encoded arrays/objects |

The [current code hashes](../manifests/code_hashes.csv) and [release-file manifest](../manifests/release_file_manifest.csv) identify distributed files. Historical hashes in the research registries remain unchanged.

# Analysis Configuration Reference

## Overview

This document describes the options currently read from `analysis.yml`. The active configuration controls replicate representation, feature selection, feature grouping, shared latent factors, and the term filters of the explorer's enrichment and set tests. The workflow creates a separate analysis output directory for each analysis configuration, while reusing the data-processing results.

## Table of Contents
- [Configuration](#configuration)
- [Replicate Pairing](#replicate-pairing)
- [Feature Selection](#feature-selection)
- [Feature Grouping](#feature-grouping)
- [Shared Latent Factors](#shared-latent-factors)
- [Pathway Enrichment](#pathway-enrichment)
- [Configuration Example](#configuration-example)

## Configuration

Analysis options are nested beneath the `analysis` key in `analysis.yml`. `replicate_pairing` is read directly from this block; `feature_selection`, `feature_grouping`, `latent_factors`, and `pathway_enrichment` are also read directly from it. These keys are not nested under an `analysis_parameters` key.

Changing analysis configuration creates an analysis hash and output directory under the current data-processing directory. Prior results are kept in their existing directories. Use the saved configuration associated with a run to reproduce its settings.

## Replicate Pairing

Configuration path: `analysis.replicate_pairing` (required; accepted values are `paired` and `unpaired`).

| Value | Integrated matrix columns | Representation |
|-------|---------------------------|----------------|
| `paired` | Shared sample names | Per-feature z-scores across samples. |
| `unpaired` | Shared `group` labels | Per-condition median abundance on the log scale, then per-feature z-scores across conditions. |

For paired data, samples are aligned across data types using the link table. For unpaired data, replicate measurements are summarized within each group. `unpaired` needs at least 4 conditions and logs a warning below 8: z-scoring *k* condition medians leaves only *k* - 2 degrees of freedom per feature (with 2 conditions every feature is +-0.707; with 3, all profiles lie on one circle), so feature correlations are meaningless or unreliable. The selected representation is used when integrating the data matrices.

## Feature Selection

Configuration path: `analysis.feature_selection`.

The supported methods are `variance` and `feature_list`. A missing method passes all integrated features through. Other method names, including `glm`, `kruskalwallis`, `lasso`, `random_forest`, and `mutual_info`, are not implemented by the current feature-selection function.

| Key under `feature_selection` | Description |
|-------------------------------|-------------|
| `method` | `variance` selects features using mean-adjusted variance from each dataset's outlier-filtered log-scale data (`outlier_filtered_data.csv`). `feature_list` selects IDs from a text file. |
| `params.max_features` | Total feature budget (default `5000`). For `variance`, the budget is shared across datasets: smaller datasets are served first and features are ranked within each dataset. For `feature_list`, it caps the number of listed features kept. |
| `params.block_scale` | When true, scales selected data-type blocks so each contributes equal total variance. Used by variance selection. |
| `params.feature_list_file` | For `feature_list`, path to a text file containing one feature ID per line. It must be readable from the workflow's current working directory. |

The integrated matrix is z-scored, so variance selection uses each dataset's `outlier_filtered_data` on the log scale rather than ranking the z-scored matrix. The example configuration uses `max_features: 12000` and `block_scale: true`.

## Feature Grouping

Configuration path: `analysis.feature_grouping`.

`method` selects the grouping backend. The active implementation supports `network_modules`, `hierarchical_clustering`, `hdbscan`, `nmf`, `leiden_knn`, and `wgcna`. Method-specific options are placed under `feature_grouping.params`.

`params.seed` (default `0`) is shared by the methods that use randomness: Louvain/Leiden in `network_modules`, pynndescent and Leiden in `leiden_knn`, and the NMF restarts. Rerunning the same config therefore gives the same groups. `hierarchical_clustering`, `hdbscan` and `wgcna` are deterministic.

| Method | Parameters used by the current implementation |
|--------|-----------------------------------------------|
| `network_modules` | `corr_method`, `corr_cutoff`, `keep_negative`, `block_size`, `cores`, `corr_mode`, `submodule_mode`, `resolution`, `max_module_size`, `network_layout`, `show_network_plot`. Correlation methods include `pearson`, `spearman`, `cosine`, `centered_cosine`, `bicor`, `dcor`, and `sparse_partial`. `corr_mode` (default `full`) accepts `full` (edges within and between data types, so single-data-type groups such as gene co-expression modules are kept), `bipartite` (edges only between different data types, so every group spans data types and features with no strong partner in another data type are not grouped), or a dataset prefix (one data type only). |
| `hierarchical_clustering` | `distance_metric`, `linkage_method`, `height_cutoff`. |
| `hdbscan` | `metric`, `min_cluster_size`, `min_samples`. |
| `nmf` | `k_min`, `k_max`, `n_runs`, `max_iter`. |
| `leiden_knn` | `n_neighbors`, `resolution_min`, `resolution_max`, `resolution_steps`. |
| `wgcna` | `power` or `power_range`, `r2_threshold`, `signed`, `min_module_size`, `merge_cut_height`, `deep_split`. |

For `network_modules`, feature correlations are calculated before Louvain/Leiden submodule grouping. Other grouping methods do not require that correlation step. `show_network_plot` controls inline network display for the network grouping method.

Method details:

- **`network_modules`**: `resolution` (default `1.0`) is the Louvain/Leiden resolution; values above 1 give more, smaller modules. Any module larger than `max_module_size` (default `400`; `null` turns this off) is clustered again until it fits or cannot be split further. Louvain and Leiden both use the absolute correlation `|r|` as the edge weight, because modularity is not defined for negative weights. With `keep_negative: true`, anti-correlated features therefore attract each other just as correlated ones do.
- **`hierarchical_clustering`**: `height_cutoff` is in the units of `distance_metric`. For `correlation` (1 − Pearson r) the range is 0–2: 0 means r = 1, 1 means r = 0, 2 means r = −1. `ward`, `centroid` and `median` linkage assume Euclidean distances, so they raise an error unless `distance_metric: euclidean`. `single`, `complete`, `average` and `weighted` work with any metric.
- **`nmf`**: each feature is min–max scaled to [0, 1] across columns before factorization, and constant features are dropped. For every k from `k_min` to `k_max`, NMF is fitted `n_runs` times from seeded random starts (`seed`, `seed + 1`, ...). k is chosen at the elbow of the median reconstruction-error curve (both axes scaled to [0, 1]). Before features are assigned to their highest-loading component, each component is rescaled so that its column profile has unit norm. Otherwise W loadings could not be compared across components. `k_min` must be at least 2 and smaller than the number of columns of the grouping matrix (samples for paired data, conditions for unpaired data); `k_max` is capped at the number of columns − 1.
- **`leiden_knn`**: the k-NN graph is the symmetric union of the neighbour lists. Two features are linked if either one is among the other's `n_neighbors` nearest neighbours (cosine), with cosine similarity as the weight. The graph is saved as `feature_network_edge_table.csv`, and the explorer draws it as the run's own network.
- **`wgcna`**: the dendrogram of TOM dissimilarity is cut at a single height (a **static** tree cut, not the adaptive Dynamic Tree Cut of the R WGCNA package). The cut is chosen from 48 evenly spaced heights. Among the heights that give at least one cluster of `min_module_size` features, `deep_split` (0–4) picks one: 0 is the highest cut (fewer, larger modules) and 4 the lowest (more, smaller modules). Clusters smaller than `min_module_size` become `grey`. The dendrogram is saved to `grouping_structure/`, and the explorer shows it as the clustering tree.

## Shared Latent Factors

Configuration path: `analysis.latent_factors`. The `latent_factors` stage (`analysis.latent_factors()`) runs after feature grouping. It fits MOFA+ (Argelaguet et al. 2020, *Genome Biology* 21:111) to find a small number of factors: patterns across samples that several features follow together. Each factor has a score per sample and a weight per feature. A factor that explains variation in two or more data types points to a process that moves the genes and metabolites together; a factor confined to one data type is specific to that omic.

**Input.** One view per data type: the features selected for grouping, on the log scale (`outlier_filtered_data`), capped at `max_features_per_view` per data type by mean-adjusted variance so that a large data type does not dominate. Values that were not detected (MS zeros, set to the detection floor in the log data) are left missing; MOFA+ models missing values directly. Samples are link-table rows: in paired runs a row is one physical sample, and a row that lacks one data type is kept. Unpaired runs have no sample-level match across data types, so the stage is skipped (`training.json` records why). The stage never reads the experimental design; the explorer relates the factors to it afterwards.

**Model and outputs.** Gaussian likelihood, one sample group, automatic relevance determination and spike-and-slab priors on the weights. The model is fitted `n_restarts` times (seeds `seed`, `seed + 1`, ...) and the fit with the highest evidence lower bound (ELBO) is kept. Factors are ordered by total variance explained and named `LF1`, `LF2`, .... For each factor the stage records the share of variance explained in each data type (MOFA+'s R², over observed values), whether it is *shared* (at least `shared_min_r2` in two or more data types) or specific to one data type, and its *stability*: for every other restart, the best absolute correlation of the factor with any of that restart's factors, then the median over restarts. Factors below 0.8 are flagged as unstable. Outputs go to `latent_factors/` (see the output files reference). Results are reused when the settings and pairing are unchanged.

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | `true` | Set `false` to skip the stage. |
| `n_factors` | `15` | Starting number of factors; MOFA+ prunes factors that explain too little. |
| `max_features_per_view` | `5000` | Most variable selected features kept per data type. |
| `drop_r2` | `0.01` | A factor is pruned during training when it explains less than this fraction of the variance in every data type. |
| `shared_min_r2` | `0.02` | A factor is "shared" when it explains at least this fraction in two or more data types. |
| `n_restarts` | `5` | Independent fits; the best is kept and the others measure stability. |
| `convergence` | `medium` | MOFA+ convergence mode: `fast`, `medium` or `slow`. |
| `seed` | `0` | Seed of the first restart. |

When the block is left out of `analysis.yml`, these defaults apply and the analysis hash does not change.

## Pathway Enrichment

Configuration path: `analysis.pathway_enrichment`. These keys define which terms the explorer tests. The enrichment test runs when the explorer bundle is built (`build_explorer` stage), not in a stage of its own. It tests every data-driven group against **every annotation type** in the feature annotation table:
- the two shared layers: KEGG pathway, module and reaction; ModelSEED reaction, MetaCyc pathway and SEED subsystem;
- GO, InterPro, protein domains and KOG;
- each dataset's other term columns: KO, COG, KEGG BRITE, EC, ClassyFire and NPClassifier classes.

Results are in `explorer/enrichment.parquet`, listed on each group's page and marked on each term's page. The same term filters also decide which terms get a coherence score and a spread over the groups (descriptive, on the Knowledge-to-Data Comparison page; see [explorer.md](explorer.md#q5-do-the-terms-co-vary-in-the-data-and-how-do-they-spread-over-the-groups)).

**The test.** For one term and one group, the number of the group's annotated features that carry the term is compared with what group membership at random would give, **separately within each data type**. Within data type *s*, the count is hypergeometric with *N*<sub>s</sub> annotated features of that type, *K*<sub>s</sub> of them carrying the term and *n*<sub>s</sub> of them in the group; the p-value is the exact probability that the sum over data types reaches the observed count (the per-type distributions are convolved), and the fold enrichment is the observed count over the sum of the per-type expectations. For single-data-type annotations this is the ordinary one-sided hypergeometric test. Stratifying matters because groups are often dominated by one data type (transcripts cluster with transcripts) and so are terms (a GO term holds only genes): an unstratified test calls such pairs "enriched" from composition alone. Benjamini–Hochberg correction is applied within each annotation type, over every term × group pair that could share a feature (pairs that share none count as p = 1). Correcting only over the pairs that do share features would let the outcome choose the family, and single shared features between small terms and small groups would look significant. An enrichment that rests on two or three shared features is weak evidence even when significant.

**What is counted.** The background is the grouped features annotated with the type (unannotated features carry no information about a term). HDBSCAN `noise` and WGCNA `grey` features stay in the background but are never tested as a group. Features that measure the same compound (the same `mx_compound_key`, typically one metabolite seen in several chromatography/polarity modes) count once, through one representative: the best library match, ties broken by the higher mean abundance. Without this, one compound detected three times makes every pathway that contains it look enriched.

| Key | Default | Description |
|-----|---------|-------------|
| `exclude_global_maps` | `true` | Excludes the KEGG global/overview maps (`map011xx`/`map012xx`, e.g. `map01100` Metabolic pathways). They contain most metabolic features and would otherwise dominate. Only KEGG maps match; ModelSEED, MetaCyc and SEED terms are never excluded by this key. The explorer's set tests of terms use the same term filter (this key and `max_term_fraction`). |
| `min_features_per_pathway` | `2` | Minimum number of grouped, annotated features for a term to be tested. |
| `min_features_per_group` | `2` | Minimum number of features in a group (compounds counted once) for it to be tested. |
| `max_term_fraction` | `0.25` | Terms that hold more than this share of the annotated features of their type (root-like terms such as "metabolic process") are not tested; `null` keeps all. |

The heatmap keys of the former `enrich` stage are no longer used: `alpha`, `bipartite_only`, `top_n`, `rank_by`, `selected_pathways`, the `trend_*` keys, `label_max_chars` and `missing_token`. A configuration that still sets them runs normally, with a warning listing them. Delete them when convenient. They are part of the analysis hash, so deleting them starts a new analysis directory.

## Feature Annotation

Configuration path: `analysis.annotation`. These options are applied when the feature annotation table (`feature_annotation_table.csv`) is built, so they affect every downstream step that uses annotations (grouping views, the explorer's tests).

| Key | Default | Description |
|-----|---------|-------------|
| `go_propagation` | `true` | GO true-path rule: each gene's GO terms are extended with every ancestor over `is_a` and `part_of`. Uses `go-basic.obo`, downloaded once into the project cache directory (`<results_path>/cache/go-basic.obo`). Alternative IDs are mapped to the current term, obsolete terms without a replacement are dropped, and term names come from the ontology. The namespace roots (GO:0008150 biological_process, GO:0003674 molecular_function, GO:0005575 cellular_component) are never added. Without propagation, a gene annotated to a specific term does not count towards the broader terms above it, so general processes are under-counted. |
| `exclude_kegg_categories` | `[Human Diseases, Organismal Systems, Drug Development]` | Top-level KEGG BRITE pathway categories (`br08901`) whose maps are removed from `kegg_pathway` / `kegg_pathway_name`. A metabolite maps to every KEGG map that contains it, including animal physiology and disease maps (e.g. Thermogenesis, Fat digestion and absorption). The other categories are Metabolism, Genetic Information Processing, Environmental Information Processing and Cellular Processes. Use `[]` to keep all maps. |
| `require_genome_support` | `true` | A term of either shared layer (KEGG pathway, module or reaction; ModelSEED reaction, MetaCyc pathway or SEED subsystem) is kept on a feature only if at least one gene or protein in the tx/px annotation tables (all annotated genes, not only measured or grouped ones) links to it through its EC numbers or KO accessions. This removes terms reached only through metabolites (e.g. bacterial antibiotic biosynthesis in an alga). The step is skipped, with a log message, when the run has no tx or px dataset. |

Each filter logs how many terms it removed. Two further rules are always applied:

- Cofactor and currency metabolites (water, ATP/ADP/AMP, NAD(P)(H), CoA, CO2, phosphate, ...) are not linked to any KEGG or ModelSEED term.
- A metabolite enters both layers through the compound of one identifying library hit (`mx_compound_hit`, normally the best one; `mx_kegg_compound`, `mx_modelseed_id`; matched by InChIKey in the data processing stage, see `output_files_explained.md`). Compound names are not matched.

**Which annotation columns become term types.** Every annotation type in the feature annotation table is tested and shown in the explorer:

| Columns | Annotation type |
|---------|-----------------|
| `kegg_pathway`, `kegg_module`, `kegg_reaction`, `modelseed_reaction`, `metacyc_pathway`, `seed_subsystem` | Cross-omic KEGG and ModelSEED terms (the shared layers). |
| `goAcc` + `goName` | GO term (after propagation). |
| `iprId` + `iprDesc` | InterPro. |
| `domainId` + `domainDesc` | Protein domain (Pfam, SUPERFAMILY, ...). |
| `kogid` + `kogdefline`; `kogClass`; `kogGroup` | KOG, KOG class, KOG group. |
| `GO`, `Pfam`, `KOG` (Phytozome `annotation_info` style) | GO term, Protein domain, KOG. |
| `<X>_ACC` + `<X>`; the configured `ec_number_col` | KO, COG, KEGG BRITE, ...; EC number. |
| Other text columns whose terms are shared across features | Labels such as ClassyFire and NPClassifier classes. |

The IDs of the GO, InterPro, domain and KOG types may be separated by `;;` or `,` within a cell. JGI's `\N` is read as missing. Bookkeeping columns stay in the table for display but are never term types: `numHits`, `domainDb`, `gotermType`, `gotermId`, `score`, `domainStarts`, `domainEnds`, `catalyticActivity`, `cofactors`, `associatedDiseases`, `definition`, `transcriptId`, `proteinId`, as well as numeric columns, the metabolomics columns `mx_mz`, `mx_rt`, `mx_compound_key`, `mx_compound_hit`, `mx_compound_hit_rank`, `mx_library_score`, `mx_modelseed_id`, `mx_kegg_compound`, `mx_modelseed_match` and `mx_kegg_match`, and the per-dataset inputs of the shared layers (`modelseed_rxn`, and the Phycocosm `pathway` column of KEGG map names), whose content is in the KEGG and ModelSEED levels.

## Configuration Example

This example follows the current schema. It omits method-specific grouping parameters not needed for the selected `hierarchical_clustering` backend.

```yaml
analysis:
  replicate_pairing: paired
  feature_grouping:
    method: hierarchical_clustering
    params:
      distance_metric: correlation
      linkage_method: weighted
      height_cutoff: 0.5
  feature_selection:
    method: variance
    params:
      max_features: 12000
      block_scale: true
  latent_factors:
    enabled: true
    n_factors: 15
    max_features_per_view: 5000
    n_restarts: 5
  pathway_enrichment:
    exclude_global_maps: true
    min_features_per_pathway: 2
    min_features_per_group: 2
    max_term_fraction: 0.25
```

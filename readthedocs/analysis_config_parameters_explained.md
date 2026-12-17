# Analysis Configuration Reference

## Overview

This document describes the options of the analysis configuration file (`input_data/config/analysis.yml`): replicate representation, feature selection, feature grouping, shared latent factors, the term filters of the explorer's Knowledge Group tests, and feature annotation.

## Table of Contents
- [Configuration](#configuration)
- [Replicate Pairing](#replicate-pairing)
- [Feature Selection](#feature-selection)
- [Feature Grouping](#feature-grouping)
- [Shared Latent Factors](#shared-latent-factors)
- [Knowledge Group Filters](#knowledge-group-filters)
- [Feature Annotation](#feature-annotation)
- [Configuration Example](#configuration-example)

## Configuration

All options sit under the top-level `analysis:` key. The whole file is hashed: any change, including to `pathway_enrichment` or `annotation`, makes a new `Analysis--<hash>` folder inside the current `Dataset_Processing--<hash>` folder, whose analysis stages all run again on the same processed data; earlier results are kept (see [run.md](run.md#configuration-and-run-hashes)). [config_examples/analysis.yml](../config_examples/analysis.yml) is a complete example with comments.

## Replicate Pairing

Configuration path: `analysis.replicate_pairing` (required; accepted values are `paired` and `unpaired`).

| Value | Integrated matrix columns | Representation |
|-------|---------------------------|----------------|
| `paired` | Shared sample names | Per-feature z-scores across samples. |
| `unpaired` | Shared `group` labels | Per-condition median abundance on the log scale, then per-feature z-scores across conditions. |

For paired data, samples are aligned across data types using the link table. For unpaired data, replicate measurements are summarized within each group. `unpaired` needs at least 4 conditions and logs a warning below 8: z-scoring *k* condition medians leaves only *k* - 2 degrees of freedom per feature (with 2 conditions every feature is +-0.707; with 3, all profiles lie on one circle), so feature correlations are meaningless or unreliable. The selected representation is used when integrating the data matrices.

## Feature Selection

Configuration path: `analysis.feature_selection`.

The methods are `variance` and `feature_list`; another name stops the run. Without a method, all integrated features are grouped.

| Key under `feature_selection` | Description |
|-------------------------------|-------------|
| `method` | `variance` selects features using mean-adjusted variance from each dataset's outlier-filtered log-scale data (`outlier_filtered_data.csv`). `feature_list` selects IDs from a text file. |
| `params.max_features` | Total feature budget (default `5000`). For `variance`, the budget is shared across datasets: smaller datasets are served first and features are ranked within each dataset. For `feature_list`, it caps the number of listed features kept. |
| `params.block_scale` | Default `true`. Scales the selected data-type blocks so each contributes equal total variance. Used by variance selection. |
| `params.feature_list_file` | For `feature_list`, path to a text file with one feature ID per line, with its dataset prefix (e.g. `tx_<gene>`). A relative path is read from the working directory, so an absolute path is safer. |

Variance selection ranks on the log scale because every feature of the z-scored integrated matrix has variance 1.

## Feature Grouping

Configuration path: `analysis.feature_grouping`.

`method` selects the grouping method: `network_modules` (the default), `hierarchical_clustering`, `hdbscan`, `nmf`, `leiden_knn`, or `wgcna`. Method-specific options are placed under `feature_grouping.params`; only those of the chosen method are used. A parameter left out takes the default shown in parentheses below, which can differ from the example config's value.

`params.seed` (default `0`) is shared by the methods that use randomness: Louvain/Leiden in `network_modules`, pynndescent and Leiden in `leiden_knn`, and the NMF restarts. Rerunning the same config therefore gives the same groups. `hierarchical_clustering`, `hdbscan` and `wgcna` are deterministic.

| Method | Parameters used by the current implementation |
|--------|-----------------------------------------------|
| `network_modules` | `corr_method` (`pearson`), `corr_cutoff` (0.5), `keep_negative` (false), `block_size` (500), `cores` (-1, all), `corr_mode` (`full`), `submodule_mode` (`louvain`), `resolution` (1.0), `max_module_size` (400), `network_layout` (none), `show_network_plot` (false). `corr_method`: `pearson`, `spearman`, `cosine`, `centered_cosine`, `bicor`, `dcor`, or `sparse_partial`. `corr_mode`: `full` (edges within and between data types, so single-data-type groups such as gene co-expression modules are kept), `bipartite` (edges only between different data types, so every group spans data types and features with no strong partner in another data type are not grouped), or a dataset prefix (one data type only). `submodule_mode`: `louvain`, `leiden`, `greedy_modularity`, `label_propagation`, `girvan_newman`, `k_clique`, `subgraphs` (connected components), or `none`. `network_layout`: `spring`, `kamada_kawai`, `circular`, `fr`, `force`, `bipartite`, `random`, or `pydot`. |
| `hierarchical_clustering` | `distance_metric` (`correlation`), `linkage_method` (`average`), `height_cutoff` (0.3). |
| `hdbscan` | `metric` (`euclidean`), `min_cluster_size` (5), `min_samples` (3). |
| `nmf` | `k_min` (2), `k_max` (30), `n_runs` (3), `max_iter` (500). |
| `leiden_knn` | `n_neighbors` (15), `resolution_min` (0.1), `resolution_max` (2.0), `resolution_steps` (20). |
| `wgcna` | `power` (none: chosen from `power_range`, default 1–10, 12–20), `r2_threshold` (0.85), `signed` (true), `min_module_size` (30), `merge_cut_height` (0.25), `deep_split` (2). |

`show_network_plot: true` draws the network inline in the notebook; it needs a `network_layout`.

Method details:

- **`network_modules`**: features are linked when their correlation is at least `corr_cutoff` (|r| with `keep_negative: true`); connected parts of fewer than 3 features are dropped, so their features, like those without an edge, are not grouped. `resolution` is the Louvain/Leiden resolution; values above 1 give more, smaller modules. Any module larger than `max_module_size` (`null` turns this off) is clustered again until it fits or cannot be split further. Louvain and Leiden both use the absolute correlation `|r|` as the edge weight, because modularity is not defined for negative weights. With `keep_negative: true`, anti-correlated features therefore attract each other just as correlated ones do. `sparse_partial` always keeps negative edges and treats `bipartite` as `full`; it and `dcor` do not use `block_size` or `cores`.
- **`hierarchical_clustering`**: `height_cutoff` is in the units of `distance_metric`. For `correlation` (1 − Pearson r) the range is 0–2: 0 means r = 1, 1 means r = 0, 2 means r = −1. `ward`, `centroid` and `median` linkage assume Euclidean distances, so they raise an error unless `distance_metric: euclidean`. `single`, `complete`, `average` and `weighted` work with any metric.
- **`nmf`**: each feature is min–max scaled to [0, 1] across columns before factorization, and constant features are dropped. For every k from `k_min` to `k_max`, NMF is fitted `n_runs` times from seeded random starts (`seed`, `seed + 1`, ...). k is chosen at the elbow of the median reconstruction-error curve (both axes scaled to [0, 1]). Before features are assigned to their highest-loading component, each component is rescaled so that its column profile has unit norm. Otherwise W loadings could not be compared across components. `k_min` must be at least 2 and smaller than the number of columns of the grouping matrix (samples for paired data, conditions for unpaired data); `k_max` is capped at the number of columns − 1.
- **`leiden_knn`**: Leiden runs at each of `resolution_steps` resolutions between `resolution_min` and `resolution_max`, and the one with the highest modularity is kept. The k-NN graph is the symmetric union of the neighbour lists. Two features are linked if either one is among the other's `n_neighbors` nearest neighbours (cosine), with cosine similarity as the weight. The graph is saved as `feature_network_edge_table.csv`, and the explorer draws it as the run's own network.
- **`wgcna`**: the dendrogram of TOM dissimilarity is cut at a single height (a **static** tree cut, not the adaptive Dynamic Tree Cut of the R WGCNA package). The cut is chosen from 48 evenly spaced heights. Among the heights that give at least one cluster of `min_module_size` features, `deep_split` (0–4) picks one: 0 is the highest cut (fewer, larger modules) and 4 the lowest (more, smaller modules). Clusters smaller than `min_module_size` become `grey`. The dendrogram is saved to `grouping_structure/`, and the explorer shows it as the clustering tree.

## Shared Latent Factors

Configuration path: `analysis.latent_factors`. The `latent_factors` stage (`analysis.latent_factors()`) runs after feature grouping. It fits MOFA+ (Argelaguet et al. 2020, *Genome Biology* 21:111) to find a small number of factors: patterns across samples that several features follow together. Each factor has a score per sample and a weight per feature. A factor that explains variation in two or more data types points to a process that moves the genes and metabolites together; a factor confined to one data type is specific to that omic.

**Input.** One view per data type: the features selected for grouping, on the log scale (`outlier_filtered_data`), capped at `max_features_per_view` per data type by mean-adjusted variance so that a large data type does not dominate. Values that were not detected (`detected_mask.csv`: MS zeros, set to the detection floor in the log data, and zero counts) are left missing; MOFA+ models missing values directly. A feature needs at least 3 observed values and some variance. Samples are the linked samples; in paired runs each is one physical sample. Unpaired runs have no sample-level match across data types, so the stage is skipped, as it is when fewer than two data types have selected features (`training.json` records why). The stage never reads the experimental design; the explorer relates the factors to it afterwards.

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

When the block is left out of `analysis.yml`, these defaults apply. The block stops the run when it contains a key it does not know.

## Knowledge Group Filters

Configuration path: `analysis.pathway_enrichment`. These keys decide which terms (Knowledge Groups) the explorer uses, for **every annotation type** in the feature annotation table:
- the two shared layers: KEGG pathway, module and reaction; ModelSEED reaction, MetaCyc pathway and SEED subsystem;
- GO, InterPro, protein domains and KOG;
- each dataset's other term columns: KO, COG, KEGG BRITE, EC, ClassyFire and NPClassifier classes.

They apply when the explorer bundle is built (`build_explorer` stage) to every term analysis: the competitive set tests of Knowledge Groups, the coherence test (do a term's features co-vary more than random features?), the enrichment test (are a term's grouped features concentrated in one Data Group?), and the counts of each term's features per Data Group on each Data Group's page (see [explorer.md](explorer.md#q5-do-the-knowledge-groups-co-vary-in-the-data-and-are-their-grouped-features-concentrated-in-one-data-group)). Features that measure the same compound (the same `mx_compound_key`, typically one metabolite seen in several chromatography/polarity modes) count once in all of them, through one representative: the best library match, ties broken by the higher mean abundance. The smallest term tested is `min_set_size` in `explorer.yml`.

| Key | Default | Description |
|-----|---------|-------------|
| `exclude_global_maps` | `true` | Excludes the KEGG global/overview maps (`map011xx`/`map012xx`, e.g. `map01100` Metabolic pathways). They contain most metabolic features and would otherwise dominate. Only KEGG maps match; ModelSEED, MetaCyc and SEED terms are never excluded by this key. |
| `max_term_fraction` | `0.25` | Terms that hold more than this share of the annotated features of their type (root-like terms such as "metabolic process") are not used; `null` keeps all. |

Keys of earlier versions: `background` stops the run (the background is every feature carrying a term of the type). `min_features_per_pathway` and `min_features_per_group` (size limits of a removed test; `min_set_size` in `explorer.yml` now sets the smallest term) and the heatmap keys of the removed `enrich` stage (`alpha`, `bipartite_only`, `top_n`, `rank_by`, `selected_pathways`, the `trend_*` keys, `label_max_chars` and `missing_token`) change nothing: the run continues with a warning listing them. Delete them when convenient; they are part of the analysis hash, so deleting them starts a new analysis directory.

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

The IDs of the GO, InterPro, domain and KOG types may be separated by `;;` or `,` within a cell. JGI's `\N` is read as missing. Bookkeeping columns stay in the table for display but are never term types: `numHits`, `domainDb`, `gotermType`, `gotermId`, `score`, `domainStarts`, `domainEnds`, `catalyticActivity`, `cofactors`, `associatedDiseases`, `definition`, `transcriptId`, `proteinId`, `pathway_type`, `predicted_formula`, `formula_source`, as well as numeric columns, the metabolomics columns `mx_mz`, `mx_rt`, `mx_compound_key`, `mx_compound_hit`, `mx_compound_hit_rank`, `mx_library_score`, `mx_modelseed_id`, `mx_kegg_compound`, `mx_modelseed_match` and `mx_kegg_match`, and the per-dataset inputs of the shared layers (`modelseed_rxn`, and the Phycocosm `pathway` column of KEGG map names), whose content is in the KEGG and ModelSEED levels.

## Configuration Example

Only the parameters of the chosen grouping method (`hierarchical_clustering`) are shown.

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
    max_term_fraction: 0.25
  annotation:
    go_propagation: true
    exclude_kegg_categories: [Human Diseases, Organismal Systems, Drug Development]
    require_genome_support: true
```

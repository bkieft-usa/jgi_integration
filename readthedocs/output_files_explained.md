# Guide to the Workflow Output Files

This guide on the outputs from the JGI multi-omics integration workflow explains:

1. how the results were generated (the processing and analysis steps, and the configuration settings that control each one),
2. what every file and folder contains, and
3. how to read the tables and figures, including what they can and cannot tell you.

> **Start here:** open the three files in `configs/` beside this guide. They record the exact settings used for the results you received. Each step below names the configuration key that controls it, so you can look up the value that was used.

---

## 1. Package layout

```
<project_name>/
├── configs/
│   ├── Dataset_Processing--<D>_Analysis--<A>_project_config.yml
│   ├── Dataset_Processing--<D>_Analysis--<A>_data_processing_config.yml
│   └── Dataset_Processing--<D>_Analysis--<A>_analysis_config.yml
├── notebooks/                    # only for runs started from the notebook
│   └── Dataset_Processing--<D>_Analysis--<A>_notebook.ipynb
└── Dataset_Processing--<D>/
    ├── transcriptomics/          # tx: one folder per dataset type that was run
    ├── metabolomics/             # mx
    ├── proteomics/               # px (only if proteomics was included)
    └── Analysis--<A>/
        ├── latent_factors/       # MOFA+ shared latent factors (paired runs)
        ├── explorer/             # precomputed tables for the interactive explorer
        └── (integration, annotation and grouping tables and figures)
```

`<project_name>` comes from `user_settings.project_name` in the project config.

### What the hash tags mean

The `<D>` and `<A>` values are random characters that are derived from a hash of the configuration file. Different iterations of the workflow can be run with different parameter sets (producing different results), so you may see one or more hashed output directories (an Analysis folder is always inside a Data_Processing folder because of the order of the workflow steps).

- **`Dataset_Processing--<D>`**: `<D>` is the first 8 characters of a SHA-256 hash of the whole data processing config (`data_processing.yml`). Any change to a filtering, normalization or transformation setting produces a new folder.
- **`Analysis--<A>`**: `<A>` is the same kind of hash, made from the analysis config (`analysis.yml`). Several analyses can share one processed dataset, so several `Analysis--*` folders can sit inside one `Dataset_Processing--*` folder.
- The project config (`project.yml`) is **not** hashed. It holds paths, the project name and the list of metadata variables used for plots.

The hashes identify the **parameters**, not the code version. Two runs with the same hashes but different workflow code versions can differ. See [Section 8](#8-reproducing-the-results).

---

## 2. Where to look first

| Example Question | File(s) |
|---|---|
| What settings were used? | `configs/*.yml` |
| What exactly was run, and what did the run log say? | `Analysis--<A>/run_manifest.json` (command, code version, stage timings), and `notebooks/*_notebook.ipynb` for notebook runs |
| I want to browse the results interactively | `jgi-integrate explore --bundle Analysis--<A>/explorer` (see `explorer.md`) |
| Which features grouped together? | `Analysis--<A>/feature_network_node_table.csv` (`group` column) |
| Do the pathways co-vary in the data, and are their grouped features concentrated in one group? | The explorer's Knowledge Groups page (coherence test) and Data Groups page (enrichment test), or the `coherence_*` and `enrichment_*` columns of `Analysis--<A>/explorer/terms.parquet` (Section 5.4) |
| Which pathways do a group's members belong to? | The group's page in the explorer, or `Analysis--<A>/explorer/term_groups.parquet` (counts, all annotation types; Section 5.4) |
| What biological annotations are known about a feature? | `Analysis--<A>/feature_annotation_table.csv` |
| Do samples separate by treatment? | `Analysis--<A>/Integrated_Data_PCA___<variable>.pdf` |
| How many features survived each processing step? | Row counts of the CSVs in each dataset folder (Section 4), or the run log |

---

## 3. How the results were generated

The workflow runs the steps below in order. Steps 1–6 run **separately for each dataset type** (`tx` transcriptomics, `mx` metabolomics, `px` proteomics) and write to `Dataset_Processing--<D>/<dataset>/`. Steps 7–11 combine the datasets and write to `Analysis--<A>/`.

| # | Step | What it does | Controlled by | Output |
|---|---|---|---|---|
| 1 | Load raw data | Reads the quantitative table for each dataset (`counts.csv` for tx, `peak-height.csv` for px, for mx, the files of `datasets.mx.method` per chromatography and polarity: `*_peak-height-filtered-3x-exctrl.csv` for standard, `aligned_features.csv` for everything_bagel, reduced to monoisotopic features that pass the extraction-control filter). Adds a dataset prefix to feature IDs (Section 7). For mx, combines all configured chromatography/polarity files with a suffix indicating which one the feature came from. | `datasets.<ds>.*` (data processing) | `raw_data.csv` |
| 2 | Build per-dataset annotations | tx/px: merges every `*_annotation_table.tsv` file and maps complete EC numbers to ModelSEED reactions. mx: summarizes library matches (names, InChIKey, chemical classes) and resolves the best hit's structure to ModelSEED and KEGG compounds. | `datasets.<ds>.annotation_columns`, `gff_*` keys | `annotation_table.csv` |
| 3 | Link samples | Renames each dataset's sample columns (data-type and method-specific names that aren't guaranteed to match between data types) to a shared sample name (`unique_group`) using the link table, then keeps only samples present in **every** dataset. | `project.link_table` (project) | `linked_data.csv`, `Analysis--<A>/integrated_metadata.csv` |
| 4 | Check input scale and filter | Records value statistics and detects whether the input is linear, log-scaled or already scaled. For `input_state: raw`, removes features that are rarely detected or very low in abundance. Skipped for `prenormalized` input. | `input_state`, `normalization_parameters.filtering` | `input_report.json`, `filtered_data.csv` |
| 5 | Normalize and transform | Raw input only: corrects for sample-to-sample differences in depth or loading with size factors (defaults: median-of-ratios for tx; PQN for mx and px, computed separately for each mx chromatography/polarity). tx: converts counts to voom log2 counts per million, using each sample's effective library size (size factor x geometric-mean library size). mx/px: treats zeros as not detected and sets each to 2/3 of the lowest value detected in its table (one table per mx chromatography/polarity), then log2-transforms. Prenormalized input: `recenter_samples` can align sample medians. | `normalization_method`, `imputation`, `recenter_samples` | `normalized_data.csv`, `detected_mask.csv`, `log_data.csv`, `effective_library_size.csv` (raw tx only) |
| 6a | Remove features with inconsistent replicates | Removes a feature when one replicate departs from the other replicates of its sample group (link-table `group`) more than chance allows at level `alpha` on the log scale: the largest studentized residual from the group means, Bonferroni-corrected over samples (Grubbs' test when there is one group). Features noisy in every replicate alike, real differences between groups, and groups in which no replicate detected the feature are not judged. A warning names any sample that is the outlying replicate of more than 20% of the removed features (a sample-level problem such as its normalization). The features that pass are integrated and tested in the explorer. | `outlier_filter` | `outlier_filtered_data.csv` |
| 6b | Scale for integration | **paired**: z-scores each feature across samples. **unpaired**: takes the median for each sample group, then z-scores each feature across groups (needs at least 4 groups; a warning is logged below 8). | `analysis.replicate_pairing` (analysis) | `scaled_data_paired.csv` or `scaled_data_unpaired.csv` |
| 7 | Integrate | Stacks the scaled matrices of all datasets into one table, keeping only the columns (samples or groups) shared by all of them. | `replicate_pairing` | `integrated_data.csv` |
| 8 | Select features | `variance`: picks the most variable features, ranked within each dataset on the log scale from step 6a. All datasets share one `max_features` budget, and smaller datasets are filled first. With `block_scale: true`, each dataset's block is then weighted so every data type carries equal total variance. `feature_list`: keeps only the features named in a supplied file. | `analysis.feature_selection` | `integrated_data_selected.csv` |
| 9 | Group features by annotation (knowledge-driven) | Joins every dataset's `annotation_table.csv` onto the integrated features, then adds the terms of the two shared layers, KEGG and ModelSEED, that link genes/proteins and metabolites (Section 5.2). | (automatic) | `feature_annotation_table.csv` |
| 10 | Group features by abundance (data-driven) | Clusters the selected features by their co-variation pattern across samples or groups. Six methods are available (Section 5.3). | `analysis.feature_grouping` | `feature_network_node_table.csv`, `feature_network_edge_table.csv`, plus method-specific files and folders |
| 10b | Shared latent factors | Fits MOFA+ to the selected features, one view per data type (log scale, non-detected values left missing), and records the variance each factor explains in each data type, whether it is shared or specific to one data type, and its stability over restarts. Paired runs only; does not use sample labels (Section 5.5b). | `analysis.latent_factors` | `latent_factors/` |
| 11 | Build the explorer bundle | Tests every feature, data-driven group and knowledge-driven term against the experimental design (one test per set), tests whether each term's features co-vary more than random features (coherence test) and whether its grouped features are concentrated in one data-driven group (enrichment test), counts each term's features per group (Section 5.4), tests the latent factors against the design, and writes the tables the interactive explorer reads. | `user_settings.design` (project), `analysis.pathway_enrichment` (term filters), `explorer.yml` (optional) | `explorer/` (Section 5.6) |
| 12 | Save provenance | Copies the three active configs into `configs/` under hash-tagged names and writes the run record. For notebook runs, also copies the notebook into `notebooks/`. | (automatic) | `configs/`, `run_manifest.json`, `notebooks/` (notebook runs only) |

### Two integration modes

`analysis.replicate_pairing` sets what a column means in every Analysis-level table:

- **`paired`** (sample resolution): each biological sample was measured by every omics platform, so samples can be matched one to one. Columns are **samples** (`unique_group` values). Correlations reflect co-variation across individual samples, so replicate 1 from sample group A should be paired with replicate 1 from sample group B.
- **`unpaired`** (condition resolution): replicates are not matched across omics platforms. Columns are **sample groups/conditions** (`group` values). Each value is the z-scored group median because replicate 1 from sample group A is equally related to replicate 1, 2, or 3 from sample group B (not paired), so correlations reflect co-variation across conditions only, with fewer points.

### Three forms of the quantitative data

Each feature's values exist in three forms. Each step uses one of them, and the explorer labels which one it shows.

| Form | Files | What it is | Used for |
|---|---|---|---|
| **Raw input** | `raw_data.csv`, `linked_data.csv`, `filtered_data.csv` | Counts (tx), peak heights or areas (mx, by `datasets.mx.method`) or peak heights (px) as supplied. Prenormalized input starts in the log2 form instead. | Presence/magnitude filters (step 4); sample size factors (step 5); detection (`detected_mask.csv`): explorer detection rates and on/off by condition, the groups the outlier filter does not judge, and the values MOFA+ treats as missing; voom precision weights for raw tx counts (explorer tests). Raw QC plots (`*_data_(raw).pdf`, `*_linked_data_PCA___*.pdf`). |
| **log2 abundance** | `log_data.csv`, then `outlier_filtered_data.csv`; explorer `abundance_log.parquet` | Normalized and log2-transformed per sample (step 5): tx log2 counts per million; mx/px log2 normalized peak height (mx everything_bagel: peak area), with non-detects set to 2/3 of their table's lowest detected value; prenormalized log input as supplied. A difference of 1 is a two-fold change. Levels compare within a dataset, not across datasets. | Replicate outlier filter (step 6a); ranking features for `variance` feature selection (step 8); MOFA+ (step 10b, non-detects left missing); **every statistical test in the explorer** (features, data-driven and knowledge-driven groups), so effects are log2 fold changes; the explorer's "log-scale abundance" plot, mean log2 abundance and adduct/isotope correlations. |
| **Integrated z-scores** | `scaled_data_*.csv`, `integrated_data.csv`, `integrated_data_selected.csv`; explorer `abundance_z.parquet` | Each feature's log2 abundance centred to mean 0 and scaled to SD 1 (step 6b): across samples (`paired`) or across condition medians (`unpaired`). Unitless, so all datasets share one scale. `integrated_data_selected.csv` may carry the `block_scale` weights. | Grouping (step 10, selected features); the integrated PCAs and heatmap trend values; in the explorer, the feature network, eigengenes, kME and group/term profile plots, the co-varying feature ranking, the sample map and sample similarity, and the "integrated z-score" plot. **Never tested.** |

The two scales do different jobs. A statistical test needs each feature's own units and variance: limma moderates every feature's variance and reports log2 fold changes, while z-scoring sets every feature's SD to 1 and removes its units. Grouping and correlation need all datasets on one scale instead, which the z-scores give; z-scoring does not change the Pearson correlation between two features. In `unpaired` runs the z-scores are condition medians, with no replicates left to test, so the tests always use the per-sample log2 data.

---

## 4. Per-dataset files: `Dataset_Processing--<D>/<dataset>/`

`<dataset>` is `transcriptomics`, `metabolomics` or `proteomics`. The tables are listed in pipeline order. Unless noted otherwise, rows are **features** and columns are **samples**, renamed to the shared `unique_group` names from step 3 onward.

| File | Scale of values | Contents |
|---|---|---|
| `raw_data.csv` | Raw (counts / peak heights or areas) | Original quantitative table. The first column is the feature ID (`CompoundID` for mx), followed by the original sample names from the instrument or sequencing files. Feature IDs carry the dataset prefix. |
| `linked_data.csv` | Raw | Same values with sample columns renamed to `unique_group`. Only samples present in all datasets are kept. If two raw columns map to the same sample, they are summed. |
| `input_report.json` | – | Input diagnostics: number of features and samples; fractions of missing, zero and negative values; min, median and max; skew; whether values are integers; and the `detected_scale` (`linear`, `log` or `scaled`) that drives later steps. |
| `filtered_data.csv` | Raw | Features that passed the presence and magnitude filters. Identical to `linked_data.csv` for prenormalized input. |
| `normalized_data.csv` | Linear, size-factor normalized | For mx/px, zeros are left **blank** (missing) here; the detection floor is applied in `log_data.csv`. |
| `detected_mask.csv` | 1/0 | `1` where the feature was actually observed (> 0, or non-missing when the input was already on a log or z scale), `0` where it was zero (tx) or not detected (mx/px; set to the detection floor in `log_data.csv`). Use it to tell real measurements apart from floor values. |
| `log_data.csv` | log2 | Final log-scale matrix of the normalize step, before the outlier filter: tx log2-CPM, mx/px log2 with non-detects at their table's floor (2/3 of the lowest detected value) (prenormalized log input is passed through). |
| `effective_library_size.csv` | Counts | Raw tx only. Columns `sample`, `effective_library_size`: the library size used for log2-CPM (size factor x geometric-mean library size of `filtered_data.csv`). Together with `filtered_data.csv` (the filtered raw counts) it is all that is needed to compute voom precision weights. |
| `outlier_filtered_data.csv` | log2 | `log_data` without the features that have an outlying replicate. **This is the final per-dataset feature set**: it is integrated, feature selection picks the grouped features from it, and the explorer tests these values. |
| `scaled_data_paired.csv` / `scaled_data_unpaired.csv` | z-score (unitless) | The integration representation (step 6b). For `unpaired`, columns are sample groups. Only the file matching the `replicate_pairing` setting is produced. |
| `annotation_table.csv` | – | Feature annotations for this dataset (see below). |
| `molecular_network.csv` (mx) | – | The GNPS2 molecular network among this dataset's features (`source`, `target`, `cosine`), from the optional `filtered_pairs.tsv` input: one row per feature pair with both features in `raw_data.csv`, keeping the higher cosine of duplicates. Empty (headers only) without the input. Context for the explorer; never tested. |
| `gene_coordinates.csv` (tx/px) | – | One row per gene of the GFF3 file (rows of type `gff_feature_type`): `feature_id` (prefixed), `gene_id`, `seqid`, `start`, `end` (smallest start and largest end of the gene's rows), `strand` (`.` when its rows disagree), `product` (GFF3 `product` or `product_name`; placeholders such as "hypothetical protein" left empty) and `name` (first name in the annotation table, else `product`). Genes not in the data are included, so neighbourhoods count them. Empty without a GFF3 file. |
| `modelseed_reactions.tsv` (tx/px) / `modelseed_compounds.tsv` (mx) | – | Local copy of the ModelSEED biochemistry database used for ID mapping. This is reference data, not results. Obsolete reactions and compounds are never used (each has a live replacement). |
| `pca_plots/` | – | Produced only if PCA plots were requested separately (not part of the standard notebook): `pca_of_<dataset>_<stage>_by_<variable>.pdf` for the `linked` and `outlier_filtered` stages, plus `pca_grid.pdf`. |

**Tip:** to see how many features each step removed, compare the row counts of `linked_data` → `filtered_data` → `log_data` → `outlier_filtered_data`. The notebook log reports the same counts.

**Note on units:** every dataset's `log_data` is on the log2 scale (tx: log2 counts per million; mx/px: log2 normalized peak height, or peak area for mx everything_bagel), so a difference of 1 is a two-fold change. Absolute levels are comparable within a dataset, not across datasets. Cross-dataset comparison only becomes meaningful after the z-scoring in step 6b. Which steps use the raw, log2 and z-scored forms is listed in [Three forms of the quantitative data](#three-forms-of-the-quantitative-data).

### `annotation_table.csv` columns

- **tx / px**: indexed by the feature ID, the prefixed counts identifier given by `gff_quant_id`. It contains **every column** of every `*_annotation_table.tsv` input file (for example, KEGG KO, EC, Pfam or GO, depending on what was supplied), plus:
  - `modelseed_rxn`: live ModelSEED reaction IDs of the complete EC numbers in the EC column (partial ECs such as `1.1.1.-` are skipped). It feeds the shared ModelSEED layer (Section 5.2) and is not itself an annotation type.
  - If `gff_quant_id` differs from `gff_annot_id`, the annotation ID is kept as a column, mapped to the counts identifier through the GFF3 file. When several annotation IDs belong to one counts identifier (for example the isoforms of a plant gene), their rows are merged, distinct values joined with `;;`.
- **mx**: indexed by `metabolome_id` (the mx feature ID). Its library columns come from the GNPS2 library search of `datasets.mx.method`: FBMN library results (standard) or the Everything Bagel feature library search, whose columns are read under the FBMN names (everything_bagel). The library columns `molecular_formula`, `Compound_Name`, `Smiles`, `INCHI`, `InChiKey`, `superclass`, `class`, `subclass`, `npclassifier_superclass`, `npclassifier_class`, `npclassifier_pathway`, `library_usi` and `display_name` pool every kept hit (see the library filter) (joined with `;;`). Further columns: `mz`, `rt`, `compound_key`, `library_score`, `compound_hit` and `compound_hit_rank` (see the data processing reference), and four that come from the **identifying hit only**: the highest-scoring kept hit with a structure, or a near-tie when that one is in neither database (`compound_hit_rank` > 1; data processing reference, Compound Matching):

  | Column | Content |
  |---|---|
  | `modelseed_id` | ModelSEED compound ID(s) (`cpd#####`) of the identifying hit's structure. |
  | `modelseed_match` | How it was matched: `exact` (full InChIKey), `protonation` (first 25 characters: same skeleton and stereochemistry, other charge state) or `planar` (first 14 characters: same skeleton, any stereoisomer). The strictest tier that matches is used. MS/MS does not resolve stereochemistry, so a planar match lists every stereoisomer in the database (e.g. D- and L-proline). |
  | `kegg_compound` | KEGG compound ID(s) (`C#####`), from the KEGG aliases of the ModelSEED compounds. |
  | `kegg_match` | Match tier of `kegg_compound`, found the same way among the compounds that have a KEGG ID, so it can be looser than `modelseed_match`. |

  The other hits are for display only and never reach a database. Compound names are not matched. Features with no spectral library hit have empty annotation fields.

  With the optional Everything Bagel `formula_consensus.tsv`, two more columns: `predicted_formula` (the consensus formula; empty when there is none) and `formula_source` (`buddy_confidence_score_le_0.01` or `_le_0.05`: BUDDY with an estimated false-discovery rate of at most 1% or 5%; `one_hop_network_consensus`: agreed by network neighbours; `standard_library`: a library match). They describe a feature but are not annotation terms: they are never counted as annotations or tested.

---

## 5. Analysis files: `Dataset_Processing--<D>/Analysis--<A>/`

### 5.1 Integration and feature selection

| File | Rows x columns | Contents |
|---|---|---|
| `integrated_metadata.csv` | samples x metadata | A copy of the link table: one row per `unique_group` sample, with the raw sample name in each dataset (`tx`, `mx_<chrom>_<pol>`, ...) and all metadata columns (for example `group`, `timepoint`). Use it to decode sample and group names, or you can review and make sure the samples from different omics data types were correctly associated with each other. |
| `integrated_data.csv` | features (all datasets) x samples or groups | All `scaled_data` matrices stacked together. Index column: `features`. Missing values are set to 0 (the feature mean, on the z-scale). |
| `integrated_data_selected.csv` | selected features x samples or groups | The subset chosen in step 8. **This matrix is the input to grouping and to the trend values in the heatmaps.** If `block_scale` was on, each dataset's values are multiplied by a constant weight (logged in the notebook as `Block weights applied per dataset`), so they are no longer exact z-scores. Relative patterns within a feature are unchanged. |

Note: `feature_selection.params.max_features` sets how many features are kept (one budget shared by all datasets).

### 5.2 Feature annotation: `feature_annotation_table.csv`

One row per feature in `integrated_data.csv` (all integrated features, not only the selected ones). Columns:

| Column(s) | Meaning |
|---|---|
| `feature_id` | Integrated feature ID (Section 7). |
| `tx_*`, `mx_*`, `px_*` | Every column of that dataset's `annotation_table.csv`, with the dataset name added as a prefix (for example `tx_KEGG_ko`, `tx_modelseed_rxn`, `mx_Compound_Name`, `mx_kegg_compound`). A feature only has values in its own dataset's columns. |
| `kegg_pathway`, `kegg_pathway_name` | **KEGG level 1: pathway maps.** Reference pathway IDs (`path:map#####`) and names, including the broad global/overview maps (`map011xx`/`map012xx`, e.g. `map01100` Metabolic pathways). Organism-, KO- and EC-specific copies (`ko00860`, `ec00860`) are collapsed to `map00860`. All three KEGG levels are assigned the same way: metabolites through `mx_kegg_compound` (the identifying library hit's compound), and transcripts/proteins through **both** their EC numbers and KO accessions (KO is optional). Every data type therefore shares one set of IDs at each level. Partial EC numbers (e.g. `EC:1.1.1.-`) are skipped. |
| `kegg_module`, `kegg_module_name` | **KEGG level 2: modules** (`M#####`, e.g. `M00001` glycolysis, `M00012` glyoxylate cycle). Smaller functional units than pathway maps. Fewer features have a module than a pathway, because many KOs are not part of any module. |
| `kegg_reaction`, `kegg_reaction_name` | **KEGG level 3: reactions** (`R#####`, e.g. `R00200` pyruvate kinase). The most specific level. It directly links an enzyme to the metabolites it acts on, but each reaction has only a few features. |
| `modelseed_reaction`, `modelseed_reaction_name` | **ModelSEED level 1: reactions** (`rxn#####`). Genes/proteins reach them through `*_modelseed_rxn` (their complete EC numbers); metabolites through `mx_modelseed_id` and every live reaction that compound takes part in. |
| `metacyc_pathway`, `metacyc_pathway_name` | **ModelSEED level 2: MetaCyc pathways** (e.g. `PWY-1042` glycolysis IV), the MetaCyc pathways listed on each reaction. MetaCyc pathway classes (e.g. "Degradation") are not pathways and are left out, as are the KEGG maps listed there (they duplicate `kegg_pathway`). |
| `seed_subsystem`, `seed_subsystem_name` | **ModelSEED level 3: SEED subsystems** (e.g. `Glycolysis_and_Gluconeogenesis`), from the reactions' subsystem assignments in ModelSEED. The name adds the subsystem's class (e.g. "Glycolysis and Gluconeogenesis (Carbohydrates > Central carbohydrate metabolism)"). Experimental and clustering-based subsystems are left out: they are not curated biological processes. |

KEGG and ModelSEED are the **two shared layers**: a gene and a metabolite with the same term in one of these columns are linked by known biochemistry. Each level is its own annotation type in enrichment and in the explorer. Other annotation types (GO, InterPro, KOG, chemical classes, …) hold one data type only. Three rules apply to both layers:

- **Currency compounds.** Cofactor/currency compounds (water, ATP, NAD(P)H, CoA, CO₂, H⁺, phosphate, …) are not linked at any level, because they take part in thousands of reactions.
- **Category filter** (`analysis.annotation.exclude_kegg_categories`, KEGG only). KEGG maps of animal physiology, disease and drug categories are removed.
- **Genome support** (`analysis.annotation.require_genome_support`). A term stays only if at least one gene/protein in the full tx/px annotation tables reaches it. This removes terms reached only through metabolites (e.g. bacterial antibiotic biosynthesis in an alga).

`Unassigned` means no annotation was found. The log prints how many features of each data type (and what percentage) received at least one term of each KEGG and ModelSEED level.

### 5.3 Data-driven feature groups

The grouping method is set by `analysis.feature_grouping.method`. Only the parameters under `params` that belong to the chosen method are used. The config lists parameters for every method (for easy access), but the rest are ignored.

| Method | How features are grouped | Group labels |
|---|---|---|
| `hierarchical_clustering` | Agglomerative clustering on pairwise distances (`distance_metric`; `correlation` = 1 − Pearson r), using `linkage_method`. The tree is cut at `height_cutoff`. With correlation distance, a cutoff of 0.5 means that features in the same cluster are, roughly, correlated at r ≳ 0.5 (the exact meaning depends on the linkage method). | `group_<n>` |
| `network_modules` | Builds a network from pairwise Pearson or Spearman correlations (`corr_method`) with r ≥ `corr_cutoff` (\|r\| ≥ `corr_cutoff` when `keep_negative: true`). By default (`corr_mode: full`) edges connect any two features; `corr_mode: bipartite` connects only features from **different** data types. It then drops components of fewer than 3 nodes and finds communities with Louvain or Leiden. Communities larger than 400 nodes are split again. Features with no edge above the cutoff are **not** in any group. | `submodule_<n>` |
| `hdbscan` | Density-based clustering. Features that fit no dense cluster are labeled `noise`. | `group_<n>`, `noise` |
| `nmf` | Non-negative matrix factorization, with the number of components chosen at the elbow of the reconstruction-error curve between `k_min` and `k_max`. Each feature is assigned to its highest-loading component. | `group_<n>` |
| `leiden_knn` | k-nearest-neighbor graph (cosine similarity, `n_neighbors`), then Leiden community detection at the resolution that maximizes modularity. | `group_<n>` |
| `wgcna` | Weighted gene co-expression network analysis: soft-threshold power selection, topological overlap, dendrogram cut and merging of similar modules. Features that fit no module are labeled `grey`. | `module_<n>`, `grey` |

#### `feature_network_node_table.csv` (all methods)

One row per grouped feature (`node_id`). **Note that this file has "network_node" in the name, but it's simply the grouping from any of the above methods**. Columns:

- `group`: the group assignment used downstream. **Group numbers are arbitrary labels.** `group_3` in one analysis has nothing to do with `group_3` in another.
- `datatype_color`, `datatype_shape`: plotting attributes based on data type.
- All `feature_annotation_table.csv` columns, so you can filter groups by annotation directly. For `network_modules`, a feature with several annotations has them joined with `;;`.
- Method-specific extras:
  - `network_modules`: `node_size`, `submodule`, `submodule_color` (colors are assigned at random on each run).
  - `wgcna`: `wgcna_module`, `kIN` (connectivity within its module), and one `kME_*` column per module (correlation of the feature with that module's eigengene; values near ±1 mark hub features).

#### `feature_network_edge_table.csv`

This file is always written, but only the two network methods fill it: the edges their groups were found on.

- `network_modules`: one row per network edge with `source`, `target` and the correlation (`weight`). Use it with the node table in Cytoscape or a similar tool.
- `leiden_knn`: one row per edge of the k-nearest-neighbour graph, with `source`, `target` and the cosine similarity (`weight`).
- All other methods: **empty** (header only). These methods do not produce edges.

#### Files from `network_modules` only

| File | Contents |
|---|---|
| `feature_correlation_table.csv` | All feature pairs that passed the correlation cutoff (positive correlations only, unless `keep_negative: true`): `feature_1`, `feature_2`, `correlation`, sorted by \|correlation\|. In `bipartite` mode, only pairs from different data types are included. |
| `feature_network_graph.graphml` | The whole network with node attributes. Opens in Cytoscape, Gephi, NetworkX or igraph. |
| `submodules/feature_network_graph_submodule<N>.graphml`, `..._nodes.csv`, `..._edges.csv` | One sub-network per community. |
| `submodules/feature_network_graph_submodule<N>_abundance.pdf` | Violin and strip plot of the mean scaled abundance of the community's members in each `group`. |

#### Files from `wgcna` only (`wgcna_results/`)

| File | Contents |
|---|---|
| `soft_threshold_plot.pdf` | Scale-free fit R² and mean connectivity for each candidate power. The chosen power is the smallest one with R² ≥ `r2_threshold`. |
| `dendrogram_modules.pdf` | Feature dendrogram with a color bar showing module membership. |
| `module_eigengenes.csv` | First principal component (eigengene) of each module x sample: the module's typical profile. |
| `module_membership_kme.csv` | Feature x module correlation with each eigengene. |
| `intramodular_connectivity_kin.csv` | Connectivity of each feature within its module. |

### 5.4 Knowledge-driven terms vs data-driven groups (in the explorer bundle)

**Do the features of a pathway (or KO, COG, EC, compound class…) co-vary in the data, and where do they fall among the data-driven groups?** Two tests answer different questions. The **coherence test** asks whether a term's features rise and fall together; it uses the abundances of all of its features, grouped or not, so it does not depend on the grouping method. The **enrichment test** asks whether a term's grouped features are concentrated in one group; it uses only which group each feature joined, so it depends on the grouping. A term can pass either, both, or neither. Counts of each term's features per group add a description without a test. The results are columns of `explorer/terms.parquet` and the table `explorer/term_groups.parquet`; the explorer shows the coherence test on its Knowledge Groups page and the enrichment test and the counts on its Data Groups page.

The terms are the annotation terms after the term filters (`analysis.pathway_enrichment`: KEGG global/overview maps removed with `exclude_global_maps`, terms holding more than `max_term_fraction` of the annotated features of their type removed), with each compound counted once (features with the same `mx_compound_key` are represented by the one with the best library match; ties go to the higher mean abundance).

- **Coherence test.** For every term with at least `min_set_size` features (`explorer.yml`; the terms of the set tests), `coherence` is the mean Pearson correlation between its features' integrated z-scores (`n_scored` features). It is the same measure as a group's coherence.
  - It is tested against random sets with the same number of features of each data type, drawn from the features carrying the same annotation type. Drawing from the same annotation type keeps what such features share in general (e.g. metabolic genes that respond together) from making every pathway look coherent.
  - `coherence_p` = (1 + *r*) / (1 + *n*), where *r* of the `coherence_n_random` random sets are at least as coherent as the term (Phipson & Smyth 2010). 1,000 random sets are drawn first; while fewer than 10 reach the term, ten times as many are drawn, up to 100,000 (sequential Monte Carlo, Besag & Clifford 1991). Terms of one composition share their random sets.
  - `member_set` is the first term (by ID) of the same annotation type scored on exactly the same features, or the term itself; `n_same_members` is how many scored terms share those features. Such terms are one test: `coherence_padj` is Benjamini–Hochberg within each annotation type over the distinct feature sets, and every term of a set carries its set's result.
  - A term **co-varies more than random features** when `coherence_padj` is below the FDR chosen in the explorer.
  - `coherence_random` and `coherence_random_95` are the median and 95th percentile of the random sets, for display.
  - Large terms pass at a much lower coherence than small ones, so the explorer compares annotation types within one size (5 features or fewer, 6–20, more than 20).
  - The correlation is signed: members moving in opposite directions cancel.
- **Enrichment test.** For every term with at least `min_set_size` grouped features (`enrichment_n`, one per compound; HDBSCAN `noise` / WGCNA `grey` is not a group, and ungrouped features are left out): one test of whether they are concentrated in one group, instead of one test per term and group pair.
  - Each group is scored by the probability of at least as many of the term's grouped features in it if they had been dealt at random among the grouped features, separately per data type: a hypergeometric tail per data type, combined by convolution, so a group made mostly of one data type does not attract every term of that type.
  - `enrichment_group` is the group with the smallest score (the term's best group) and `enrichment_k` its grouped features there.
  - `enrichment_p` = (1 + *r*) / (1 + *n*), where *r* of the `enrichment_n_random` random sets of grouped features, with the term's number per data type and drawn from the grouped features carrying the same annotation type, have a best score at least as small (min-p over the groups, Westfall & Young 1993; drawn as for the coherence test). This accounts for picking the best of many groups, for their sizes and for their dependence.
  - `enrichment_set` is the first term (by annotation type, then ID) with exactly the same grouped features, in any annotation type, or the term itself; `enrichment_n_same` is how many terms share them. Such terms are one test. `enrichment_padj` is Benjamini–Hochberg **once across all annotation types** over the distinct grouped feature sets. Correcting per annotation type would give each of about 20 types its own allowance and, with few true hits, let a false call through in about half of the runs.
  - A term is **enriched** in `enrichment_group` when `enrichment_padj` is below the FDR chosen in the explorer. Few or none is usual (see below). An enriched term describes some of the group's members, never the group.
- **Counts per group (descriptive).** `explorer/term_groups.parquet` has one row per term and group holding at least one of its features: `k` (the term's features in the group), `k_<data type>` (the same per data type) and `K` (all of the term's features in the integrated data). HDBSCAN `noise` / WGCNA `grey` is not a group. The explorer lists these on each group's page with the share held there (*k* / *K*) and the other groups holding the rest. They describe some of the group's members, not the group, which is never named after a term. The terms the enrichment test finds concentrated in the group come first, marked. A test for every term and group pair is not run: it would carry a heavy multiple-testing burden and rarely detect anything; the enrichment test asks one question per term instead.

A pathway rarely sits in one data-driven group. Its enzymes and metabolites respond in different directions and at different times, a metabolite takes part in many pathways, and each feature belongs to one group only. Few terms concentrated in one group is therefore expected and does not mean the integration failed.

### 5.5 Grouping structure: `grouping_structure/` (hierarchical clustering, HDBSCAN and WGCNA only)

The grouping method's own structure, saved so that the explorer can draw it faithfully.

| File | Contents |
|---|---|
| `hierarchical_linkage.csv`, `_leaf_ids.csv`, `.json` | scipy linkage matrix (`left, right, distance, size`), the feature for each leaf, and the distance/linkage/cut settings. |
| `hdbscan_condensed_tree.csv`, `_leaf_ids.csv`, `.json` | HDBSCAN condensed tree (`parent, child, lambda_val, child_size`) and the cluster IDs selected as groups (`group_<i+1>` is `selected_clusters[i]`). |
| `wgcna_linkage.csv`, `_leaf_ids.csv`, `.json` | WGCNA's dendrogram (average linkage on 1 − TOM) as a scipy linkage matrix, the feature for each leaf, and the cut height, `min_module_size` and `merge_cut_height`. A module merged from branches that are apart in the tree sits on more than one branch. |

### 5.5b Shared latent factors: `latent_factors/`

Written by the `latent_factors` stage (MOFA+; see the analysis configuration reference). Factors are named `LF1`, `LF2`, ... in order of total variance explained; the sign of a factor is arbitrary and is set so that its largest-|weight| feature loads positively.

| File | Contents |
|---|---|
| `factors.csv` | Factor scores, one row per sample (`sample_id`), one column per factor. |
| `weights_<dataset>.csv` | Feature weights (loadings), one row per feature of that data type. Large positive or negative weights mark the features that follow the factor. |
| `variance_explained.csv` | Per factor: fraction of each data type's variance it explains, `factor_class` (`shared`, or `<dataset>-specific`) and `stability` (median best correlation with the factors of the other restarts; below 0.8 is unstable). |
| `training.json` | Settings, pairing, number of factors, features per data type, total variance explained per data type, ELBO of every restart and the restart kept, or `skipped` with the reason (unpaired run, disabled, fewer than two data types). |
| `model.hdf5` | The fitted MOFA+ model (readable by the MOFA2 R package or `mofax`). |

### 5.6 Explorer bundle: `explorer/`

Precomputed tables for the interactive explorer (`jgi-integrate explore`), written by the last pipeline stage (`build_explorer`). The folder is self-contained: copy it anywhere and open it with `jgi-integrate explore --bundle <folder>`. All tables are parquet files; open them with `pandas.read_parquet`. See `explorer.md` and the explorer's Methods tab for the statistics used.

| File | Contents |
|---|---|
| `manifest.json` | Run identity, grouping method, feature counts (per data type in the raw data, `n_raw_features`; integrated; selected; grouped), the experimental design used (factors, block, reference levels, contrasts, formula, notes such as level combinations that were never sampled), every comparison (with what its effect means) and the ones skipped as not estimable, the model of each data type (limma-trend or voom, block correlation, prior degrees of freedom and whether they are infinite; the explorer warns about a correlation that is not positive or is near 1, and about prior degrees of freedom below 1 or infinite), set-test summary, latent-factor summary (class, stability, variance explained, design R² and strongest association per factor), counting units, the term filters (`term_filters`), the coherence test settings (`term_covariation`: random sets drawn first and at most, the exceedances sought before stopping, the displayed percentile and the smallest term scored), the enrichment test settings (`term_enrichment`: random sets drawn first and at most, the exceedances sought, the fewest grouped features and the number of distinct grouped feature sets tested), annotation types, feature-network summary, context summary (molecular-network edges, features and families; genome genes, linked pairs and window), number of tests, settings, build timings. |
| `samples.parquet`, `sample_metadata.parquet`, `sample_similarity.parquet` | Aligned metadata with sample PCA/UMAP coordinates; per-sample metadata (with the `condition` used for detection rates); sample correlation matrix (clustered order). |
| `features.parquet` | One row per integrated feature (every one is tested; `is_selected` marks those used for grouping): data type, display name, group, noise flag, annotation count, network position (`x`, `y`) and degree, kME (correlation with its group eigengene), mean and SD of log abundance; for metabolites m/z, retention time, library score, compound key, `duplicate_of` (another feature measures the same compound) and `adduct_of`/`adduct_relation` (likely adduct, isotope or in-source fragment of another feature), `formula`/`formula_source` (predicted formula, Everything Bagel) and `mol_family` (molecular family: the connected part of the molecular network among integrated features, `MF1` the largest); for genes and proteins `locus` (`seqid:start–end (strand)`); detection rate and `condition_specific` (detected in most samples of one condition and in none of another). |
| `abundance_z.parquet`, `abundance_log.parquet` | Integrated z-scores (grouping, correlations, profiles; never tested); per-dataset log2 abundance from `outlier_filtered_data.csv` (the data every test uses). See [Three forms of the quantitative data](#three-forms-of-the-quantitative-data). |
| `annotations_long.parquet`, `terms.parquet` | Feature–term pairs (full annotation scope); one row per term with sizes (`n_features`, `n_<data type>`, and `n_dtypes`, the number of data types with members), whether it is tested, its strongest set-test result, its coherence test against random sets (`n_scored`, `coherence`, `coherence_random`, `coherence_random_95`, `coherence_n_random`, `coherence_p`, `coherence_padj`, `member_set`, `n_same_members`), its enrichment test (`enrichment_n`, `enrichment_group`, `enrichment_k`, `enrichment_n_random`, `enrichment_p`, `enrichment_padj`, `enrichment_set`, `enrichment_n_same`; Section 5.4). |
| `groups.parquet`, `group_eigengenes.parquet` | Group summaries (size, data types, coherence, strongest set-test result); eigengene per sample (display). |
| `term_eigengenes.parquet` | Eigengene per sample for every tested term with at least `min_set_size` features (display). |
| `term_groups.parquet` | Every term–group pair with a shared feature (all annotation types): the term's features in the group, per data type and in total, and all of the term's features (counts, no test; Section 5.4). |
| `associations.parquet` | Tests against the experimental design. Features: moderated t (one-df comparisons) or F (several df) per data type. Groups: `fry` (self-contained, directional); terms: `camera` (competitive). The explorer calls them the self-contained and competitive set tests. One test per set and one-df comparison, in one scope: `joint` across data types for a set with features of several data types in a paired run (camera centres and scales each data type's statistics before pooling), otherwise the set's own data type. Columns: `entity_type, entity_id, variable, contrast` (`b vs a` = b minus a, the reference level second), `test, statistic, effect` (log2 fold change, or the mean member log2 fold change for sets), `p, padj, n, unit` (repeated-measures block or sample), `dtype`. `padj` is BH within each comparison and data type for features; within each comparison and annotation type (or the groups) for sets; across factors within each comparison for factors. |
| `feature_edges.parquet` | The feature network: the run's own edges (network methods) or the k-nearest-neighbour correlation edges derived for display (other methods). |
| `context_edges.parquet` | Context links between integrated features, for display (never tested): `source, target, kind`. `kind = molecular`: an edge of the mx molecular network (`molecular_network.csv`), with its `cosine`. `kind = genomic`: two tx/px features within `genomic_window` genes of each other on one sequence (genes outside the data count), with `gene_distance` (genes apart; 0 when a transcript and protein share a gene), `bp_gap` (bases between them) and `same_strand`. |
| `gene_coords.parquet` | Every GFF3 gene of the tx/px datasets: `feature_id, gene_id, seqid, start, end, strand, rank` (position among the sequence's genes), `label` (gene name, else GFF3 product, else ID) and `in_data` (an integrated feature). Draws the genome view. |
| `detection.parquet` | For features not detected in every sample: detection rate per condition. |
| `factors.parquet`, `factor_weights.parquet` | Latent-factor scores per sample; feature weights in long form (`feature_id, dtype, factor, weight, weight_std` (weight divided by the SD of its data type's weights), `rank` (1 = largest absolute weight)). Present when the `latent_factors` stage ran. Factor-vs-design tests are in `associations.parquet` (`entity_type = factor`, tests `GLS t`/`GLS F`, `dtype = joint`). |
| `factor_design.parquet` | Share of each factor's variance explained by the design (`design (all model terms)`), by each model term alone (dropping a factor also drops its interactions: `treatment (with its interactions)`) and by the block beyond the design (OLS, descriptive). |
| `native_structure.json` | Dendrogram or HDBSCAN cluster tree (hierarchical clustering / HDBSCAN only). |

### 5.7 Other figures in the Analysis folder

| File | Contents |
|---|---|
| `TX_data_(raw).pdf`, `MX_data_(raw).pdf` (and `PX_...`) | Histogram of every value in `linked_data` (raw scale, log-scaled y-axis). Use it to check the input for a sensible distribution and for an excess of zeros. |
| `distribution_of_integrated_datasets.pdf` | Overlaid histograms of the scaled values of each dataset. After z-scoring, the datasets should overlap, centered at 0. A dataset that is visibly offset or much wider suggests a processing problem. |
| `Integrated_Data_PCA_(all_features)___<variable>.pdf` | The same PCA for all features in `integrated_data.csv`, before feature selection. |
| `TX_linked_data_PCA___<variable>.pdf`, `MX_...` (and `PX_...`) | PCA of each dataset's `linked_data` (raw values, before filtering and normalization), one file per variable. Use it to spot outlier samples or batch effects in the raw input. |
| `Integrated_Data_PCA___<variable>.pdf` | PCA of `integrated_data_selected.csv` (PC1 against PC2), one file per factor in `user_settings.design` (every metadata variable when no design is given). Points are samples or groups, colored by that variable, with density contours. Clear separation by a treatment variable means the selected features carry a treatment signal. Separation by a technical variable (batch, run order) is a warning sign. |

---

## 6. Configuration files: `configs/`

| File | Contents |
|---|---|
| `..._project_config.yml` | Project name, PI and proposal ID, list of dataset types, input and output paths, the link table location, and the experimental `design`: the factors, interactions, repeated-measures block, reference levels and named contrasts that every test in the explorer uses. |
| `..._data_processing_config.yml` | For each dataset: input folder, `input_state`, ID and annotation column mapping, filtering, normalization, non-detect floor (`imputation`) and outlier-filter settings. A dataset block such as `px:` can be present even if that dataset was not run. `project.dataset_list` says which ones were. |
| `..._analysis_config.yml` | `replicate_pairing`, `feature_grouping`, `feature_selection`, `latent_factors`, `pathway_enrichment` and `annotation`. |

See `project_config_parameters_explained.md`, `data_processing_config_parameters_explained.md` and `analysis_config_parameters_explained.md` for details on each parameter.

### Run record: `Analysis--<A>/run_manifest.json`

Written at the end of every run (CLI or notebook): the command line, git commit of the workflow code (`git_sha`), host, slurm job ID and the time each stage took. The configs saved in `configs/` are the exact text that was hashed when the run started, so edits made to the active config files during a run cannot be saved under the wrong hash.

### Notebook: `notebooks/`

Present only when the run was started from the notebook. `..._notebook.ipynb` is a copy of the notebook as it was saved at the end of the run, including the printed log of every step: features kept and removed at each filter, size-factor ranges, number of groups found, annotation coverage and any warnings. It opens in Jupyter, VS Code or GitHub without the data. If something in the outputs looks surprising, read this log first.

---

## 7. Conventions used across files

**Feature IDs** always start with the dataset prefix:

| Prefix | Example | Origin |
|---|---|---|
| `tx_` | `tx_Os01g0100100` | Gene ID from the first column of `counts.csv`. |
| `px_` | `px_Os01g0100100` | Protein ID from the first column of `peak-height.csv`. |
| `mx_` | `mx_1234` or `mx_1234_hilic_pos` | Feature `row ID` of the peak table (FBMN scan number, or Everything Bagel feature ID). When more than one chromatography or polarity was run, a `_<chromatography>_<polarity>` suffix is added. The same number in two suffixes refers to **different** features. |

**Sample IDs**: columns from `linked_data.csv` onward use the `unique_group` names from the link table (see `integrated_metadata.csv`). In `unpaired` mode, Analysis-level columns are `group` values instead.

---

## 8. Reproducing the results

*Note: this is only used when you have the source code in a container that is running locally*

1. Note the two hashes from the folder names (for example `Dataset_Processing--5d861c04`, `Analysis--e340140e`).
2. Put the original raw inputs and link table back at the paths listed in the project config.
3. Place the `configs/` folder at `output_data/<project_name>/configs/` and run:
   ```bash
   jgi-integrate run --config-dir output_data/<project_name>/configs -d 5d861c04 -a e340140e
   ```
   or, in the notebook, `objs.Project(config_dir="<...>/configs", data_processing_hash="5d861c04", analysis_hash="e340140e")`. This copies the hash-tagged configs back to the active config names. The workflow warns if the recomputed hashes do not match. `jgi-integrate list --results-dir output_data` flags saved configs that do not hash to their run's name.

What may still differ:

- **Code version.** The hashes do not include the workflow code. The commit used is recorded as `git_sha` in `run_manifest.json`. Check out that commit (or use the container image built from it) to rerun the same code.
- **External databases.** ModelSEED (reactions, compounds, SEED subsystems and MetaCyc pathway names, downloaded from the `dev` branch of the ModelSEED database), KEGG (REST API) and the GO ontology are fetched live the first time and then cached. A fresh run without the cache can produce different pathway annotations if those databases have changed.
- **Cached outputs.** With `overwrite=False`, existing files in the hashed folders are reused instead of recomputed. To regenerate a step, delete its output file or run with `overwrite=True`.
- **Network colors** and the numbering of communities or clusters can change between runs. Group membership is what matters.

---

## 9. Interpretation guidance and caveats

- **Groups show co-variation, not causation.** Features in one group change together across samples or conditions. A gene and a metabolite in the same group are candidates for a functional link, not evidence of one.
- **`unpaired` mode has few data points.** It needs at least 4 conditions (a warning is logged below 8). With, for example, 6 conditions, each feature profile has 6 values, so strong correlations can arise by chance. Interpret groups more cautiously than in `paired` mode.
- **Feature selection shapes the grouping.** Only `integrated_data_selected.csv` features are grouped; every integrated feature is tested. A feature absent from the node table may simply not have been selected.
- **The background for the coherence and enrichment tests is the measured, filtered features,** not the genome or metabolome. The coherence test's random sets are drawn from the integrated features carrying the same annotation type, and the enrichment test's from the grouped ones, so their p-values are relative to the features that were measured, passed filtering, and (for enrichment) were grouped.
- **Annotation coverage differs by data type.** Typically far more genes than metabolites have pathway annotations. A group may look like a gene-only cluster simply because its metabolites are unannotated. Check `feature_annotation_table.csv`.
- **Metabolite identities are putative.** A metabolite reaches the shared layers through one identifying library hit (`mx_compound_hit`; usually the best hit, or a near-tie when the best hit is in neither database). `mx_modelseed_match` / `mx_kegg_match` = `planar` means every stereoisomer of the skeleton is linked (MS/MS cannot tell them apart), so a metabolite may sit in pathways of an isomer the organism does not make. A metabolite takes part in every reaction that uses it; hub metabolites such as glutamate therefore link to many reactions and pathways.
- **Non-detects sit at a floor.** For mx and px, a value not detected in a sample was set to 2/3 of the lowest value detected in its table (one table per mx chromatography/polarity), the same in every sample. It carries no information beyond "below detection". A metabolite absent in every replicate of one condition has no spread there, so its test mainly says "absent here, present there", and its fold change is relative to the floor, not a measured abundance. Use `detected_mask.csv` or the explorer's detection-by-condition panel to check whether a pattern rests on real detections.
- **Repeated measures are replicated by units.** When the design has a block (e.g. each culture sampled several times), an effect that differs between cultures, such as the treatment, rests on the number of cultures (3 vs 3), not samples. One within-culture correlation is used for every feature of a data type; for a feature whose cultures differ much more than usual, such comparisons look more significant than they are.
- **Combinations never sampled.** When two factors are not fully crossed (e.g. afternoon samples on days 1–2 only) and the design has no interaction between them, their comparisons rest on the model's prediction for the missing combinations, which assumes the two effects add up. The design notes in the manifest and on the explorer's Methods page name them.
- **Co-variation is not co-regulation.** Features that both respond to the design correlate across samples whether or not they share a regulator or a pathway; groups, latent factors and the co-varying feature ranking all include this shared response.
- **Small counts.** Two or three of a pathway's features in one group can happen by chance; the counts on a group's page describe its members and are not evidence that the group does what the pathway does. Even a term the enrichment test finds concentrated in a group describes some of its members, not the group.

---

## 10. Troubleshooting and FAQs

| Symptom | Likely explanation |
|---|---|
| `feature_network_edge_table.csv` is empty | The grouping method was neither `network_modules` nor `leiden_knn`. The other methods produce no edges. |
| `submodules/` is empty | Same reason. It is filled only by `network_modules`. |
| No `wgcna_results/` folder | The grouping method was not `wgcna`. |
| No `explorer/` folder | The `build_explorer` stage did not finish. Check the end of the run log (or the notebook, for notebook runs) for errors, then run `jgi-integrate build-explorer`. |
| A feature is missing from the node table | It was removed by filtering, not selected in step 8, labeled as noise, or (for `network_modules`) had no edge above the correlation cutoff. Trace it through the per-dataset tables in Section 4. |
| The number of samples is lower than expected | Only samples present in **all** datasets and listed in the link table are kept (step 3). |
| Two `Analysis--*` folders under one processing folder | Two analyses with different settings were run on the same processed data. Compare their `analysis_config.yml` files. |

---

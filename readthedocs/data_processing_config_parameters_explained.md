# Data Processing Configuration Reference

---  

## Overview

This document describes the practical effect of each option in the **data processing** configuration file (`/input_data/config/data_processing.yml`). Each omics dataset (`tx` counts, `mx` peak heights or areas, `px` peak heights) declares whether its input is `raw` or `prenormalized`, then passes through: raw filtering, sample normalization and log transform (with non-detected values of `mx`/`px` set to a floor), and the replicate outlier filter. The features that pass all three are the features of everything downstream: they are integrated, grouped (after feature selection) and tested in the explorer. None of these steps depends on the differences between sample groups, so they do not bias the statistical tests run later on the same data. How the processed data are represented for integration (per-sample or per-condition) is set separately by `analysis.replicate_pairing` in the analysis config. The log2 data from these steps are what every explorer test uses; the integrated z-scores built from them are used for grouping and correlation, never for tests (see [Three forms of the quantitative data](output_files_explained.md#three-forms-of-the-quantitative-data)).

---

## Table of Contents
- [Configuration](#configuration)
- [Dataset Folder](#dataset-folder)
- [Input State](#input-state)
- [Annotation Columns](#annotation-columns)
- [Metabolomics Method](#metabolomics-method)
  - [Everything Bagel blank filter](#metabolomics-blank-filter)
- [Metabolomics Chromatography](#metabolomics-chromatography)
- [Metabolomics Library Filter](#metabolomics-library-filter)
- [Metabolomics Compound Matching](#metabolomics-compound-matching)
- [GFF Identifier Fields](#gff-identifier-fields)
- [Normalization Parameters](#normalization-parameters)
  - [Filtering](#filtering)
  - [Sample normalization, non-detects and log transform](#sample-normalization)
  - [Outlier Filter](#outlier-filter)
- [Example Configuration](#example-configuration)
- [Processing Order and Outputs](#outputs)
- [Removed Keys](#removed-keys)

---

## Configuration <a id="configuration"></a>

The keys sit under `datasets.<dataset_name>` (`tx`, `mx`, `px`); only the datasets in `project.dataset_list` (`project.yml`) are run. The whole file is hashed: any change makes a new `Dataset_Processing--<hash>` folder and keeps earlier results (see [run.md](run.md#configuration-and-run-hashes)). [config_examples/data_processing.yml](../config_examples/data_processing.yml) is a complete example with comments.

Several blocks (`blank_filter`, `library_filter`, `compound_matching`, `imputation`) stop the run when they contain a key they do not know, so a misspelled key is never silently ignored.

---

## Dataset Folder <a id="dataset-folder"></a>

`datasets.<dataset_name>.dataset_dir` (required) is the dataset's subfolder of `project.raw_data_path`: `transcriptomics`, `metabolomics` and `proteomics` in the example config. The folder layout and file names it must hold are in [setup.md](setup.md#input-directory-layout).

---

## Input State <a id="input-state"></a>

`datasets.<dataset_name>.input_state` (default `raw`):

| Value | Meaning |
|-------|---------|
| `raw` | Counts (`tx`), peak heights or areas (`mx`, depending on `datasets.mx.method`) or peak heights (`px`). Values must be non-negative and linear; negative or log-like values stop the run with an error. Non-integer `tx` counts (e.g. expected counts) are accepted with a warning. |
| `prenormalized` | Already normalized and/or transformed. The scale is detected automatically, in this order: already feature-scaled when features are centered with unit variance; log when any value is negative; linear when all values are integers; log when the largest value is at most 40 and the skew below 3; otherwise linear. The report is logged and written to `input_report.json` in the dataset output folder. Raw filters and sample normalization are never applied; a log transform is applied only if the data are detected as linear (`tx`: log2-CPM without re-normalization; `mx`/`px`: log2 with the non-detect floor). |

---

## Annotation Columns <a id="annotation-columns"></a>

`datasets.<dataset_name>.annotation_columns` names the columns that link features to the two shared annotation layers, KEGG and ModelSEED (see `output_files_explained.md`, Section 5.2). Every other column of the annotation files is kept as-is and becomes its own annotation type where it holds shared terms (GO, InterPro, KOG, ...).

| Dataset | Key | Required | Description |
|---------|-----|----------|-------------|
| `tx`, `px` | `ec_number_col` | yes | Column with EC numbers. Only complete EC numbers (`1.1.1.1`, not `1.1.1.-`) are linked, to KEGG and to ModelSEED reactions. |
| `tx`, `px` | `kegg_id_col` | no | Column with KEGG KO accessions (`K#####`), linked to KEGG only. Leave it empty when the files have no KO column (e.g. Phycocosm annotations, which have EC numbers only). Do not point it at KOG IDs (`KOG####`): they are not KEGG accessions. |
| `tx`, `px` | `ec_delimiter`, `kegg_id_delimiter` | no (default `,`) | Separator between several IDs in one cell. `;;` is always split as well. |
| `mx` | `inchikey_col` | yes | Column with InChIKeys in the library-results files. Use `InChIKey` for `method: everything_bagel` (its `INCHIAUX` column is renamed to it). |

A warning is logged when a configured EC or KO column is missing from the annotation files or holds no valid IDs.

---

## Metabolomics Method <a id="metabolomics-method"></a>

`datasets.mx.method` names the workflow that produced the metabolomics results. It is also the folder below `raw_data/metabolomics/` that holds them (see `setup.md`, Metabolomics Input), so one project can keep both and switch by changing this key; each choice gets its own data processing hash.

| Value | Results read | Quantity |
|-------|--------------|----------|
| `standard` (default) | JGI untargeted deliverables: `*_<positive\|negative>_peak-height-filtered-3x-exctrl.csv` (MZmine, already filtered by JGI against extraction controls and to a retention-time window) and GNPS2 FBMN `*library-results.tsv`; optionally the FBMN molecular network (`*_<positive\|negative>_filtered_pairs.tsv`) | peak height |
| `everything_bagel` | GNPS2 Everything Bagel `aligned_features.csv` and `merged_feature_library_search_results.tsv` in each `<chromatography>/<POS\|NEG>/` folder, optionally with `filtered_pairs.tsv` (molecular network) and `formula_consensus.tsv` (predicted formulas); file names may keep the GNPS2 task-ID prefix | peak area |

Everything Bagel reports isotopes as separate features and does not filter against the extraction controls, so the loader keeps only monoisotopic features (`isotope` = `M+0`) and then applies the blank filter below. That gives a feature set comparable to the standard tables. In-source fragments and adducts are kept, as in the standard tables. The quantity (height or area) does not change any later step; normalization and the log transform treat both alike.

### Everything Bagel blank filter <a id="metabolomics-blank-filter"></a>

`datasets.mx.blank_filter` applies to `method: everything_bagel` only. It is the filter JGI applies to the standard tables: a feature is kept when it elutes inside the chromatography's retention-time window **and** its highest value over the samples is more than `min_fold` times its highest value over the extraction controls. Under `method: standard` the block is ignored (logged), because those tables arrive filtered.

| Config key | Default | Description |
|------------|---------|-------------|
| `enabled` | `true` | `false` keeps every monoisotopic feature. |
| `blank_pattern` | `ExCtrl` | Sample columns whose name contains this text (any case) are extraction controls; every other run of the table, including internal-standard runs, counts as a sample. The run stops if no column matches while `min_fold` is set. |
| `min_fold` | `3` | Keep a feature when max(samples) > `min_fold` × max(extraction controls). `null` skips this check. |
| `rt_window` | `HILIC: [0.8, 17.5]`, `C18: [0.5, 10]` | Retention-time window in minutes per chromatography folder (names matched in any case). A configured `rt_window` replaces the defaults. A folder set to `null` keeps all RTs; a folder not listed keeps all RTs with a warning; `rt_window: null` skips all windows. |

```yaml
datasets:
  mx:
    method: everything_bagel
    blank_filter:
      enabled: true
      blank_pattern: ExCtrl
      min_fold: 3
      rt_window:
        HILIC: [0.8, 17.5]
        C18: [0.5, 10]
```

Checked against JGI's filtering summaries of the standard tables, the rule keeps JGI's features exactly or misses a few (at most 1.4% of a table): for those features JGI's sample maximum exceeds every value in the exported table. The C18 window ends at 10 min even for the 20-min C18-Lipid method, as in JGI's filter; widen it in `rt_window` to keep late-eluting lipids. The log reports the feature count after each step.

---

## Metabolomics Chromatography <a id="metabolomics-chromatography"></a>

For `datasets.mx`, `chromatography` accepts one folder name or a list of folder names. `polarity` accepts `POS`, `NEG`, or a list of both. For example:

```yaml
datasets:
  mx:
    chromatography: [HILIC, C18]
    polarity: [POS, NEG]
```

The workflow combines available peak tables across the configured chromatography/polarity combinations. When more than one combination is configured, feature IDs are suffixed with `_<chromatography>_<polarity>` (for example, `mx_123_hilic_neg`), and normalization is performed separately for each combination. Add matching columns to `link_table.csv` using the pattern `mx_<chromatography>_<polarity>`, with lowercase chromatography and `pos`/`neg` polarity suffixes (for example, `mx_hilic_neg` and `mx_c18_pos`). Missing file/link-column combinations are skipped.

---

## Metabolomics Library Filter <a id="metabolomics-library-filter"></a>

`datasets.mx.library_filter` sets which GNPS library hits (standard: `*library-results.tsv`; everything_bagel: `merged_feature_library_search_results.tsv`, whose `cosine` and `matched_peaks` are read as `MQScore` and `SharedPeaks`) are used to annotate metabolite features. With the filter enabled, a hit is kept only if every set threshold is met; features whose hits all fail are unannotated. With `enabled: false`, every library hit is used as an identification.

| Config key | Default | Description |
|------------|---------|-------------|
| `enabled` | `true` | `false` turns the filter off: every hit in the library-results files is treated as a correct identification. Use it when the hits were already curated, or filtered upstream with your own thresholds. |
| `min_cosine` | `0.7` | Minimum `MQScore`, the modified cosine similarity between the measured and the library MS/MS spectrum. `null` skips this threshold. |
| `min_shared_peaks` | `6` | Minimum `SharedPeaks`, the number of matched fragment peaks. Few shared peaks can give a high cosine by chance. `null` skips this threshold. |

```yaml
datasets:
  mx:
    library_filter:
      enabled: true
      min_cosine: 0.7
      min_shared_peaks: 6
```

The defaults are the GNPS library-search defaults. The trade-off is identification confidence against coverage: small metabolites (e.g. choline, adenine, amino acids) often produce only 3–5 fragment peaks, so `min_shared_peaks: 6` removes many of them even when their cosine is high, and with them many links to the KEGG and ModelSEED layers. The log reports how many hits and features each setting keeps. The library-results files must contain the `MQScore` and `SharedPeaks` columns for the thresholds that are applied (all GNPS/GNPS2 outputs contain both); `MQScore` also ranks the hits of a feature. The kept hits of a feature are pooled (unique names, InChIKeys and compound classes joined with `;;`), and each metabolite feature gets these columns in the annotation tables (prefixed `mx_` in `feature_annotation_table.csv`):

| Column | Content |
|--------|---------|
| `mx_mz`, `mx_rt` | Measured m/z and retention time (numeric) from the peak table. |
| `mx_compound_hit`, `mx_compound_hit_rank` | Name and rank of the **identifying hit**: the one kept hit whose structure stands for the feature (see [Compound Matching](#metabolomics-compound-matching)). The rank counts distinct candidate compounds, best first (a library often lists one compound several times, e.g. at several collision energies). Rank 1 is the compound of the highest-scoring kept hit with a structure; a higher rank means a near-tie was used because the best hit's structure is in neither database. |
| `mx_compound_key` | Planar InChIKey (first 14-character block, from `InChIKey-Planar` or the first 14 characters of the InChIKey) of the identifying hit. Empty when the feature is unannotated. Features measured more than once (adducts, isomers, several chromatographies or polarities) share a key, so a compound can be counted once. |
| `mx_library_score` | Highest `MQScore` among the kept hits (numeric; empty when unannotated). |
| `mx_modelseed_id`, `mx_kegg_compound` | ModelSEED (`cpd#####`) and KEGG (`C#####`) compound IDs of the identifying hit's structure. These link the metabolite to the shared KEGG and ModelSEED layers; the other hits never do. |
| `mx_modelseed_match`, `mx_kegg_match` | How each was matched, strictest first: `exact` (full InChIKey), `protonation` (first 25 characters: other charge state) or `planar` (first 14 characters: same skeleton, any stereoisomer, since MS/MS does not resolve stereochemistry). Compound names are never matched. |

---

## Metabolomics Compound Matching <a id="metabolomics-compound-matching"></a>

A feature often has several kept library hits: candidate compounds whose reference spectra resemble the measured one. Only one of them, the **identifying hit**, places the feature in the KEGG and ModelSEED layers, so that each feature stands for one compound. It is normally the highest-scoring hit that has a structure. `datasets.mx.compound_matching` sets when a lower-ranked hit is used instead:

| Config key | Default | Description |
|------------|---------|-------------|
| `fallback_margin` | `0.1` | When the best hit's structure is in neither KEGG nor ModelSEED, the highest-ranked hit whose `MQScore` is at most this much lower and whose structure is in one of them is used. `0` (or `null`) uses the best hit only. |

```yaml
datasets:
  mx:
    compound_matching:
      fallback_margin: 0.1
```

Why: libraries sometimes record one compound under another name or tautomer, whose InChIKey neither database uses (e.g. "6-oxopurine" for hypoxanthine), while a second hit with a nearly equal score is the database form. Score differences this small do not tell the candidates apart, and in a biological sample the compound known to metabolic databases is the more plausible identity. Outside the margin the spectra favour the best hit, so it is kept even if it stays unlinked. The fallback is never used when the best hit is in either database. The identifying hit defines `mx_compound_key` as well as the database IDs, and the log reports how many features use a lower-ranked hit.

---

## GFF Identifier Fields <a id="gff-identifier-fields"></a>

`datasets.<dataset_name>.gff_quant_id`, `gff_annot_id` and `gff_feature_type` apply to `tx` and `px` datasets only.

The first two keys name the attributes in column 9 of the GFF3 file that hold the feature IDs of each input file. They are independent, so the quantitative data and the annotation files can use different identifiers without any pre-processing. `gff_quant_id` also locates each gene on the genome for the explorer's genome context, so set it even when both files use the same identifiers.

| Config key | Type | Default | Description |
|------------|------|---------|-------------|
| `gff_quant_id` | string | first column header of `counts.csv` / `peak-height.csv` | GFF9 attribute whose values appear as the **first column of the quantitative data file** (e.g. `counts.csv`). These values, prefixed `tx_`/`px_`, are the feature IDs of `annotation_table.csv` and of the integrated data. |
| `gff_annot_id` | string | same as `gff_quant_id` | GFF9 attribute whose values appear as the **first column of the annotation files** (e.g. `*_annotation_table.tsv`). When this differs from `gff_quant_id`, the GFF3 is scanned to build a bridge that re-keys each annotation row to the corresponding quant-data identifier before the annotation table is written. |
| `gff_feature_type` | string | blank (keep all rows) | Keep only GFF3 rows whose third column equals this value, so each feature is read once. Use the record type that carries the `gff_quant_id` attribute: usually `CDS` for bacteria, `gene` for algae, `mRNA` for plants. |

**Common examples**

| Scenario | `gff_quant_id` | `gff_annot_id` |
|----------|---------------|----------------|
| Both files use the same locus tag | `locus_tag` | `locus_tag` |
| Counts use `locus_tag`, annotations use `ID` | `locus_tag` | `ID` |
| Counts use `Name`, annotations use `protein_id` | `Name` | `protein_id` |
| Both files use the GFF `ID` attribute | `ID` | `ID` |

When both keys are omitted, `gff_quant_id` is the first column header of the quantitative data file and `gff_annot_id` equals it. When the two differ, the run stops if there is no GFF3 file or its rows lack either attribute.

---

## Normalization Parameters <a id="normalization-parameters"></a>

All normalization sub-sections share the same path pattern: `datasets.<dataset_name>.normalization_parameters.<step>`.

### Filtering <a id="filtering"></a>

Raw filters (raw input only; each can be `null` to skip):

| Config key | Type | Default | Description |
|------------|------|---------|-------------|
| `presence_min_percent` | number 0-100 | `null` | Keep features with a raw value > 0 in at least this percentage of samples. |
| `magnitude_min_mean` | number | `null` | Keep features whose mean raw value across all samples is greater than this value. |

### Sample normalization, non-detects and log transform <a id="sample-normalization"></a>

Applied by the `normalize` stage.

| Config key | Type | Default | Description |
|------------|------|---------|-------------|
| `normalization_method` | string | `auto` | Raw input only. `auto` uses median-of-ratios size factors for `tx` and probabilistic quotient normalization (PQN) for `mx`/`px` (`mx` is normalized separately for each configured chromatography/polarity combination). Other options: `median_of_ratios`, `pqn`, `median`, `tic`, `none`. |
| `imputation` | mapping | see below | `mx`/`px` only. The value given to non-detected values (see below). |
| `recenter_samples` | boolean | `false` | Prenormalized input only; setting it to `true` for raw input stops the run with an error (raw input is already sample-normalized). Shifts each sample so that the medians of its detected values are equal on the log scale, separately for each `mx` chromatography/polarity combination. For prenormalized input, a warning is logged when sample medians differ by more than one log2 unit and recentering is off. |

**Transcriptomics (`tx`).** Raw counts are converted to log2 counts per million as defined by voom (Law et al. 2014):

`log2((count + 0.5) / (N + 1) x 10^6)`

`N` is the effective library size of the sample: its size factor (from `normalization_method`, geometric mean 1) multiplied by the geometric mean of the library sizes (column sums of `filtered_data.csv`). With `median_of_ratios`, `N` is the composition-corrected library size; with `tic`, `N` equals the sample's library size (classic voom); with `none`, `N` is the same for all samples (no normalization). The effective library sizes are written to `effective_library_size.csv`. `tx` zeros need no floor: the voom offset of 0.5 counts gives them a finite log2-CPM.

**Metabolomics and proteomics (`mx`, `px`).** After normalization, a zero means the compound or protein was not detected in that sample (below the detection limit).

- **The floor.** Every non-detected value is set to `fraction` (default 2/3) times the lowest value detected in its quantitative table, on the normalized linear scale. Then all values are log2-transformed.
- **What a table is.** For `mx`, each chromatography/polarity combination is one table with its own detection limit, so it gets its own floor. For `px`, the dataset is one table.
- **No randomness.** The floor is one constant per table: the same in every sample and every feature, so the same input always gives the same values.
- **Dropped features.** Features with no detected value at all are dropped.

**What the floor means for the tests.** A metabolite absent in every replicate of one condition has no spread there, so its test mainly says "absent here, present there", and its fold change is relative to the floor, not a measured abundance. The explorer shows each feature's detection by condition so these cases can be recognized.

| Config key (`imputation.`) | Type | Default | Description |
|------------|------|---------|-------------|
| `method` | string | `min_fraction` | The only method: a fraction of the table's lowest detected value. |
| `fraction` | number in (0, 1] | `2/3` | The fraction of the lowest detected value given to non-detects. Leave blank for the default. |

`detected_mask.csv` records which values were observed (`1`) and which were not detected and set to the floor (`0`). Prenormalized data detected as log or feature-scaled are passed through unchanged.

### Outlier Filter <a id="outlier-filter"></a>

Removes features whose replicates disagree: one replicate departs from the other replicates of its group (the link-table `group` column) by more than chance allows. Such a feature cannot be trusted, so it is removed from everything downstream: the integration, the grouping and the explorer's tests. Applied to the log-scale matrix (also for prenormalized input).

For each feature, each sample's residual from its replicate group's mean, `e_j = x_j - mean(group of j)`, is pooled over all groups. The most outlying replicate is the one with the largest studentized residual

`r_j = e_j / (s * sqrt(1 - 1/m_j))`, with `s² = Σ e² / (n - k)`

(*n* samples, *k* groups, *m_j* replicates in sample *j*'s group). It is tested on Student's *t* with *n* - *k* - 1 degrees of freedom, Bonferroni-corrected for the number of replicates that have a group mate (the outlier test for a linear model, Cook & Weisberg 1982), and the feature is removed when that is significant at `alpha`. With a single group this is Grubbs' test (Grubbs 1969). The threshold adapts to the design, so about `alpha` of the features without an outlying replicate are removed, whatever the number of samples and groups. A group in which no replicate detected the feature is consistently absent and is not judged: its values sit at the detection floor (mx/px) or, for zero counts, a floor set by each sample's library size. A non-detected replicate in a group where the others were detected stays in and counts as a disagreement.

With fewer than 2 residual degrees of freedom (too few replicates) the filter removes nothing and logs a warning. When one sample is the outlying replicate of more than 20% of the removed features (and at least 20 features are removed), a warning names it. That points to a problem with the whole sample (for example a size factor or library size far from its group mates), which shifts every feature in it; fix the sample's normalization or remove it from the link table rather than losing the features.

What it does not remove:

- **Features that are noisy in every replicate alike.** The statistic is a ratio of residuals, so it does not depend on how large the replicate spread is. The tests already weigh each feature by its spread; removing features *because* of their spread would make the tests too optimistic.
- **Real differences between groups.** A difference between groups moves the group means, not the residuals, so the filter cannot remove a feature for it, and a group with a single sample is never judged (it has no replicates to compare with).

Because it reads only the residuals from the group means, the filter is independent of the tests of those means and leaves their false-positive rate unchanged (Bourgon *et al.* 2010). There is no low-variance filter: it would make the tests too optimistic with few replicates, and grouping already uses only the most variable features (`analysis.feature_selection`).

| Config key | Type | Default | Description |
|------------|------|---------|-------------|
| `method` | string | `"none"` | `grubbs` or `none`. |
| `params.alpha` | number 0-1 | `0.01` | Level of the test for one outlying replicate; a feature is removed when it is significant. |

---

## Example Configuration <a id="example-configuration"></a>

A `datasets` block for transcriptomics (`tx`) and proteomics (`px`), which use the same annotation files and formats. `mx` does not use the GFF identifier fields; its keys are in the sections above.

```yaml
datasets:
  tx:
    dataset_dir: transcriptomics
    input_state: raw
    gff_quant_id: locus_tag   # GFF9 attribute matching the first column of counts.csv
    gff_annot_id: locus_tag   # GFF9 attribute matching the first column of annotation files
    gff_feature_type: CDS     # GFF3 record type carrying these attributes
    annotation_columns:
      ec_number_col: EC       # required
      kegg_id_col: KEGG_ko    # optional
    normalization_parameters:
      filtering:
        presence_min_percent: 20
        magnitude_min_mean: 10
      normalization_method: auto
      recenter_samples: false
      outlier_filter:
        method: grubbs
        params:
          alpha: 0.01

  px:
    dataset_dir: proteomics
    input_state: raw
    gff_quant_id: locus_tag   # GFF9 attribute matching the first column of peak-height.csv
    gff_annot_id: protein_id  # GFF9 attribute matching the first column of annotation files
    gff_feature_type: CDS     # GFF3 record type carrying these attributes
    annotation_columns:
      ec_number_col: EC
    normalization_parameters:
      filtering:
        presence_min_percent: 20
        magnitude_min_mean: 1000
      normalization_method: auto
      imputation:
        method: min_fraction
        fraction:              # blank = 2/3
      recenter_samples: false
      outlier_filter:
        method: grubbs
        params:
          alpha: 0.01
```

---

## Processing Order and Outputs <a id="outputs"></a>

| Stage | Output files |
|-------|--------------|
| (setup) Load raw data and annotations | `raw_data.csv`, `annotation_table.csv`, and `molecular_network.csv` (mx) or `gene_coordinates.csv` (tx/px) |
| `link` | `linked_data.csv` |
| `filter` | `input_report.json`, `filtered_data.csv` |
| `normalize` (tx: log2-CPM; mx/px: non-detects at a fraction of the table minimum, then log2) | `normalized_data.csv`, `detected_mask.csv`, `log_data.csv`, `effective_library_size.csv` (raw tx only) |
| `outlier_filter` | `outlier_filtered_data.csv` |
| `scale` | `scaled_data_paired.csv` or `scaled_data_unpaired.csv` |

The stage names also work with `jgi-integrate run --start-at`, `--stop-after` and `--skip` ([run.md](run.md#option-b-the-command-line)). The scaled representation is per-feature z-scores across samples (`paired`) or per-feature z-scored condition medians (`unpaired`, which requires at least 4 conditions and warns below 8), chosen by `analysis.replicate_pairing`. All files are written to `Dataset_Processing--<D>/<dataset_dir>/`; rows are feature IDs, and columns are the linked sample names (`unique_group`), or the `group` labels in `scaled_data_unpaired.csv`. [output_files_explained.md](output_files_explained.md#4-per-dataset-files-dataset_processing--ddataset) describes each file.

---

## Removed Keys <a id="removed-keys"></a>

These keys of earlier versions stop the run with a message saying what replaced them; delete them from the config:

- `normalization_parameters.replicate_handling` (a within-group SD filter; use `outlier_filter`), `devariancing` (a variance filter), `transformation_method` and `pseudocount` (the transform is fixed: voom log2-CPM for counts, log2 with a non-detect floor for mx/px).
- In `imputation` (mx/px), the MinProb keys `q`, `tune_sigma`, `seed` and `method: minprob` (use `fraction`).

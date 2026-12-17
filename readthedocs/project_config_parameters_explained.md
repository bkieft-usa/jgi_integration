# Project Configuration Reference

This document describes the options in the project configuration file (`input_data/config/project.yml`): the datasets and paths of the project (`project`), its name, and the experimental design that every test in the explorer uses (`user_settings`).

`project.yml` is not part of any run hash. Editing the `design` only rebuilds the explorer's tests of a run; it never starts a new Analysis run. Editing the link table or `dataset_list` does not change the hashes either, so outputs that already exist for the same settings are reused: after such a change, re-run with `jgi-integrate run --overwrite` (see [run.md](run.md)).

---

## Table of Contents
- [Project](#project)
- [Project Name](#project-name)
- [Experimental Design](#design)
- [Example Configuration](#example-configuration)

---

## Project <a id="project"></a>

All keys are required.

| Config key | Description |
|------------|-------------|
| `project.dataset_list` | The datasets to run: `tx` (transcriptomics), `mx` (metabolomics), `px` (proteomics). Each needs a block in `data_processing.yml` and a column in the link table. |
| `project.PI_name`, `project.proposal_ID` | The principal investigator and the JGI proposal. They identify the project and are not used in the analysis. |
| `project.results_path` | Folder for all results, normally `/home/jovyan/work/output_data` (the container path of `project_data/output_data`). Results go to `<results_path>/<project_name>/`, and downloaded reference files (KEGG, GO, ModelSEED) to `<results_path>/cache/`. |
| `project.raw_data_path` | Folder holding one subfolder per dataset (its `dataset_dir`), normally `/home/jovyan/work/input_data/raw_data`. See [setup.md](setup.md#input-directory-layout). |
| `project.link_table` | The link table (CSV or TSV) that maps each dataset's raw sample names to shared sample names and holds the sample metadata, normally `/home/jovyan/work/input_data/link_table.csv`. See [setup.md](setup.md#metadata-link-table). |

The paths are paths inside the container, so they work on any computer that runs it.

---

## Project Name <a id="project-name"></a>

| Config key | Type | Description |
|------------|------|-------------|
| `user_settings.project_name` | string | Required. Name of the project's results folder (`<results_path>/<project_name>/`), e.g. `Smith_123456_Rice` (PI, proposal ID and a keyword). |

---

## Experimental Design <a id="design"></a>

`user_settings.design` describes how the samples were produced, so that the explorer tests each feature, Data Group, Knowledge Group and latent factor against the metadata with a model that matches the experiment. It is optional.

| Config key | Type | Default | Description |
|------------|------|---------|-------------|
| `factors` | list of link-table columns | automatic (see below) | Experimental factors, modelled together as fixed effects. Every comparison of one factor is adjusted for the other factors. These columns also colour the PCA plots. |
| `continuous` | list of factors | `[]` | Numeric factors to model as a straight-line trend (one slope) instead of as categories. Numeric columns with 6 or more distinct values are continuous by default. |
| `interactions` | list of factor pairs | `[]` | Pairs of factors whose effects may depend on each other (e.g. a treatment effect that differs between morning and evening). Adds an interaction test and the simple effects of the first factor at each level of the second. |
| `block` | list of link-table columns | `[]` | Repeated measures: samples that share these values come from the same experimental unit (one culture, plant, animal or patient) and are not independent. A list is combined, so `[treatment, replicate]` means "replicate 1 of treatment A" is one unit. Example: 3 cultures per pH, each sampled on 4 days, give 24 samples but only 3 vs 3 independent cultures for the pH comparison; declaring the block makes the test count cultures for it, while day comparisons still use every sample (each culture is compared with itself). The model estimates one correlation between samples of the same unit (consensus over the features of a data type) and uses it in every test. At least 3 units are needed. |
| `reference` | mapping factor → level | first level in sorted order | The level that the other levels of a factor are compared with, e.g. `{treatment: control}`. Every effect is a level minus its reference. |
| `contrasts` | mapping name → expression | `{}` | Named comparisons, in addition to the automatic ones (below). |

**Automatic comparisons.**
- **Direction.** Every pair of levels is written "b vs a", and its effect is b − a on the log2 scale, where a is the earlier level: the reference first, then the others in sorted order. Examples: `pH9 vs pH7` = pH9 − pH7, `PM vs AM`, `2 vs 1` (positive = higher on day 2). The explorer's "Reverse direction" switch shows the other way round.
- **Categorical factors.** An F test across all levels (when there are more than two) and every pair of levels.
- **Continuous factors.** The slope.
- **Interactions.** The interaction test and the simple effects (`pH9 vs pH7 | timeofday=AM`). For two factors with two levels each, the interaction is a difference of differences with the same direction, `(pH9 − pH7 at PM) − (pH9 − pH7 at AM)`: positive when the pH effect is larger at PM.
- **Adjustment.** Each level's value is its estimated marginal mean: the model's prediction for that level, averaged with equal weight over the levels of the other factors. Comparisons are therefore not distorted when some combinations have more samples than others.
- **Combinations never sampled.** When two factors are not fully crossed (e.g. evening samples exist only on days 1–2) and the design has no interaction between them, the model predicts the missing combinations by assuming the two effects add up (the evening–morning difference is the same every day). The day and time-of-day comparisons rest on that assumption. The explorer lists such combinations as design notes; declare the interaction if the assumption is doubtful, and the comparisons that need the missing combinations are then skipped instead.

**Contrast expressions.** Named contrasts keep the direction you write. `factor[level]` is the estimated marginal mean of that level. Combine them with `+`, `-`, `*`, `/` and parentheses; the weights must sum to zero. Add `| factor=level, factor=level` to condition on other factors (the comparison is then made within that level instead of averaged over it). Examples:

```yaml
contrasts:
  pH_effect_AM: "treatment[pH9] - treatment[pH7] | timeofday=AM"
  late_vs_early: "(day[3] + day[4])/2 - (day[1] + day[2])/2"
  pH_x_time: "(treatment[pH9] - treatment[pH7] | timeofday=PM) - (treatment[pH9] - treatment[pH7] | timeofday=AM)"
```

**What the model refuses.** A comparison that the samples cannot estimate (for example an interaction cell that was never sampled) is listed on the explorer's Methods page and skipped, never approximated. A factor that is constant within the levels of another factor (lineage within organism) is not tested next to that factor, because its comparisons would only compare those specific units. To test it, list it in `factors` and put the finer factor in `block` instead:

```yaml
design:
  factors: [lineage]
  block: [organism]
```

**When `design` is absent**, all metadata columns of the link table are used as additive factors, except the dataset and identifier columns, the bookkeeping columns `group`, `replicate` and `unique_group`, columns with the same grouping as an earlier column, and columns that are combinations of other columns. Repeated measures are never assumed: if the same culture, plant or animal was sampled more than once, declare `block` (e.g. `[treatment, replicate]`). The chosen design is shown on the explorer's Methods page.

---

## Example Configuration <a id="example-configuration"></a>

```yaml
user_settings:
  project_name: my_jgi_project
  design:
    factors: [treatment, timeofday, day]
    interactions: [[treatment, timeofday]]
    block: [treatment, replicate]        # each culture was sampled repeatedly
    reference: {treatment: pH7}          # effects are pH9 - pH7 (pH7 also sorts first)
    contrasts:
      pH_effect_AM: "treatment[pH9] - treatment[pH7] | timeofday=AM"
      pH_effect_PM: "treatment[pH9] - treatment[pH7] | timeofday=PM"

project:
  dataset_list:
    - tx
    - mx
  PI_name: Smith
  proposal_ID: 123456
  results_path: /home/jovyan/work/output_data
  raw_data_path: /home/jovyan/work/input_data/raw_data
  link_table: /home/jovyan/work/input_data/link_table.csv
```

---
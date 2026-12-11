# Integration Explorer

The explorer is an interactive web app for one finished run. It is built to answer five questions:

1. How did the experimental design variables, alone and together, affect the features and biological processes? (**Feature-Metadata Associations**)
2. Which features, of the same and of different omics, co-vary across the conditions (data-driven groups)? (**Data-Driven Groupings**, and **Latent Factors** for paired runs)
3. Which features share a pathway, reaction or module, including features of different omics annotated to the same IDs (knowledge-driven groups)? (**Knowledge-Driven Groupings**)
4. Given a bait (a pathway, reaction, module, any other annotation, a data-driven group, or a single feature), which unannotated features co-vary with it? (**Find Co-varying Features**)
5. Do the knowledge-driven groups co-vary in the data, and how do their features spread over the data-driven groups? (**Knowledge-to-Data Comparison**)

Everything is precomputed when the run finishes (`explorer/` folder), so the app responds immediately and never recomputes anything.

Start it from a terminal:

```bash
jgi-integrate explore -d <data hash> -a <analysis hash>   # hashes from `jgi-integrate list`
jgi-integrate explore --bundle <path to explorer/>     # a copied bundle works on its own
```

Or start it from the last cell of `workflow.ipynb` with `start_explorer(project.analysis_dir)`; that cell runs the explorer in the background, and `stop_explorer()` stops it. In the JupyterLab container, either way works without extra options (see [setup.md](setup.md), step 4).

Open `http://localhost:8050`. The sidebar sets the false discovery rate, the minimum group size and whether HDBSCAN noise / WGCNA grey features are shown. The search box in the top bar finds features, groups and terms of any annotation type. Every page has a link you can share: the URL holds the selection (e.g. `/groups?group=group_12`).

## Reading the results

These points apply on every page.

- **Effect = level minus reference, on the log2 scale.** `pH9 vs pH7` is pH9 − pH7: +1 means twice as high at pH9, −1 half as high. The reference is the first level in sorted order (pH7 before pH9, AM before PM, day 1 before day 2) unless `design.reference` in `project.yml` names another. **Reverse direction** shows the same result the other way round.
- **Effects are adjusted for the other factors.** `pH9 vs pH7` is the pH difference averaged over time of day and day, each level weighted equally. An unbalanced design therefore does not distort it.
- **Interaction: does one factor's effect depend on another?**
  - For two factors with two levels each it is a difference of differences, e.g. `(pH9 − pH7 at PM) − (pH9 − pH7 at AM)`. Positive means the pH effect is larger in the afternoon.
  - With more levels it is an F test of any difference. The simple effects (`pH9 vs pH7 | day=3`) show where the difference lies.
- **padj is the Benjamini–Hochberg adjusted p-value.**
  - If you call every result with padj < 0.05 significant, the expected share of false calls among them is 5%. This is the false discovery rate (FDR); set it in the sidebar.
  - The correction is done separately for each comparison and each data type, so the number of metabolites that respond does not move the threshold for transcripts.
- **Significant is not the same as large.** With many samples a small effect can be significant; with few, a large one may not be. Read padj and the effect together, as the volcano plot shows them.
- **Groups and terms ask different questions.**
  - fry, for data-driven groups: does the group as a whole move up or down?
  - camera, for terms such as pathways, KOs and compound classes: do the term's features move more than the other features of their data type? "Up" means up relative to a typical feature. If most genes rise a little, a pathway whose genes rise a little is not called.
- **"joint"** means a set with features of several data types was tested on all its features together (paired runs). Each set is tested once, in one scope.
- **A pathway rarely sits in one data-driven group, and that is expected.**
  - Its enzymes and metabolites can respond in different directions and at different times, a metabolite belongs to many pathways, and each feature joins one group only.
  - Knowledge-to-Data Comparison therefore asks whether a term's features co-vary more than random features of the same kind, and whether the groups keep them closer together than random features. Few terms concentrated in one group does not mean the integration failed.
  - Groups are never named after a pathway. The terms over-represented in a group (its page) describe some of its members; a term and a group that share two or three features are weak evidence even when significant.
- **Repeated measures.** When the design has a block (e.g. each culture sampled several times), an effect that differs between cultures, such as the treatment, is replicated by cultures, not by samples. Six cultures give 3 vs 3 however often each was sampled. Associations says so for each comparison.
- **Non-detected metabolites.**
  - A metabolite not detected in a sample is set to 2/3 of the lowest value detected in its table (one table per chromatography and polarity).
  - A metabolite absent in one condition and present in another therefore shows a large effect and a small p-value. These mean "absent here, present there", not a measured fold change.
  - Check the feature's "Detection by condition" panel.
- **Some pages run no test.** Find Co-varying Features, Knowledge-to-Data Comparison, eigengene profiles, networks and the sample map are descriptive: they suggest hypotheses and do not test them.

## Pages

| Page | Question it answers |
|---|---|
| **Overview** | How do the samples relate, and what was annotated? Links each of the five questions to its page. |
| **Feature-Metadata Associations** | Q1: which features, groups, terms and latent factors respond to each design comparison? |
| **Features** | What is known about one feature, and how does it respond? |
| **Data-Driven Groupings** | Q2: which features co-vary across the samples? |
| **Knowledge-Driven Groupings** | Q3: what do the features of one pathway, module, reaction or compound class do? |
| **Knowledge-to-Data Comparison** | Q5: do the terms co-vary in the data, and how do their features spread over the data-driven groups? |
| **Latent Factors** | Q2 for paired runs: which processes move together across omics, and which are specific to one? |
| **Find Co-varying Features** | Q4: which features, especially unannotated ones, follow a bait? |
| **Methods** | Every statistic in plain language, with a methods paragraph for this run. |

### Overview
- The design formula and any design warnings appear at the top.
- A sample map (PCA/UMAP) and a correlation heatmap of the integrated data.
- One row per annotation type gives descriptive counts: annotated features, terms, terms shared across data types, terms scored for coherence, and the percentage of those that co-vary more than random features (about 5% would by chance). Click an annotation type to see which groups its features fall in, and its terms.

### Feature-Metadata Associations
- **Controls.**
  - What to test: features, data-driven groups, terms or (when the run has them) latent factors.
  - A design variable, and one of its comparisons: all levels (F test), two levels, a slope, an interaction, a simple effect (two levels within one level of another factor), or a named contrast.
  - **Reverse direction** flips a two-level comparison.
- **Header and notes.**
  - The header shows each data type's model (formula, method, block correlation) and the design warnings.
  - Notes under the plot say what the effect is. For effects between cultures (or other blocks), they also say how many units are compared.
- **What each test shows.**
  - Features: a volcano plot, or ranked F statistics for an F test.
  - Groups and terms: one set test per set, for one-degree-of-freedom comparisons. The data-type selector filters by scope, and "Only sets spanning data types" keeps sets with features of several data types.
  - Latent factors: tests of the factor scores.
- **Opening a result.** Click any result to open it. An interaction or simple effect opens with its profile split by the second factor.

### Features
- A searchable, sortable table of every integrated feature with its test results (CSV download). It also shows detection rate and:
  - for metabolites: m/z, retention time, compound key (the identifying library hit), predicted formula and molecular family;
  - for genes and proteins: the locus.

  Features not selected for grouping have no group or network position.
- One feature shows:
  - the library hit that identifies it (with a note when a near-tie was used because the best hit is in neither KEGG nor ModelSEED);
  - its annotations and group;
  - abundance by a metadata variable (optionally split by a second);
  - the result of every comparison, and detection by condition (when not detected everywhere);
  - network neighbours and latent-factor weights.
- Flags:
  - "same compound as": features that measure one compound;
  - "likely adduct/isotope of": co-eluting features at an adduct or isotope mass difference that correlate strongly.
- A **Context** card (below) and **Use this feature as bait**.

### Data-Driven Groupings
- **The network.**
  - For `network_modules` and `leiden_knn` it is the network the groups were found on.
  - For the other methods it is a derived nearest-neighbour correlation network, drawn one cluster per group.
  - Hierarchical clustering, HDBSCAN and WGCNA also show their clustering tree. A WGCNA module merged from distant branches appears on each branch, and grey (unassigned) features are left out of the drawing.
- **Large networks.** Above 20,000 edges, each feature's strongest edges are drawn first. Positions, degrees, neighbours and every statistic use all edges, and the caption says how many are drawn.
- **Display.** Colour by group, data type or annotation status, and highlight terms or features. "Only groups spanning data types" filters the table and the group picker.
- **A selected group shows:**
  - its eigengene profile (display only) with its fry results;
  - its members' annotations, and a table of the terms over-represented among them (stratified hypergeometric test). Few or none is usual, and the terms describe some members, not the group: groups are never named after a term;
  - its members, its within-group network and the group size distribution;
  - **Use this grouping as bait**.

### Knowledge-Driven Groupings
- Type a pathway, module, reaction, KO, EC, COG or compound class to see:
  - its coherence (mean correlation between its features) beside random sets of features of the same data types and annotation type;
  - how its features divide among groups, and how many groups random features would span;
  - its eigengene profile (display only) with camera results for every comparison;
  - every feature carrying it, and summary statistics.
- **Use this grouping as bait**.
- "Browse by annotation type" lists the terms of one type, with coherence and spread. "Shared across data types" lists terms with features of more than one data type (e.g. a KEGG reaction with genes and metabolites). "Only terms spanning data types" limits the search to those.

### Knowledge-to-Data Comparison
- **By annotation type.** The share of scored terms whose features co-vary more than random features, against the 5% expected by chance. Click a bar to list that type's terms.
- **(a) Coherence.** For the most coherent terms of the type: each term's coherence (dot) beside the range of random sets of the same composition (grey bar, median to 95th percentile).
- **(b) Spread.** Each term's groups spanned against the groups random features would span. Points below the diagonal: the grouping kept the term's features closer together than chance.
- **Table.** Every scored term with its coherence, random range, groups spanned and largest share in one group. Click a term or group to open it.
- "Only terms spanning data types" keeps the terms with features of more than one data type.
- Nothing on this page is a test.

### Latent Factors
- For paired runs with the `latent_factors` stage (MOFA+): the variance each factor explains in each data type, its class (shared, `tx-specific`, ...) and its stability across restarts.
- Open a factor to see:
  - its scores by any metadata variable;
  - the share of its variance the design explains, and its tests against every comparison;
  - the features with the largest weights;
  - the terms that load on it (camera on the weights) and the data-driven groups that line up with it (correlation r, descriptive).
- Without the stage, or for unpaired runs, the page says why.

### Find Co-varying Features
- **Ranking.** Pick a bait: a term, a data-driven group or one feature. Every integrated feature is ranked by its Pearson correlation r with the bait's profile; for a term or group, that is the eigengene of its members. A switch ranks by |r| instead, which includes anti-correlated features.
- **Filters.** Show unannotated features (the default), features outside the bait, or all features; filter by data type.
- **Yardstick for a term or group.**
  - The median correlation of each member with the eigengene of the other members: the bar a candidate must reach to look like a member.
  - The AUROC of these held-out members against every other feature. Below 0.6 is flagged: the members barely co-vary, so their candidates are unreliable.
- **Plot.** The bait is plotted with its top 5 candidates. Tick **add to plot** to draw others (up to 20).
- **Context columns**, when the run has context: **bait links**, **annotated context**, and **context** (view network / view locus).
- Nothing on this page is a test.

### Methods
- Every statistic in plain language with references.
- A methods paragraph for this run with its numbers filled in, ready to adapt for a publication.
- Design notes, and comparisons the samples cannot estimate, listed as warnings.

### Context

Two optional inputs describe where a feature sits, which helps to interpret an unannotated one. Neither is a test, neither counts as an annotation, and neither changes a group or a ranking.

- **Molecular network** (metabolites; GNPS2 `filtered_pairs.tsv`, see [setup.md](setup.md#molecular-network-and-predicted-formulas)).
  - Two features are linked when their MS/MS spectra are similar (modified cosine), so they likely share a structure. A molecular family is a connected part of this network among the integrated features.
  - "View network" draws the family:
    - node labels give the ID and the name (or predicted formula);
    - unannotated features are hollow;
    - the opened feature and the highlighted ones (bait or group members) have a ring;
    - line width follows the cosine.

    Families larger than 150 features draw the part closest to the opened feature. Click a node to open its feature.
  - The table lists each family member with its m/z difference from the opened feature, its cosine when directly linked, its group, whether it is annotated, and r.
- **Genome neighbourhood** (genes and proteins; the GFF3 file, see [setup.md](setup.md#gff3-file)).
  - "View locus" draws `genomic_window` genes on each side of the gene along its sequence, as arrows in the direction of their strand. Each gene is labelled with its name: from the annotation table, else the GFF3 product, else the ID.
  - Colours:
    - the opened gene has a ring;
    - highlighted genes and the other genes of the data have their own colours;
    - genes not in the data are grey;
    - unannotated genes of the data are hollow.

    Hover a gene for its details.
  - Neighbouring genes in bacteria often form operons and work in one process.
  - A table lists the window's genes:
    - how many genes away from the opened one, gene ID, name and strand;
    - coordinates;
    - whether it is in the data and annotated;
    - group and r.

The sidebar's "This run" section lists the samples, groups and annotation types; click a line to expand it.

Each tab remembers its selections while the browser tab stays open: dropdowns, switches, and the selected group, term or feature. You can move between tabs and come back to the same view.
- Find Co-varying Features keeps its selections in the page address, so a bait sent by a **Use this … as bait** button always replaces the one shown before.
- **Reset tab** (top right of each tab) restores that tab's default view.
- Search dropdowns open with a scrollable list (most common items first); type to search everything.
- Wherever a group or term is named, its features per data type follow the name, e.g. `submodule_4 (291 tx · 109 mx)`; a single data type reads `(41 tx)`.

## Statistics

The Methods tab describes every test in full, with references. Here each method is listed under the question it answers, with what to watch for.

**What is tested.** Three forms of the data are used, and each plot says which one it shows.

| Form | What it is | Used for |
|---|---|---|
| **Per-sample log2 abundance** (`outlier_filtered_data.csv`) | tx log2 counts per million; mx/px log2 peak height, or peak area for mx everything_bagel. Non-detects are set to 2/3 of their table's lowest detected value. | **Every test**, so effects are log2 fold changes. |
| **Integrated z-scores** | Each feature centred and scaled to SD 1, so all data types share one scale. | Grouping, the network, eigengenes, profile plots, the co-varying feature ranking and the sample map. Never tested. |
| **Raw values** | The values as measured. | The filters, normalization, detection rates and voom precision weights only. |

See [output_files_explained.md](output_files_explained.md#three-forms-of-the-quantitative-data) for the full table.

### Q1. Which features, groups and terms respond to the design?

*In short:* one linear model per data type, the way limma does it; each comparison is a difference of model means; groups and terms are tested as gene sets on the same model.

- **Features.**
  - The model is `user_settings.design` in `project.yml` (see [project_config_parameters_explained.md](project_config_parameters_explained.md#design)), fitted to the per-sample log2 data. Feature variances are moderated by empirical Bayes: each feature borrows strength from all the others.
  - Log-scale data use an abundance-dependent prior (limma-trend). Raw RNA-seq counts get voom precision weights.
  - Each comparison is a contrast of estimated marginal means, so it is adjusted for the other factors.
  - Tests:
    - one-degree-of-freedom comparisons (two levels, slopes, simple effects, named contrasts): moderated t;
    - several degrees of freedom (all levels, larger interactions): moderated F.
- **Groups and terms.** The same models and comparisons give one set test per set (Wu & Smyth 2012), for one-degree-of-freedom comparisons only.
  - **fry** for data-driven groups is self-contained: does the group as a whole move?
  - **camera** for terms is competitive: do the term's features move more than the other features? It allows a small preset correlation between members (0.01, as in limma), since estimating it per term is very conservative. A self-contained test would call nearly every term whenever the design shifts most features.
  - A set with features of several data types is tested jointly in a paired run. camera then compares it with the other features of its own data types: each data type's statistics are centred and scaled before they are pooled. A shift of a whole data type (e.g. most metabolites higher at one pH) therefore does not make metabolite-rich terms look significant.
  - The eigengene (first principal component of the members' z-scores) is only drawn, never tested.
- **Watch for:**
  - **Repeated measures.**
    - One within-unit correlation (duplicateCorrelation) is estimated for all features of a data type. It is right on average.
    - For a feature whose cultures differ much more than usual, comparisons between cultures (e.g. the treatment, when the culture is the unit) look more significant than they are.
    - Read such a result as "3 vs 3 cultures" and check the feature's profile.
  - **Combinations never sampled.**
    - When two factors are not fully crossed (e.g. PM sampled on days 1–2 only) and the design has no interaction between them, their comparisons use the model's prediction for the missing combinations. That prediction assumes the two factors' effects add up.
    - The design notes name these combinations.
  - **Non-detects.**
    - A condition where every replicate sits at the detection floor has no spread there.
    - The p-value of an on/off metabolite mainly says "absent here, present there", and its fold change is relative to the floor.

### Q2. Which features co-vary? (data-driven groups and latent factors)

*In short:* groups and factors are found without the sample labels. They are then related to the design, and described with the terms that load on them.

- **Groups.** The grouping method of the run finds groups on the integrated z-scores; this is not a test.
  - Features in a group co-vary across all samples, and that includes a shared response to the design. Two genes that both rise with pH join one group whether or not they share a regulator.
  - Co-variation suggests co-regulation; it does not show it.
- **Latent factors** (MOFA+, Argelaguet et al. 2020; the `latent_factors` stage, see [analysis_config_parameters_explained.md](analysis_config_parameters_explained.md#shared-latent-factors)).
  - **Scores vs the design.** Each factor's scores are tested against the design with one generalized least squares fit per factor (its own within-block correlation), using ordinary t/F tests with between-within degrees of freedom (Schluchter & Elashoff 1990). When the block is, for example, the organism and the factor is lineage, the test counts organisms, not samples.
  - **Design share.** The share of each factor's variance explained by the design is descriptive. Each term's unique share is computed by dropping that term together with the interactions that contain it.
  - **Terms.** camera on the factor's weights: do a term's features have larger (Up) or smaller (Down) weights than other features?
    - A factor is interpreted only in the data types where it is active: R² ≥ `shared_min_r2`, or, if it reaches that in none, the data type where it explains most.
    - A term spanning those data types is tested jointly, with each data type's weights centred and scaled first.
  - **Data-driven groups** are described, not tested: the correlation r of the group's eigengene with the factor scores, and the members' mean standardized weight. Groups and factors are both built from the same co-variation, so a p-value would be circular.

### Q3. What do the features of a pathway, module or reaction do?

*In short:* each term's response to the design is its camera test (Q1). The term page adds its coherence and how its features divide among groups (Q5) and an eigengene profile; none of these is a test.

### Q4. Which features follow a bait?

*In short:* a ranking, not a test.

- Every integrated feature is ranked by its Pearson correlation with the bait's profile (the integrated z-scores). Molecular-network and genome neighbours are shown beside it as context; they are not combined with the correlation.
- Guilt by association often fails: in gene networks, what a set shares usually rests on a few strong links, not on co-variation of all its members (Gillis & Pavlidis 2012). That is why each term or group bait gets a yardstick, the leave-one-out score of its own members (Pages, above).
- If the bait's own members are not recovered (AUROC below 0.6), its candidates mean little.

### Q5. Do the terms co-vary in the data, and how do they spread over the groups?

*In short:* two descriptive comparisons with random features of the same kind, and no test. A separate exact test lists the terms over-represented in each group on that group's page.

- **Coherence.** For each term with at least `min_set_size` features (one per compound), the mean Pearson correlation between its features' integrated z-scores. This is the same measure as a data-driven group's coherence.
- **Against random features.**
  - The term is compared with 1,000 random sets that have the same number of features of each data type, drawn from the features with the same annotation type (for a KEGG pathway, features with any KEGG pathway).
  - Drawing from the same annotation type matters. Metabolic genes, for example, often respond together; random features of any kind would make every metabolic pathway look coherent.
  - A term **co-varies more than random features** when its coherence is above 95% of the random sets.
- **How to read it.**
  - About 5% of terms pass by chance alone. Read the share of terms that pass in each annotation type against that 5%, and treat a single term near the edge with care.
  - Small terms have a wide random range, so they need a high coherence to pass.
  - The correlation is signed: members that move in opposite directions cancel. A term split into two opposite camps can score low although it responds; its camera result and profile show that.
- **Spread over data-driven groups.**
  - For each term with at least two grouped features: the groups they span and the largest share in one group.
  - Beside them, the median number of groups that 1,000 random sets of grouped features of the same data types and annotation type would span.
  - Fewer groups than random features means the grouping kept the term's features together, even when no single group holds most of them.
- **Why a pathway rarely sits in one group.** Enzymes and metabolites of one pathway respond in different directions and at different times, a metabolite takes part in many pathways, and each feature belongs to one group only. Guilt by association is the exception rather than the rule in gene networks (Gillis & Pavlidis 2012). Coherence and spread show the agreement that does exist.
- **Terms over-represented in a group** (each group's page). This is a one-sided hypergeometric test, stratified by data type. The background is the grouped features annotated with that type, so a group made mostly of one omic does not look enriched for terms of that omic.
  - Benjamini–Hochberg runs over every term × group pair that could share a feature, not only the pairs that do; pairs that share none count as p = 1. The number of pairs in each family is recorded in the manifest (`enrichment_family`).
  - Hits are few and mostly tight units such as protein complexes. They describe some of a group's members; a group is never named after them.

### Counting and correction

- **Counting units.** Features that measure one compound (same compound key, e.g. the same metabolite in two chromatographies) count once in every test that counts features (set tests, enrichment) and in a term bait's profile. Co-eluting metabolite features at an adduct or isotope mass difference that correlate strongly are flagged.
- **Benjamini–Hochberg families.** Adding comparisons does not change the correction for any single comparison.

  | Test | Corrected within |
  |---|---|
  | Feature tests | each comparison and data type |
  | Set tests | each comparison and annotation type (or the groups), over every scope |
  | Enrichment | each annotation type, over every term × group pair that could share a feature |
  | Latent-factor tests | across factors, within each comparison |
  | camera on factor weights | each factor and annotation type |

## Settings (`explorer.yml`, optional)

These settings are not part of the run hash. Pass the file with `--explorer-config` to `run`, `build-explorer` or `explore`. See `config_examples/explorer.yml`.

| Key | Default | Meaning |
|---|---|---|
| `min_set_size` | 3 | Smallest term or group that gets a set test (fry, camera): features in its data type, or in all data types together for a set tested jointly. |
| `fdr` | 0.05 | Default FDR in the app (can be changed in the sidebar). |
| `network_k` | 5 | Neighbours per feature in the derived network (methods without edges). |
| `adduct_rt_tol` | 0.1 | Co-elution window for adduct/isotope flags, in minutes. |
| `adduct_ppm` | 10 | m/z tolerance for adduct/isotope flags, in ppm. |
| `adduct_min_r` | 0.9 | Minimum correlation across samples for adduct/isotope flags. |
| `condition_specific_rate` | 0.8 | A feature is condition-specific when detected in at least this share of one condition's samples and in none of another's. |
| `genomic_window` | 10 | Genes either side of a gene (tx/px) that count as its genome neighbours (context only), and the width of the locus view. Every GFF gene counts, measured or not. |
| `seed` | 0 | Random seed for layouts, embeddings, the random feature sets of the coherence and spread comparisons, and the sample of members used by the co-varying-features yardstick of large terms. |

Settings that live elsewhere:
- **The latent factors** (number of factors, restarts, features per data type) are `analysis.latent_factors` in `analysis.yml` (see [analysis_config_parameters_explained.md](analysis_config_parameters_explained.md#shared-latent-factors)); the explorer reads the stage's results and tests them against the design.
- **The experimental design** (factors, continuous factors, interactions, block, reference levels, named contrasts) is `user_settings.design` in `project.yml`. Without it, the link-table columns are used as additive factors (see [project_config_parameters_explained.md](project_config_parameters_explained.md#design)). Editing it rebuilds only the bundle.
- **Term filters** come from `analysis.pathway_enrichment` in `analysis.yml` and apply to every term test (set tests, enrichment, camera on factor weights): `min_features_per_pathway` (smallest term, default 2), `min_features_per_group` (smallest group, default 2), `exclude_global_maps` (default true) and `max_term_fraction` (largest term as a share of annotated features, default 0.25).

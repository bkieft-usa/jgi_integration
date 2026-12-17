# Integration Explorer

The explorer is an interactive web app for one finished run. It is built to answer five questions:

1. How did the experimental design variables, alone and together, affect the features and biological processes? (**Experimental Design Significance**)
2. Which features, of the same and of different omic layers, co-vary across the conditions (Data Groups)? (**Data Groups**, and **Latent Factors** for paired runs)
3. Which features share a pathway, reaction, or module, including features of different omic layers annotated to the same IDs (Knowledge Groups)? (**Knowledge Groups**)
4. Given a bait (a Knowledge Group such as a pathway, reaction, or module; a Data Group; or a single feature), which unannotated features co-vary with it? (**Discover Relationships**)
5. Do the Knowledge Groups co-vary in the data, and are their grouped features concentrated in one Data Group? (**Knowledge Groups** for the coherence test, **Data Groups** for the enrichment test)

Everything except the Discover Relationships ranking is precomputed when the run finishes (`explorer/` folder), so the app responds immediately; that ranking is computed on request from the precomputed data.

Start it from a terminal:

```bash
jgi-integrate explore -d <data hash> -a <analysis hash>   # hashes from `jgi-integrate list`
jgi-integrate explore --bundle <path to explorer/>     # a copied bundle works on its own
```

Or start it from the last cell of `workflow.ipynb` with `start_explorer(project.analysis_dir)`; that cell runs the explorer in the background, and `stop_explorer()` stops it. In the JupyterLab container, either way works without extra options (see [run.md](run.md#explore-the-results)).

Open `http://localhost:8050`. The sidebar sets the false discovery rate (0.001, 0.01, 0.05, 0.1, or 0.25) and whether noise / unassigned features (HDBSCAN noise, WGCNA grey) are shown. The search box in the top bar finds features, Data Groups, and Knowledge Groups of any annotation type. Every page has a link you can share: the URL holds the selection (e.g. `/groups?group=group_12`). Every table has a **Download CSV** button.

## Reading the results

These points apply on every page.

- **Effect = level minus reference, on the log2 scale.** `pH9 vs pH7` is pH9 − pH7: +1 means twice as high at pH9, −1 half as high. The reference is the first level in sorted order (pH7 before pH9, AM before PM, day 1 before day 2) unless `design.reference` in `project.yml` names another. A pair without the reference is the later level minus the earlier one (`day3 vs day2`). **Reverse direction** shows the same result the other way round.
- **Effects are adjusted for the other factors.** `pH9 vs pH7` is the pH difference averaged over time of day and day, each level weighted equally. An unbalanced design therefore does not distort it.
- **Interaction: does one factor's effect depend on another?**
  - For two factors with two levels each it is a difference of differences, e.g. `(pH9 − pH7 at PM) − (pH9 − pH7 at AM)`. Positive means the pH effect is larger in the afternoon.
  - With more levels it is an F test of any difference. The simple effects (`pH9 vs pH7 | day=3`) show where the difference lies.
- **padj is the Benjamini–Hochberg adjusted p-value.**
  - If you call every result with padj < 0.05 significant, the expected share of false calls among them is 5%. This is the false discovery rate (FDR); set it in the sidebar.
  - The correction is done separately for each comparison and each data type (for set tests, each annotation type; see [Counting and correction](#counting-and-correction)), so the number of metabolites that respond does not move the threshold for transcripts.
- **Significant is not the same as large.** With many samples a small effect can be significant; with few, a large one may not be. Read padj and the effect together, as the volcano plot shows them.
- **Data Groups and Knowledge Groups ask different questions.**
  - The self-contained set test, for Data Groups: does the Data Group as a whole move up or down?
  - The competitive set test, for Knowledge Groups such as pathways, KOs, and compound classes: do the Knowledge Group's features move more than the other features of their data type? "Up" means up relative to a typical feature. If most genes rise a little, a pathway whose genes rise a little is not called.
- **"joint"** means a set with features of several data types was tested on all its features together (paired runs). Each set is tested once, in one scope.
- **A pathway rarely sits in one Data Group, and that is expected.**
  - Its enzymes and metabolites can respond in different directions and at different times, a metabolite belongs to many pathways, and each feature joins one Data Group only.
  - The Knowledge Groups tab therefore tests whether a Knowledge Group's features co-vary more than random features of the same kind (the coherence test), which does not depend on the grouping method. The Data Groups tab tests separately whether its grouped features are concentrated in one Data Group (the enrichment test). Few Knowledge Groups concentrated in one Data Group does not mean the integration failed.
  - Data Groups are never named after a pathway. The Knowledge Groups counted on a Data Group's page describe some of its members, not the Data Group.
- **Repeated measures.** When the design has a block (e.g. each culture sampled several times), an effect that differs between cultures, such as the treatment, is replicated by cultures, not by samples. Six cultures give 3 vs 3 however often each was sampled. The Experimental Design Significance tab warns when the correlation between a culture's samples looks wrong (see below).
- **Non-detected metabolites.**
  - A metabolite or protein not detected in a sample is set to a fraction (default 2/3) of the lowest value detected in its table (one table per mx chromatography and polarity).
  - A metabolite absent in one condition and present in another therefore shows a large effect and a small p-value. These mean "absent here, present there", not a measured fold change.
  - Check the feature's "Detection by condition" panel.
- **Some pages run no test.** Discover Relationships, eigengene profiles, networks, and the sample map are descriptive: they suggest hypotheses and do not test them.

## Pages

| Page | Question it answers | Subtabs |
|---|---|---|
| **Overview** | How do the samples relate, and what was annotated? Links each of the five questions to its page. | |
| **Experimental Design Significance** | Q1: which features, Data Groups, Knowledge Groups, and latent factors respond to each design comparison? | |
| **Features** | What is known about one feature, and how does it respond? | Feature List, Feature Highlight |
| **Data Groups** | Q2: which features co-vary across the samples? Q5: which Knowledge Groups have their grouped features concentrated in one Data Group (enrichment test)? | Groups Visualization, Group Table, Group Highlight, Enrichment Leaderboard |
| **Knowledge Groups** | Q3: what do the features of one pathway, module, reaction, or compound class do? Q5: which Knowledge Groups' features move together (coherence test)? | Group Table, Group Highlight, Coherence Leaderboard |
| **Latent Factors** | Q2 for paired runs: which processes move together across omic layers, and which are specific to one? | Overview, Factor Highlight |
| **Discover Relationships** | Q4: which features, especially unannotated ones, follow a bait? | |
| **Methods** | Every statistic in plain language: the shared foundations, then one section per tab, then a methods paragraph for this run. | |

Subtabs sit under a page's title and description. Opening an item (a feature, a Data Group, a Knowledge Group, or a factor) by a click or a link shows the subtab that holds it. Opening a Data Group or Knowledge Group lands on its page's **Group Highlight**. A link can also name a subtab with `tab=`, e.g. `/groups?tab=table`, `/groups?tab=enrichment`, or `/terms?tab=coherence`.

### Overview
- Summary tiles: samples; for each data type its integrated features, out of the features in its raw data (`raw_data.csv`, before linking and the data-processing filters), and the share annotated; grouped features; Data Groups; Knowledge Groups (distinct annotation type and ID, with at least one integrated feature); annotation types (on two lines: how many have features of more than one data type, and how many of one).
- The design formula and any design warnings appear below the tiles.
- A sample map (PCA/UMAP) and a correlation heatmap of the integrated data.

### Experimental Design Significance
Titled "Feature and Group Associations with Metadata": it tests features, Data Groups, Knowledge Groups, and latent factors against the design.
- **Controls.**
  - What to test: features, Data Groups, Knowledge Groups (one annotation type at a time, chosen with **Annotation type**), or (when the run has them) latent factors.
  - A design variable, and one of its comparisons: all levels (F test), two levels, a slope, an interaction, a simple effect (two levels within one level of another factor), or a named contrast.
  - **Reverse direction** flips a two-level comparison.
  - A data type, and for sets "Only sets spanning data types" (sets with features of several data types).
- **Header and notes.**
  - The header shows the model formula and warnings: design notes, comparisons the samples cannot estimate, and problems with a data type's fit. A fit is flagged when its within-block correlation could not be estimated, is not positive (a culture's samples are no more alike than samples of different cultures: check the block), or is 0.95 or more (a culture's samples are near copies); or when its prior degrees of freedom are below 1 (almost nothing is borrowed between features) or infinite (every feature got the variance of the abundance trend, often after imputation or scaling that made features alike). A sound fit adds nothing.
  - Notes above the plot say what the effect is.
- **What each test shows.**
  - Features: a volcano plot, or ranked F statistics for an F test.
  - Data Groups and Knowledge Groups: one set test per set, for one-degree-of-freedom comparisons. The data type selector filters them by scope.
  - Latent factors: tests of the factor scores.
- **Results table.** The results with padj below the FDR, or the 200 smallest p-values when none pass.
- **Opening a result.** Click any result to open it. An interaction or simple effect opens with its profile split by the second factor.

### Features
- **Feature List** (the subtab shown when no feature is open): a searchable, sortable table of every integrated feature: its data type, name, Data Group, whether it is annotated and how many annotations it has, kME and network degree, mean log2 abundance, detection rate, and on/off by condition, and
  - for metabolites: m/z, retention time, compound key (the identifying library hit), predicted formula, molecular family, and the duplicate and adduct/isotope flags (below);
  - for genes and proteins: the locus.

  Features not selected for grouping have no Data Group or network position. Test results are in Feature Highlight and on the Experimental Design Significance tab.
- **Feature Highlight** (click a feature ID in the list, search for one, or follow a link): one feature shows
  - the library hit that identifies it (with a note when a near-tie was used because the best hit is in neither KEGG nor ModelSEED);
  - its annotations and Data Group;
  - abundance by a metadata variable (optionally split by a second), as log2 abundance or integrated z-scores (**Scale**);
  - its test results for the comparisons that involve the plotted variables (every comparison when none does), and detection by condition (when not detected everywhere);
  - network neighbours and latent-factor weights.
- Flags:
  - "same compound as": features that measure one compound;
  - "likely adduct/isotope of": co-eluting features at an adduct or isotope mass difference that correlate strongly.
- A **Context** card (below) and **Use this feature as bait**.

### Data Groups
Four subtabs:
- **Groups Visualization**: the feature network, or the clustering tree (**View**).
  - **The network.** For `network_modules` and `leiden_knn` it is the network the Data Groups were found on. For the other methods it is a derived nearest-neighbour correlation network, drawn one cluster per Data Group.
  - **The clustering tree** (hierarchical clustering, HDBSCAN, and WGCNA). A WGCNA module merged from distant branches appears on each branch, and grey (unassigned) features are left out of the drawing.
  - **Large networks.** Above 20,000 edges, each feature's strongest edges are drawn first. Positions, degrees, neighbours, and every statistic use all edges, and the caption says how many are drawn. **Show edges** is on for the run's own network, or when at most 5,000 edges are drawn.
  - **Display.** Colour by data type (the default), Data Group (the largest 8; every Data Group when there are at most 64; or chosen ones), or annotation status. Highlight Data Groups, Knowledge Groups, or features (search by ID or name; several at once); a summary of the highlighted features sits under the plot. Opening a Data Group adds it to the highlights in place of the Data Group opened before; remove it there to turn it off.
- **Group Table**: every Data Group, one row each: its features (in total and per data type), the data types, the share annotated, coherence (the mean correlation between members), the strongest design response (the comparison with the smallest padj of its self-contained set test, and that padj), and the number of Knowledge Groups the enrichment test places in it. "Only Data Groups spanning data types" filters it. The Data Group size distribution sits below. Click a Data Group to open it in Group Highlight.
- **Group Highlight**: one Data Group in detail. Pick it from the list, or click one anywhere: the network, the Group Table, the Enrichment Leaderboard, or a link from another tab. Its tabs:
  - **Abundance profile**: its eigengene profile (display only) with its self-contained set test results for the comparisons that involve the plotted variables.
  - **Members' annotations**: the Knowledge Groups its members belong to. A note names the Knowledge Groups (of every annotation type) that the enrichment test finds concentrated here; a bar chart shows the Knowledge Groups of one annotation type with the most members here (enriched ones coloured and always drawn); and a table lists every Knowledge Group with at least two members here. Each row gives whether it is enriched here (and its enrichment padj), the members here (in total and per data type), the Knowledge Group's features in the integrated data, the share of them held here, the other Data Groups holding the rest, and those in no Data Group. Enriched Knowledge Groups come first, then the rest by members here. A broad Knowledge Group can lead by count while holding a small share; sort by share for the other view. These Knowledge Groups, enriched or not, describe some members, not the Data Group: Data Groups are never named after a Knowledge Group.
  - **Members** and **Members' network** (the network among them, drawn for up to 300 members and 1,500 edges).
  - **Use this Data Group as bait**.
- **Enrichment Leaderboard: Knowledge Groups concentrated in one Data Group** (Q5). Every Knowledge Group whose grouped features are concentrated in one Data Group (enrichment padj below the sidebar's FDR), one row per distinct grouped feature set. Each row gives the Data Group, the grouped features there and tested, the share there, enrichment p and padj, and how many Knowledge Groups have these grouped features. Rows are ranked by enrichment p, then the share. A chart above the table shows each enriched Knowledge Group under its Data Group, with the share of its grouped features there and in the other Data Groups ("k of n"); click a bar to open the Data Group. Its own "spanning data types" switch keeps Knowledge Groups enriched in a Data Group that spans data types. Few or none is usual.

### Knowledge Groups
Three subtabs:
- **Group Table**: every Knowledge Group, one row each: its type and name, its features (in total and per data type), the data types, its coherence test (coherence, padj, and whether it co-varies), its grouped features and the Data Group the enrichment test places them in, and its strongest design response (the comparison with the smallest padj of its competitive set test). Pick an annotation type to list only its Knowledge Groups, or "Shared across data types" for Knowledge Groups with features of more than one data type (e.g. a KEGG reaction with genes and metabolites); "Only Knowledge Groups spanning data types" also filters it. The Knowledge Group column stays in view when the table scrolls sideways. Click a Knowledge Group to open it in Group Highlight.
  - **Annotation types at a glance** (below the table). One row per annotation type with descriptive counts: the data types whose features carry it (e.g. `Transcripts (tx); Metabolites (mx)`), annotated features, Knowledge Groups, Knowledge Groups shared across data types, Knowledge Groups scored for coherence, the distinct feature sets among them (Knowledge Groups with identical features count once), the percentage of those sets that co-vary more than random features (coherence test), and the number of distinct grouped feature sets concentrated in one Data Group (enrichment test), both at the sidebar's FDR. Click an annotation type to see which Data Groups its features fall in (click a bar to open the Data Group), and its Knowledge Groups.
- **Group Highlight**: one Knowledge Group in detail. Pick it from the list (every Knowledge Group, of every type: a pathway, module, reaction, KO, EC, COG, compound class, ...), or click one anywhere: the Group Table, the Coherence Leaderboard, or a link from another tab. It shows:
  - its **coherence test** (Q5): its coherence (mean correlation between all its features, grouped or not), tested against random sets of features of the same data types and annotation type (coherence p, padj), with a chart of its coherence beside the random range. Does not depend on the Data Groups;
  - how its features divide among Data Groups, with one line giving its enrichment test result (Data Groups tab) and the enriched Data Group coloured;
  - its eigengene profile (display only) with its competitive set test results for the comparisons that involve the plotted variables;
  - every feature carrying it, and summary statistics;
  - **Use this Knowledge Group as bait**.
- **Coherence Leaderboard: Knowledge Groups whose features move together** (Q5). Every Knowledge Group whose features co-vary more than random features (coherence padj below the sidebar's FDR), one row per distinct feature set (Knowledge Groups with identical features share a row). Rows are ranked by coherence p, then coherence. p, unlike padj, does not depend on how many Knowledge Groups an annotation type has; Knowledge Groups that no random set reached share the smallest p, and coherence orders them. Each row also gives the features per data type, the coherence, the random sets' median and 95th percentile, coherence p and padj, and how many Knowledge Groups have these features. Large Knowledge Groups pass at smaller correlations than small ones. A chart above the table shows the top 25: each Knowledge Group's coherence (dot) beside the range of random sets of the same composition (grey bar, median to 95th percentile). Click a dot or a Knowledge Group to open it. The subtab has its own "spanning data types" switch for the leaderboard and the chart by size.
  - **Coherence test by annotation type and Knowledge Group size** (below the leaderboard). The share of each annotation type's distinct feature sets that co-vary more than random features, in one panel per Knowledge Group size (5 features or fewer, 6–20, more than 20). Knowledge Groups with identical features (e.g. reactions assigned through one EC number) pass or fail together, so they count once. Random sets of many features vary little, so large Knowledge Groups pass at a much lower coherence than small ones: compare annotation types within one panel. A size band with fewer than 5 distinct feature sets is labelled "too few" instead of drawn. Click a bar to list that type's Knowledge Groups in the Group Table.

### Latent Factors
- For paired runs with the `latent_factors` stage (MOFA+): the variance each factor explains in each data type, its class (shared, `tx-specific`, ...), and its stability across restarts.
- **Overview**: the variance explained per data type (heatmap) and a table of all factors. Click a factor in either to open it in **Factor Highlight**.
- A note at the top of the Overview gives the fit: the factors kept (how many are shared, and how many unstable), the samples, the input features of each data type, and the variance all factors explain. The input is each data type's most variable selected features, at most `max_features_per_view` (default 5,000; `latent_factors` in `analysis.yml`), so that a data type with many features does not dominate the factors. The Methods tab gives the settings and the factor-vs-design test.
- **Factor Highlight** shows one factor:
  - its scores by any metadata variable;
  - the share of its variance the design explains, and its tests against every comparison;
  - the features with the largest weights.
- Without the stage, or for unpaired runs, the page says why.

### Discover Relationships
The page title reads "Find co-varying features using a feature or group as bait".
- **Ranking.** Pick a bait: a Knowledge Group, a Data Group, or one feature (**Annotation type** narrows the Knowledge Group list, and a switch keeps only Knowledge Groups and Data Groups spanning data types). Every integrated feature is ranked by rho, its Pearson correlation with the bait's profile; for a Knowledge Group or Data Group, that is the eigengene of its members. A switch ranks by |rho| instead, which includes anti-correlated features. The page writes rho in full so it is not read as R².
- **Filters.** Show unannotated features (the default), features outside the bait, or all features; filter by data type. The table lists the top 1,000; features that measure the same compound as a listed one are left out.
- **Yardstick for a Knowledge Group or Data Group.**
  - The median correlation of each member with the eigengene of the other members: the bar a candidate must reach to look like a member.
  - The AUROC of these held-out members against every other feature. Below 0.6 is flagged: the members barely co-vary, so their candidates are unreliable.
- **Plot.** The bait is plotted with its top 5 candidates by a metadata variable (**Plot by**; `group`, each sample's combination of design levels, when the samples have it). Tick **add to plot** to draw others (up to 20), in grey and labelled at the end of their line. The top 5, already drawn, have their box greyed out. Long level names are turned 45° and the legend sits below the axis title, so neither overlaps.
- **Context columns**, when the run has context: **context links to bait**, **context** (view network / view locus), and **annotated context neighbours**; **predicted formula** when the run has predicted formulas.
- Nothing on this page is a test.

### Methods
- **Shared foundations**: the glossary, how to read a result, what each tab answers, the three forms of the data, the linear model of the design, redundant metabolite features, and the context shown for unannotated features.
- **Methods by tab**: one section per tab (Experimental Design Significance, Features, Data Groups, Knowledge Groups, Latent Factors, Discover Relationships), so the method behind any analysis sits under the tab that shows it.
- References for every method.
- A methods paragraph for this run with its numbers filled in, ready to adapt for a publication.
- Design notes, and comparisons the samples cannot estimate, listed as warnings.

### Context

Two optional inputs describe where a feature sits, which helps to interpret an unannotated one. Neither is a test, neither counts as an annotation, and neither changes a Data Group or a ranking.

- **Molecular network** (metabolites; GNPS2 `filtered_pairs.tsv`, see [setup.md](setup.md#molecular-network-and-predicted-formulas)).
  - Two features are linked when their MS/MS spectra are similar (modified cosine), so they likely share a structure. A molecular family is a connected part of this network among the integrated features.
  - "View network" draws the family:
    - node labels give the ID and the name (or predicted formula);
    - unannotated features are hollow;
    - the opened feature has a ring, and the highlighted ones (bait or Data Group members) are filled in the highlight colour;
    - line width follows the cosine.

    Families larger than 150 features draw the part closest to the opened feature. Click a node to open its feature.
  - The table lists each family member with its m/z difference from the opened feature, its cosine when directly linked, its Data Group, whether it is annotated, and rho (its correlation with the bait).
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
    - how many genes away from the opened one, gene ID, name, and strand;
    - coordinates;
    - whether it is in the data and annotated;
    - Data Group and rho (correlation with the bait).

The sidebar's "This run" section gives the grouping method and the integrated features, and lists the samples (conditions in unpaired runs), Data Groups, and annotation types: click a line to expand it, and a Data Group or annotation type to open it. Its "Experiment" section gives the design's model terms and the repeated-measures block. The top bar shows the run (project and both hashes), the search box, and the dark-mode switch.

Each tab remembers its selections while the browser tab stays open: dropdowns, switches, and the selected Data Group, Knowledge Group, or feature. You can move between tabs and come back to the same view.
- Experimental Design Significance and Discover Relationships keep their selections in the page address, so a link reopens the same view and a bait sent by a **Use this … as bait** button always replaces the one shown before.
- **Reset tab** (top right of each tab) restores that tab's default view.
- Search dropdowns open with a scrollable list (most common items first); type to search everything.
- Wherever a Data Group or Knowledge Group is named, its features per data type follow the name, e.g. `submodule_4 (291 tx · 109 mx)`; a single data type reads `(41 tx)`.

## Statistics

The Methods tab describes every test in full, with references. Here each method is listed under the question it answers, with what to watch for.

**What is tested.** Three forms of the data are used, and each plot says which one it shows.

| Form | What it is | Used for |
|---|---|---|
| **Per-sample log2 abundance** (`outlier_filtered_data.csv`) | tx log2 counts per million; mx/px log2 peak height, or peak area for mx everything_bagel. Non-detects are set to a fraction (default 2/3) of their table's lowest detected value. | **Every test against the design**, so effects are log2 fold changes. |
| **Integrated z-scores** | Each feature centred and scaled to SD 1, so all data types share one scale. | Grouping, the coherence test, the network, eigengenes, profile plots, the co-varying feature ranking, and the sample map. Never tested against the design. |
| **Raw values** | The values as measured. | The filters, normalization, detection rates, and voom precision weights only. |

See [output_files_explained.md](output_files_explained.md#three-forms-of-the-quantitative-data) for the full table.

### Q1. Which features, Data Groups, and Knowledge Groups respond to the design?

*In short:* one linear model per data type, the way limma does it; each comparison is a difference of model means; Data Groups and Knowledge Groups are tested as gene sets on the same model.

- **Features.**
  - The model is `user_settings.design` in `project.yml` (see [project_config_parameters_explained.md](project_config_parameters_explained.md#design)), fitted to the per-sample log2 data. Feature variances are moderated by empirical Bayes: each feature borrows strength from all the others.
  - Log-scale data use an abundance-dependent prior (limma-trend). Raw RNA-seq counts get voom precision weights.
  - Each comparison is a contrast of estimated marginal means, so it is adjusted for the other factors.
  - Tests:
    - one-degree-of-freedom comparisons (two levels, slopes, simple effects, named contrasts): moderated t;
    - several degrees of freedom (all levels, larger interactions): moderated F.
- **Data Groups and Knowledge Groups.** The same models and comparisons give one set test per set, for one-degree-of-freedom comparisons only.
  - The **self-contained set test** (limma's fry; Wu et al. 2010, Giner & Smyth 2016) for Data Groups: does the Data Group as a whole move?
  - The **competitive set test** (limma's camera; Wu & Smyth 2012) for Knowledge Groups: do the Knowledge Group's features move more than the other features? It allows a small preset correlation between members (0.01, as in limma), since estimating it per Knowledge Group is very conservative. A self-contained test would call nearly every Knowledge Group whenever the design shifts most features.
  - A set with features of several data types is tested jointly in a paired run whose data types were measured on the same samples (otherwise in each data type separately). The competitive test then compares it with the other features of its own data types: each data type's statistics are centred and scaled before they are pooled. A shift of a whole data type (e.g. most metabolites higher at one pH) therefore does not make metabolite-rich Knowledge Groups look significant.
  - The eigengene (first principal component of the members' z-scores) is only drawn, never tested.
- **Watch for:**
  - **Repeated measures.**
    - One within-unit correlation (duplicateCorrelation) is estimated for all features of a data type. It is right on average.
    - For a feature whose cultures differ much more than usual, comparisons between cultures (e.g. the treatment, when the culture is the unit) look more significant than they are.
    - Read such a result as "3 vs 3 cultures" and check the feature's profile.
    - The Experimental Design Significance tab warns about doubtful fits (see [Experimental Design Significance](#experimental-design-significance)).
  - **Combinations never sampled.**
    - When two factors are not fully crossed (e.g. PM sampled on days 1–2 only) and the design has no interaction between them, their comparisons use the model's prediction for the missing combinations. That prediction assumes the two factors' effects add up.
    - The design notes name these combinations.
  - **Non-detects.**
    - A condition where every replicate sits at the detection floor has no spread there.
    - The p-value of an on/off metabolite mainly says "absent here, present there", and its fold change is relative to the floor.

### Q2. Which features co-vary? (Data Groups and latent factors)

*In short:* Data Groups and latent factors are found without the sample labels. They are then related to the design.

- **Data Groups.** The grouping method of the run finds Data Groups on the integrated z-scores; this is not a test.
  - Features in a Data Group co-vary across all samples, and that includes a shared response to the design. Two genes that both rise with pH join one Data Group whether or not they share a regulator.
  - Co-variation suggests co-regulation; it does not show it.
- **Latent factors** (MOFA+, Argelaguet et al. 2020; the `latent_factors` stage, see [analysis_config_parameters_explained.md](analysis_config_parameters_explained.md#shared-latent-factors)).
  - **Scores vs the design.** Each factor's scores are tested against the design with one generalized least squares fit per factor (its own within-block correlation), using ordinary t/F tests with between-within degrees of freedom (Schluchter & Elashoff 1990). When the block is, for example, the organism and the factor is lineage, the test counts organisms, not samples.
  - **Design share.** The share of each factor's variance explained by the design is descriptive. Each model term's unique share is computed by dropping that model term together with the interactions that contain it.

### Q3. What do the features of a pathway, module, or reaction do?

*In short:* each Knowledge Group's response to the design is its competitive set test (Q1). The Knowledge Group page adds its coherence and enrichment tests and how its features divide among Data Groups (Q5), and an eigengene profile (display only).

### Q4. Which features follow a bait?

*In short:* a ranking, not a test.

- Every integrated feature is ranked by its Pearson correlation with the bait's profile (the integrated z-scores). Molecular-network and genome neighbours are shown beside it as context; they are not combined with the correlation.
- Guilt by association often fails: in gene networks, what a set shares usually rests on a few strong links, not on co-variation of all its members (Gillis & Pavlidis 2012). That is why each Knowledge Group or Data Group bait gets a yardstick, the leave-one-out score of its own members (Pages, above).
- If the bait's own members are not recovered (AUROC below 0.6), its candidates mean little.

### Q5. Do the Knowledge Groups co-vary in the data, and are their grouped features concentrated in one Data Group?

*In short:* two tests that answer different questions. The **coherence test** asks whether a Knowledge Group's features rise and fall together more than random features of the same kind; it uses their abundances and does not depend on the grouping method. The **enrichment test** asks whether a Knowledge Group's grouped features are concentrated in one Data Group more than random grouped features; it uses only which Data Group each feature joined. A Knowledge Group can pass either, both, or neither. The coherence test is on the Knowledge Groups tab, the enrichment test on the Data Groups tab. Beside them, a description without a test: on each Data Group's page, how many members each Knowledge Group has there.

| | Coherence test | Enrichment test |
|---|---|---|
| Question | Do the Knowledge Group's features rise and fall together? | Are its grouped features concentrated in one Data Group? |
| Uses | The abundance profiles of all its features, grouped or not | Only which Data Group each of its grouped features joined |
| Depends on the grouping | No | Yes |
| Compared with | Random sets of features of the same data types and annotation type | Random sets of grouped features of the same data types and annotation type |
| Correction | BH within each annotation type, over distinct feature sets | One BH across all annotation types, over distinct grouped feature sets |
| Shown | Knowledge Groups tab: the Coherence Leaderboard, and each Knowledge Group in Group Highlight | Data Groups tab: the Enrichment Leaderboard, and each Data Group in Group Highlight (linked from each Knowledge Group) |

- **Coherence test.** For each Knowledge Group with at least `min_set_size` features (one per compound), the mean Pearson correlation between its features' integrated z-scores. This is the same measure as a Data Group's coherence.
- **Test against random features.**
  - Random sets have the same number of features of each data type, drawn from the features with the same annotation type (for a KEGG pathway, features with any KEGG pathway).
  - Drawing from the same annotation type matters. Metabolic genes, for example, often respond together; random features of any kind would make every metabolic pathway look coherent. The random sets share the samples, so shifts of whole samples cancel too.
  - p = (1 + *r*) / (1 + *n*), where *r* of the *n* random sets are at least as coherent as the Knowledge Group (Phipson & Smyth 2010).
  - 1,000 random sets are drawn first. While fewer than 10 of them reach the Knowledge Group, ten times as many are drawn, up to 100,000 (sequential Monte Carlo, Besag & Clifford 1991). The most coherent Knowledge Groups thereby get p-values small enough to pass correction, while the rest need only the first 1,000. Knowledge Groups of one composition share their random sets.
  - Knowledge Groups of one annotation type with identical features (e.g. reactions assigned through one EC number) are one test and share its result. Benjamini–Hochberg runs within each annotation type over these distinct feature sets.
  - A Knowledge Group **co-varies more than random features** when its coherence padj is below the sidebar's FDR.
- **How to read it.**
  - The shares on the Knowledge Groups tab count each distinct feature set once.
  - Small Knowledge Groups have a wide random range, so they need a high coherence to pass; large Knowledge Groups have a narrow one, so they pass at a low coherence (a Knowledge Group of dozens of features can pass with a mean correlation of a few hundredths). The share is therefore split by Knowledge Group size (5 features or fewer, 6–20, more than 20); compare annotation types within one size.
  - The correlation is signed: members that move in opposite directions cancel. A Knowledge Group split into two opposite camps can score low although it responds; its competitive set test and profile show that.
- **Enrichment test.** One test per Knowledge Group with at least `min_set_size` grouped features (one per compound), instead of one per Knowledge Group and Data Group pair: thousands of pairs need a heavy correction and rarely detect anything.
  - Only grouped features count. Noise / unassigned is not a Data Group, and features outside the Data Groups are left out, so a Knowledge Group whose features are simply grouped more often does not look enriched.
  - Each Data Group is scored by the probability of at least as many of the Knowledge Group's grouped features in it if they had been dealt at random among the grouped features, separately per data type (a hypergeometric tail per data type, combined by convolution). Scoring per data type keeps a Data Group made mostly of one data type from attracting every Knowledge Group of that type.
  - A Data Group holding only one of the Knowledge Group's grouped features scores 1: one feature is not concentration. Otherwise a lone feature in a small Data Group would score near zero and win, for the Knowledge Group and for most random sets alike, drowning real concentration in a large Data Group. A Knowledge Group with no two grouped features in one Data Group gets p = 1.
  - The statistic is the smallest score over the Data Groups; the Data Group that gives it is the **best Data Group** (ties go to the Data Group with more of its features).
  - p = (1 + *r*) / (1 + *n*), where *r* of *n* random sets of grouped features, with the same number per data type and drawn from the grouped features carrying the same annotation type, have a best score at least as small (min-p over the Data Groups, Westfall & Young 1993; drawn as for the coherence test, 1,000 up to 100,000). This accounts for picking the best of many Data Groups, for their sizes, and for their dependence.
  - Knowledge Groups with identical grouped features, in any annotation type, are one test and share its result. Benjamini–Hochberg runs **once across all annotation types** over these distinct grouped feature sets. A Knowledge Group is **enriched** in its best Data Group when its enrichment padj is below the sidebar's FDR.
  - Why one correction across annotation types, when coherence is corrected per type: enriched Knowledge Groups of every type are read together, on each Data Group's page and in one leaderboard. Correcting per type would give each of about 20 types its own allowance and, with few true hits, let a false call through in about half of the runs.
  - Few or none is usual (see below). An enriched Knowledge Group describes some of the Data Group's members, never the Data Group.

### Counting and correction

- **Counting units.** Features that measure one compound (same compound key, e.g. the same metabolite in two chromatographies) count once in every test that counts features (set tests, the coherence and enrichment tests), in the counts per Data Group, in the profile of a Knowledge Group or Data Group bait, and among the Discover Relationships candidates. Co-eluting metabolite features at an adduct or isotope mass difference that correlate strongly are flagged.
- **Benjamini–Hochberg families.** Adding comparisons does not change the correction for any single comparison.

  | Test | Corrected within |
  |---|---|
  | Feature tests | each comparison and data type |
  | Set tests | each comparison and annotation type (or the Data Groups), over every scope |
  | Coherence test (Knowledge Groups) | each annotation type, over distinct feature sets |
  | Enrichment test (Knowledge Groups) | one family across all annotation types, over distinct grouped feature sets |
  | Latent-factor tests | across factors, within each comparison |

## Settings (`explorer.yml`, optional)

These settings are not part of the run hash. See `config_examples/explorer.yml`. They apply when the explorer data are built, and `run` and `explore` reuse explorer data that are up to date. To apply changed settings to a run, rebuild it with the file: `jgi-integrate build-explorer -d <D> -a <A> --force --explorer-config explorer.yml` (or `jgi-integrate explore ... --rebuild --explorer-config explorer.yml`). A build without the file uses the defaults below; this includes the rebuild that `explore` and `start_explorer` make on their own after a design edit.

| Key | Default | Meaning |
|---|---|---|
| `min_set_size` | 3 | Smallest Knowledge Group or Data Group that gets a set test (self-contained or competitive): features in its data type, or in all data types together for a set tested jointly. Also the fewest features (one per compound) for the coherence test, and the fewest grouped features for the enrichment test. |
| `fdr` | 0.05 | Default FDR in the app, one of the sidebar's choices (0.001, 0.01, 0.05, 0.1, 0.25). |
| `network_k` | 5 | Neighbours per feature in the derived network (methods without edges). |
| `adduct_rt_tol` | 0.1 | Co-elution window for adduct/isotope flags, in minutes. |
| `adduct_ppm` | 10 | m/z tolerance for adduct/isotope flags, in ppm. |
| `adduct_min_r` | 0.9 | Minimum correlation across samples for adduct/isotope flags. |
| `condition_specific_rate` | 0.8 | A feature is condition-specific when detected in at least this share of one condition's samples and in none of another's. |
| `genomic_window` | 10 | Genes either side of a gene (tx/px) that count as its genome neighbours (context only), and the width of the locus view. Every GFF gene counts, measured or not. |
| `seed` | 0 | Random seed for layouts, embeddings, the random feature sets of the coherence and enrichment tests, and the sample of members (300) used by the yardstick of large Knowledge Group and Data Group baits. |

Settings that live elsewhere:
- **The latent factors** (number of factors, restarts, features per data type) are `analysis.latent_factors` in `analysis.yml` (see [analysis_config_parameters_explained.md](analysis_config_parameters_explained.md#shared-latent-factors)); the explorer reads the stage's results and tests them against the design.
- **The experimental design** (factors, continuous factors, interactions, block, reference levels, named contrasts) is `user_settings.design` in `project.yml`. Without it, the link-table columns are used as additive factors (see [project_config_parameters_explained.md](project_config_parameters_explained.md#design)). Editing it rebuilds only the bundle.
- **Knowledge Group filters** come from `analysis.pathway_enrichment` in `analysis.yml` and apply to every Knowledge Group test (set tests, the coherence and enrichment tests) and to the counts per Data Group: `exclude_global_maps` (default true) and `max_term_fraction` (largest Knowledge Group as a share of annotated features, default 0.25). The smallest Knowledge Group tested is `min_set_size` (above).

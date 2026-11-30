"""Methods: every statistic used in the explorer, in plain language, plus a paragraph for this run."""
from __future__ import annotations

from dash import dcc, html

from explorer import components as ui

GLOSSARY = """
#### Glossary

| Word | Meaning |
|---|---|
| **Feature** | One measured entity after integration: a transcript (gene), a protein or a metabolite. |
| **Data type** | The omics layer a feature comes from: transcriptomics (tx), proteomics (px) or metabolomics (mx). |
| **Sample metadata variable** | A column of the sample table describing the experiment, e.g. *temp* or *timepoint*. *Group* is a built-in sample metadata variable that combines all unique levels of the experiment. |
| **Level** | One value of a categorical sample metadata variable, e.g. *t0* for *timepoint*. |
| **Annotation** | A database label assigned to a feature, e.g. KEGG pathway map00195 or KEGG ortholog K00855. |
| **Annotation type** | The database and kind of annotation, e.g. KEGG pathway, KEGG ortholog (KO), Enzyme Commission (EC) number, Clusters of Orthologous Groups (COG) category, ModelSEED pathway, ClassyFire class or NPClassifier pathway. Types marked by data type (tx, mx, px) exist only for that type rather than a shared ontology among data types. |
| **Knowledge-driven group** | All features with a particular annotation of an annotation type, e.g. every feature annotated with KEGG pathway map00195. Defined by prior knowledge, independent of the data. A feature can belong to many knowledge-driven groups. |
| **Data-driven group** | A set of features placed together by the run's grouping method because their quantitative (scaled, normalized) abundances co-vary across samples. A feature belongs to at most one data-driven group. |
| **Grouped feature** | A feature assigned to any data-driven group (as opposed to features that have no significant co-variance with any other features). |
| **Noise / grey** | Features that the grouping method could not assign to any data-driven group - only for grouping method HDBSCAN (*noise*) and WGCNA: (*grey*). |
| **z-score** | A feature's abundance centered to mean 0 and scaled to standard deviation (SD) 1 across samples, so features on different scales can be compared. |
| **log2 FC** | log2 fold change: the difference in mean log2 abundance between two levels (e.g., log2 FC of 1 = twice as abundant) |
| **VST** | Variance-stabilizing transformation used for transcript counts; approximately log2 for well-expressed genes. |
| **Eigengene** | A single profile summarizing a data- or knowledge-driven group, calculated as the first principal component of its members' z-scores (see section 2). |
| **kME** | Correlation of a feature with its data-driven group's eigengene. I.e., how typical the feature is of its group. |
| **limma** | The standard linear-model method for omics data - "moderated" tests borrow variance information across all features (see section 1). |
| **Moderated t / F** | limma's test statistics: t for one comparison (two levels or a slope), F for any difference among three or more levels (see section 1). |
| **Nested variable** | A sample metadata variable whose levels each contain whole levels of a finer variable (multiple *timepoints* belong to the same *day*) (see section 1). |
| **Hypergeometric test** | Tests whether two sets overlap more than expected by chance (one-sided Fisher's exact test, see section 3). |
| **Fold enrichment** | Observed overlap in the hypergeometric test divided by the overlap expected by chance. |
| **Permutation test** | Compares an observed value with the values obtained after randomly shuffling labels many times (see section 4). |
| **p / padj** | p-value / p-value adjusted for multiple testing, typically using the Benjamini-Hochberg procedure (see section 3). |
| **BH** | Benjamini-Hochberg procedure, which turns p-values into false-discovery-rate (FDR) adjusted padj values. |
| **Network neighbor** | A feature directly connected to another feature in the feature network (see section 5). |
| **kNN network** | k-nearest-neighbor network: each feature linked to the k features it correlates with most. |
| **Neighbor voting** | Proposing annotations for a feature from the annotations of its network neighbors (see section 6). |
| **PCA / UMAP** | Principal component analysis / uniform manifold approximation and projection: two ways to draw samples in 2-D so similar samples sit close together. |
"""

REFERENCES = """
1. Smyth GK (2004). Linear models and empirical Bayes methods for assessing differential expression in microarray
   experiments. *Statistical Applications in Genetics and Molecular Biology* 3(1):Article 3.
   doi:10.2202/1544-6115.1027
2. Ritchie ME, Phipson B, Wu D, Hu Y, Law CW, Shi W, Smyth GK (2015). limma powers differential expression analyses
   for RNA-sequencing and microarray studies. *Nucleic Acids Research* 43(7):e47. doi:10.1093/nar/gkv007
3. Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to
   multiple testing. *Journal of the Royal Statistical Society: Series B* 57(1):289-300.
   doi:10.1111/j.2517-6161.1995.tb02031.x
4. Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis?
   *BMC Neuroscience* 11:5. doi:10.1186/1471-2202-11-5
5. Langfelder P, Horvath S (2008). WGCNA: an R package for weighted correlation network analysis.
   *BMC Bioinformatics* 9:559. doi:10.1186/1471-2105-9-559
6. Tomfohr J, Lu J, Kepler TB (2005). Pathway level analysis of gene expression using singular value decomposition.
   *BMC Bioinformatics* 6:225. doi:10.1186/1471-2105-6-225
7. Rivals I, Personnaz L, Taing L, Potier M-C (2007). Enrichment or depletion of a GO category within a class of
   genes: which test? *Bioinformatics* 23(4):401-407. doi:10.1093/bioinformatics/btl633
8. Phipson B, Smyth GK (2010). Permutation p-values should never be zero: calculating exact p-values when
   permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9(1):Article 39.
   doi:10.2202/1544-6115.1585
9. Gillis J, Pavlidis P (2012). "Guilt by association" is the exception rather than the rule in gene networks.
   *PLoS Computational Biology* 8(3):e1002444. doi:10.1371/journal.pcbi.1002444
10. Fruchterman TMJ, Reingold EM (1991). Graph drawing by force-directed placement.
    *Software: Practice and Experience* 21(11):1129-1164. doi:10.1002/spe.4380211102
11. Rodrigues EM, Milic-Frayling N, Smith M, Shneiderman B, Hansen D (2011). Group-in-a-box layout for
    multi-faceted analysis of communities. *IEEE Third International Conference on Social Computing (SocialCom)*,
    354-361. doi:10.1109/PASSAT/SocialCom.2011.139
"""


def _levels_text(b, var):
    if b.var_types.get(var) == "continuous":
        return f"{var} (continuous)"
    n = len(b.levels(var))
    pairs = n * (n - 1) // 2
    return f"{var} ({n} levels; {pairs} pairwise comparison{'s' if pairs != 1 else ''})"


def _run_paragraph(b) -> str:
    m = b.manifest
    cfg = m.get("config", {})
    tested = [v for v in b.variables if v not in b.aliases]
    var_text = "; ".join(_levels_text(b, v) for v in tested) or "none"
    alias_text = "".join(f" '{a}' divided the samples exactly like '{k}' and was therefore not tested separately."
                         for a, k in b.aliases.items())
    nest_text = "".join(f" Because each {u} belongs to a single {v}, {v} was tested on {u}-level means "
                        f"(n = number of {u}s) to avoid pseudoreplication [4]." for v, u in b.nesting.items())
    netw = m.get("network", {})
    if netw.get("kind") == "real":
        net_text = (f"The feature network shown is the correlation network used for grouping "
                    f"({netw.get('n_nodes', 0):,} features, {netw.get('n_edges', 0):,} edges), drawn with a "
                    "force-directed layout [10].")
    else:
        net_text = (f"Because {m.get('grouping_method')} does not produce a network, a network was derived for display "
                    f"and discovery by linking each grouped feature to its {netw.get('k')} most correlated grouped "
                    f"features (Pearson correlation of integrated z-scores; {netw.get('n_edges', 0):,} edges), drawn "
                    "with a group-in-a-box layout [11] in which each data-driven group is laid out by force-directed "
                    "placement [10].")
    fdr = cfg.get("fdr", 0.05)
    gm = m.get("grouping_method")
    noise = " (excluding noise/unassigned features)" if m.get("n_noise") else ""
    return f"""
Feature abundance was tested against sample metadata variables with linear models and empirical-Bayes variance
moderation (limma method [1,2]), fitted separately for each data type on the normalized, log-transformed abundances
produced by the workflow (log2 for metabolites and proteins; variance-stabilizing transformation, approximately log2,
for transcripts). Features with missing values in the samples used for a variable were not tested for it. Variables
tested: {var_text}. For categorical variables with more than two levels, a moderated F test assessed any difference
among levels; moderated t tests compared every pair of levels (effect: difference in mean transformed abundance);
continuous variables were tested for a non-zero slope.{alias_text}{nest_text} P-values were adjusted with the
Benjamini-Hochberg procedure [3] within each comparison, across all features of all data types. Each of the
{m.get('n_groups', 0):,} data-driven groups ({gm}){noise} and each knowledge-driven group (the features carrying one
annotation, such as one KEGG pathway) with at least {cfg.get('min_set_size_tests', 3)} integrated features was
summarized by its eigengene, the first principal component of its members' integrated z-scores, scaled to unit
variance and signed to follow their mean [5,6], and tested with the same model (adjusted within each comparison across
data-driven groups, and within each comparison and annotation type for knowledge-driven groups). Over-representation
of each knowledge-driven group in each data-driven group was assessed with a one-sided hypergeometric test [7]; the
background was the grouped features belonging to at least one retained knowledge-driven group of that annotation type
(knowledge-driven groups with fewer than {cfg.get('min_term_size', 2)} grouped
features{', and KEGG global overview maps,' if cfg.get('exclude_global_maps') else ''} excluded; data-driven groups
with fewer than {cfg.get('min_group_size', 2)} features{', and noise,' if m.get('n_noise') else ''} not tested), and
p-values were adjusted within each annotation type over all pairs of groups sharing at least one feature. Overall
agreement between the data-driven groups and each annotation type was measured as the share of feature pairs from the
same knowledge-driven group that fall in the same data-driven group (averaged over knowledge-driven groups), compared
with {cfg.get('n_permutations', 1000):,} random permutations of data-driven group labels among the same features,
preserving group sizes; permutation p-values were computed as (b + 1)/(m + 1) [8]. {net_text} Candidate annotations
for features lacking an annotation type were obtained by neighbor voting [9]: for each knowledge-driven group of that
type, the number of the feature's network neighbors belonging to it was tested with the hypergeometric test
(background: network features annotated with that type), adjusted within each annotation type over all
feature-knowledge-driven group pairs with at least one supporting neighbor. Significance was assessed at
FDR < {fdr}.
""".strip()


def layout(b, params):
    m = b.manifest
    cfg = m.get("config", {})
    n_tests = m.get("n_tests", {})
    nperm = cfg.get("n_permutations", 1000)
    nesting_text = ("Nested in this run: " + "; ".join(f"**{v}** is tested on **{u}**-level means"
                                                       for v, u in b.nesting.items()) + "."
                    if b.nesting else "No nested variables in this run.")
    alias_text = ("Metadata variables that split the samples perfectly into groups of replicates are tested once: " +
                  ", ".join(f"**{a}** = **{k}**" for a, k in b.aliases.items()) + "."
                  if b.aliases else "No two variables split the samples identically in this run.")
    body = f"""
#### What is tested, and how

The explorer uses **three statistical tests**. Everything else on its pages is descriptive.

| Question | Method | Where |
|---|---|---|
| Does a feature, a data-driven group or a knowledge-driven group change with a sample metadata variable? | Moderated linear model (limma): F test across all levels, t test for every pair of levels, or slope test | Feature-Metadata Associations, Features, Data-Driven Groupings, Knowledge-Driven Groupings |
| Is a knowledge-driven group over-represented in a data-driven group? | One-sided hypergeometric test (Fisher's exact test) | Knowledge-to-Data Comparison, Data-Driven Groupings, Knowledge-Driven Groupings |
| Overall, do the data-driven groups keep each annotation type's knowledge-driven groups together better than chance? | Label-permutation test | Overview |

Unannotated Feature Discovery reuses the hypergeometric test on a feature's network neighbors instead of a
data-driven group. P-values from the first two tests are corrected with the Benjamini-Hochberg false discovery rate
(FDR); the FDR threshold in the sidebar (default {cfg.get('fdr', 0.05)}) only changes what is highlighted.

#### 1. Features vs sample metadata variables: moderated linear model

* **Data.** Each data type's normalized, log-transformed abundance per sample, as produced by the workflow's
  data-processing stages. Every integrated feature is tested, not only grouped features.
  A feature with missing values in the samples used for a variable is skipped for that variable.
* **Model.** For a categorical variable, the model estimates each feature's mean abundance in every level from the
  replicate samples of that level. The scatter of the replicates around those means is the residual variance and is moderated,
  meaning it is shrunk toward the typical variance of all features (empirical Bayes). With 3-5
  replicates per level, per-feature variances are very noisy; borrowing strength across thousands of features makes
  the tests reliable without inflating false positives. **This is the standard limma method for omics data.**
* **Comparisons.**
  * Categorical variable with two levels: one moderated t test per feature.
  * Categorical variable with more than 2 levels: one moderated F test per feature for any difference among the
    levels, plus a moderated t test for every pair of levels.
  * Continuous variable (numeric with at least 6 distinct values, unless set otherwise in `explorer.yml`): a
    moderated t test of the slope.
  * The pairwise effect of each test listed above is the difference in mean abundance, first level minus second. 
    Reversing the order of the levels in the explorer only flips the sign.
* **Multiple testing.** BH within each comparison, across all features of all data types. Adding more comparisons
  does not change the correction for any single comparison. Tests in this bundle: {n_tests.get('moderated_t', 0):,} t tests and {n_tests.get('moderated_F', 0):,} F tests.
* **Nested variables.** When every level of a finer variable lies inside a single level of a coarser one 
  (e.g., multiple timepoints within a single day), replicate samples of the finer variable are not independent evidence
  about the coarser variable (they share information). The coarser variable is therefore tested on the replicate
  means of the finer one (n = number of timepoints). Nesting is detected automatically from the metadata.
  {nesting_text}
* **Identical variables.** {alias_text}

#### 2. Data- and knowledge-driven groups vs sample metadata variables: eigengene + the same model

A data- or knowledge-driven group can contain many features. To test the group as a whole, it is summarized by its
**eigengene**: a single profile across samples that takes the place of the group. The eigengene is the first
principal component of the members' integrated z-scores, scaled to unit variance and signed to follow the members'
average (Langfelder & Horvath 2008; the same idea as PLAGE pathway activity, Tomfohr *et al.* 2005). Unlike a plain
average, it captures the members' shared pattern even when some members move in the opposite direction, and it gives
little weight to members that do not follow the pattern. It is then tested exactly like a feature (section 1,
including the handling of nested variables).

* Data-driven groups use their grouped members.
* Knowledge-driven groups use every integrated feature carrying that annotation and need at least
  {cfg.get('min_set_size_tests', 3)} features (use `min_set_size_tests` in `explorer.yml` to change this).
* Effects are in eigengene standard deviations, not log2 FC.
* Knowledge-driven groups were not formed from the data, so their members may not move together. A significant
  eigengene then reflects a coherent subset of members that have a similar expression pattern, not necessarily the whole group.
* BH within each comparison: across all data-driven groups, and separately across the knowledge-driven groups of each
  annotation type.

#### 3. Knowledge-driven group enrichment in a data-driven group: hypergeometric test

For every pair of a data-driven group and a knowledge-driven group (of each annotation type), the question is "Does the
data-driven group contain more members of the knowledge-driven group than expected by chance?" That is, did the feature grouping
that was done exclusively based on quantitative data agree with feature grouping based on known biology? This is a one-sided
hypergeometric test (equivalent to a one-sided Fisher's exact test) with

* *N* = grouped features annotated with this annotation type (the background),
* *K* = those of them that belong to the knowledge-driven group,
* *n* = members of the data-driven group annotated with this annotation type,
* *k* = members of the data-driven group that belong to the knowledge-driven group.

Restricting the background to annotated features prevents data-driven groups with many unannotated features from
looking depleted. HDBSCAN noise / WGCNA grey features stay in the background but are never tested as a data-driven
group. Knowledge-driven groups with fewer than {cfg.get('min_term_size', 2)} grouped features (`min_term_size` in
`explorer.yml`){" and KEGG global overview maps (map011xx/map012xx)" if cfg.get('exclude_global_maps') else ""} are
left out of both the tests and the background. Data-driven groups with fewer than {cfg.get('min_group_size', 2)}
features (`min_group_size`) are not tested. Pairs that share no feature are not tested (their p-value would be 1).
BH within each annotation type over the pairs tested.

#### 4. Data-driven and knowledge-driven grouping overall agreement: permutation test

The question, for one annotation type (e.g. KEGG pathway or ModelSEED pathway): do the data-driven groups keep members
of the same knowledge-driven group together more often than random data-driven groups of the same sizes would?

* **Features used.** Grouped features (noise / grey excluded) that belong to at least one knowledge-driven group of
  this annotation type, after the same exclusions as section 3.
* **Observed value.** For every knowledge-driven group with at least two of these features, the share of its feature
  pairs that sit in the same data-driven group. These shares are averaged over knowledge-driven groups, so a small
  knowledge-driven group counts as much as a large one.
* **Expected value.** The data-driven group labels are shuffled among the same features {nperm:,} times, keeping the
  data-driven group sizes and every feature's annotations unchanged, and the observed value is recomputed each time.
  The mean of the shuffles is the expected value; the Overview plot shows it as mean ± 2 SD, and the table gives
  observed / expected.
* **p-value.** p = (1 + shuffles at least as high as observed) / (1 + {nperm:,}), which is never zero (Phipson &
  Smyth 2010). The smallest possible value is 1/{nperm + 1:,}; it means no shuffle reached the observed value.
* **No multiple-testing correction.** There is one test per annotation type, and these p-values are not BH-adjusted.
  Read the observed / expected ratio as the size of the agreement and the p-value only as a check that it is not
  chance.

#### 5. The feature network

{"The run grouped features with a correlation network, so the network shown is that network: its edges are what defined the data-driven groups. Positions come from a force-directed layout (Fruchterman-Reingold) of each connected component." if b.network_kind == "real" else f"The run's grouping method does not produce a network, so for display and discovery each grouped feature is linked to its {m.get('network', {}).get('k', 5)} most correlated grouped features (a kNN network; Pearson correlation of integrated z-scores; an edge exists when either feature is among the other's {m.get('network', {}).get('k', 5)} nearest). This describes relationships; it is not how the data-driven groups were formed. The 'Clustering tree' view shows that. The picture uses a group-in-a-box layout: each data-driven group is laid out on its own (Fruchterman-Reingold) inside a disc sized by its number of features, and the discs are placed so that data-driven groups sharing more edges sit closer together."}
Distances on the picture are approximate.

#### 6. Unannotated feature discovery: neighbor voting

"Guilt by association": a feature whose network neighbors share a function may share it too. For a feature in the
network that lacks an annotation type (and, for an annotation type that only applies to one data type, is of that
data type), count its network neighbors annotated with that type (*n*) and how many of them belong to each
knowledge-driven group (*k*). Test *k* with the hypergeometric test of section 3, using all network features annotated
with that type as the background (*N*, *K*; no size filter here). BH within each annotation type over all (feature,
knowledge-driven group) pairs with *k* ≥ 1; the {cfg.get('max_votes_per_feature', 20)} best knowledge-driven groups
per feature and annotation type are kept. The "same data-driven group" option uses the enrichment of section 3
instead. Gillis & Pavlidis (2012) showed that guilt-by-association predictions are often driven by a few strong links,
so treat these as hypotheses to test experimentally, not annotations.

#### Descriptive numbers (not tests)

* **kME**: correlation of a feature with its data-driven group's eigengene (how typical it is of the group).
* **Coherence**: mean pairwise correlation among a data-driven group's members.
* **Largest share in one data-driven group**: the fraction of a knowledge-driven group's grouped features that sit in
  its most common data-driven group.
* **Fold enrichment**: observed / expected overlap, k / (K·n/N).
* **Share** (discovery): k / n, the fraction of a feature's annotated network neighbors that belong to the
  knowledge-driven group.

#### Methods text for this run

Ready to adapt for a publication. Numbers and settings are filled in from this bundle.
"""
    return html.Div([
        ui.page_header("Methods", "Every statistic in the explorer, why it was chosen, and a methods paragraph for "
                                  "this run."),
        html.Div([
            dcc.Markdown(GLOSSARY, className="methods-md"),
            dcc.Markdown(body, className="methods-md"),
            html.Div(dcc.Markdown(_run_paragraph(b)), className="methods-paragraph"),
            dcc.Markdown("#### References\n" + REFERENCES, className="methods-md mt-3"),
            html.Div(f"Explorer bundle schema {m.get('schema_version')}, built {m.get('built_at')}.",
                     className="small text-secondary mt-3"),
        ], className="methods"),
    ])


def register(app, b):
    return None

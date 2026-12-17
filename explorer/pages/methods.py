"""Methods: every statistic used in the explorer, in plain language, plus a paragraph for this run."""
from __future__ import annotations

from dash import dcc, html

from explorer import bait as bt
from explorer import components as ui
from explorer.data import MIN_DF_PRIOR, RHO_HIGH, and_list
from explorer import term_tests as kt
from tools.explorer_bundle import settests as stt

SHARED_HEAD = """### Shared foundations

Used by every tab: the vocabulary, how to read a result, the data, the model of the design, and how metabolites are
counted.
"""

GLOSSARY = """
#### Glossary

| Word | Meaning |
|---|---|
| **Feature** | One measured entity after integration: a transcript (gene), a protein, or a metabolite. |
| **Data type** | The omic layer a feature comes from: transcriptomics (tx), proteomics (px), or metabolomics (mx). |
| **Design** | The factors, their interactions, the repeated-measures block, and the comparisons to test (`user_settings.design` in `project.yml`; automatic when absent). |
| **Factor / level** | A sample metadata column in the design (e.g. *treatment*) and one of its values (e.g. *pH9*). |
| **Block / unit** | The unit that was sampled repeatedly, e.g. one culture sampled on several days. Its samples are correlated, so they are not independent replicates (section 2). |
| **Reference level** | The level the others are compared with: the first in sorted order unless `design.reference` names another. |
| **Estimated marginal mean** | The model's mean for a level, averaged with equal weight over the levels of the other factors. |
| **log2 FC** | The difference between two estimated marginal means on the log2 scale, level minus reference: 1 = twice as abundant, −1 = half. |
| **limma, moderated t / F** | The standard linear-model method for omics data. Its t (one comparison) and F (several at once) borrow variance information across features (section 2). |
| **voom** | Precision weights for RNA-seq counts, from the mean-variance trend of log2-CPM values. |
| **Self-contained / competitive set test** | One test of a whole set of features. Self-contained (limma's fry; Data Groups): does the set respond at all? Competitive (limma's camera; Knowledge Groups): does it respond more than the other features of its data type? (Experimental Design Significance) |
| **Annotation type** | The database and kind of a feature's label (KEGG pathway, KO, EC, GO term, compound class, ...). A type marked with a data type exists only for that data type. |
| **Knowledge Group** | All features with one annotation (e.g. every feature in KEGG map00195): prior knowledge, independent of the data. |
| **Data Group** | Features that the run's grouping method placed together because their abundances co-vary. A feature belongs to at most one; features left out are *noise* (HDBSCAN) or *grey* (WGCNA). |
| **Compound key** | The structure part of the InChIKey of a metabolite's best library match. Features that share it are one compound and count once (section 3). |
| **log2 abundance / z-score** | A feature's normalized per-sample abundance on the log2 scale, used by every test; and the same values centred to mean 0 and scaled to SD 1, used to group, correlate, and draw, never to test (section 1). |
| **Eigengene / kME** | The first principal component of a set's member z-scores (its shared profile; drawn, and used as a bait's profile, never tested); a feature's correlation with its Data Group's eigengene. |
| **Coherence** | The mean correlation between the features of a set across samples. For a Knowledge Group it is tested against random sets: the **coherence test** (Knowledge Groups). |
| **Enrichment test** | Whether a Knowledge Group's grouped features are concentrated in one Data Group, against random grouped features (Data Groups). |
| **Permutation p-value** | (1 + *r*) / (1 + *n*), for *r* of *n* random sets at least as extreme as the observed one. |
| **p / padj / BH / FDR** | p-value / Benjamini-Hochberg adjusted p-value. Calling every result with padj below the FDR (false discovery rate) keeps the expected share of false calls among them at the FDR. |
| **Detection floor** | The value of a metabolite or protein in a sample that did not detect it: 2/3 of the lowest value detected in its table (section 1). |
| **Bait** | A Knowledge Group, a Data Group, or a feature whose profile the other features are ranked against (Discover Relationships). |
| **AUROC** | Area under the ROC curve: the probability that a true member is ranked above a non-member (0.5 = random). |
| **Scope** | Where a set is tested: jointly across data types (a set whose features span them, in paired runs) or in one data type (Experimental Design Significance). |
| **Latent factor** | An axis of variation across samples, found by MOFA+ from all data types at once. *Shared* factors move several data types, *specific* factors one (Latent Factors). |
| **Molecular family / genome neighbourhood** | Metabolite features joined by GNPS2 molecular-network edges (similar MS/MS spectra); genes near each other on a chromosome or contig. Context only (section 4). |
"""

REFERENCES = """
1. Smyth GK (2004). Linear models and empirical Bayes methods for assessing differential expression in microarray
   experiments. *Statistical Applications in Genetics and Molecular Biology* 3(1):Article 3. doi:10.2202/1544-6115.1027
2. Law CW, Chen Y, Shi W, Smyth GK (2014). voom: precision weights unlock linear model analysis tools for RNA-seq read
   counts. *Genome Biology* 15:R29. doi:10.1186/gb-2014-15-2-r29
3. Smyth GK, Michaud J, Scott HS (2005). Use of within-array replicate spots for assessing differential expression in
   microarray experiments. *Bioinformatics* 21(9):2067-2075. doi:10.1093/bioinformatics/bti270
4. Searle SR, Speed FM, Milliken GA (1980). Population marginal means in the linear model: an alternative to least
   squares means. *The American Statistician* 34(4):216-221. doi:10.1080/00031305.1980.10483031
5. Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to multiple
   testing. *Journal of the Royal Statistical Society: Series B* 57(1):289-300. doi:10.1111/j.2517-6161.1995.tb02031.x
6. Wu D, Lim E, Vaillant F, Asselin-Labat M-L, Visvader JE, Smyth GK (2010). ROAST: rotation gene set tests for complex
   microarray experiments. *Bioinformatics* 26(17):2176-2182. doi:10.1093/bioinformatics/btq401
7. Giner G, Smyth GK (2016). fry: a fast interactive biological pathway miner. *F1000Research* 5:2605 (poster).
8. Wu D, Smyth GK (2012). Camera: a competitive gene set test accounting for inter-gene correlation. *Nucleic Acids
   Research* 40(17):e133. doi:10.1093/nar/gks461
9. Grubbs FE (1969). Procedures for detecting outlying observations in samples. *Technometrics* 11(1):1-21.
   doi:10.1080/00401706.1969.10490657
10. Phipson B, Smyth GK (2010). Permutation P-values should never be zero: calculating exact P-values when
    permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9(1):Article 39.
    doi:10.2202/1544-6115.1585
11. Gillis J, Pavlidis P (2012). "Guilt by association" is the exception rather than the rule in gene networks.
    *PLoS Computational Biology* 8(3):e1002444. doi:10.1371/journal.pcbi.1002444
12. Langfelder P, Horvath S (2008). WGCNA: an R package for weighted correlation network analysis. *BMC Bioinformatics*
    9:559. doi:10.1186/1471-2105-9-559
13. Fruchterman TMJ, Reingold EM (1991). Graph drawing by force-directed placement. *Software: Practice and Experience*
    21(11):1129-1164. doi:10.1002/spe.4380211102
14. Rodrigues EM, Milic-Frayling N, Smith M, Shneiderman B, Hansen D (2011). Group-in-a-box layout for multi-faceted
    analysis of communities. *IEEE Third International Conference on Social Computing (SocialCom)*, 354-361.
    doi:10.1109/PASSAT/SocialCom.2011.139
15. Argelaguet R, Arnol D, Bredikhin D, Deloro Y, Velten B, Marioni JC, Stegle O (2020). MOFA+: a statistical
    framework for comprehensive integration of multi-modal single-cell data. *Genome Biology* 21:111.
    doi:10.1186/s13059-020-02015-1
16. Argelaguet R, Velten B, Arnol D, Dietrich S, Zenz T, Marioni JC, Buettner F, Huber W, Stegle O (2018). Multi-Omics
    Factor Analysis—a framework for unsupervised integration of multi-omics data sets. *Molecular Systems Biology*
    14:e8124. doi:10.15252/msb.20178124
17. Schluchter MD, Elashoff JD (1990). Small-sample adjustments to tests with unbalanced repeated measures assuming
    several covariance structures. *Journal of Statistical Computation and Simulation* 37(1-2):69-87.
    doi:10.1080/00949659008811295
18. Cook RD, Weisberg S (1982). *Residuals and Influence in Regression*. Chapman and Hall, New York.
19. Bourgon R, Gentleman R, Huber W (2010). Independent filtering increases detection power for high-throughput
    experiments. *Proceedings of the National Academy of Sciences* 107(21):9546-9551. doi:10.1073/pnas.0914005107
20. Nothias LF, Petras D, Schmid R, et al. (2020). Feature-based molecular networking in the GNPS analysis environment.
    *Nature Methods* 17:905-908. doi:10.1038/s41592-020-0933-6
21. Xing S, Shen S, Xu B, Li X, Huan T (2023). BUDDY: molecular formula discovery via bottom-up MS/MS interrogation.
    *Nature Methods* 20:881-890. doi:10.1038/s41592-023-01850-x
22. Besag J, Clifford P (1991). Sequential Monte Carlo p-values. *Biometrika* 78(2):301-304.
    doi:10.1093/biomet/78.2.301
23. Westfall PH, Young SS (1993). *Resampling-Based Multiple Testing: Examples and Methods for p-Value Adjustment*.
    Wiley, New York.
"""


def _outlier_levels(b):
    """``(applied, not_applied)`` from the run's data-processing config: ``{dataset: alpha}`` and a dataset list;
    ``None`` when the bundle does not know the settings."""
    of = b.manifest.get("outlier_filter") or {}
    if not of:
        return None
    applied = {ds: v.get("alpha") for ds, v in of.items() if v.get("method") not in (None, "none")}
    return applied, [ds for ds in of if ds not in applied]


def _alpha_list(applied: dict) -> str:
    alphas = set(applied.values())
    if len(alphas) == 1:
        return f"α = {next(iter(alphas)):g}"
    return ", ".join(f"{ds} α = {a:g}" for ds, a in applied.items())


def _outlier_status(b) -> str:
    """One sentence for section 1: where this run applied the replicate outlier filter."""
    levels = _outlier_levels(b)
    if levels is None:
        return ""
    applied, off = levels
    if not applied:
        return " This run applied no replicate outlier filter."
    return (f" This run: {_alpha_list(applied)}" + (f"; not applied in {', '.join(off)}" if off else "") + ".")


def _outlier_text(b) -> str:
    """The replicate outlier filter, for the methods paragraph."""
    rule = ("A feature was removed when one replicate departed from its replicate group: its largest studentized "
            "residual from the replicate-group means was significant on Student's t with a Bonferroni correction over "
            "replicates")
    refs = ("Cook & Weisberg [18], Grubbs [9]). The filter depends only on the direction of the residuals, not on "
            "the replicate-group means or the residual variance, so it does not bias the tests [19].")
    levels = _outlier_levels(b)
    if levels is None:
        return f"{rule} ({refs}"
    applied, off = levels
    if not applied:
        return "No replicate outlier filter was applied."
    where = f" in {', '.join(applied)} (not in {', '.join(off)})" if off else ""
    return f"{rule}{where} ({_alpha_list(applied)}; {refs}"


def _model_text(b) -> str:
    """One clause per data type: method, block correlation and prior degrees of freedom."""
    parts = []
    for ds, m in b.models.items():
        method = "voom precision weights" if m.get("method") == "voom" else "an abundance-dependent variance prior (limma-trend)"
        block = (f", consensus within-{m['block']} correlation {m['block_correlation']:.2f} over {m.get('n_blocks')} "
                 "units" if m.get("block") else "")
        prior = ", infinite prior degrees of freedom" if m.get("df_prior_infinite") else \
            (f", prior degrees of freedom {m['df_prior']:.1f}" if m.get("df_prior") is not None else "")
        parts.append(f"{ds} ({m.get('n_features', 0):,} features, {m.get('n_samples')} samples; {method}{block}{prior})")
    return "; ".join(parts) or "none"


def _comparisons_text(b) -> str:
    out = []
    for v in b.variables:
        cs = b.comparisons_for(v)
        n_t = sum(c["kind"] == "t" for c in cs)
        n_f = sum(c["kind"] == "F" for c in cs)
        bits = []
        if n_f:
            bits.append(f"{n_f} F test{'s' if n_f > 1 else ''}")
        if n_t:
            bits.append(f"{n_t} one-df comparison{'s' if n_t > 1 else ''}")
        out.append(f"{b.variable_label(v)}: {', '.join(bits)}")
    return "; ".join(out) or "none"


def _network_section(b) -> str:
    """Section 5: what the feature network is and how it is drawn."""
    if b.network_kind == "real":
        return (f"The run grouped features on a {b.network_name}, so the network shown is that network: its edges "
                "defined the Data Groups. Positions come from a force-directed layout (Fruchterman-Reingold) "
                "on all edges." + b.drawn_edges_text())
    k = b.manifest.get("network", {}).get("k", 5)
    tree = "; the 'Clustering tree' view shows that" if b.native else ""
    return (f"The run's grouping method does not produce a network, so each grouped feature is linked to its {k} most "
            "correlated grouped features for display (a kNN network on integrated z-scores). It is not how the Data "
            f"Groups were formed{tree}. Each Data Group is drawn as its own cluster (group-in-a-box layout).")


def _mx_input_text(b) -> str:
    """One sentence naming the metabolomics quantity and processing method; '' when the bundle has none."""
    mi = b.manifest.get("mx_input")
    if not mi:
        return ""
    return f" Metabolite intensities are {mi['quantity']}s from {mi['name']}."


def _context_section(b) -> str:
    """Section 9: molecular families and genome neighbourhoods ('' when the bundle has neither)."""
    ctx = b.manifest.get("context") or {}
    mol, gen = ctx.get("molecular") or {}, ctx.get("genomic") or {}
    has_formula = b.has_formulas
    if not (mol.get("n_edges") or gen.get("n_genes") or has_formula):
        return ""
    parts = ["#### 4. Context for unannotated features (display only)\n",
             "Nothing here is tested, and none of it counts as an annotation: an unannotated feature stays unannotated. "
             "It shows what surrounds a feature, so that a co-varying unannotated feature can be read through its "
             "annotated neighbours (\"view network\" / \"view locus\" in Discover Relationships; the Features tab).\n"]
    if mol.get("n_edges"):
        parts.append(f"* **Molecular network.** GNPS2 molecular-network edges (modified cosine of MS/MS spectra, after "
                     f"GNPS's topology filtering) between features of the analysis [20]: {mol['n_edges']:,} edges "
                     f"joining {mol.get('n_features', 0):,} metabolite features into {mol.get('n_families', 0):,} "
                     "molecular families (connected components, recomputed on the analysed features: isotopes and "
                     "filtered features are not in them). Neighbours in a family usually differ by a modification "
                     "(the Δm/z).")
    if has_formula:
        parts.append("* **Predicted formula.** From GNPS2 Everything Bagel (BUDDY [21]): formulas accepted at an "
                     "estimated FDR ≤ 5%, formulas agreed by a feature's network neighbours, or the library match's "
                     "formula; low-confidence predictions are left out.")
    if gen.get("n_genes"):
        parts.append(f"* **Genome neighbourhood.** Gene coordinates from the GFF ({gen['n_genes']:,} genes, "
                     f"{gen.get('n_features', 0):,} of them analysed). Two analysed genes are neighbours when at most "
                     f"{gen.get('window', 10)} genes apart on one sequence, counting every gene in between "
                     f"({gen.get('n_pairs', 0):,} pairs). In bacteria, adjacent genes on one strand are often one "
                     "operon; in eukaryotes, neighbourhood rarely implies co-regulation, except in gene clusters.")
    return "\n".join(parts)


def _context_text(b) -> str:
    """Run-paragraph sentence on the context shown with candidates ('' when there is none)."""
    ctx = b.manifest.get("context") or {}
    bits = []
    if (ctx.get("molecular") or {}).get("n_edges"):
        bits.append("their GNPS2 molecular families (feature-based molecular network [20])")
    if b.has_formulas:
        bits.append("predicted molecular formulas (BUDDY [21], estimated FDR ≤ 5%)")
    if (ctx.get("genomic") or {}).get("n_genes"):
        bits.append(f"their genome neighbours (within {(ctx.get('genomic') or {}).get('window', 10)} genes, from the "
                    "GFF annotation)")
    if not bits:
        return ""
    return f" To help interpret unannotated features, {and_list(bits)} were shown as context; they were not tested."


def _data_forms(b) -> str:
    """The three forms of the quantitative data and what each one feeds, as a markdown table."""
    unpaired = b.manifest.get("replicate_pairing") == "unpaired"
    across = ("the condition medians (this run is unpaired: one column per condition, so z-score plots, "
              "correlations, the grouping, and the sample map are over conditions, not samples)"
              if unpaired else "samples")
    why_unpaired = (" In an unpaired run the z-scores are condition medians, with no replicates left to test."
                    if unpaired else "")
    return f"""| Form | What it is | Used for |
|---|---|---|
| **Raw input** (`filtered_data.csv`) | The supplied counts or intensities after the presence/magnitude filters.{_mx_input_text(b)} Prenormalized data start in the log2 form. | The presence/magnitude filters and the sample size factors; detection (observed or not): detection rates, on/off by condition, and the values MOFA+ treats as missing; voom weights for raw transcript counts. Not plotted or tested. |
| **log2 abundance** (`outlier_filtered_data.csv`; bundle `abundance_log`) | Each data type normalized and log2-transformed per sample (below). A difference of 1 is a two-fold change; levels compare within a data type, not across. | The replicate outlier filter; **every test** against the design (features, Data Groups, and Knowledge Groups), so every effect is a log2 fold change; variance-based feature selection; MOFA+ (Latent Factors); "log-scale abundance" plots; adduct/isotope correlations (section 3). |
| **Integrated z-scores** (`integrated_data.csv`; grouped features `integrated_data_selected.csv`; bundle `abundance_z`) | Each feature's log2 abundance centred to mean 0 and scaled to SD 1 across {across}, so all data types share one scale. | Forming the Data Groups (with `block_scale`, each data type weighted to equal total variance); the feature network (Data Groups); eigengenes, kME, and profile plots; the co-varying feature ranking (Discover Relationships); the sample map and sample similarity (Overview); "integrated z-score" plots. **Never tested.** |

* **Why two scales.** A test needs each feature's own units and variance (limma moderates every feature's variance
  and reports log2 fold changes); grouping and correlation need all data types on one scale, which the z-scores
  give. z-scoring does not change the Pearson correlation between two features.{why_unpaired}"""


def _run_paragraph(b) -> str:
    m = b.manifest
    cfg = m.get("config", {})
    d = b.design
    es = m.get("term_filters", {})
    st = b.set_info
    netw = m.get("network", {})
    fdr = cfg.get("fdr", 0.05)
    gm = m.get("grouping_method")
    block = d.get("block") or []
    design_src = ("specified in the project configuration" if d.get("source") == "config"
                  else "built automatically from the sample metadata (additive model of the study variables)")
    block_text = (f" Samples of the same {'+'.join(block)} unit are repeated measures; their correlation was modelled "
                  "with a consensus within-unit correlation estimated across features by REML and generalized least "
                  "squares [3]." if block else "")
    ref = d.get("reference") or {}
    ref_text = ("; effects are expressed relative to " + ", ".join(f"{f} = {lv}" for f, lv in ref.items()) +
                ((", and" if len(ref) > 1 else " and") + " otherwise the first level in sorted order"
                 if len(ref) < len(d.get("factors", [])) else "")
                if ref else "; effects are expressed relative to the first level of each factor in sorted order")
    if netw.get("kind") == "real":
        net_text = (f"The feature network shown is the {b.network_name} used for grouping ({netw.get('n_nodes', 0):,} "
                    f"features, {netw.get('n_edges', 0):,} edges), drawn with a force-directed layout [13].")
    else:
        net_text = (f"Because {gm} does not produce a network, a network was derived for display by linking each "
                    f"grouped feature to its {netw.get('k')} most correlated grouped features "
                    f"({netw.get('n_edges', 0):,} edges), drawn with a group-in-a-box layout [14].")
    rho_text = (f" with one common within-unit correlation ({st.get('joint_block_correlation') or 0:.2f})"
                if block else "")
    joint = (f" Sets whose features span data types were tested jointly across them{rho_text}: the self-contained test on the "
             "members' effects divided by their posterior residual standard deviations, the competitive test on the "
             "z-scores of each data type, centred and scaled within the data type and then pooled; every other set in its own data type."
             if st.get("joint") else " Each set was tested in each data type where it had enough features.")
    voom_text = ("; raw RNA-seq counts used voom weights [2]"
                 if any(mm.get("method") == "voom" for mm in b.models.values()) else "")
    excl = _term_exclusions(es)
    set_excl = f" Every Knowledge Group analysis excluded {excl}." if excl else ""
    return f"""
Feature abundances were modelled per data type on per-sample log2 values of every feature that passed the presence
and magnitude filters and the replicate outlier filter: log2 counts per million (voom definition, effective library sizes from median-of-ratios size
factors) for raw transcript counts, the supplied values for pre-normalized data, and log2 intensities for metabolites
and proteins, in which values not detected were set to two thirds of the lowest detected value of their table
(chromatography/polarity) before log transformation.{_mx_input_text(b)} No
features were removed for low variance. {_outlier_text(b)} Variance-based selection was applied only to the data used for grouping. For grouping,
correlation, and display, each feature's log2 values were z-scored across {'condition medians' if m.get('replicate_pairing') == 'unpaired' else 'samples'} to put all data
types on one scale; these integrated z-scores were not used in any test. The experimental design was
{design_src}: `{d.get('formula', '')}`{ref_text}.{block_text} Linear models were fitted with empirical-Bayes variance moderation
(limma method [1]) using {_model_text(b)}{voom_text}. Comparisons were linear
combinations of estimated marginal means [4] (level means averaged with equal weight over the other factors): {_comparisons_text(b)}.
Moderated t tests were used for one-degree-of-freedom comparisons and moderated F tests for several; comparisons
that the sampled factor combinations could not estimate were not tested. P-values were adjusted with the
Benjamini-Hochberg procedure [5] within each comparison and data type. Data Groups
({gm}) and Knowledge Groups (features sharing one annotation) with at least {cfg.get('min_set_size', 3)}
features were tested on the same model for every one-degree-of-freedom comparison, once each: Data Groups
with a self-contained, directional set test (fry [6,7]) and Knowledge Groups with a competitive set test (camera [8], on the
features' moderated t statistics converted to z-scores, with a preset inter-feature correlation of
{stt.CAMERA_INTER_FEATURE_COR}).{joint}{set_excl} P-values were adjusted within each comparison and annotation type
(or across Data Groups). {_covariation_paragraph(b)}
Metabolite features sharing the structure part of the InChIKey of their best library match
were counted once (best library score) in the set tests, the coherence and enrichment tests, and the counts per
Data Group. {net_text} Features that co-vary with a
Knowledge Group, a Data Group, or a single feature (the bait) were ranked by the Pearson correlation of
their integrated z-scores with the bait's profile (for a Knowledge Group or Data Group, its eigengene [12]) [11]; no
test was applied. For a Knowledge Group or Data Group bait, each member's correlation with the eigengene of the other
members was reported as a yardstick, with the AUROC of these held-out members against all non-member features.{_context_text(b)}
{_factor_paragraph(b)}Significance was assessed at FDR < {fdr}.
""".strip()


def _enrichment_text(b) -> str:
    """This bundle's distinct grouped feature sets enriched in a Data Group at the run's FDR."""
    n_tests = int(b.term_enrichment.get("n_tests", 0))
    if not n_tests:
        return ""
    t = kt.enriched_terms(b, b.fdr)
    return (f" This bundle: {n_tests:,} distinct grouped feature sets tested, {len(t):,} enriched at FDR < {b.fdr} "
            f"({int(t['enrichment_n_same'].sum()) if len(t) else 0:,} Knowledge Groups) in "
            f"{t['enrichment_group'].nunique() if len(t) else 0:,} Data Groups.")


def _covariation_paragraph(b) -> str:
    cv = b.term_covariation or {}
    en = b.term_enrichment or {}
    n, n_max = cv.get("n_random_sets", 1000), cv.get("max_random_sets", 100_000)
    return (f"For each Knowledge Group with at least {cv.get('min_set_size', 3)} features, coherence (the mean "
            "Pearson correlation between its members' integrated z-scores) was tested against random feature sets "
            "with the same number of features per data type, drawn from the features carrying the same annotation "
            "type: the p-value was (1 + r)/(1 + n), for r of n random sets at least as coherent [10], with "
            f"n = {n:,}, increased tenfold up to {n_max:,} while fewer than {cv.get('min_exceed', 10)} random sets "
            "reached the observed coherence (sequential Monte Carlo [22]). Knowledge Groups with identical features "
            "were tested once, and p-values were adjusted within each annotation type over these distinct feature "
            "sets [5]. Whether each Knowledge Group's grouped features were concentrated in one Data Group was "
            f"tested once per Knowledge Group with at least {en.get('min_grouped', 3)} grouped features (enrichment "
            "test): each Data Group holding at least two of its grouped features was scored by the probability of "
            "at least as many there under random allocation, a hypergeometric tail per data type combined by "
            "convolution (a Data Group with one of them scored 1), and the smallest score over the Data Groups was "
            "compared with those of random sets of grouped features with "
            "the same number per data type, drawn from the grouped features carrying the same annotation type "
            "(min-p over Data Groups [23]; p-values as above). Knowledge Groups with identical grouped features "
            "were tested once, and p-values were adjusted once across all annotation types over these distinct "
            "sets [5]. Noise / unassigned features were not a Data Group.")


def _term_exclusions(es: dict) -> str:
    """The term filters of every Knowledge Group analysis, as a phrase ('' when none)."""
    bits = []
    if es.get("exclude_global_maps"):
        bits.append("KEGG global maps (map011xx/map012xx)")
    if es.get("max_term_fraction"):
        bits.append(f"Knowledge Groups covering more than {es['max_term_fraction']:.0%} of the annotated features "
                    "of their type")
    return and_list(bits)


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:g}%"


def _factor_section(b) -> str:
    lf = b.latent
    head = "#### Latent Factors\n\n"
    if not b.factors_available:
        reason = lf.get("skipped") or "the latent_factors stage has not run for this analysis"
        return head + f"Not fitted for this run: {reason}."
    tr, st, tests = lf.get("training", {}), lf.get("settings", {}), lf.get("tests", {})
    feats = ", ".join(f"{ds} {n:,}" for ds, n in tr.get("features_per_view", {}).items())
    unit = tests.get("unit")
    df_text = (f"This run: block {unit}, {tests.get('df_between')} df between units, {tests.get('df_within')} within."
               if unit and unit != "sample" else f"This run: no block, {tests.get('df_within')} residual df.")
    return head + f"""*In short: a few axes of variation found in all data types at once, without the sample labels; each is
then related to the design.*

* **What a factor is.** A soft view of question 2: MOFA+ (Argelaguet *et al.* 2018, 2020) writes every data type as
  a few latent factors (one score per sample) times feature weights, plus noise, so a feature has a weight on every
  factor instead of belonging to one Data Group. A factor that explains at least {_pct(st.get('shared_min_r2'))} of
  the variance of two or more data types is *shared*: one process seen in several omic layers. Otherwise it is
  *specific* to the data type it explains.
* **Inputs.** The log2 abundance of each data type (section 1), not the integrated z-scores: the features selected
  for grouping, at most {st.get('max_features_per_view', 5000):,} most variable per type (this run: {feats}), with
  values that were not detected left missing instead of set to the floor. Samples are matched across data types by the link
  table (paired runs only; a sample missing one data type is kept).
* **Fit.** {st.get('n_factors')} starting factors; factors explaining less than {_pct(st.get('drop_r2'))} of every data
  type are dropped (this run: {tr.get('n_factors')} kept, {tr.get('n_shared', 0)} shared). {st.get('n_restarts')}
  restarts with different seeds; the best (highest ELBO) is kept. Stability = median over the other restarts of a
  factor's best absolute correlation with their factors; below {tr.get('stable_min', 0.8):.2f} the factor depends on
  the random start and should not be interpreted.
* **Factor vs design.** One generalized least squares fit of each factor's scores on the design, with that factor's own
  REML within-block correlation, and ordinary t (one df) or F tests. The degrees of freedom are between-within
  (Schluchter & Elashoff 1990): a comparison of levels that differ between blocks (e.g. lineages, with organisms as
  blocks) is tested on the number of blocks minus the between-block coefficients, not on the number of samples. BH
  across factors within each comparison. {df_text}
* **Design R²** (descriptive, least squares): the share of a factor's variance explained by the whole design, by
  each model term (dropped together with the interactions that contain it, "treatment (with its interactions)",
  since a main effect without its interactions is not well defined), and by the block beyond the design.
* **Weights.** Each feature's weight, and its weight divided by the standard deviation of its data type's weights
  (standardized weight), for the features with the largest weights."""


def _factor_paragraph(b) -> str:
    if not b.factors_available:
        return ""
    lf = b.latent
    tr, st, tests = lf.get("training", {}), lf.get("settings", {}), lf.get("tests", {})
    unit = tests.get("unit")
    df_text = (f"with between-within degrees of freedom ({tests.get('df_between')} between {unit} units, "
               f"{tests.get('df_within')} within) [17]" if unit and unit != "sample"
               else f"on {tests.get('df_within')} residual degrees of freedom")
    return (f"Shared and data-type-specific axes of variation were estimated with MOFA+ [15,16] on the log2 data of "
            f"each data type (features selected for grouping, at most {st.get('max_features_per_view', 5000):,} most "
            f"variable per type, values below detection left missing; "
            f"{st.get('n_factors')} starting factors, factors explaining less than {_pct(st.get('drop_r2'))} of every "
            f"data type dropped, best of {st.get('n_restarts')} restarts); {tr.get('n_factors')} factors were kept, "
            f"{tr.get('n_shared', 0)} explaining at least {_pct(st.get('shared_min_r2'))} of two or more data types. "
            f"Each factor was tested against the design by generalized least squares with its own within-block "
            f"correlation, {df_text}, adjusted across factors within each comparison. ")


def _warnings(b):
    out = [ui.note(n, "warn") for n in b.design.get("notes", [])]
    skipped = b.manifest.get("skipped_comparisons", [])
    if skipped:
        out.append(ui.note("Not tested (not estimable from the sampled combinations): " + "; ".join(skipped), "warn"))
    if not b.set_info.get("joint") and b.set_info.get("joint_reason"):
        out.append(ui.note(f"Set tests were run per data type only: {b.set_info['joint_reason']}."))
    return out


def layout(b, params):
    m = b.manifest
    cfg = m.get("config", {})
    es = m.get("term_filters", {})
    n_tests = m.get("n_tests", {})
    d = b.design
    cu = m.get("counting_units", {})
    cv = b.term_covariation
    en = b.term_enrichment
    gm = m.get("grouping_method")
    model_rows = "\n".join(f"| {ds} | {mm.get('method')} | {mm.get('n_samples')} | {mm.get('n_features', 0):,} | "
                           f"{mm.get('block') or '–'} | "
                           f"{'%.2f' % mm['block_correlation'] if mm.get('block_correlation') is not None else '–'} | "
                           f"{'∞' if mm.get('df_prior_infinite') else '%.1f' % mm['df_prior'] if mm.get('df_prior') is not None else '–'} |"
                           for ds, mm in b.models.items())
    body_shared = f"""
#### How to read the results

* **Effect = level minus reference, on the log2 scale.** `pH9 vs pH7` is pH9 − pH7: +1 means twice as high at pH9,
  adjusted for the other factors. "Reverse direction" shows the same result the other way round.
* **padj < FDR = significant**, with Benjamini-Hochberg per comparison and data type. The sidebar FDR (default
  {cfg.get('fdr', 0.05)}) only changes what is highlighted. **Significant is not large:** read the effect next to
  padj (volcano plots show both).
* **Repeated measures.** An effect that differs between cultures (or other units) is replicated by cultures: 6
  cultures give 3 vs 3, however often each was sampled.
* **Not tested:** co-varying feature rankings, eigengene profiles, networks, the sample map, and the Knowledge Group
  counts on each Data Group and Knowledge Group. They suggest hypotheses.

#### What each tab answers

| Question | Method (section) | Tab |
|---|---|---|
| 1. How did the design variables, alone and together, affect features and biological processes? | Features: the linear model of the design (section 2). Processes: one set test per Data Group and Knowledge Group on the same model (Experimental Design Significance) | Experimental Design Significance; Features, Data Groups, and Knowledge Groups ("Split by" shows two factors together) |
| 2. Which features, of the same and of different omic layers, co-vary across the conditions? | The run's Data Groups (no test); MOFA+ latent factors | Data Groups, Latent Factors |
| 3. Which features share a pathway, reaction, or module, including across omic layers? | Annotations; KEGG and ModelSEED give genes and metabolites shared IDs (no test) | Knowledge Groups ("Shared across data types") |
| 4. Which unannotated features co-vary with a pathway, reaction, annotation, Data Group, or feature? | Ranking by correlation with the bait's profile (no test) | Discover Relationships |
| 5. Do the Knowledge Groups co-vary in the data, and are their grouped features concentrated in one Data Group? | The coherence test (Knowledge Groups) and the enrichment test (Data Groups) | Knowledge Groups (Coherence Leaderboard); Data Groups (Enrichment Leaderboard) |

#### 1. The data: three forms, and where each is used

*In short: every test uses each feature's own log2 abundance; the z-scores that put all data types on one scale are
used only to group, correlate, and draw.*

{_data_forms(b)}

* **log2 abundance.** Raw transcript counts: log2 counts per million, log2((count + 0.5) / (N + 1) × 10⁶), with
  effective library sizes N from median-of-ratios size factors (the voom definition). Pre-normalized data: as
  supplied. Metabolites and proteins: zeros are non-detects; after sample normalization, each is set to 2/3 of the
  lowest value detected in its table (one table per chromatography/polarity for metabolites), then log2 transformed.
  One floor per table, the same in every sample, with no randomness.
* **What the floor means for the tests.** A metabolite absent in every replicate of one condition has no spread
  there, so its test mainly says "absent here, present there", and its log2 FC is relative to the floor, not a
  measured abundance. Read such features through their detection by condition (Features).
* **Replicate outlier filter.** Before anything else, a feature is removed when one replicate departs from its
  replicate group (link-table `group`) more than chance allows: the largest studentized residual from the
  replicate-group means, tested on Student's t with a Bonferroni correction over replicates (Cook & Weisberg 1982;
  Grubbs' test when there is one replicate group, Grubbs 1969). The residuals carry no information about the
  replicate-group means, so for normal data the filter leaves the error rates of the tests unchanged (Bourgon *et
  al.* 2010). A replicate group in which no replicate detected the feature is not judged. No feature is removed for
  low variance, which would make the moderated tests anti-conservative with few replicates; variance-based selection
  only chooses the features used for grouping.{_outlier_status(b)}

#### 2. The linear model of the experimental design

*In short: one linear model per data type (limma); each comparison is a difference of model means, adjusted for the
other factors; variances borrow strength across features. Every test against the design uses it.*

* **Design.** Model: `{d.get('formula', '–')}` ({'from `user_settings.design` in project.yml' if d.get('source') == 'config' else 'automatic: an additive model of the link-table variables, without IDs, the bookkeeping columns `group`, `replicate`, and `unique_group`, columns that duplicate another, and combinations of other columns; set `user_settings.design` to choose'}).
  Categorical factors use treatment coding, continuous factors are centred, and interactions are pairwise products.
  A fixed factor that is constant within another (e.g. lineage within organism) is dropped, since its comparisons
  would compare specific levels of the finer factor; to test it, list it as a factor and the finer factor as the
  block.
* **Repeated measures.** When `design.block` names the sampled unit (e.g. `[treatment, replicate]` = one culture),
  the within-unit correlation is estimated per feature by restricted maximum likelihood and pooled into one
  consensus value per data type (trimmed mean on the Fisher-z scale; Smyth, Michaud & Scott 2005), and the model is
  fitted by generalized least squares. One value is right on average, but for a feature whose units differ much more
  than typical, comparisons between units look more significant than they are. The Experimental Design Significance
  tab warns when the correlation is not positive or is at least {RHO_HIGH:g}.
* **Variance moderation.** Each feature's residual variance is shrunk toward a prior that follows mean abundance
  (limma-trend; Smyth 2004); raw RNA-seq counts get voom precision weights instead (Law *et al.* 2014), estimated
  together with the block correlation (iterated once). The prior degrees of freedom (table below) say how much is
  borrowed; the Experimental Design Significance tab warns when they are below {MIN_DF_PRIOR:g} (almost nothing
  borrowed) or infinite (every feature given the trend's variance).
* **Comparisons** are linear combinations of estimated marginal means (Searle, Speed & Milliken 1980), so they are
  adjusted for the other factors even when the design is unbalanced.
  * Categorical factor: an F test of all levels (more than two levels) and every pairwise comparison, written
    "b vs a" = b minus a, with the reference level first ("Reverse direction" flips the sign).
  * Continuous factor: the slope (log2 change per unit).
  * Interaction: an interaction test plus simple effects ("b vs a | factor=level", or slopes per level). With two
    levels each, a difference of differences, e.g. (pH9 − pH7 at PM) − (pH9 − pH7 at AM): positive when the pH
    effect is larger at PM.
  * Named contrasts from `design.contrasts`, e.g. `treatment[pH9] - treatment[pH7] | timeofday=AM`.
  * A comparison that needs a factor combination that was never sampled is not tested. Two factors without an
    interaction that were not fully crossed are compared through the model's predictions for the unsampled
    combinations, which assume the effects add up; the design notes at the top of this page name them.

| Data type | Method | Samples | Features | Block | Block correlation | Prior df |
|---|---|---|---|---|---|---|
{model_rows}

#### 3. Redundant metabolite features

*In short: one compound measured several times counts once; likely adducts and isotopes are flagged.*

* **One compound, one count.** Features whose best library match has the same structure (first block of the
  InChIKey; stereoisomers are indistinguishable by MS) are one compound measured several times, typically in several
  chromatography/polarity modes. The feature with the best library score (then the higher mean abundance)
  represents it in the set tests, the coherence and enrichment tests, the counts per Data Group, and the co-varying
  feature lists; the others are marked "duplicate of" and keep their own feature tests. This run:
  {cu.get('n_compound_duplicates', 0):,} duplicate features.
* **Likely adducts and isotopes.** Within one chromatography/polarity mode, two features that co-elute (retention
  time within {cfg.get('adduct_rt_tol', 0.1)} min), correlate strongly across samples (r ≥ {cfg.get('adduct_min_r', 0.9)}),
  and differ in m/z by a known adduct, isotope, in-source loss, or dimer relation (within {cfg.get('adduct_ppm', 10)}
  ppm) are probably one compound. The derived feature is flagged (descriptive; nothing is removed). This run:
  {cu.get('n_adduct_flags', 0):,} flags.

{_context_section(b)}
"""
    body_tabs = f"""
### Methods by tab

One section per tab, in the order of the tabs. Each builds on the shared foundations above.

#### Experimental Design Significance

*In short: features, Data Groups, Knowledge Groups, and latent factors against each comparison of the design.*

* **Features.** The moderated t (two levels, a slope, a contrast) or F (all levels of a factor, an interaction) of
  the linear model (section 2): a volcano plot, or ranked F statistics. BH within each comparison and data type, so
  a strong response of one data type does not relax the threshold for another. This bundle:
  {n_tests.get('moderated t', 0):,} moderated t and {n_tests.get('moderated F', 0):,} moderated F tests.
* **Data Groups and Knowledge Groups: one set test per set.** Sets are tested on the same model and comparisons as
  single features, on the members' per-sample log2 data (not an eigengene), once for every one-degree-of-freedom
  comparison.
  * **Data Groups: self-contained set test** (limma's fry; Wu *et al.* 2010; Giner & Smyth 2016), directional. A
    Data Group's members were put together because they co-vary, so the question is whether the Data Group as a
    whole responds. The test works in the residual space of the model, so it respects the block and the
    correlation between members.
  * **Knowledge Groups: competitive set test** (limma's camera; Wu & Smyth 2012), on the members' moderated t
    converted to z-scores, with a small preset correlation between members ({stt.CAMERA_INTER_FEATURE_COR},
    limma's default; an estimate per Knowledge Group from few residual degrees of freedom is noisy and very
    conservative). When the design shifts many features, a self-contained test calls almost every large Knowledge
    Group significant; the competitive test picks out those that stand out.
  * **One scope per set.** {'A set whose features span data types is tested jointly across them (one common block correlation); every other set in its own data type. To pool data types, the self-contained test divides each member effect by its posterior residual standard deviation, and the competitive test standardizes the z-scores within each data type, so a shift of a whole data type (e.g. most metabolites higher at one pH) does not make its Knowledge Groups look significant.' if b.set_info.get('joint') else 'Each set is tested in each data type where it has enough features (no joint test: ' + (b.set_info.get('joint_reason') or 'single data type') + ').'}
  * Sets need at least {cfg.get('min_set_size', 3)} features with complete data in their scope, one per compound
    (section 3). Effect = mean log2 FC of the members. BH within each comparison and annotation type (the Data
    Groups are one family). This bundle: {n_tests.get('fry', 0):,} self-contained tests on
    {b.set_info.get('n_groups_tested', 0):,} Data Groups and {n_tests.get('camera', 0):,} competitive tests on
    {b.set_info.get('n_terms_tested', 0):,} Knowledge Groups.
* **Latent factors.** Each factor's scores against the design (Latent Factors, below).

#### Features

*In short: one feature's annotations, abundance, tests, and surroundings; nothing here is a new test.*

* **Abundance across metadata.** "log-scale abundance" plots the log2 abundance, "integrated z-score" the z-scores
  (section 1).
* **Tests.** The feature's moderated t or F for every comparison (section 2).
* **Detection rate.** The share of each condition's
  samples{(' (' + m['condition_column'] + ')') if m.get('condition_column') else ''} that detected the feature
  (metabolites and proteins with non-detects). *On/off by condition*: detected in at least
  {cfg.get('condition_specific_rate', 0.8):.0%} of one condition's samples and in none of another's.
* **Flags.** "Same compound as" and "likely adduct/isotope of" (section 3).
* **Surroundings.** Network neighbours (Data Groups, below), latent-factor weights (Latent Factors, below), and its
  molecular family or genome neighbourhood{' (section 4)' if _context_section(b) else ''}.

#### Data Groups

*In short: the run's groups of co-varying features, described here without a test; the enrichment test asks which
Knowledge Groups have their grouped features concentrated in one.*

* **How they are formed.** The run's grouping method ({gm}) groups the features selected for grouping
  (variance-based selection, without the sample labels) by their integrated z-scores (section 1). A feature joins
  at most one Data Group; those left out are noise / unassigned. The grouping is not a test.
* **Feature network** (Groups Visualization). {_network_section(b)}
* **Per Data Group** (Group Table, Group Highlight; descriptive). Coherence: the mean correlation between its
  members. Eigengene: the first principal component of the members' z-scores (Langfelder & Horvath 2008), drawn as
  its profile; kME: a member's correlation with it. The Knowledge Groups its members belong to, with the share of
  each held here. Its response to the design is its self-contained set test (Experimental Design Significance).
* **Enrichment test** (Enrichment Leaderboard, and each Data Group in Group Highlight). For every Knowledge Group
  with at least {en.get('min_grouped', 3)} grouped features (one per compound; noise / unassigned is not a Data
  Group): one test of whether they are concentrated in one Data Group, not one test per Knowledge Group and Data
  Group pair. It uses only which Data Group each grouped feature joined, not abundances.
  * Each Data Group is scored by the probability of at least as many of the Knowledge Group's grouped features in it
    if they had been dealt at random among the grouped features: a hypergeometric tail per data type, combined by
    convolution, so a Data Group made mostly of one data type does not attract every Knowledge Group of that type.
    The smallest score is the statistic, and its Data Group is reported as the best.
  * A Data Group holding only one of the Knowledge Group's grouped features scores 1: one feature is not
    concentration. Otherwise a lone feature in a small Data Group scores near zero and wins, for the Knowledge Group
    and for most random sets alike, and real concentration in a large Data Group is drowned out. A Knowledge Group
    with no two grouped features in one Data Group gets p = 1.
  * p = (1 + *r*) / (1 + *n*) for *r* of *n* random sets of grouped features (same number per data type, drawn from
    the grouped features carrying the same annotation type) whose best score is at least as small (min-p over the
    Data Groups; Westfall & Young 1993; Phipson & Smyth 2010). {en.get('n_random_sets', 1000):,} random sets are
    drawn, then ten times as many while fewer than {en.get('min_exceed', 10)} reach the Knowledge Group, up to
    {en.get('max_random_sets', 100_000):,} (sequential Monte Carlo; Besag & Clifford 1991). This accounts for picking
    the best of many Data Groups, for their sizes, and for only part of the features being grouped.
  * Knowledge Groups with identical grouped features, of any annotation type, are one test. **One BH across all
    annotation types** ({int(en.get('n_tests', 0)):,} tests in this run): enriched Knowledge Groups of every type are
    read together, and a correction per type would, with few true hits, let a false call through in about half of
    the runs.{_enrichment_text(b)}
  * **Few enriched Knowledge Groups is usual.** A pathway's enzymes and metabolites can respond in different
    directions and at different times, a metabolite takes part in many pathways, and each feature joins one Data
    Group only (in gene networks, guilt by association is the exception rather than the rule; Gillis & Pavlidis
    2012). An enriched Knowledge Group describes some of a Data Group's members, never the Data Group, so Data Groups
    are not named after pathways.

#### Knowledge Groups

*In short: features grouped by prior knowledge, one annotation each; the coherence test asks whether a Knowledge
Group's features move together in the data.*

* **What they are.** All features with one annotation, for {len(b.ann_types)} annotation types. KEGG and ModelSEED
  give genes and metabolites shared IDs (e.g. a reaction with its enzyme's transcripts and its metabolites), so a
  Knowledge Group can link omic layers ("Shared across data types"). Each compound counts once (section
  3).{(' Every Knowledge Group analysis excludes ' + _term_exclusions(es) + '.') if _term_exclusions(es) else ''}
* **Two tests on each Knowledge Group.** They answer different questions; a Knowledge Group can pass either, both,
  or neither.

| | Coherence test | Enrichment test |
|---|---|---|
| Question | Do the Knowledge Group's features rise and fall together? | Are its grouped features concentrated in one Data Group? |
| Uses | The abundance profiles of all its features, grouped or not | Only which Data Group each of its grouped features joined |
| Depends on the grouping | No | Yes |
| Compared with | Random sets of features of the same data types and annotation type | Random sets of grouped features of the same data types and annotation type |
| Correction | BH within each annotation type, over distinct feature sets | One BH across all annotation types, over distinct grouped feature sets |
| Shown | Knowledge Groups tab: the coherence leaderboard, and each Knowledge Group in Group Highlight | Data Groups tab: the enrichment leaderboard, and each Data Group in Group Highlight |

* **Coherence test** (Coherence Leaderboard, and each Knowledge Group in Group Highlight). For every Knowledge Group
  with at least {cv.get('min_set_size', cfg.get('min_set_size', 3))} features (one per compound): the mean Pearson
  correlation between its features' integrated z-scores across samples, the same measure as a Data Group's
  coherence. It is signed: members that move in opposite directions cancel, so a Knowledge Group split into two
  opposite camps scores low even when it responds (its competitive set test and profile show that).
  * Random sets have the same number of features of each data type, drawn from the features carrying the same
    annotation type (for a KEGG pathway, features with any KEGG pathway), so what such features share in general,
    e.g. metabolic genes that respond together, does not make every pathway look coherent.
  * p = (1 + *r*) / (1 + *n*) for *r* of *n* random sets at least as coherent (Phipson & Smyth 2010).
    {cv.get('n_random_sets', 1000):,} random sets are drawn, then ten times as many while fewer than
    {cv.get('min_exceed', 10)} reach the Knowledge Group, up to {cv.get('max_random_sets', 100_000):,} (sequential
    Monte Carlo; Besag & Clifford 1991), so the most coherent Knowledge Groups get p-values small enough to pass
    correction.
  * Knowledge Groups of one annotation type with identical features (e.g. reactions assigned through one EC number)
    are one test; BH within each annotation type over these **distinct feature sets**.
  * Small Knowledge Groups need a high coherence to pass, while a large one can pass with a mean correlation of a few
    hundredths, so shares are also given per Knowledge Group size (5 features or fewer, 6–20, more than 20; the
    chart on the Coherence Leaderboard): compare annotation types within one size. Counts per annotation type are in
    "Annotation types at a glance" (Group Table).
* **Response to the design.** Each Knowledge Group's competitive set test (Experimental Design Significance), and
  its eigengene drawn as its profile.

{_factor_section(b)}

#### Discover Relationships

*In short: which features follow the profile of a pathway, Data Group, or feature? A ranking, checked against how
well the bait's own members would be found.*

* **Bait.** A Knowledge Group of any annotation type, a Data Group, or a single feature. Its profile is the feature's
  integrated z-scores, or for a Knowledge Group or Data Group the eigengene of its members' z-scores (one feature
  per compound), signed to follow the members' mean.
* **Ranking.** Every integrated feature of every data type, grouped or not, by its Pearson correlation (rho) with
  the bait's profile; optionally by |rho|, so anti-correlated features count too. The page lists unannotated
  features by default; rank and percentile are among all integrated features. **Nothing is tested**: co-variation
  includes a shared response to the design (two features that both rise with pH correlate whether or not they work
  together), so the list is a set of hypotheses, ordered.
* **Yardstick (Knowledge Groups and Data Groups).** Guilt by association often fails (Gillis & Pavlidis 2012), so
  each member's correlation with the eigengene of the *other* members is computed (at most {bt.MAX_HELD_OUT}
  members, a seeded sample of larger sets). Its median ("typical member rho") is the bar a candidate has to reach to
  look like a member. The AUROC of these held-out members against every other feature ("member recovery") says
  whether the members co-vary at all; below {bt.WEAK_AUROC} the page warns that the candidates are unreliable.
* The ranking uses every integrated feature, not network neighbours, so it also works when the network links only
  different data types (e.g. genes to metabolites).{' Context columns: section 4.' if _context_section(b) else ''}

### Methods text for this run

Ready to adapt for a publication. Numbers and settings are filled in from this bundle.
"""
    return html.Div([
        ui.page_header("Methods", "Every statistic in the explorer and why it was chosen: first the foundations "
                                  "every tab shares, then one section per tab, then a methods paragraph for this "
                                  "run."),
        html.Div([
            *_warnings(b),
            dcc.Markdown(SHARED_HEAD + GLOSSARY, className="methods-md"),
            dcc.Markdown(body_shared, className="methods-md"),
            dcc.Markdown(body_tabs, className="methods-md"),
            html.Div(dcc.Markdown(_run_paragraph(b)), className="methods-paragraph"),
            dcc.Markdown("### References\n" + REFERENCES, className="methods-md mt-3"),
            html.Div(f"Explorer bundle schema {m.get('schema_version')}, built {m.get('built_at')}.",
                     className="small text-secondary mt-3"),
        ], className="methods"),
    ])


def register(app, b):
    return None

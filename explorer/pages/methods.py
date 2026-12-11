"""Methods: every statistic used in the explorer, in plain language, plus a paragraph for this run."""
from __future__ import annotations

from dash import dcc, html

from explorer import bait as bt
from explorer import components as ui
from tools.explorer_bundle import settests as stt

GLOSSARY = """
#### Glossary

| Word | Meaning |
|---|---|
| **Feature** | One measured entity after integration: a transcript (gene), a protein or a metabolite. |
| **Data type** | The omics layer a feature comes from: transcriptomics (tx), proteomics (px) or metabolomics (mx). |
| **Design** | The experimental factors, their interactions, the repeated-measures block and the comparisons to test (`user_settings.design` in `project.yml`; automatic when absent). |
| **Factor / level** | A sample metadata column used in the design (e.g. *treatment*) and one of its values (e.g. *pH9*). |
| **Block / unit** | The unit that was sampled repeatedly, e.g. one culture sampled on several days. Samples of one unit are correlated (repeated measures), so they are not independent replicates: an effect that differs between units, such as the treatment of a culture, is replicated by units. |
| **Reference level** | The level other levels are compared with: the first in sorted order (pH7 before pH9, day 1 before day 2) unless `design.reference` names another. Every effect is a level minus the reference. |
| **Estimated marginal mean** | The mean the model predicts for a level, averaged with equal weight over the levels of the other factors. Comparisons of these means are adjusted for the other factors. |
| **log2 FC** | log2 fold change: the difference between two estimated marginal means on the log2 scale, level minus reference (`pH9 vs pH7` = pH9 − pH7; 1 = twice as abundant at pH9, −1 = half). |
| **limma** | The standard linear-model method for omics data: "moderated" tests borrow variance information across all features (section 2). |
| **Moderated t / F** | limma's statistics: t for one comparison (two levels, a slope or a contrast), F for several at once (all levels of a factor, an interaction). |
| **voom** | Precision weights for RNA-seq counts, from the mean-variance trend of log2-CPM values. |
| **fry / camera** | Set tests on the same model: fry asks whether a set's features respond together (self-contained; used for data-driven groups); camera whether they respond more than the other features of their data type (competitive; used for knowledge-driven groups). |
| **Self-contained vs competitive** | A self-contained test asks "does this set respond at all?"; a competitive test asks "does it respond more than other features?". When the design moves most features, nearly every set responds, so only the competitive question picks out particular pathways. |
| **Annotation / annotation type** | A database label of a feature (e.g. KEGG pathway map00195) and the database and kind of label (KEGG pathway, KO, EC, GO term, compound class, ...). Types marked by data type exist only for that data type. |
| **Knowledge-driven group** | All features with one annotation (e.g. every feature in map00195). Defined by prior knowledge, independent of the data. |
| **Data-driven group** | Features placed together by the run's grouping method because their abundances co-vary across samples. A feature belongs to at most one. |
| **Noise / grey** | Features that HDBSCAN (*noise*) or WGCNA (*grey*) did not assign to a data-driven group. |
| **Compound key** | The structure part of the InChIKey of the library hit that identifies a metabolite (its best match). Features that share it measure the same compound and count once. |
| **log2 abundance** | A feature's normalized per-sample abundance on the log2 scale (log2-CPM for transcripts, log2 intensity for metabolites and proteins). A difference of 1 is a two-fold change. All tests use it (section 1). |
| **z-score** | A feature's log2 abundance centred to mean 0 and scaled to SD 1 across samples (across condition medians in unpaired runs), so all data types share one scale. Used for grouping, correlations and display, never for tests (section 1). |
| **Eigengene** | The first principal component of a set's member z-scores: its shared profile. Displayed for groups and terms, and used as a set's profile when it is a bait (section 6); never tested. |
| **kME** | Correlation of a feature with its data-driven group's eigengene: how typical the feature is of its group. |
| **Coherence** | The mean correlation between the features of a set (a data-driven group or a term) across samples: how much they rise and fall together. For a term it is set beside random sets of features of the same data types and annotation type (section 4). |
| **Hypergeometric test** | Tests whether two sets overlap more than expected by chance (one-sided Fisher's exact test). Used for the terms over-represented in a data-driven group (section 4). |
| **AUROC** | Area under the ROC curve: the probability that a true member is ranked above a non-member (0.5 = random). |
| **p / padj / BH** | p-value / Benjamini-Hochberg adjusted p-value. |
| **FDR** | False discovery rate: the expected share of false calls among the results called significant. Calling every result with padj < 0.05 keeps it at 5%. |
| **Detection floor** | The value given to a metabolite or protein that was not detected in a sample: 2/3 of the lowest value detected in its table (chromatography/polarity), on the normalized scale (section 1). |
| **Network neighbour** | A feature directly connected to another feature in the feature network (section 5). |
| **Bait** | A term, a data-driven group or a single feature whose profile the other features are ranked against, to find features (often unannotated) that co-vary with it (section 6). |
| **Scope** | Where a set is tested: jointly across data types (a set whose features span them, paired runs) or in one data type. Each set is tested in one scope. |
| **Molecular family** | Metabolite features joined, directly or through each other, by GNPS2 molecular-network edges (similar MS/MS spectra, so probably related structures). Context only (section 9). |
| **Predicted formula** | A metabolite feature's molecular formula predicted from its spectra (BUDDY in GNPS2 Everything Bagel), kept only at an estimated FDR ≤ 5%, by network consensus or from a library match. Context only. |
| **Genome neighbourhood** | The genes near a gene on its chromosome or contig (from the GFF): neighbours in bacteria are often co-transcribed (operons) or in one biosynthetic cluster. Context only (section 9). |
| **Latent factor** | An axis of variation across samples found by MOFA+ from all data types at once: a score per sample and a weight per feature. *Shared* factors move several data types together; *specific* factors one data type (section 8). |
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
10. Rivals I, Personnaz L, Taing L, Potier M-C (2007). Enrichment or depletion of a GO category within a class of genes:
    which test? *Bioinformatics* 23(4):401-407. doi:10.1093/bioinformatics/btl633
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
            "samples")
    refs = ("Cook & Weisberg [18], Grubbs [9]). The filter depends only on the direction of the residuals, not on "
            "the group means or the residual variance, so it does not bias the tests [19].")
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
        prior = f", prior degrees of freedom {m['df_prior']:.1f}" if m.get("df_prior") is not None else ""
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
                "defined the data-driven groups. Positions come from a force-directed layout (Fruchterman-Reingold) "
                "on all edges." + b.drawn_edges_text())
    k = b.manifest.get("network", {}).get("k", 5)
    tree = "; the 'Clustering tree' view shows that" if b.native else ""
    return (f"The run's grouping method does not produce a network, so each grouped feature is linked to its {k} most "
            "correlated grouped features for display (a kNN network on integrated z-scores). It is not how the groups "
            f"were formed{tree}. Each group is drawn as its own cluster (group-in-a-box layout).")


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
    parts = ["#### 9. Context for unannotated features (display only)\n",
             "Nothing here is tested, and none of it counts as an annotation: an unannotated feature stays unannotated. "
             "It shows what surrounds a feature, so that a co-varying unannotated feature can be read through its "
             "annotated neighbours (\"View context\" in Find Co-varying Features; the Feature page).\n"]
    if mol.get("n_edges"):
        parts.append(f"* **Molecular network.** GNPS2 molecular-network edges (modified cosine of MS/MS spectra, after "
                     f"GNPS's topology filtering) between features of the analysis [20]: {mol['n_edges']:,} edges "
                     f"joining {mol.get('n_features', 0):,} metabolite features into {mol.get('n_families', 0):,} "
                     "molecular families (connected components, recomputed on the analysed features: isotopes and "
                     "filtered features are not in them). Neighbours in a family usually differ by a modification "
                     "(the Δm/z).")
    if has_formula:
        parts.append("* **Predicted formula.** From GNPS2 Everything Bagel (BUDDY [21]): accepted formulas at an "
                     "estimated FDR ≤ 1% or ≤ 5%, formulas agreed by a feature's network neighbours, or the library "
                     "match's formula; low-confidence predictions are left out.")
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
    listed = bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]
    return f" To help interpret unannotated features, {listed} were shown as context; they were not tested."


def _data_forms(b) -> str:
    """The three forms of the quantitative data and what each one feeds, as a markdown table."""
    unpaired = b.manifest.get("replicate_pairing") == "unpaired"
    across = ("the condition medians (this run is unpaired: one column per condition, so z-score plots, "
              "correlations, the grouping and the sample map are over conditions, not samples)"
              if unpaired else "samples")
    why_unpaired = (" In an unpaired run the z-scores are condition medians, with no replicates left to test."
                    if unpaired else "")
    return f"""| Form | What it is | Used for |
|---|---|---|
| **Raw input** (`filtered_data.csv`) | The supplied counts or intensities after the presence/magnitude filters.{_mx_input_text(b)} Raw input only: prenormalized data start in the log2 form. | The presence/magnitude filters and the sample size factors; detection (observed or not), which gives the detection rates, on/off by condition, the groups the replicate outlier filter does not judge (no replicate detected) and the values MOFA+ treats as missing; voom precision weights for raw transcript counts. Not plotted or tested in the explorer. |
| **log2 abundance** (`outlier_filtered_data.csv`; bundle `abundance_log`) | Each data type normalized and log2-transformed per sample: log2-CPM for transcripts; log2 intensity for metabolites and proteins, with non-detects set to 2/3 of their table's lowest detected value; the supplied log values for prenormalized data. A difference of 1 is a two-fold change; levels compare within a data type, not across. | The replicate outlier filter; **every test** against the design (features, data-driven and knowledge-driven groups), so every effect is a log2 fold change; ranking features for variance-based feature selection; MOFA+ (section 8); the "log-scale abundance" plot and the mean log2 abundance on the Features tab; adduct/isotope correlations (section 7). |
| **Integrated z-scores** (`integrated_data.csv`, grouped features `integrated_data_selected.csv`; bundle `abundance_z`) | Each feature's log2 abundance centred to mean 0 and scaled to SD 1 across {across}. Unitless, so all data types share one scale. | The data-driven grouping (the selected features; with `block_scale` each data type's block is weighted to equal total variance); the feature network (section 5); eigengenes, kME and the group and term profile plots; the co-varying feature ranking (section 6); the sample map and sample similarity (Overview); the "integrated z-score" plot on the Features tab. **Never tested.** |

* **Why two scales.** A test needs each feature's own units and variance: limma moderates every feature's variance
  and reports log2 fold changes, while z-scoring sets every feature's SD to 1 and removes its units. Grouping and
  correlation need all data types on one scale instead, which the z-scores give; z-scoring does not change the
  Pearson correlation between two features.{why_unpaired}"""


def _run_paragraph(b) -> str:
    m = b.manifest
    cfg = m.get("config", {})
    d = b.design
    es = m.get("enrichment_settings", {})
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
                (" and otherwise the first level in sorted order" if len(ref) < len(d.get("factors", [])) else "")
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
    joint = (f" Sets whose features span data types were tested jointly across them{rho_text}: fry on the members' "
             "effects divided by their posterior residual standard deviations, camera on the z-scores of each data "
             "type, centred and scaled within the data type and then pooled; every other set in its own data type."
             if st.get("joint") else " Each set was tested in each data type where it had enough features.")
    frac = es.get("max_term_fraction")
    frac_text = f", terms covering more than {frac:.0%} of the annotated features of their type" if frac else ""
    voom_text = ("; raw RNA-seq counts used voom weights [2]"
                 if any(mm.get("method") == "voom" for mm in b.models.values()) else "")
    excl = _term_exclusions(es)
    set_excl = f" Knowledge-driven groups excluded {excl}, as in the enrichment test." if excl else ""
    return f"""
Feature abundances were modelled per data type on per-sample log2 values of every feature that passed the presence
and magnitude filters and the replicate outlier filter: log2 counts per million (voom definition, effective library sizes from median-of-ratios size
factors) for raw transcript counts, the supplied values for pre-normalized data, and log2 intensities for metabolites
and proteins, in which values not detected were set to two thirds of the lowest detected value of their table
(chromatography/polarity) before log transformation.{_mx_input_text(b)} No
features were removed for low variance. {_outlier_text(b)} Variance-based selection was applied only to the data used for grouping. For grouping,
correlation and display, each feature's log2 values were z-scored across {'condition medians' if m.get('replicate_pairing') == 'unpaired' else 'samples'} to put all data
types on one scale; these integrated z-scores were not used in any test. The experimental design was
{design_src}: `{d.get('formula', '')}`{ref_text}.{block_text} Linear models were fitted with empirical-Bayes variance moderation
(limma method [1]) using {_model_text(b)}{voom_text}. Comparisons were linear
combinations of estimated marginal means [4] (level means averaged with equal weight over the other factors): {_comparisons_text(b)}.
Moderated t tests were used for one-degree-of-freedom comparisons and moderated F tests for several; comparisons
that the sampled factor combinations could not estimate were not tested. P-values were adjusted with the
Benjamini-Hochberg procedure [5] within each comparison and data type. Data-driven groups
({gm}) and knowledge-driven groups (features sharing one annotation) with at least {cfg.get('min_set_size', 3)}
features were tested on the same model for every one-degree-of-freedom comparison, once each: data-driven groups
with fry [6,7] (self-contained, directional) and knowledge-driven groups with camera [8] (competitive, on the
features' moderated t statistics converted to z-scores, with a preset inter-feature correlation of
{stt.CAMERA_INTER_FEATURE_COR}).{joint}{set_excl} P-values were adjusted within each comparison and annotation type
(or across data-driven groups). {_covariation_paragraph(b)} Over-representation of each knowledge-driven group in each
data-driven group was assessed with a one-sided exact test that stratifies the hypergeometric distribution by data
type (the sum over data types of hypergeometric counts, computed by convolution) [10]; the background was the grouped
features annotated with that type (knowledge-driven groups with fewer than {es.get('min_term_size', 2)} grouped
features{', KEGG global maps' if es.get('exclude_global_maps') else ''}{frac_text} excluded; data-driven groups with fewer
than {es.get('min_group_size', 2)} features{', and noise,' if m.get('n_noise') else ''} not tested), adjusted within
each annotation type over every term-group pair that could share a feature (pairs sharing none counted as p = 1).
Metabolite features sharing the structure part of the InChIKey of their best library match
were counted once (best library score) in enrichment and set tests. {net_text} Features that co-vary with a
knowledge-driven group, a data-driven group or a single feature (the bait) were ranked by the Pearson correlation of
their integrated z-scores with the bait's profile (for a group, its eigengene [12]) [11]; no test was applied. For a
group bait, each member's correlation with the eigengene of the other members was reported as a yardstick, with the
AUROC of these held-out members against all non-member features.{_context_text(b)}
{_factor_paragraph(b)}Significance was assessed at FDR < {fdr}.
""".strip()


def _covariation_text(b) -> str:
    """This bundle's share of scored terms that co-vary more than random features, per annotation type."""
    by = (b.term_covariation or {}).get("by_type") or {}
    parts = [f"{b.ann_label.get(at, at)} {v['n_covary']:,} of {v['n_scored']:,}"
             for at, v in by.items() if v.get("n_scored")]
    return (" This bundle, terms that co-vary more than random features: " + "; ".join(parts) + ".") if parts else ""


def _covariation_paragraph(b) -> str:
    cv = b.term_covariation or {}
    n, pct = cv.get("n_random_sets", 1000), cv.get("percentile", 95)
    return (f"For each knowledge-driven group with at least {cv.get('min_set_size', 3)} features, coherence (the mean "
            "Pearson correlation between its members' integrated z-scores) was compared with that of "
            f"{n:,} random feature sets with the same number of features per data type, drawn from the features "
            f"carrying the same annotation type; terms above the {pct}th percentile were reported as co-varying more "
            "than random features (descriptive, no test). The number of data-driven groups spanned by each term's "
            "grouped features was compared in the same way with random sets of grouped features.")


def _family_text(m: dict) -> str:
    """Size of each enrichment BH family, e.g. 'KEGG pathway 12,345 pairs; GO 67,890 pairs'."""
    fam = m.get("enrichment_family") or {}
    return "; ".join(f"{at} {n:,} pairs" for at, n in fam.items()) or "no enrichment tests"


def _term_exclusions(es: dict) -> str:
    """The term filters that the set tests share with the enrichment test, as a phrase ('' when none)."""
    bits = []
    if es.get("exclude_global_maps"):
        bits.append("KEGG global maps (map011xx/map012xx)")
    if es.get("max_term_fraction"):
        bits.append(f"terms covering more than {es['max_term_fraction']:.0%} of the annotated features of their type")
    return " and ".join(bits)


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:g}%"


def _factor_section(b) -> str:
    lf = b.latent
    head = "#### 8. Shared latent factors (MOFA+)\n\n"
    if not b.factors_available:
        reason = lf.get("skipped") or "the latent_factors stage has not run for this analysis"
        return head + f"Not fitted for this run: {reason}."
    tr, st, tests = lf.get("training", {}), lf.get("settings", {}), lf.get("tests", {})
    feats = ", ".join(f"{ds} {n:,}" for ds, n in tr.get("features_per_view", {}).items())
    unit = tests.get("unit")
    df_text = (f"This run: block {unit}, {tests.get('df_between')} df between units, {tests.get('df_within')} within."
               if unit and unit != "sample" else f"This run: no block, {tests.get('df_within')} residual df.")
    return head + f"""*In short: a few axes of variation found in all data types at once, without the sample labels; each is
then related to the design and to the terms whose features load on it.*

* **Why.** A second, soft view of question 2: a feature has a weight on every factor instead of belonging to one
  group, and each factor says which data types it moves (shared vs data-type-specific axes).
* **What a factor is.** MOFA+ (Argelaguet *et al.* 2018, 2020) writes every data type as a few latent factors
  (one score per sample) times feature weights, plus noise. A factor that explains at least
  {_pct(st.get('shared_min_r2'))} of the variance of two or more data types is *shared*: one process seen in several
  omics. Otherwise it is *specific* to the data type it explains. The factors are fitted without the sample labels.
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
* **Design R²** (descriptive, least squares): the share of a factor's variance explained by the whole design, the
  unique share of each term and the share of the block beyond the design. A factor's unique share is computed by
  dropping it together with the interactions that contain it ("treatment (with its interactions)"): a main effect
  without its interactions is not well defined.
* **Which terms load on a factor.** camera (Wu & Smyth 2012) with the factor's standardized weights as the feature
  statistic and the same preset inter-feature correlation as the term tests: do a term's features have larger
  (Up: they rise with the factor) or smaller (Down) weights than the other features? Only in the data types where the
  factor is active (it explains at least the "shared" threshold of their variance, or most of it for a factor active
  nowhere): elsewhere its weights are near zero and standardizing them would turn noise into loadings. One test per
  term: jointly across the active data types when the term spans them (each data type's weights centred and scaled
  first), otherwise in its data type; BH within each factor and annotation type.
* **Which data-driven groups line up with a factor** (descriptive): the correlation r of the group's eigengene with
  the factor scores, and the members' mean standardized weight. Not tested: groups and factors are both built from
  the same co-variation of the features, so the members' weights are strongly correlated and a p-value would have no
  clear null."""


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
            f"correlation, {df_text}, adjusted across factors within each comparison, and interpreted with camera [8] "
            "of annotation terms on its weights in the data types where it is active; data-driven groups were "
            "related to the factors descriptively (correlation of the group eigengene with the factor scores). ")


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
    es = m.get("enrichment_settings", {})
    n_tests = m.get("n_tests", {})
    d = b.design
    cu = m.get("counting_units", {})
    cv = b.term_covariation
    pct = int(cv.get("percentile", 95))
    model_rows = "\n".join(f"| {ds} | {mm.get('method')} | {mm.get('n_samples')} | {mm.get('n_features', 0):,} | "
                           f"{mm.get('block') or '–'} | "
                           f"{'%.2f' % mm['block_correlation'] if mm.get('block_correlation') is not None else '–'} | "
                           f"{'%.1f' % mm['df_prior'] if mm.get('df_prior') is not None else '–'} |"
                           for ds, mm in b.models.items())
    body = f"""
#### How to read the results

* **Effect = level minus reference, on the log2 scale.** `pH9 vs pH7` is pH9 − pH7: +1 means twice as high at pH9.
  The reference is the first level in sorted order unless `design.reference` names another; "Reverse direction"
  shows the same result the other way round. Effects are adjusted for the other factors (averaged over their levels).
* **padj < FDR = significant.** Benjamini-Hochberg keeps the expected share of false calls among the significant
  results at the FDR (sidebar). The correction is per comparison and per data type.
* **Significant is not large.** Read the effect next to padj (volcano plots show both).
* **Groups vs terms.** fry (data-driven groups): does the group as a whole move? camera (terms): do the term's features
  move more than other features of their data type? "Up" is relative to a typical feature.
* **Repeated measures.** An effect that differs between cultures (or other units) is replicated by cultures: 6
  cultures give 3 vs 3, however often each was sampled.
* **Non-detects.** A metabolite absent in one condition sits at the detection floor there: its p-value says "absent
  here, present there", and its fold change is relative to the floor, not a measured abundance.
* **No test** on: co-varying feature rankings, eigengene profiles, networks, the sample map, group-to-factor
  correlations, term coherence and spread. They suggest hypotheses.
* **Groups are not named after pathways.** A data-driven group's members can carry many functions; the terms
  over-represented among them describe some members, not the group.

#### What each page answers

| Question | Method | Where |
|---|---|---|
| 1. How did the design variables, alone and together, affect features and biological processes? | Features: linear model of the design per data type (limma; voom for raw counts; repeated-measures block), moderated t / F of estimated-marginal-mean comparisons, interactions and simple effects (section 2). Processes: one set test per group (fry) and term (camera) on the same model (section 3) | Feature-Metadata Associations; Features, Data-Driven and Knowledge-Driven Groupings ("Split by" shows two factors together) |
| 2. Which features, of the same and of different omics, co-vary across the conditions? | The run's data-driven groups (no test); MOFA+ latent factors as a soft, cross-omic view (section 8) | Data-Driven Groupings, Latent Factors |
| 3. Which features share a pathway, reaction or module, including across omics? | Annotations; KEGG and ModelSEED layers give genes and metabolites shared IDs (no test) | Knowledge-Driven Groupings ("Shared across data types") |
| 4. Which unannotated features co-vary with a pathway, reaction, annotation, data-driven group or feature? | Ranking by correlation with the bait's profile, with a leave-one-out yardstick (no test; section 6) | Find Co-varying Features |
| 5. Do the knowledge-driven terms co-vary in the data, and how do their features spread over the data-driven groups? | Each term's coherence against random sets of features of the same data types and annotation type, and the groups it spans against random features (no test). Terms over-represented in one group: stratified exact test (section 4) | Knowledge-to-Data Comparison, Knowledge-Driven Groupings; over-represented terms on each group's page (Data-Driven Groupings) |

P-values are corrected with the Benjamini-Hochberg false discovery rate (FDR); the FDR in the sidebar (default
{cfg.get('fdr', 0.05)}) only changes what is highlighted.

#### 1. The data: three forms, and where each is used

*In short: every test uses each feature's own log2 abundance; the z-scores that put all data types on one scale are
used only to group, correlate and draw.*

{_data_forms(b)}

* **The tests use the per-sample log2 data of every integrated feature**, not the integrated z-scores and not only
  grouped features. These are the features that passed the presence/magnitude filters and the replicate outlier
  filter of their data type; the same features make up the integrated data.
  * Raw transcript counts: log2 counts per million, log2((count + 0.5) / (N + 1) × 10⁶), with effective library sizes
    N from median-of-ratios size factors (the voom definition), so effects are log2 fold changes.
  * Pre-normalized data: used as supplied (log scale).
  * Metabolites and proteins: log2 intensities. Zeros are non-detects: after sample normalization, each is set to 2/3
    of the lowest value detected in its table (one table per chromatography/polarity for metabolites), then log2
    transformed. One floor per table, the same in every sample, with no randomness. Floor values enter the tests;
    where they were needed is shown as detection rates and "Detection by condition" (Features tab).
  * **What the floor means for the tests.** A metabolite absent in every replicate of one condition has no spread
    there, so its test mainly says "absent here, present there", and its log2 FC is relative to the floor, not a
    measured abundance. Read on/off metabolites through their detection by condition.
* **Features with inconsistent replicates are removed before everything else.** A feature is removed when one
  replicate departs from its replicate group (link-table `group`) more than chance allows: the largest studentized
  residual from the replicate-group means, tested on Student's t with a Bonferroni correction over samples (Cook &
  Weisberg 1982; Grubbs' test when there is one group, Grubbs 1969). The residuals carry no information about the
  group means and the test does not depend on their size, so for normally distributed data the filter is independent
  of the tests below and leaves their error rates unchanged (Bourgon *et al.* 2010). A group in which no replicate
  detected the feature is not judged (its values sit at the detection floor or a library-size floor). Features that are noisy in every
  replicate alike are kept: the moderated tests already weigh them by their spread. No feature is removed for low
  variance, which would make the moderated tests anti-conservative with few replicates; variance-based feature
  selection only chooses the features used for grouping, without the labels.{_outlier_status(b)}

#### 2. Features vs the experimental design: linear model

*In short: one linear model per data type (limma); each comparison is a difference of model means, adjusted for the
other factors; variances borrow strength across features.*

* **Design.** Model: `{d.get('formula', '–')}` ({'from `user_settings.design` in project.yml' if d.get('source') == 'config' else 'automatic: an additive model of the link-table variables, without IDs, the bookkeeping columns group, replicate and unique_group, columns that duplicate another, and combinations of other columns; set `user_settings.design` to choose'}).
  Categorical factors use treatment coding; continuous factors are centred; interactions are pairwise products. A
  fixed factor that is constant within another fixed factor (e.g. lineage within organism) is dropped: its
  comparisons would compare specific levels of the finer factor. To test it, list it as a factor and the finer
  factor as the block.
* **Repeated measures.** When `design.block` names the sampled unit (e.g. `[treatment, replicate]` = one culture),
  samples of one unit are correlated. The correlation is estimated per feature by restricted maximum likelihood and
  pooled into one consensus value (trimmed mean on the Fisher-z scale; Smyth, Michaud & Scott 2005); the model is
  then fitted by generalized least squares, so factors that vary between units are judged mainly by the variation
  between units. The correlation is one value for all features of a data type: right on average, but for a feature
  whose units differ much more than typical, comparisons between units (e.g. treatment, when a culture is the unit)
  look more significant than they are. Associations states the number of units behind each such comparison (e.g.
  3 vs 3 cultures).
* **Variance moderation.** Each feature's residual variance is shrunk toward a prior that follows mean abundance
  (limma-trend; Smyth 2004). Raw RNA-seq counts get voom precision weights instead (Law *et al.* 2014), estimated
  together with the block correlation (iterated once).
* **Comparisons** are linear combinations of the coefficients built from estimated marginal means (Searle, Speed &
  Milliken 1980): the model's mean for a level, averaged with equal weight over the levels of the factors not named
  and conditioned on the factors after `|`. So a comparison of days is adjusted for time of day even when the design
  is unbalanced.
  * Categorical factor: an F test of all levels (more than two levels) and every pairwise comparison, written
    "b vs a" = b minus a, where a comes first (the reference level is first; "Reverse direction" flips the sign).
  * Continuous factor: the slope (log2 change per unit).
  * Interaction: an interaction test plus simple effects ("b vs a | factor=level", or slopes per level). With two
    levels each, the interaction is a difference of differences with the same sign rule, e.g. (pH9 − pH7 at PM) −
    (pH9 − pH7 at AM): positive when the pH effect is larger at PM.
  * Named contrasts from `design.contrasts`, e.g. `treatment[pH9] - treatment[pH7] | timeofday=AM`.
  * A comparison that needs a factor combination that was never sampled is reported as not estimable and not tested.
  * When two factors without an interaction in the design were not fully crossed (e.g. PM sampled on days 1–2
    only), their comparisons average over the model's predictions for the unsampled combinations, which assume the
    two effects add up. The design notes at the top of this page name these combinations.
* **Multiple testing.** BH within each comparison and data type, so a strong response of one data type does not
  relax the threshold for another. This bundle: {n_tests.get('moderated t', 0):,} moderated t and
  {n_tests.get('moderated F', 0):,} moderated F tests.

| Data type | Method | Samples | Features | Block | Block correlation | Prior df |
|---|---|---|---|---|---|---|
{model_rows}

#### 3. Data-driven and knowledge-driven groups vs the design: one set test per set

*In short: does a data-driven group move as a whole (fry)? Does a pathway or other term move more than the rest of its
data type (camera)?*

Groups and terms are tested on the same model and comparisons as single features, using the members' per-sample log2
data (not an eigengene), for every one-degree-of-freedom comparison. Each set gets **one** test per comparison:

* **Data-driven groups: fry** (Wu *et al.* 2010; Giner & Smyth 2016), self-contained and directional: do the members
  move together, up or down? A group's members were put together because they co-vary, so the question is whether
  the module as a whole responds. fry works in the residual space of the model, so it respects the block and the
  correlation between members.
* **Knowledge-driven groups (terms): camera** (Wu & Smyth 2012), competitive: do the members respond more than the
  other features? The feature statistic is the moderated t, converted to a z-score. The variance of a term's mean is
  inflated for a small preset correlation between its members
  ({stt.CAMERA_INTER_FEATURE_COR}, limma's default): estimating the correlation of each term instead is very
  conservative, because the estimate from few residual degrees of freedom is noisy. Thousands of overlapping terms
  are tested, and when the design shifts many features a self-contained test calls almost every large term
  significant; camera picks out the terms that stand out (the limma authors' recommendation for testing many sets).
* **One scope per set.** {'A set whose features span data types is tested jointly across them (paired run, one common block correlation); every other set in its own data type. To pool data types, fry divides each member effect by its posterior residual standard deviation, and camera centres and scales the z-scores of each data type before pooling them, so a term is compared with the other features of its own data types: a shift of a whole data type (e.g. most metabolites higher at one pH) does not make metabolite-rich terms look significant.' if b.set_info.get('joint') else 'Each set is tested in each data type where it has enough features (no joint test: ' + (b.set_info.get('joint_reason') or 'single data type') + ').'}
* Sets need at least {cfg.get('min_set_size', 3)} features with complete data in their scope. {('Terms exclude ' + _term_exclusions(es) + ', as in the enrichment test (section 4); its minimum term size does not apply.') if _term_exclusions(es) else ''}
  Each compound counts once (section 7).
* Effect = mean log2 FC of the members. BH within each comparison and annotation type (or across data-driven
  groups). This bundle: {n_tests.get('fry', 0):,} fry tests on {b.set_info.get('n_groups_tested', 0):,} groups and
  {n_tests.get('camera', 0):,} camera tests on {b.set_info.get('n_terms_tested', 0):,} terms.
* The eigengene (first principal component of the member z-scores; Langfelder & Horvath 2008) is shown as a profile
  for display only.

#### 4. Knowledge vs data: do terms co-vary, and where do their features fall?

*In short: do a pathway's (or other term's) features rise and fall together more than random features of the same
kind, and do the data-driven groups keep them closer together than random features? Descriptive: no p-values.*

* **Coherence.** For every term with at least {cv.get('min_set_size', cfg.get('min_set_size', 3))} features (one per
  compound; the terms of the set tests): the mean Pearson correlation between its features' integrated z-scores, the
  same measure as a data-driven group's coherence. It is signed: members that move in opposite directions cancel, so a
  term split into two opposite camps scores low even when it responds (its camera result and profile show that).
* **Against random features.** {cv.get('n_random_sets', 1000):,} random sets with the same number of features of each
  data type, drawn from the features carrying the same annotation type (for a KEGG pathway, features with any KEGG
  pathway). Drawing from the same annotation type keeps what such features share in general, e.g. metabolic genes
  that respond together, from making every pathway look coherent. A term **co-varies more than random features** when
  its coherence is above {pct}% of the random sets. Small terms have a wide random range, so they need a high
  coherence to pass.
* **How to read it.** About {100 - pct}% of terms pass by chance alone, so the readout is the share of terms that pass
  in each annotation type (Knowledge-to-Data Comparison, Overview); a single term near the edge is not a finding. No
  p-value and no FDR are attached.{_covariation_text(b)}
* **Spread over data-driven groups.** For terms with at least {es.get('min_term_size', 2)} grouped features: the
  groups they span, the largest share in one group, and the median number of groups spanned by
  {cv.get('n_random_sets', 1000):,} random sets of grouped features with the same number per data type, drawn from the
  grouped features carrying a term of the same annotation type. Spanning fewer groups than random features means the
  grouping kept the term's features together, even where no single group holds most of them.
* **Why a pathway rarely sits in one group.** Enzymes and metabolites of one pathway can respond in different
  directions and at different times, a metabolite takes part in many pathways, and each feature belongs to one group
  only. In gene networks, guilt by association is the exception rather than the rule (Gillis & Pavlidis 2012). A term
  that is not concentrated in one group is expected and does not mean the integration failed; coherence and spread
  show the agreement that is there.

**Terms over-represented in a data-driven group: stratified exact test.** Listed on each group's page as a
description of some of its members, never as a name for the group. For each pair of a data-driven group and a term:
does the group contain more of the term's features than expected? Groups and terms are often dominated by one data
type (transcripts cluster with transcripts; a GO term holds only genes), so the test is stratified by data type *s*:

* *N_s* = grouped features of type *s* annotated with this annotation type (the background),
* *K_s* = those that carry the term, *n_s* = group members of type *s* annotated with the type,
* *k* = group members that carry the term (all types).

Under the null, the count of type *s* is hypergeometric (*N_s*, *K_s*, *n_s*); the p-value is P(Σ_s X_s ≥ *k*),
computed exactly by convolving the per-type distributions. For a single-data-type annotation it is the ordinary
one-sided hypergeometric (Fisher's exact) test. Fold enrichment = *k* / Σ_s *K_s n_s* / *N_s*.
Terms with fewer than {es.get('min_term_size', 2)} grouped features{', KEGG global maps (map011xx/map012xx)' if es.get('exclude_global_maps') else ''}{(', and terms covering more than %d%% of the annotated features' % round(100 * es['max_term_fraction'])) if es.get('max_term_fraction') else ''}
are excluded (settings from `analysis.pathway_enrichment`); groups with fewer than {es.get('min_group_size', 2)}
features and noise/grey are not tested but stay in the background.

* **Multiple testing.** BH within each annotation type, over every term × group pair that could share a feature (some
  data type has both *K_s* > 0 and *n_s* > 0), not only the pairs that do; pairs that share none count as p = 1.
  Correcting over the shared pairs only would choose the family by the outcome, and one shared feature between a
  small term and a small group would look significant. This bundle: {_family_text(m)}.
* **Few hits are usual.** Over-representation needs many of a term's features in one group, which the reasons above
  make rare; the hits are mostly tight units such as protein complexes. Read *k* (shared features) next to the term
  and group sizes: small overlaps are weak evidence.

#### 5. The feature network

*In short: how the features of the run connect; drawn, not tested.*

{_network_section(b)}

#### 6. Co-varying features: ranking against a bait

*In short: which features follow the profile of a pathway, group or feature? A ranking, checked against how well the
bait's own members would be found.*

* **Bait.** A knowledge-driven group of any annotation type (pathway, module, reaction, KO, EC, compound class, ...),
  a data-driven group, or a single feature. Its profile is the feature's integrated z-scores, or for a term or group
  the eigengene of its members' z-scores (one feature per compound), signed to follow the members' mean.
* **Ranking.** Every integrated feature of every data type, grouped or not, is ranked by its Pearson correlation with
  the bait's profile ("guilt by association"); optionally by |r|, so anti-correlated features count too. The page
  lists unannotated features by default. Rank and percentile are among all integrated features. **Nothing is
  tested**: the list is a set of hypotheses, ordered.
* **Why a yardstick.** Guilt by association often fails: in gene networks, what a set shares usually rests on a few
  strong links rather than on co-variation of all its members (Gillis & Pavlidis 2012). And co-variation includes a
  shared response to the design: two features that both rise with pH correlate whether or not they work together.
* **Yardstick (terms and groups).** Each member's correlation with the eigengene of the *other* members
  (leave-one-out, that eigengene signed to follow the bait's profile; at most {bt.MAX_HELD_OUT} members, a seeded
  sample of larger sets). Its median is the bar a candidate
  has to reach to look like a member. The AUROC of these held-out members against every other feature says whether the
  set's members co-vary at all: 0.5 means a member is no closer to the rest of its set than any feature is, and below
  {bt.WEAK_AUROC} the page warns that the candidates are unreliable.
* **Why not network neighbours?** The ranking uses every integrated feature, not only those in the network, and it
  works when the network links only different data types (e.g. genes to metabolites), where a gene's neighbours can
  never carry gene-only annotations.

#### 7. Redundant metabolite features

*In short: one compound measured several times counts once; likely adducts and isotopes are flagged.*

* **One compound, one count.** Features whose best library match has the same structure (first block of the
  InChIKey; stereoisomers are indistinguishable by MS) are one compound measured several times, typically in several
  chromatography/polarity modes. The feature with the best library score (then the higher mean abundance) represents
  it in enrichment and set tests and in the co-varying feature lists; the others are marked "duplicate of" and keep
  their own feature tests. This run: {cu.get('n_compound_duplicates', 0):,} duplicate features.
* **Likely adducts and isotopes.** Within one chromatography/polarity mode, two features that co-elute (retention
  time within {cfg.get('adduct_rt_tol', 0.1)} min), correlate strongly across samples (r ≥ {cfg.get('adduct_min_r', 0.9)})
  and differ in m/z by a known adduct, isotope, in-source loss or dimer relation (within {cfg.get('adduct_ppm', 10)}
  ppm) are probably one compound. The derived feature is flagged (descriptive; nothing is removed). This run:
  {cu.get('n_adduct_flags', 0):,} flags.

{_factor_section(b)}

{_context_section(b)}

#### Descriptive numbers (not tests)

* **kME**: correlation of a feature with its data-driven group's eigengene. **Coherence**: mean pairwise correlation
  among a group's or a term's members; for terms set beside random sets of features (section 4).
* **Largest share in one data-driven group**: fraction of a term's grouped features in its most common group.
  **Groups spanned**, beside the groups random features of the same kind would span (section 4).
* **Detection rate**: share of samples (per condition{(', ' + m['condition_column']) if m.get('condition_column') else ''}) in which a feature was observed.
  **On/off by condition**: detected in at least {cfg.get('condition_specific_rate', 0.8):.0%} of one condition's
  samples and in none of another's.
* **Annotation types at a glance** (Overview): counts of features, terms, terms with features of more than one data
  type, terms scored for coherence and the share of them that co-vary more than random features.
* **r, rank, percentile, typical member r, member recovery AUROC** (Find Co-varying Features, section 6).

#### Methods text for this run

Ready to adapt for a publication. Numbers and settings are filled in from this bundle.
"""
    return html.Div([
        ui.page_header("Methods", "Every statistic in the explorer, why it was chosen, and a methods paragraph for "
                                  "this run."),
        html.Div([
            *_warnings(b),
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

"""Overview: run summary, the five questions and where each is answered, and the sample structure. (The
annotation types at a glance are on the Knowledge Groups tab.)"""
from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, html

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th

# The questions the explorer answers, in navigation order: (question, [(route, page name), ...])
QUESTIONS = [
    ("How did the design variables, alone and together, affect features and biological processes?",
     [("/associations", "Experimental Design Significance")]),
    ("Which features, of the same and of different omic layers, co-vary across the conditions?",
     [("/groups", "Data Groups"), ("/factors", "Latent Factors")]),
    ("Which features share a pathway, reaction, or module, including across omic layers?",
     [("/terms", "Knowledge Groups")]),
    ("Which unannotated features co-vary with a pathway, reaction, annotation, or feature?",
     [("/discovery", "Discover Relationships")]),
    ("Do the Knowledge Groups co-vary in the data, and are their grouped features concentrated in one Data Group?",
     [("/terms?tab=coherence", "Knowledge Groups (coherence test)"),
      ("/groups?tab=enrichment", "Data Groups (enrichment test)")]),
]


def _scope_note(b) -> list:
    """How many annotation types have features of more than one data type in this run, and how many of one (one
    line each)."""
    n_cross = sum(len(d) > 1 for d in b.ann_type_dtypes.values())
    n_within = sum(len(d) == 1 for d in b.ann_type_dtypes.values())
    return [html.Div(f"{n_cross} across data types"), html.Div(f"{n_within} within one data type")]


def n_knowledge_groups(b) -> int:
    """Distinct Knowledge Groups (annotation type and ID) with at least one integrated feature."""
    return int(b.terms.index[b.terms["n_features"] > 0].nunique())


def _questions_card():
    items = []
    for q, links in QUESTIONS:
        out = [q, " → "]
        for i, (route, name) in enumerate(links):
            out += ([", "] if i else []) + [html.A(name, href=route)]
        items.append(html.Li(out, className="mb-1"))
    return ui.card("What this explorer answers", html.Ol(items, className="small mb-0"))


def layout(b, params):
    m = b.manifest
    f = b.features
    by_dtype = f.groupby("dtype").size()
    annotated = f.groupby("dtype")["is_annotated"].mean()
    raw = m["n_raw_features"]
    coords = [c for c in ("PCA", "UMAP") if (c == "PCA" and "PC1" in b.samples) or (c == "UMAP" and "UMAP1" in b.samples)]
    stats = ui.stat_row([
        ui.stat("Samples" if m.get("replicate_pairing") != "unpaired" else "Conditions", m.get("n_samples"),
                "integrated columns" if m.get("replicate_pairing") == "unpaired" else None),
        *[ui.stat(th.DTYPE_LABEL.get(d, d), f"{n:,}",
                  [html.Div(f"{raw[d]:,} in raw data ({n / raw[d]:.0%})"),
                   html.Div(f"{annotated.get(d, 0):.0%} annotated")])
          for d, n in by_dtype.items()],
        ui.stat("Grouped features", f"{m.get('n_grouped'):,}", f"of {m.get('n_selected'):,} selected"),
        ui.stat("Data Groups", f"{m.get('n_groups'):,}",
                f"{m.get('n_noise'):,} noise features" if m.get("n_noise") else None),
        ui.stat("Knowledge Groups", f"{n_knowledge_groups(b):,}"),
        ui.stat("Annotation types", len(b.ann_types), _scope_note(b)),
    ])
    d = b.design
    notes = [ui.note(["Design: ", html.Code(d.get("formula", "–")),
                      " (automatic, from the link table: set user_settings.design in project.yml to choose factors, "
                      "a repeated-measures block, and contrasts)" if d.get("source") == "auto" else ""])] if d else []
    notes += [ui.note(n, "warn") for n in d.get("notes", [])]
    if m.get("replicate_pairing") == "unpaired":
        notes.append(ui.note("Unpaired run: samples of different data types are not matched, so the integrated "
                             "matrix has one column per condition and the set tests are run per data type only. "
                             "Feature and set tests use each data type's per-sample data."))
    return html.Div([
        ui.page_header("Overview", "The run at a glance: what the explorer answers and where, and how the "
                                   "integrated samples relate to each other. Each data type's count is its integrated "
                                   "features, those that passed the data-processing filters (see Methods); below it, "
                                   "the features in its raw data and the share of them that were integrated. What "
                                   "each annotation type covers is on the Knowledge Groups tab."),
        stats, *notes, _questions_card(),
        dbc.Row([
            dbc.Col(ui.card("Samples on integrated data", [
                html.Div([
                    ui.labeled("Embedding", ui.dropdown("ov-embed", coords, coords[0] if coords else None)),
                    ui.labeled("Color by", ui.dropdown("ov-color", [v for v in b.plot_variables if v in b.samples.columns],
                                                       next((v for v in b.plot_variables if v in b.samples.columns), None))),
                ], className="controls"),
                ui.graph("ov-samples", 430),
            ], "Each point is a sample, placed by its profile across all selected integrated features."), lg=6),
            dbc.Col(ui.card("Sample-to-sample correlation", ui.graph("ov-sim", 488),
                            "Pearson correlation on integrated features, clustered (average linkage)."), lg=6),
        ]),
    ])


def register(app, b):
    @app.callback(Output("ov-samples", "figure"), Input("ov-embed", "value"), Input("ov-color", "value"),
                  Input("theme", "data"))
    def samples_fig(embed, color, theme):
        s = b.samples
        if embed == "UMAP":
            x, y, xl, yl = "UMAP1", "UMAP2", "UMAP 1", "UMAP 2"
        else:
            ev = b.manifest.get("sample_pca_explained", [0, 0])
            x, y = "PC1", "PC2"
            xl, yl = f"PC1 ({ev[0]:.0%})", f"PC2 ({ev[1]:.0%})" if len(ev) > 1 else "PC2"
        levels = b.levels(color) if color and b.factor_types.get(color) != "continuous" else []
        return fg.sample_scatter(s, x, y, color if color else None, theme, levels, xl, yl, 430)

    @app.callback(Output("ov-sim", "figure"), Input("theme", "data"))
    def sim_fig(theme):
        return fg.similarity_heatmap(b.similarity, theme, 488)

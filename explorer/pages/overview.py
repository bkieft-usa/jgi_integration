"""Overview: run summary, the five questions and where each is answered, sample structure, and the
annotation types at a glance."""
from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer.pages import comparison

# The questions the explorer answers, in navigation order: (question, route, page name)
QUESTIONS = [
    ("How did the design variables, alone and together, affect features and biological processes?",
     "/associations", "Feature-Metadata Associations"),
    ("Which features, of the same and of different omics, co-vary across the conditions?",
     "/groups", "Data-Driven Groupings (and Latent Factors)"),
    ("Which features share a pathway, reaction or module, including across omics?",
     "/terms", "Knowledge-Driven Groupings"),
    ("Which unannotated features co-vary with a pathway, reaction, annotation or feature?",
     "/discovery", "Find Co-varying Features"),
    ("Do the knowledge-driven terms co-vary in the data, and how do their features spread over the data-driven "
     "groups?", "/comparison", "Knowledge-to-Data Comparison"),
]


def _questions_card():
    items = [html.Li([q, " → ", html.A(name, href=route)], className="mb-1") for q, route, name in QUESTIONS]
    return ui.card("What this explorer answers", html.Ol(items, className="small mb-0"))


def type_summary(b) -> pd.DataFrame:
    """Per annotation type, descriptive: annotated features, terms, terms with features of more than one
    data type, terms with a coherence score and the share of those that co-vary more than random
    features (Knowledge-to-Data Comparison)."""
    rows = []
    t = b.terms
    scored = comparison.scored_terms(b)
    for a in b.ann_types:
        at = a["key"]
        tt = t[t["ann_type"] == at]
        sc = scored[scored["ann_type"] == at]
        rows.append({"ann_type": at, "annotation": a["label"],
                     "scope": th.DTYPE_LABEL.get(a.get("dtype_scope"), a.get("dtype_scope")) if a.get("dtype_scope")
                     else "shared across data types",
                     "n_features": int(b.ann.loc[b.ann["ann_type"] == at, "feature_id"].nunique()),
                     "n_terms": len(tt), "n_shared": int((tt["n_dtypes"] > 1).sum()) if "n_dtypes" in tt else 0,
                     "n_scored": len(sc), "pct_covary": round(100 * float(sc["covaries"].mean())) if len(sc) else None})
    return pd.DataFrame(rows)


def layout(b, params):
    m = b.manifest
    f = b.features
    by_dtype = f.groupby("dtype").size()
    annotated = f.groupby("dtype")["is_annotated"].mean()
    coords = [c for c in ("PCA", "UMAP") if (c == "PCA" and "PC1" in b.samples) or (c == "UMAP" and "UMAP1" in b.samples)]
    stats = ui.stat_row([
        ui.stat("Samples" if m.get("replicate_pairing") != "unpaired" else "Conditions", m.get("n_samples"),
                "integrated columns" if m.get("replicate_pairing") == "unpaired" else None),
        *[ui.stat(th.DTYPE_LABEL.get(d, d), f"{n:,}", f"{annotated.get(d, 0):.0%} annotated")
          for d, n in by_dtype.items()],
        ui.stat("Grouped features", f"{m.get('n_grouped'):,}", f"of {m.get('n_selected'):,} selected"),
        ui.stat("Data-driven groups", f"{m.get('n_groups'):,}",
                f"{m.get('n_noise'):,} noise features" if m.get("n_noise") else None),
        ui.stat("Annotation types", len(b.ann_types)),
    ])
    d = b.design
    notes = [ui.note(["Design: ", html.Code(d.get("formula", "–")),
                      " (automatic, from the link table: set user_settings.design in project.yml to choose factors, "
                      "a repeated-measures block and contrasts)" if d.get("source") == "auto" else ""])] if d else []
    notes += [ui.note(n, "warn") for n in d.get("notes", [])]
    if m.get("replicate_pairing") == "unpaired":
        notes.append(ui.note("Unpaired run: samples of different data types are not matched, so the integrated "
                             "matrix has one column per condition and the set tests are run per data type only. "
                             "Feature and set tests use each data type's per-sample data."))
    return html.Div([
        ui.page_header("Overview", "The run at a glance: what the explorer answers and where, how the integrated "
                                   "samples relate to each other, and what each annotation type covers."),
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
        ui.card("Annotation types at a glance", [
            html.Div("For each annotation type: how many features carry it, how many of its terms have features of "
                     "more than one data type (shared IDs linking omics), and the share of its scored terms whose "
                     f"features co-vary more than random features (Knowledge-to-Data Comparison; about "
                     f"{100 - comparison._settings(b)[1]}% by chance). Descriptive; no test. Click a row to see where "
                     "that type's features fall.", className="small text-secondary mb-2"),
            dbc.Row([
                dbc.Col(html.Div(id="ov-types"), lg=7),
                dbc.Col(html.Div(id="ov-type-panel", children=ui.note(
                    "Click an annotation type in the table to see how its features divide among the data-driven "
                    "groups.")), lg=5),
            ]),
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

    @app.callback(Output("ov-types", "children"), Input("filters", "data"))
    def types(filters):
        t = type_summary(b)
        if t.empty:
            return ui.note("No annotation types in this run.")
        return ui.grid("ov-types-grid", t, [("annotation", "Annotation type", None, 220), ("scope", None, None, 170),
                                            ("n_features", "features", "int", 100), ("n_terms", "terms", "int", 90),
                                            ("n_shared", "terms shared across data types", "int", 200),
                                            ("n_scored", "terms scored", "int", 110),
                                            ("pct_covary", "% co-varying more than random", "num", 210)],
                       height=min(520, 80 + 42 * len(t)), export_name="annotation_types", row_id="ann_type")

    @app.callback(Output("ov-type-panel", "children"),
                  Input({"type": "nav-grid", "id": "ov-types-grid"}, "cellClicked"), Input("filters", "data"),
                  Input("theme", "data"), prevent_initial_call=True)
    def type_panel(cell, filters, theme):
        at = (cell or {}).get("rowId")
        if at not in b.ann_label:
            return no_update
        label = b.ann_label[at]
        include_noise = (filters or {}).get("include_noise")
        feats = b.ann.loc[b.ann["ann_type"] == at, "feature_id"].unique()
        f = b.features.reindex(feats).dropna(subset=["group"])
        if not include_noise:
            f = f[~f["is_noise"].fillna(False).astype(bool)]
        counts = f["group"].value_counts().rename("k").rename_axis("group").reset_index()
        counts["size"] = counts["group"].map(b.groups["size"])
        counts["share_of_group"] = counts["k"] / counts["size"]
        terms = b.terms[b.terms["ann_type"] == at].reset_index().sort_values("n_grouped", ascending=False)
        stats = ui.stat_row([
            ui.stat("Annotated features", f"{len(feats):,}", f"{len(f):,} in data-driven groups"),
            ui.stat("Groups containing them", f"{len(counts):,}"),
            ui.stat("Terms", f"{len(terms):,}"),
        ])
        return ui.card(f"{label}: where its features fall", [
            stats,
            ui.graph("ov-type-groups", max(220, 18 * min(len(counts), 25) + 70),
                     figure=fg.type_group_bars(counts.head(25), theme)),
            html.Div("Bars: grouped features annotated with this type in each data-driven group (largest 25). "
                     "Click a bar to open the group.", className="small text-secondary mb-2"),
            ui.grid("ov-type-terms", terms, [("entity_id", None, None, 120), ("term_name", "name"),
                                             ("n_grouped", "grouped features", "int", 120),
                                             ("top_group", "most common group", None, 150),
                                             ("concentration", "share in that group", "num", 130),
                                             ("n_groups", "groups spanned", "int", 110),
                                             ("n_groups_random", "random features span", "num", 150)],
                    height=320, export_name=f"{at}_terms"),
        ])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("ov-type-groups", "clickData"),
                  prevent_initial_call=True)
    def open_group(click):
        if not click:
            return no_update
        return ui.href("/groups", group=click["points"][0]["y"])

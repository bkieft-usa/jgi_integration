"""Overview: run summary, sample structure, and knowledge vs data-driven agreement."""
from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th


def layout(b, params):
    m = b.manifest
    f = b.features
    by_dtype = f.groupby("dtype").size()
    annotated = f.groupby("dtype")["is_annotated"].mean()
    coords = [c for c in ("PCA", "UMAP") if (c == "PCA" and "PC1" in b.samples) or (c == "UMAP" and "UMAP1" in b.samples)]
    stats = ui.stat_row([
        ui.stat("Samples" if not m.get("descriptive_only") else "Conditions", m.get("n_samples")),
        *[ui.stat(th.DTYPE_LABEL.get(d, d), f"{n:,}", f"{annotated.get(d, 0):.0%} annotated")
          for d, n in by_dtype.items()],
        ui.stat("Grouped features", f"{m.get('n_grouped'):,}", f"of {m.get('n_selected'):,} selected"),
        ui.stat("Data-driven groups", f"{m.get('n_groups'):,}",
                f"{m.get('n_noise'):,} noise features" if m.get("n_noise") else None),
        ui.stat("Annotation types", len(b.ann_types)),
    ])
    notes = []
    if m.get("descriptive_only"):
        notes.append(ui.note("Unpaired run: columns are conditions, so group and term association tests have little "
                             "or no replication. Treat their p-values as descriptive.", "warn"))
    if b.nesting:
        notes.append(ui.note("Nested variables: " + "; ".join(
            f"'{v}' is tested on '{u}'-level means (replicates of one {u} are not independent observations of {v})"
            for v, u in b.nesting.items()) + "."))
    return html.Div([
        ui.page_header("Overview", "How the integrated samples relate to each other, and how well the data-driven "
                                   "groups agree with knowledge-driven annotations overall."),
        stats, *notes,
        dbc.Row([
            dbc.Col(ui.card("Samples on integrated data", [
                html.Div([
                    ui.labeled("Embedding", ui.dropdown("ov-embed", coords, coords[0] if coords else None)),
                    ui.labeled("Color by", ui.dropdown("ov-color", b.variables, b.variables[0] if b.variables else None)),
                ], className="controls"),
                ui.graph("ov-samples", 430),
            ], "Each point is a sample, placed by its profile across all selected integrated features."), lg=6),
            dbc.Col(ui.card("Sample-to-sample correlation", ui.graph("ov-sim", 488),
                            "Pearson correlation on integrated features, clustered (average linkage)."), lg=6),
        ]),
        ui.card("Do data-driven groups recover knowledge-driven terms?", [
            html.Div("For each annotation type: of all pairs of features that share a term, what share fall in the "
                     "same data-driven group? The dot is the observed share (averaged over terms); the gray bar is the "
                     f"share expected if group labels were random ({b.manifest.get('config', {}).get('n_permutations', 1000):,} "
                     "shuffles keeping group sizes). A dot to the right of the bar (blue: permutation p < 0.05) means "
                     "the groups recover that kind of biology better than chance. The table below lists the same "
                     "numbers. Click a dot to see where that annotation type's features fall.",
                     className="small text-secondary mb-2"),
            dbc.Row([
                dbc.Col([ui.graph("ov-agree", 520), html.Div(id="ov-agree-table", className="mt-3")], lg=7),
                dbc.Col(html.Div(id="ov-type-panel", children=ui.note(
                    "Click an annotation type in the plot to see how its features divide among the data-driven "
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
        levels = b.levels(color) if color and b.var_types.get(color) != "continuous" else []
        return fg.sample_scatter(s, x, y, color if color else None, theme, levels, xl, yl, 430)

    @app.callback(Output("ov-sim", "figure"), Input("theme", "data"))
    def sim_fig(theme):
        return fg.similarity_heatmap(b.similarity, theme, 488)

    @app.callback(Output("ov-agree", "figure"), Output("ov-agree-table", "children"), Input("theme", "data"))
    def agree(theme):
        t = b.agree
        if t.empty:
            return th.empty_figure(theme, "No annotation types with enough grouped features"), html.Div()
        tab = t.assign(annotation=t["ann_type"].map(b.ann_label)).sort_values("ratio", ascending=False)
        grid = ui.grid("ov-agree-grid", tab, [("annotation", "Annotation type", None, 220),
                                             ("observed", "observed share", "num"),
                                             ("expected", "expected (random groups)", "num"),
                                             ("ratio", "observed / expected", "num"), ("p", "permutation p", "p"),
                                             ("n_features", "features", "int"), ("n_terms", "terms", "int"),
                                             ("n_groups", "groups", "int")],
                       height=360, export_name="agreement")
        return fg.agreement_dots(t, b.ann_label, theme, 520), grid

    @app.callback(Output("ov-type-panel", "children"), Input("ov-agree", "clickData"), Input("filters", "data"),
                  Input("theme", "data"), prevent_initial_call=True)
    def type_panel(click, filters, theme):
        if not click:
            return no_update
        label = click["points"][0].get("y")
        at = next((k for k, v in b.ann_label.items() if v == label), None)
        if at is None:
            return no_update
        include_noise = (filters or {}).get("include_noise")
        feats = b.ann.loc[b.ann["ann_type"] == at, "feature_id"].unique()
        f = b.features.reindex(feats).dropna(subset=["group"])
        if not include_noise:
            f = f[~f["is_noise"].fillna(False).astype(bool)]
        counts = f["group"].value_counts().rename("k").rename_axis("group").reset_index()
        counts["size"] = counts["group"].map(b.groups["size"])
        counts["share_of_group"] = counts["k"] / counts["size"]
        terms = b.terms[b.terms["ann_type"] == at].reset_index().sort_values("n_grouped", ascending=False)
        row = b.agree.set_index("ann_type").loc[at] if at in set(b.agree["ann_type"]) else None
        stats = ui.stat_row([
            ui.stat("Annotated features", f"{len(feats):,}", f"{len(f):,} in data-driven groups"),
            ui.stat("Groups containing them", f"{len(counts):,}"),
            ui.stat("Terms", f"{len(terms):,}"),
            ui.stat("Observed / random", f"{row['ratio']:.1f}×" if row is not None and pd.notna(row["ratio"]) else "–",
                    f"permutation p {ui.fmt_p(row['p'])}" if row is not None else None),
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
                                             ("n_groups", "groups spanned", "int", 110)],
                    height=320, export_name=f"{at}_terms"),
        ])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("ov-type-groups", "clickData"),
                  prevent_initial_call=True)
    def open_group(click):
        if not click:
            return no_update
        return ui.href("/groups", group=click["points"][0]["y"])

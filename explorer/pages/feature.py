"""Features: browse/search the full feature table, and one feature's annotations, abundance and neighbours."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, dcc, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th

TABLE_COLUMNS = [("feature_id", None, None, 220), ("dtype", None, None, 70), ("display_name", "name"),
                 ("group", None, None, 130), ("is_annotated", "annotated", None, 100), ("n_terms", "terms", "int", 80),
                 ("kME", "kME", "num", 80), ("degree", "network degree", "int", 120),
                 ("mean_log_abundance", "mean log abundance", "num", 150)]
GRID_OPTIONS = {"pagination": True, "paginationPageSize": 50, "animateRows": False, "enableCellTextSelection": True}


def _selected(search):
    return parse_qs((search or "").lstrip("?")).get("id", [None])[0]


def layout(b, params):
    fid = params.get("id")
    table = b.features.reset_index()[[c[0] for c in TABLE_COLUMNS if c[0] in b.features.reset_index().columns]]
    return html.Div([
        ui.page_header("Features", "Search or browse every integrated feature; open one to see its annotations, "
                                   "abundance across metadata, test results and network neighbours."),
        html.Div([ui.labeled("Open a feature", ui.dropdown(
            "ft-pick", [{"label": b.feature_label(fid), "value": fid}] if fid else [], fid, clearable=True,
            searchable=True, placeholder="Search a feature ID or name…", style={"minWidth": "460px"}))],
            className="controls"),
        dbc.Row([
            dbc.Col(html.Div([html.Div(id="ft-head"), ui.card("Abundance across metadata", [
                html.Div([ui.labeled("Metadata variable", ui.dropdown("ft-var", b.variable_options(),
                                                                      b.variables[0] if b.variables else None)),
                          ui.labeled("Scale", ui.dropdown("ft-scale", [{"label": "log-scale abundance", "value": "log"},
                                                                       {"label": "integrated z-score", "value": "z"}],
                                                          "log"))],
                         className="controls"),
                ui.graph("ft-profile", 340), html.Div(id="ft-assoc")])]), lg=7),
            dbc.Col([
                ui.card("Annotations", html.Div(id="ft-ann")),
                ui.card("Network neighbours", html.Div(id="ft-neighbors")),
                html.Div(id="ft-discovery-link", className="small mb-3"),
            ], lg=5),
        ], id="ft-detail-row", style={} if fid else {"display": "none"}),
        ui.card("All features", [
            html.Div([ui.labeled("Filter the table", dcc.Input(
                id="ft-quick", type="text", debounce=True, placeholder="any text: ID, name, group…",
                className="form-control form-control-sm", style={"minWidth": "320px"}))], className="controls"),
            ui.grid("ft-all", table, TABLE_COLUMNS, height=560, export_name="features"),
            html.Div("Column headers sort; the filter icon in each header filters that column. Click a feature ID "
                     "to open it.", className="small text-secondary mt-1"),
        ]),
    ])


def register(app, b):
    @app.callback(Output("ft-pick", "options"), Input("ft-pick", "search_value"), State("ft-pick", "value"))
    def pick_options(query, current):
        opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                for o in b.search(query, kinds=["feature"], limit=300)] if query else \
            b.default_options(["feature"], strip_kind=True)
        return b.with_current(opts, current)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("ft-pick", "value"), State("url", "search"),
                  prevent_initial_call=True)
    def pick(value, search):
        if not value or value == _selected(search):
            return no_update
        return ui.href("/feature", id=value)

    @app.callback(Output({"type": "nav-grid", "id": "ft-all"}, "dashGridOptions"), Input("ft-quick", "value"))
    def quick_filter(text):
        return {**GRID_OPTIONS, "quickFilterText": text or ""}

    @app.callback(Output("ft-detail-row", "style"), Output("ft-head", "children"), Output("ft-ann", "children"),
                  Output("ft-discovery-link", "children"), Output("ft-pick", "value"), Input("url", "search"))
    def detail(search):
        fid = _selected(search)
        if not fid:
            return {"display": "none"}, None, None, None, None
        if fid not in b.features.index:
            return {}, ui.note(f"Feature '{fid}' is not in this run."), None, None, no_update
        r = b.features.loc[fid]
        group = r["group"] if isinstance(r["group"], str) else None
        head = html.Div([
            html.H5([fid, html.Span(f"  {r['display_name']}" if r["display_name"] else "",
                                    className="text-secondary")]),
            ui.stat_row([
                ui.stat("Data type", th.DTYPE_LABEL.get(r["dtype"], r["dtype"])),
                ui.stat("Group", html.A(group, href=ui.href("/groups", group=group)) if group else "not grouped",
                        "noise" if r.get("is_noise") else None),
                ui.stat("kME", f"{r['kME']:.2f}" if pd.notna(r.get("kME")) else "–", "correlation with group eigengene"),
                ui.stat("Annotations", int(r["n_terms"])),
            ]),
        ])
        ann = b.feature_annotations(fid).assign(entity_id=lambda d: d["ann_type"] + "::" + d["term_id"],
                                                annotation=lambda d: d["ann_type"].map(b.ann_label))
        ann_view = ui.grid("ft-ann-grid", ann, [("annotation", "type", None, 170), ("entity_id", None, None, 130),
                                                ("term_name", "name")], height=300, export_name=f"{fid}_annotations") \
            if len(ann) else ui.note("No annotations of any type. See the discovery page for hypotheses.")
        link = html.A("Find annotation hypotheses for this feature →", href=ui.href("/discovery", feature=fid))
        return {}, head, ann_view, link, fid

    @app.callback(Output("ft-profile", "figure"), Output("ft-assoc", "children"), Input("url", "search"),
                  Input("ft-var", "value"), Input("ft-scale", "value"), Input("theme", "data"))
    def profile(search, var, scale, theme):
        fid = _selected(search)
        if not fid or not var or fid not in b.features.index:
            return th.empty_figure(theme, ""), None
        if scale == "log" and fid in b.logab.index:
            vals, ylab, meta = b.logab.loc[fid].dropna(), "log-scale abundance", b.sample_meta
        elif fid in b.z.index:
            vals, ylab, meta = b.z.loc[fid], "integrated z-score", b.samples
        else:
            return th.empty_figure(theme, "No abundance values"), None
        fig = fg.profile_strip(vals, meta, var, b.levels(var, meta), theme, ylab)
        a = b.associations_for("feature", fid)
        a = a[a["variable"] == b.canonical(var)]
        return fig, ui.grid("ft-assoc-grid", a, [("contrast", "comparison", None, 220), ("effect", "Δ log abundance", "num", 120),
                                                 ("statistic", "t / F", "num", 80), ("padj", "padj", "p", 90)],
                            height=260, export_name=f"{fid}_associations")

    @app.callback(Output("ft-neighbors", "children"), Input("url", "search"))
    def neighbors(search):
        fid = _selected(search)
        if not fid or fid not in b.features.index:
            return None
        nb = b.neighbors(fid)
        if nb.empty:
            return ui.note("Not in the feature network (not selected for grouping)." if pd.isna(b.features.at[fid, "x"])
                           else "No network neighbours.")
        df = b.features.loc[nb["neighbor"], ["dtype", "display_name", "group", "is_annotated"]] \
            .assign(r=nb["weight"].to_numpy()).rename_axis("feature_id").reset_index().sort_values("r", ascending=False)
        return html.Div([
            html.Div("Directly connected features in the " +
                     ("run's correlation network." if b.network_kind == "real" else "derived nearest-neighbour network."),
                     className="small text-secondary mb-1"),
            ui.grid("ft-nb-grid", df, [("feature_id", None, None, 200), ("dtype", None, None, 60),
                                       ("display_name", "name"), ("r", "r", "num", 70)], height=300,
                    export_name=f"{fid}_neighbors")])

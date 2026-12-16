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
                 ("group", "Data Group", None, 130), ("is_annotated", "annotated", None, 100),
                 ("n_terms", "annotations", "int", 110),
                 ("kME", "kME", "num", 80), ("degree", "network degree", "int", 120),
                 ("mean_log_abundance", "mean log2 abundance", "num", 150),
                 ("detection_rate", "detected in", "num", 110), ("condition_specific", "on/off by condition", None, 150),
                 ("mz", "m/z", "num", 100), ("rt", "RT (min)", "num", 90), ("compound_key", "compound key", None, 150),
                 ("formula", "predicted formula", None, 140), ("mol_family", "molecular family", None, 140),
                 ("locus", "locus", None, 230),
                 ("duplicate_of", "duplicate of", None, 170), ("adduct_of", "likely adduct/isotope of", None, 190)]
SUBTABS = ("list", "highlight")
GRID_OPTIONS = {"pagination": True, "paginationPageSize": 50, "animateRows": False, "enableCellTextSelection": True}


def _selected(search):
    return parse_qs((search or "").lstrip("?")).get("id", [None])[0]


def layout(b, params):
    fid = params.get("id")
    table = b.features.reset_index()
    columns = [c for c in TABLE_COLUMNS if c[0] in table.columns and table[c[0]].notna().any()
               and not (table[c[0]].dtype == object and (table[c[0]].fillna("") == "").all())]
    table = table[[c[0] for c in columns]]
    highlight = [
        html.Div([ui.labeled("Open a feature", ui.dropdown(
            "ft-pick", [{"label": b.feature_label(fid), "value": fid}] if fid else [], fid, clearable=True,
            searchable=True, placeholder="Search a feature ID or name…", style={"minWidth": "460px"}))],
            className="controls"),
        html.Div(ui.note("Pick a feature: click its ID in the Feature List, or search for it above."), id="ft-empty",
                 style={"display": "none"} if fid else {}),
        dbc.Row([
            dbc.Col(html.Div([html.Div(id="ft-head"), ui.card("Abundance across metadata", [
                ui.profile_controls(b, "ft", params, extra=[
                    ui.labeled("Scale", ui.dropdown("ft-scale", [{"label": "log-scale abundance", "value": "log"},
                                                                 {"label": "integrated z-score", "value": "z"}], "log",
                                                    style={"minWidth": f"{ui.PROFILE_CONTROL_PX}px"}))]),
                ui.graph("ft-profile", 340), html.Div(id="ft-assoc")]),
                html.Div(id="ft-context"), html.Div(id="ft-detection"), html.Div(id="ft-factors")]), lg=7),
            dbc.Col([
                ui.card("Annotations", html.Div(id="ft-ann")),
                ui.card("Network neighbours", html.Div(id="ft-neighbors")),
            ], lg=5),
        ], id="ft-detail-row", style={} if fid else {"display": "none"}),
    ]
    listing = [
        ui.card("All features", [
            html.Div([ui.labeled("Filter the table", dcc.Input(
                id="ft-quick", type="text", debounce=True, placeholder="any text: ID, name, Data Group…",
                className="form-control form-control-sm", style={"minWidth": "320px"}))], className="controls"),
            ui.grid("ft-all", table, columns, height=560, export_name="features"),
            html.Div("Column headers sort; the filter icon in each header filters that column. Click a feature ID "
                     "to open it in Feature Highlight.", className="small text-secondary mt-1"),
        ]),
    ]
    return html.Div([
        ui.page_header("Features", "Feature List: every tested feature, searchable and sortable. Feature Highlight: "
                                   "one feature's annotations, abundance across metadata, test results, and network "
                                   "neighbours; clicking a feature anywhere opens it here."),
        ui.subtabs("ft-subtabs", [("list", "Feature List", listing), ("highlight", "Feature Highlight", highlight)],
                   ui.subtab_for(params, SUBTABS, {"id": "highlight"}, otherwise="list")),
    ])


def _val(r, col):
    v = r.get(col)
    if isinstance(v, str):
        return v or None
    return None if v is None or pd.isna(v) else v


def _ms_facts(b, r):
    """m/z, retention time, compound key, redundancy and detection facts (when present)."""
    bits = []
    if _val(r, "mz") is not None:
        bits.append(f"m/z {r['mz']:.4f}")
    if _val(r, "rt") is not None:
        bits.append(f"RT {r['rt']:.2f} min")
    if _val(r, "compound_hit") is not None:
        bits.append(f"identified as {r['compound_hit']}")
    if _val(r, "compound_key") is not None:
        bits.append(f"compound key {r['compound_key']}")
    if _val(r, "library_score") is not None:
        bits.append(f"library score {r['library_score']:.2f}")
    if ui.formula_text(r) is not None:
        bits.append(f"predicted formula {ui.formula_text(r)}")
    if _val(r, "mol_family") is not None:
        bits.append(f"molecular family {r['mol_family']}")
    if _val(r, "locus") is not None:
        bits.append(f"locus {r['locus']}")
    if _val(r, "detection_rate") is not None:
        bits.append(f"detected in {r['detection_rate']:.0%} of samples")
    out = [html.Div(" · ".join(bits), className="small text-secondary mb-1")] if bits else []
    if (_val(r, "compound_hit_rank") or 1) > 1:
        out.append(ui.note(f"KEGG and ModelSEED annotations come from library hit #{int(r['compound_hit_rank'])}: the "
                           "best hit's structure is in neither database, and this hit scored within the "
                           "fallback margin of it (datasets.mx.compound_matching)."))
    if _val(r, "duplicate_of") is not None:
        d = r["duplicate_of"]
        out.append(ui.note(["Same compound as ", html.A(d, href=ui.href("/feature", id=d)),
                            " (shared compound key; that feature has the better library match). This feature keeps "
                            "its own tests but does not count in set tests or Knowledge Group coherence, and is left out of the co-varying "
                            "feature lists."]))
    if _val(r, "adduct_of") is not None:
        d = r["adduct_of"]
        out.append(ui.note([f"Likely {r.get('adduct_relation') or 'adduct/isotope'} of ",
                            html.A(d, href=ui.href("/feature", id=d)),
                            " (co-eluting, strongly correlated, matching m/z difference). Possibly the same "
                            "compound."], "warn"))
    if bool(r.get("condition_specific")):
        out.append(ui.note("On/off by condition: detected in most samples of at least one condition and in none of "
                           "another (see 'Detection by condition'). Descriptive, not a test.", "warn"))
    return html.Div(out)




def _factor_card(b, fid):
    """The feature's weight on every latent factor (None when the run has no latent factors)."""
    if not b.factors_available:
        return None
    w = b.feature_factor_weights(fid)
    if w.empty:
        body = ui.note("Not a latent-factor input: MOFA+ uses the integrated features, at most "
                       f"{b.latent.get('settings', {}).get('max_features_per_view', 5000):,} most variable per data "
                       "type.")
    else:
        n = b.latent.get("training", {}).get("features_per_view", {}).get(b.features.at[fid, "dtype"])
        body = ui.grid("ft-factor-grid", w.sort_values("rank"),
                       [("factor", None, None, 90), ("factor_class", "class", None, 120), ("weight", None, "num", 90),
                        ("weight_std", "standardized", "num", 110),
                        ("rank", f"rank of {n:,}" if n else "rank", "int", 110)],
                       height=220, export_name=f"{fid}_factor_weights")
    return ui.card("Latent factor weights", body,
                   subtitle="How strongly the feature loads on each MOFA+ factor (rank 1 = largest |weight| in its data "
                            "type). Click a factor to open it.")


def register(app, b):
    @app.callback(Output("ft-pick", "value"), Output("ft-pick", "options"), Input("url", "search"),
                  Input("ft-pick", "search_value"), State("ft-pick", "value"), State("url", "pathname"))
    def pick_options(search, query, current, pathname):
        """The picker shows the feature the URL opens (a click in the Feature List or a link on this page changes
        only the URL). Value and options go out together: the dropdown drops a value its options lack."""
        if pathname != "/feature":
            return no_update, no_update
        value = no_update
        if ui.trigger() in (None, "url"):
            fid = _selected(search)
            value = current = fid if fid in b.features.index else None
        opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                for o in b.search(query, kinds=["feature"], limit=300)] if query else \
            b.default_options(["feature"], strip_kind=True)
        return value, b.with_current(opts, current)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("ft-pick", "value"), State("url", "search"),
                  prevent_initial_call=True)
    def pick(value, search):
        if not value or value == _selected(search):
            return no_update
        return ui.href("/feature", id=value)

    @app.callback(Output({"type": "nav-grid", "id": "ft-all"}, "dashGridOptions"), Input("ft-quick", "value"))
    def quick_filter(text):
        return {**GRID_OPTIONS, "quickFilterText": text or ""}

    ui.register_subtabs(app, "ft-subtabs")

    @app.callback(Output("ft-subtabs", "active_tab"), Input("url", "search"), State("url", "pathname"))
    def subtab(search, pathname):
        """A feature opened from anywhere shows in Feature Highlight; with none, the Feature List."""
        return ui.subtab_for(search, SUBTABS, {"id": "highlight"}, otherwise="list") if pathname == "/feature" \
            else no_update

    @app.callback(Output("ft-detail-row", "style"), Output("ft-empty", "style"), Output("ft-head", "children"),
                  Output("ft-ann", "children"), Input("url", "search"))
    def detail(search):
        fid = _selected(search)
        if not fid:
            return {"display": "none"}, {}, None, None
        if fid not in b.features.index:
            return {}, {"display": "none"}, ui.note(f"Feature '{fid}' is not in this run."), None
        r = b.features.loc[fid]
        group = r["group"] if isinstance(r["group"], str) else None
        head = html.Div([
            html.Div([html.H5([fid, html.Span(f"  {r['display_name']}" if r["display_name"] else "",
                                              className="text-secondary")], className="mb-0"),
                      ui.bait_button("feature", fid) if fid in b.z.index else None],
                     className="d-flex align-items-center flex-wrap gap-3 mb-2"),
            ui.stat_row([
                ui.stat("Data type", th.DTYPE_LABEL.get(r["dtype"], r["dtype"])),
                ui.stat("Data Group", html.A(group, href=ui.href("/groups", group=group)) if group else "not grouped",
                        "noise" if r.get("is_noise") else None),
                ui.stat("kME", f"{r['kME']:.2f}" if pd.notna(r.get("kME")) else "–",
                        "correlation with Data Group eigengene"),
                ui.stat("Annotations", int(r["n_terms"])),
            ]),
            _ms_facts(b, r),
        ])
        ann = b.feature_annotations(fid).assign(entity_id=lambda d: d["ann_type"] + "::" + d["term_id"],
                                                annotation=lambda d: d["ann_type"].map(b.ann_label))
        ann_view = ui.grid("ft-ann-grid", ann, [("annotation", "type", None, 170), ("entity_id", None, None, 150),
                                                ("term_name", "name")], height=300, export_name=f"{fid}_annotations") \
            if len(ann) else ui.note("No annotations of any type. The features it co-varies with (“Use this feature "
                                     "as bait”, above) show which processes it may take part in.")
        return {}, {"display": "none"}, head, ann_view

    @app.callback(Output("ft-profile", "figure"), Output("ft-assoc", "children"), Input("url", "search"),
                  Input("ft-var", "value"), Input("ft-split", "value"), Input("ft-scale", "value"),
                  Input("theme", "data"))
    def profile(search, var, split, scale, theme):
        fid = _selected(search)
        if not fid or not var or fid not in b.features.index:
            return th.empty_figure(theme, ""), None
        if scale == "log" and fid in b.logab.index:
            vals, ylab, meta = b.logab.loc[fid].dropna(), "log-scale abundance", b.sample_meta
            fig = fg.profile_strip(vals, meta, var, b.levels(var, meta), theme, ylab, split=split,
                                   split_levels=b.levels(split, meta) if split else None)
        elif scale != "log" and fid in b.z.index:
            vals, ylab, meta = b.z.loc[fid], "integrated z-score", b.samples
            fig = fg.profile_strip(vals, meta, var, b.levels(var, meta), theme, ylab, split=split,
                                   split_levels=b.levels(split, meta) if split else None)
        else:
            fig = th.empty_figure(theme, "No abundance values")
        a = b.associations_for("feature", fid)
        wanted = {v for v in (var, split) if v}
        involves = a["variable"].map(lambda v: bool(wanted & set(v.split(" × ")))) if len(a) else a.get("variable")
        if len(a) and involves.any():
            a = a[involves]
        if a.empty:
            return fig, ui.note("No test results for this feature.")
        return fig, ui.grid("ft-assoc-grid", a.sort_values("p"),
                            [("variable", None, None, 120), ("comparison", None, None, 200),
                             ("effect", "log2 FC", "num", 90), ("statistic", "t / F", "num", 80),
                             ("padj", "padj", "p", 90)], height=260, export_name=f"{fid}_associations")

    @app.callback(Output("ft-detection", "children"), Input("url", "search"), Input("theme", "data"))
    def detection(search, theme):
        fid = _selected(search)
        if not fid or fid not in b.features.index:
            return None
        d = b.detection_for(fid)
        if d.empty:
            return None
        col = b.manifest.get("condition_column") or "condition"
        fig = fg.detection_bars(d, theme, col)
        return ui.card("Detection by condition", [
            ui.graph("ft-detect", max(200, 18 * len(d) + 70), figure=fig),
            html.Div("Share of each condition's samples in which the feature was observed (not zero / not at the detection floor). "
                     "Imputed values are used in the tests; this view shows where they were needed.",
                     className="small text-secondary")])

    @app.callback(Output("ft-context", "children"), Input("url", "search"), Input("theme", "data"))
    def context(search, theme):
        """The feature's molecular family (mx) or genome neighbourhood (tx/px), its group's members highlighted."""
        fid = _selected(search)
        if not fid or fid not in b.features.index:
            return None
        kind = b.context_kind(fid)
        dtype = b.features.at[fid, "dtype"]
        if kind is None and not ((dtype == "mx" and b.has_molecular_context) or
                                 (dtype in ("tx", "px") and b.has_genomic_context)):
            return None      # the run has no context of this kind
        g = b.features.at[fid, "group"]
        members = b.bait_members("group", g) if isinstance(g, str) and not bool(b.features.at[fid, "is_noise"]) else []
        title = {"molecular": "Molecular family", "genomic": "Genome neighbourhood"}.get(kind, "Context")
        return ui.card(title, ui.context_panel(b, fid, members, theme, "ft", highlight_label="same Data Group"),
                       subtitle="Display only: what surrounds the feature in the molecular network or the genome. "
                                "Annotated neighbours hint at what an unannotated feature may be or do.")

    @app.callback(Output("url", "href", allow_duplicate=True), Input("ft-ctx-cyto", "tapNodeData"),
                  prevent_initial_call=True)
    def tap_context_node(data):
        return ui.href("/feature", id=data["id"]) if data else no_update

    @app.callback(Output("ft-factors", "children"), Input("url", "search"))
    def factors(search):
        fid = _selected(search)
        if not fid or fid not in b.features.index:
            return None
        return _factor_card(b, fid)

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
        owner = "run's " if b.network_kind == "real" else ""
        return html.Div([
            html.Div(f"Directly connected features in the {owner}{b.network_name}.", className="small text-secondary mb-1"),
            ui.grid("ft-nb-grid", df, [("feature_id", None, None, 200), ("dtype", None, None, 60),
                                       ("display_name", "name"), ("r", b.edge_weight_label, "num", 70)], height=300,
                    export_name=f"{fid}_neighbors")])

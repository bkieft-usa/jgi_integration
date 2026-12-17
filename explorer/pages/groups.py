"""Data-driven groupings, in four subtabs: the feature network (Groups Visualization), every Data Group (Group
Table), one Data Group's biology (Group Highlight), and the enrichment leaderboard (Knowledge Groups whose grouped
features are concentrated in one Data Group)."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
import numpy as np
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer import term_tests as kt
from explorer.data import SET_TEST_LABEL, contrast_label
from tools.explorer_bundle import network as net


def set_test_table(b, entity_type, entity_id, variables, grid_id, export_name):
    """The set test of one group (self-contained) or term (competitive) for every one-df comparison; comparisons involving
    the plotted variables (``variables``: the plotted and split-by variables) only, when there are any."""
    a = b.associations_for(entity_type, entity_id)
    if a.empty:
        return ui.note("No set tests: too few features with complete data in any data type, or no one-df comparison.")
    wanted = {v for v in variables if v}
    involves = a["variable"].map(lambda v: bool(wanted & set(v.split(" × "))))
    if involves.any():
        a = a[involves]
    a = a.sort_values("p").assign(test=lambda d: d["test"].map(SET_TEST_LABEL).fillna(d["test"]))
    caption = ("Self-contained set test on the experimental design (do the members move together?), one test per "
               "comparison (see Methods). The profile above is the Data Group's eigengene, a display of the members' "
               "shared pattern; the test uses the members' per-sample log2 data." if entity_type == "group" else
               "Competitive set test on the experimental design (do its features respond more than the other "
               "features of their data type?), one test per comparison (see Methods). The profile is the Knowledge "
               "Group's eigengene, a display only; the test uses the members' per-sample log2 data.")
    return html.Div([html.Div(caption, className="small text-secondary mb-1"),
                     ui.grid(grid_id, a, [("variable", None, None, 120), ("comparison", None, None, 200),
                                          ("test", None, None, 190), ("dtype", "data type", None, 90),
                                          ("n", "features", "int", 80), ("effect", "mean log2 FC", "num", 110),
                                          ("padj", "padj", "p", 80)], height=320, export_name=export_name)])

MAX_WITHIN = 300
MAX_TERM_BARS = 20       # Knowledge Groups drawn per annotation type in a Data Group's annotations tab
MIN_TERM_MEMBERS = 2     # members a Knowledge Group needs in a Data Group to be listed in its table
MAX_WITHIN_EDGES = 1500   # a denser within-group network is slow to lay out and unreadable
N_COLORED_GROUPS = 8
MAX_ENRICHED_LISTED = 12  # Knowledge Groups named in a Data Group's enrichment note; the table lists them all


def _selected(search) -> str | None:
    return parse_qs((search or "").lstrip("?")).get("group", [None])[0]


def _network_caption(b) -> str:
    n = b.manifest.get("network", {})
    if b.network_kind == "real":
        return (f"The run's own {b.network_name} ({n.get('n_nodes', 0):,} features, {n.get('n_edges', 0):,} edges): "
                "these edges are what defined the Data Groups. Each point is a feature; nearby features are connected."
                + b.drawn_edges_text())
    return (f"Derived network for display ({n.get('n_nodes', 0):,} features, {n.get('n_edges', 0):,} edges): the "
            f"{b.manifest.get('grouping_method')} method does not produce edges, so each feature is linked to its "
            f"{n.get('k', 5)} most correlated grouped features. Each Data Group is drawn as its own cluster; "
            "related Data Groups (more edges between them) sit closer together. Data Groups were formed by the "
            "clustering itself"
            + (" (see 'Clustering tree')" if b.native else "") + ", not by these edges." + b.drawn_edges_text())


def layout(b, params):
    native = b.native or {}
    views = [{"label": "Feature network", "value": "network"}]
    if native.get("kind") == "dendrogram":
        views.append({"label": native["label"], "value": "native"})
    elif native.get("kind") == "hdbscan_tree":
        views.append({"label": "Clustering tree (HDBSCAN condensed tree)", "value": "native"})
    hl_values = [v for v in (params.get("highlight") or "").split("|") if v]
    viz = [
        html.Div([
            ui.labeled("View", ui.dropdown("gr-view", views, "network", style={"minWidth": "280px"})),
            ui.labeled("Color", ui.dropdown("gr-color", _color_options(b), "dtype", style={"minWidth": "240px"})),
            html.Div(ui.labeled("Data Groups to color", ui.dropdown(
                "gr-color-groups", _group_options(b, False, []), [], multi=True, clearable=True, searchable=True,
                placeholder="pick one or more Data Groups…", style={"minWidth": "300px"})),
                id="gr-color-groups-wrap", style={"display": "none"}),
            dbc.Switch(id="gr-edges", label="Show edges", className="mb-1 small",
                       value=b.network_kind == "real" or len(b.drawn_edges) <= 5000),
            # the value never depends on the URL's Data Group, so the session's remembered value is restored (the
            # dropdown keeps only values among its options, here the default list); the opened Data Group is added
            # by a callback (``highlight``)
            ui.labeled("Highlight Data Groups, Knowledge Groups, or features (several allowed)",
                       ui.dropdown("gr-highlight", _hl_options(b, b.default_options(HL_KINDS), hl_values),
                                   hl_values, multi=True, clearable=True, searchable=True,
                                   placeholder="type a Data Group, pathway, KO, EC, compound class, feature ID…",
                                   style={"minWidth": "480px"})),
        ], className="controls"),
        ui.card("Feature network", [html.Div(ui.graph("gr-net", 640), id="gr-net-wrap"),
                                    html.Div(ui.graph("gr-native", 640), id="gr-native-wrap", style={"display": "none"}),
                                    html.Div(id="gr-map-note", className="small text-secondary mt-1")]),
        html.Div(id="gr-highlight-summary"),
    ]
    table = [
        html.Div(ui.spanning_switch("gr-spanning", b, "Only Data Groups spanning data types"), className="controls"),
        html.Div(id="gr-table"),
        dbc.Row(dbc.Col(ui.card("Data Group sizes", ui.graph("gr-sizes", 260),
                                "Number of features in each Data Group."), lg=6)),
    ]
    group = params.get("group") if params.get("group") in b.groups.index else None
    highlight = [
        html.Div(ui.labeled("Data Group", ui.dropdown(
            "gr-pick", _group_options(b, False, [group] if group else []), group, clearable=True, searchable=True,
            placeholder="Search Data Groups…", style={"minWidth": "360px"})), className="controls"),
        html.Div(id="gr-summary"),
        html.Div(id="gr-detail"),
    ]
    leaderboard = [
        html.Div(ui.spanning_switch("gr-lb-spanning", b, "Only Data Groups spanning data types"), className="controls"),
        html.Div(id="gr-leaderboard"),
    ]
    return html.Div([
        ui.page_header("Data Groups",
                       "Groups Visualization: every grouped feature and how it relates to the others; highlight Data "
                       "Groups, Knowledge Groups, or features to see where they fall. Group Table: every Data Group "
                       "with its size, data types, annotation, coherence, and strongest design response. Group "
                       "Highlight: one Data Group's abundance profile, annotations, and members (including "
                       "unannotated ones); clicking a Data Group anywhere opens it here, and it joins the "
                       "highlights. Enrichment Leaderboard: the Knowledge Groups whose grouped features are "
                       "concentrated in one Data Group. Whether a Knowledge Group's features move together is a "
                       "different test, the coherence test, on the Knowledge Groups tab."),
        ui.subtabs("gr-subtabs", [("viz", "Groups Visualization", viz), ("table", "Group Table", table),
                                  ("highlight", "Group Highlight", highlight),
                                  ("enrichment", "Enrichment Leaderboard", leaderboard)],
                   ui.subtab_for(params, SUBTABS, {"group": "highlight"}, otherwise="viz")),
    ])


HL_KINDS = ["group", "term", "feature"]
SUBTABS = ("viz", "table", "highlight", "enrichment")
OPEN = "open"    # highlight value kind of the opened Data Group (``open:<id>``): replaced when another is opened


def _highlight_sets(b, values):
    """``[(label, feature_ids)]`` for the highlight dropdown values."""
    out = []
    for v in values or []:
        kind, key = v.split(":", 1)
        if kind == "term":
            ids = set(b.term_members(key).index)
            out.append((b.term_label(key, 40), ids))
        elif kind in ("group", OPEN) and key in b.groups.index:
            out.append((key, set(b.features.index[b.features["group"] == key])))
        elif kind == "feature":
            out.append((key, {key}))
    return out


def _hl_options(b, opts, current):
    """Highlight options with the selected values among them (readable labels). The opened Data Group
    (``open:<id>``) is labelled like any Data Group, and its ``group:<id>`` option is left out so it cannot be
    picked twice."""
    current = list(current or [])
    opened = {v.split(":", 1)[1] for v in current if v.startswith(f"{OPEN}:")}
    labels = [{"label": b.option_label(f"group:{v.split(':', 1)[1]}"), "value": v}
              for v in current if v.startswith(f"{OPEN}:")]
    rest = [o for o in opts if not (o["value"].startswith("group:") and o["value"].split(":", 1)[1] in opened)]
    return labels + b.with_current(rest, [v for v in current if not v.startswith(f"{OPEN}:")])


def opened_highlights(b, current, group):
    """The highlight values once ``group`` is opened (from the URL): ``open:<group>`` replaces the previously
    opened Data Group, unless the user already highlights ``group``; every other highlight stays. None when
    nothing changes (no valid group, or it is already highlighted)."""
    current = list(current or [])
    if group not in b.groups.index or f"{OPEN}:{group}" in current:
        return None
    values = [v for v in current if not v.startswith(f"{OPEN}:")]
    if f"group:{group}" not in values:
        values.append(f"{OPEN}:{group}")
    return values if values != current else None


MAX_DISTINCT = 64  # 8 hues x 8 marker symbols


def _color_options(b):
    n = int((~b.groups["is_noise"]).sum())
    opts = [{"label": f"Data Group (largest {N_COLORED_GROUPS} in color)", "value": "group"}]
    if n <= MAX_DISTINCT:
        opts.append({"label": f"Every Data Group ({n} colors × symbols)", "value": "every"})
    opts += [{"label": "Chosen Data Groups…", "value": "chosen"},
             {"label": "Data type", "value": "dtype"},
             {"label": "Annotated vs not", "value": "annotation"}]
    return opts


def enriched_here(b, held: pd.DataFrame, group: str, fdr: float) -> np.ndarray:
    """For the Knowledge Groups of ``b.term_groups_in(group)``: True where the enrichment test finds the
    Knowledge Group's grouped features concentrated in ``group`` (its best Data Group, enrichment padj < ``fdr``)."""
    if "enrichment_padj" not in b.terms or held.empty:
        return np.zeros(len(held), dtype=bool)
    t = b.terms.reindex(held["entity_id"])
    return ((t["enrichment_group"] == group) & (t["enrichment_padj"] < fdr)).to_numpy()


def _enriched_note(b, held: pd.DataFrame, group: str, fdr: float):
    """Names the Knowledge Groups the enrichment test places in ``group``, every annotation type."""
    hits = held[held["enriched"]]
    head = html.B("Enrichment test: ")
    if hits.empty:
        return ui.note([head, f"No Knowledge Group of any annotation type is enriched in {group} at FDR < {fdr}. "
                              "Few or none is usual: a pathway's features usually spread over several Data Groups."])
    links = []
    for eid in hits["entity_id"].head(MAX_ENRICHED_LISTED):
        links += [html.A(b.term_label(eid, 60), href=ui.href("/terms", term=eid)), "; "]
    more = len(hits) - MAX_ENRICHED_LISTED
    links[-1] = f" and {more} more (see the table)." if more > 0 else "."
    return ui.note([head, f"{len(hits)} Knowledge Group{'s' if len(hits) != 1 else ''} enriched in {group} at "
                          f"FDR < {fdr}: "] + links +
                   [" Coloured in the chart when of the chosen annotation type. These describe some of the members, "
                    "not the Data Group."])


def enrichment_board(b, fdr: float, spanning: bool = False) -> pd.DataFrame:
    """Enrichment leaderboard: Knowledge Groups whose grouped features are concentrated in one Data Group
    (``term_tests.enriched_terms``), ranked; ``spanning`` keeps those enriched in a Data Group with features of
    more than one data type."""
    t = kt.enriched_terms(b, fdr).reset_index()
    if spanning:
        t = t[(t["enrichment_group"].map(b.groups["n_dtypes"]).fillna(0) > 1).to_numpy()]
    t = t.assign(annotation=t["ann_type"].map(b.ann_label)).reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def _enrichment_leaderboard(b, fdr: float, spanning: bool, theme):
    """The enrichment leaderboard: its chart (each enriched Knowledge Group's share in its Data Group) and table."""
    t = enrichment_board(b, fdr, spanning)
    title = "Enrichment leaderboard: Knowledge Groups concentrated in one Data Group" + \
        (" (Data Groups spanning data types)" if spanning else "")
    other = [kt.EITHER, " The coherence test is on the ", html.A("Knowledge Groups", href="/terms?tab=coherence"), " tab."]
    if t.empty:
        return ui.card(title, ui.note([
            f"No Knowledge Group has its grouped features concentrated in one Data Group"
            f"{' spanning data types' if spanning else ''} at FDR < {fdr}. Few or none is usual: only part of the "
            "features are in Data Groups, and a pathway's features usually spread over several. "] + other),
            kt.ENRICHMENT_TEST)
    en = b.term_enrichment
    caption = (f"{len(t):,} distinct grouped feature sets ({int(t['enrichment_n_same'].sum()):,} Knowledge Groups) "
               f"concentrated in one Data Group at FDR < {fdr}, in {t['enrichment_group'].nunique():,} Data "
               f"Group{'s' if t['enrichment_group'].nunique() != 1 else ''}. Only the Knowledge Group's features "
               f"that are in Data Groups count (at least {int(en.get('min_grouped', 3))}, one per compound); their "
               "abundances play no part. Every Data Group holding at least two of them is scored by a hypergeometric "
               "test stratified by data type, and the best is kept. Enrichment p: the share of random sets of grouped features, with the "
               "same number per data type and the same annotation type, whose best Data Group scores at least as "
               f"well ({int(en.get('n_random_sets', 1000)):,} drawn, up to "
               f"{int(en.get('max_random_sets', 100_000)):,}). One BH across all annotation types, over distinct "
               "grouped feature sets: Knowledge Groups with identical grouped features are one row. Ranked by "
               "enrichment p, then the share in the Data Group. These Knowledge Groups describe some of the Data "
               "Group's members, not the Data Group. Chart: each Knowledge Group under its Data Group, the share of "
               "its grouped features there (k of n); click a bar to open the Data Group. ")
    cols = [("rank", "#", "int", 64), ("entity_id", "Knowledge Group", None, 150), ("term_name", "name"),
            ("annotation", "type", None, 170), ("enrichment_group", "Data Group", None, 140),
            ("enrichment_k", "grouped features there", "int", 120),
            ("enrichment_n", "grouped features tested", "int", 120),
            ("enrichment_share", "share there", "pct", 100), ("enrichment_p", "enrichment p", "p", 110),
            ("enrichment_padj", "enrichment padj", "p", 120),
            ("enrichment_n_same", "Knowledge Groups with these grouped features", "int", 170)]
    fig = fg.enrichment_bars(t.assign(label=t["entity_id"].map(lambda e: b.term_label(e, 44))), theme)
    return ui.card(title, [
        html.Div([caption] + other, className="small text-secondary mb-1"),
        ui.graph("gr-enrichment-fig", int(fig.layout.height), figure=fig),
        ui.grid("gr-enrichment-grid", t, cols, height=min(560, 120 + 42 * len(t)),
                export_name="knowledge_group_enrichment")], kt.ENRICHMENT_TEST)


def group_table_rows(b, spanning: bool, fdr: float) -> pd.DataFrame:
    """Every Data Group (largest first; ``spanning``: with features of more than one data type) and what the
    Group Table shows of it: its strongest design response, and the Knowledge Groups enriched in it at ``fdr``."""
    g = _groups_shown(b, spanning).reset_index()
    enriched = (b.terms.loc[b.terms["enrichment_padj"] < fdr, "enrichment_group"].value_counts()
                if "enrichment_padj" in b.terms else pd.Series(dtype=int))
    g["n_enriched"] = g["group"].map(enriched).fillna(0).astype(int)
    g["response"] = [f"{v} · {contrast_label(c)}" if isinstance(v, str) else ""
                     for v, c in zip(g["best_variable"], g["best_contrast"])]
    return g


def _group_table(b, spanning: bool, fdr: float):
    """The Group Table card: every Data Group, one row each; a click opens it in Group Highlight."""
    g = group_table_rows(b, spanning, fdr)
    title = f"{len(g):,} Data Groups" + (" spanning data types" if spanning else "")
    if g.empty:
        return ui.card(title, ui.note("No Data Group spans data types." if spanning else "This run has no Data "
                                                                                      "Groups."))
    caption = ("Features per data type (sort by one to find the Data Groups richest in it); annotated: the share of "
               "members with an annotation of any type; coherence: the mean correlation between members (descriptive); "
               "strongest design response: the comparison with the smallest padj of the Data Group's self-contained "
               f"set test; enriched Knowledge Groups: those whose grouped features the enrichment test places here "
               f"(padj < {fdr}). Click a Data Group to open it in Group Highlight.")
    cols = ([("group", "Data Group", None, 135), ("size", "features", "int", 90)] + b.composition_columns() +
            [("n_dtypes", "data types", "int", 90), ("frac_annotated", "annotated", "pct", 100),
             ("coherence", "coherence", "num", 100), ("response", "strongest design response", "wrap"),
             ("best_padj", "set test padj", "p", 100), ("n_enriched", "enriched Knowledge Groups", "int", 120)])
    return ui.card(title, [html.Div(caption, className="small text-secondary mb-1"),
                           ui.grid("gr-table-grid", g, cols, height=min(560, 120 + 42 * len(g)),
                                   export_name="data_groups")])


def _groups_shown(b, spanning: bool):
    """The non-noise groups, largest first; ``spanning`` keeps those with features of more than one data type."""
    g = b.groups[~b.groups["is_noise"]].sort_values("size", ascending=False)
    return g[g["n_dtypes"] > 1] if spanning else g


def _group_options(b, spanning: bool, keep=None):
    """Options of the group picker, labelled with the features per data type; ``keep`` stays listed."""
    g = _groups_shown(b, spanning)
    extra = [x for x in (keep or []) if x in b.groups.index and x not in g.index]
    rows = pd.concat([b.groups.loc[extra], g]) if extra else g
    return [{"label": f"{gid} ({c})", "value": gid} for gid, c in rows["composition"].items()]


def _colored_groups(b, mode="group", chosen=None):
    g = b.groups[~b.groups["is_noise"]].sort_values("size", ascending=False)
    if mode == "every":
        return g.index[:MAX_DISTINCT].tolist()
    if mode == "chosen":
        return [x for x in (chosen or []) if x in g.index][:MAX_DISTINCT]
    return g.index[:N_COLORED_GROUPS].tolist()


def register(app, b):
    @app.callback(Output("gr-highlight", "value"), Output("gr-highlight", "options"), Input("url", "search"),
                  Input("gr-highlight", "search_value"), Input("gr-highlight", "value"))
    def highlight(search, query, current):
        """The highlight dropdown's options (a search, or the default list) and, when the URL opens a Data Group
        (a table row, a network point, another tab), its value: the opened Data Group joins the highlights in
        place of the one opened before, so it can be turned off there like any other highlight. Value and
        options are set together: the dropdown drops any value missing from its options."""
        values = opened_highlights(b, current, _selected(search)) if ui.trigger() in (None, "url") else None
        opts = b.search(query, kinds=HL_KINDS, limit=300) if query else b.default_options(HL_KINDS)
        return (no_update if values is None else values), _hl_options(b, opts, current if values is None else values)

    @app.callback(Output("gr-color-groups-wrap", "style"), Input("gr-color", "value"))
    def show_group_picker(color):
        return {} if color == "chosen" else {"display": "none"}

    @app.callback(Output("gr-net-wrap", "style"), Output("gr-native-wrap", "style"), Output("gr-map-note", "children"),
                  Input("gr-view", "value"))
    def map_container(view):
        hide = {"display": "none"}
        if view == "native":
            return hide, {}, (b.native or {}).get("note", "")
        return {}, hide, [
            _network_caption(b), " Scroll to zoom, drag to pan, click a feature to open its Data Group. ",
            "Use the sidebar to include noise / unassigned features."]

    @app.callback(Output("gr-net", "figure"), Output("gr-highlight-summary", "children"),
                  Input("gr-highlight", "value"), Input("gr-color", "value"), Input("gr-color-groups", "value"),
                  Input("gr-edges", "value"), Input("filters", "data"), Input("theme", "data"))
    def network(hl, color, chosen, show_edges, filters, theme):
        f = b.features.loc[b.network_nodes]
        if not (filters or {}).get("include_noise"):
            f = f[~f["is_noise"].fillna(False).astype(bool)]
        sets = _highlight_sets(b, hl)
        color = color or "dtype"
        fig = fg.network_figure(f, b.drawn_edges if show_edges else b.drawn_edges.iloc[:0], theme,
                                color if color in ("dtype", "annotation") else "group",
                                _colored_groups(b, color, chosen), sets)
        fig.update_layout(uirevision="network")
        summary = None
        if sets:
            rows = []
            for label, ids in sets:
                in_net = f.index.intersection(list(ids))
                groups = b.features.loc[in_net, "group"].value_counts()
                rows.append(html.Li([html.B(label), f": {len(ids):,} features, {len(in_net):,} in the network",
                                     (", mostly in " + ", ".join(f"{g} ({n})" for g, n in groups.head(3).items()))
                                     if len(groups) else ""]))
            summary = ui.note(html.Ul(rows, className="mb-0 ps-3"))
        return fig, summary

    @app.callback(Output("gr-sizes", "figure"), Input("theme", "data"))
    def sizes(theme):
        return fg.size_histogram(b.groups, theme)

    @app.callback(Output("gr-native", "figure"), Input("url", "search"), Input("theme", "data"))
    def native_fig(search, theme):
        n = b.native or {}
        if n.get("kind") == "dendrogram":
            return fg.dendrogram(n, theme, _selected(search), height=640)
        if n.get("kind") == "hdbscan_tree":
            return fg.hdbscan_icicle(n, theme, _selected(search), height=640)
        return th.empty_figure(theme, "No clustering tree for this grouping method")

    @app.callback(Output("url", "href", allow_duplicate=True), Input("gr-net", "clickData"), State("url", "search"),
                  State("gr-highlight", "value"), prevent_initial_call=True)
    def click_feature(click, search, hl):
        if not click or "customdata" not in click["points"][0]:
            return no_update
        g = click["points"][0]["customdata"][1]
        if not g or g == "–" or g == _selected(search):
            return no_update
        # highlights are not written to the URL: the dropdown remembers them, and a stale highlight in the
        # URL would come back on reload / Back after being removed
        return ui.href("/groups", group=g)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("gr-native", "clickData"),
                  prevent_initial_call=True)
    def click_native(click):
        if not click:
            return no_update
        cd = click["points"][0].get("customdata")
        # dendrogram leaves carry the group name; condensed-tree segments carry [label, size, stability, group]
        g = cd if isinstance(cd, str) else (cd[3] if isinstance(cd, list) and len(cd) > 3 else None)
        return ui.href("/groups", group=g) if g else no_update

    @app.callback(Output("gr-table", "children"), Input("gr-spanning", "value"), Input("filters", "data"))
    def group_table(spanning, filters):
        return _group_table(b, bool(spanning), (filters or {}).get("fdr", b.fdr))

    @app.callback(Output("gr-pick", "value"), Output("gr-pick", "options"), Input("url", "search"),
                  State("url", "pathname"))
    def pick_sync(search, pathname):
        """The picker shows the Data Group the URL opens (a click anywhere changes only the URL). Value and
        options go out together: the dropdown drops a value its options lack."""
        if pathname != "/groups":
            return no_update, no_update
        g = _selected(search)
        g = g if g in b.groups.index else None
        return g, _group_options(b, False, [g] if g else [])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("gr-pick", "value"), State("url", "search"),
                  State("url", "pathname"), prevent_initial_call=True)
    def pick(value, search, pathname):
        if pathname != "/groups" or not value or value == _selected(search):
            return no_update
        return ui.href("/groups", group=value)

    # ---- the opened Data Group ------------------------------------------------------------------
    @app.callback(Output("gr-summary", "children"), Output("gr-detail", "children"), Input("url", "search"),
                  State("filters", "data"))
    def detail(search, filters):
        g = _selected(search)
        params = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        if not g or g not in b.groups.index:
            return ui.note("Pick a Data Group above, or click one in the network, the Group Table, or the "
                           "Enrichment Leaderboard."), None
        r = b.groups.loc[g]
        summary = ui.card(html.Div([g, ui.bait_button("group", g)],
                                   className="d-flex align-items-center flex-wrap gap-3"), [
            ui.stat_row([
                ui.stat("Features", f"{int(r['size']):,}", r["composition"]),
                ui.stat("Annotated", f"{r['frac_annotated']:.0%}" if pd.notna(r["frac_annotated"]) else "–"),
                ui.stat("Coherence", f"{r['coherence']:.2f}" if pd.notna(r.get("coherence")) else "–",
                        "mean member correlation"),
            ]),
            html.Div([html.Span("Strongest design response (self-contained set test): ", className="text-secondary"),
                      html.Span(f"{r['best_variable']} · {contrast_label(r['best_contrast'])} (padj {ui.fmt_p(r['best_padj'])})"
                                if isinstance(r.get("best_variable"), str) else "–")], className="small mb-1"),
        ])
        # default annotation type: that of the first Knowledge Group enriched here, else the one with the most
        # members in one Knowledge Group
        held = b.term_groups_in(g)
        hits = held[enriched_here(b, held, g, (filters or {}).get("fdr", b.fdr))]
        first = hits if len(hits) else held
        at_default = first.iloc[0]["ann_type"] if len(first) else (b.ann_types[0]["key"] if b.ann_types else None)
        tabs = dbc.Tabs([
            dbc.Tab(label="Abundance profile", tab_id="profile", children=html.Div([
                html.Div(ui.profile_controls(b, "gr", params), className="mt-2"),
                dbc.Row([dbc.Col(ui.graph("gr-profile", 360), lg=7), dbc.Col(html.Div(id="gr-assoc"), lg=5)]),
            ])),
            dbc.Tab(label="Members' annotations", tab_id="annotations", children=html.Div([
                html.Div([ui.labeled("Annotation type", ui.dropdown(
                    "gr-anntype", [{"label": a["label"], "value": a["key"]} for a in b.ann_types], at_default,
                    style={"minWidth": "260px"}))], className="controls mt-2"),
                html.Div(id="gr-enriched"),
                # responsive: drawn while its tab is hidden, the chart takes its width when the tab shows
                ui.graph("gr-comp", 440, responsive=True),
                html.Div(id="gr-knowledge", className="mt-3"),
            ])),
            dbc.Tab(label="Members", tab_id="members", children=html.Div(id="gr-members", className="mt-2")),
            dbc.Tab(label="Members' network", tab_id="within", children=html.Div(id="gr-within", className="mt-2")),
        ], active_tab="profile", className="mt-2")
        return summary, ui.card(f"Inside {g}", tabs)

    ui.register_subtabs(app, "gr-subtabs")

    @app.callback(Output("gr-subtabs", "active_tab"), Input("url", "search"), State("url", "pathname"))
    def subtab(search, pathname):
        """A Data Group opened from anywhere (the network, a table row, a leaderboard bar, a link) shows in Group
        Highlight."""
        return ui.subtab_for(search, SUBTABS, {"group": "highlight"}) if pathname == "/groups" else no_update

    @app.callback(Output("gr-leaderboard", "children"), Input("filters", "data"), Input("gr-lb-spanning", "value"),
                  Input("theme", "data"))
    def leaderboard_card(filters, spanning, theme):
        return _enrichment_leaderboard(b, (filters or {}).get("fdr", b.fdr), bool(spanning), theme)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("gr-enrichment-fig", "clickData"),
                  prevent_initial_call=True)
    def open_enriched_group(click):
        cd = (click or {}).get("points", [{}])[0].get("customdata")
        return ui.href("/groups", group=cd[0]) if isinstance(cd, list) and cd else no_update

    @app.callback(Output("gr-profile", "figure"), Output("gr-assoc", "children"),
                  Input("url", "search"), Input("gr-var", "value"), Input("gr-split", "value"), Input("filters", "data"),
                  Input("theme", "data"))
    def profile(search, var, split, filters, theme):
        g = _selected(search)
        if not g or g not in b.eig.index or not var:
            return th.empty_figure(theme, "No eigengene for this Data Group"), None
        fig = fg.profile_strip(b.eig.loc[g], b.samples, var, b.levels(var), theme,
                               "Data Group eigengene (display only, SD)", split=split,
                               split_levels=b.levels(split) if split else None)
        return fig, set_test_table(b, "group", g, (var, split), "gr-assoc-grid", f"{g}_set_tests")

    @app.callback(Output("gr-comp", "figure"), Output("gr-comp", "style"), Output("gr-enriched", "children"),
                  Output("gr-knowledge", "children"), Input("url", "search"), Input("gr-anntype", "value"),
                  Input("filters", "data"), Input("theme", "data"))
    def composition(search, at, filters, theme):
        g = _selected(search)
        if not g or not at:
            return th.empty_figure(theme, "Select an annotation type"), {"height": "440px"}, None, None
        fdr = (filters or {}).get("fdr", b.fdr)
        held = b.term_groups_in(g)
        held = held.assign(enriched=enriched_here(b, held, g, fdr))
        label = b.ann_label.get(at, at)
        of_type = held[held["ann_type"] == at]
        # the largest by members here, and every enriched one even when smaller
        top = of_type[(np.arange(len(of_type)) < MAX_TERM_BARS) | of_type["enriched"].to_numpy()]
        if top.empty:
            fig = th.empty_figure(theme, f"No {label} Knowledge Group among this Data Group's members")
        else:
            fig = fg.composition_bars(top.assign(label=top["entity_id"].map(lambda x: b.term_label(x, 48))), theme)
        shown = held[(held["k"] >= MIN_TERM_MEMBERS) | held["enriched"]]
        padj = b.terms["enrichment_padj"] if "enrichment_padj" in b.terms else pd.Series(dtype=float)
        shown = shown.assign(enriched_here=np.where(shown["enriched"], "yes", ""),
                             enrichment_padj=shown["entity_id"].map(padj).where(shown["enriched"]))
        shown = shown.sort_values(["enriched", "k", "share"], ascending=False, kind="mergesort")
        caption = (f"Every Knowledge Group (all annotation types) with at least {MIN_TERM_MEMBERS} of this Data "
                   "Group's members, one feature per compound: members here per data type, the Knowledge Group's "
                   "features in the integrated data, the share of them held here, the other Data Groups holding the "
                   "rest, and those in no Data Group. Enriched here: the enrichment test finds the Knowledge Group's "
                   f"grouped features concentrated in this Data Group (enrichment padj < {fdr}, one test per "
                   "Knowledge Group over every Data Group; all of them are in the Enrichment Leaderboard); these come "
                   "first, then the rest by members here. A broad Knowledge Group can lead by count while holding a small share, so "
                   "sort by share for the other view. These Knowledge Groups describe some of the members, not the "
                   "Data Group, whose other members may do something else. Whether a Knowledge Group's features "
                   "move together is a different question (the coherence test, on the Knowledge Groups tab), "
                   "answered without the Data Groups.")
        cols = ([("entity_id", "Knowledge Group", None, 130), ("term_name", "name"), ("annotation", "type", None, 150),
                 ("enriched_here", "enriched here", None, 110), ("enrichment_padj", "enrichment padj", "p", 120),
                 ("k", "members here", "int", 100)] + [(f"k_{d}", f"here {d}", "int", 80) for d in b.dtypes] +
                [("K", "Knowledge Group features", "int", 120), ("share", "share here", "pct", 90),
                 ("elsewhere", "other Data Groups", None, 220), ("ungrouped", "in no Data Group", "int", 110)])
        tbl = html.Div([html.Div(caption, className="small text-secondary mb-1"),
                        ui.grid("gr-knowledge-grid", shown.drop(columns="enriched"), cols, height=400,
                                export_name=f"{g}_knowledge_groups")])
        return fig, {"height": f"{int(fig.layout.height or 440)}px"}, _enriched_note(b, held, g, fdr), tbl

    @app.callback(Output("gr-members", "children"), Input("url", "search"))
    def members(search):
        g = _selected(search)
        if not g:
            return None
        m = b.group_members(g).reset_index().sort_values("kME", ascending=False)
        n_un = int((~m["is_annotated"]).sum())
        cols = [("feature_id", None, None, 220), ("dtype", None, None, 70), ("display_name", "name"),
                ("kME", "kME", "num", 90), ("degree", "degree", "int", 90),
                ("is_annotated", "annotated", None, 100), ("n_terms", "annotations", "int", 110)]
        if b.has_formulas and "formula" in m.columns:
            cols.insert(3, ("formula", "predicted formula", None, 140))
        return html.Div([
            html.Div(f"{len(m):,} members; {n_un:,} have no annotation of any type. kME = correlation with the "
                     "Data Group eigengene (how typical the feature is of the Data Group). Degree = network "
                     "neighbours. A feature's page shows its molecular family or genome neighbourhood.",
                     className="small text-secondary mb-1"),
            ui.grid("gr-mem-grid", m, cols, height=480, export_name=f"{g}_members"),
        ])

    @app.callback(Output("gr-within", "children"), Input("url", "search"), Input("theme", "data"))
    def within(search, theme):
        g = _selected(search)
        if not g:
            return None
        m = b.group_members(g)
        e = b.feature_edges
        inside = e[e["source"].isin(m.index) & e["target"].isin(m.index)]
        degree = pd.concat([inside["source"], inside["target"]]).value_counts()
        m = m.assign(deg_in=degree.reindex(m.index).fillna(0)).sort_values(["deg_in", "kME"], ascending=False)
        ids = list(m.index[:MAX_WITHIN])
        idset = set(ids)
        sub = inside[inside["source"].isin(idset) & inside["target"].isin(idset)]
        caption = (f"Edges of the run's {b.network_name} between members of this Data Group."
                   if b.network_kind == "real" else
                   "Edges of the derived nearest-neighbour network between members of this Data Group "
                   "(a display aid; the clustering did not use edges).")
        if len(m) > MAX_WITHIN:
            caption += f" Showing the {MAX_WITHIN} best-connected members of {len(m):,}."
        if len(sub) > MAX_WITHIN_EDGES:
            caption += (f" Drawing {MAX_WITHIN_EDGES:,} of their {len(sub):,} edges: every member's strongest edges "
                        "first.")
            sub = net.strongest_edges(sub, MAX_WITHIN_EDGES)
        connected = set(sub["source"]) | set(sub["target"])
        if len(ids) - len(connected) > 0:
            caption += f" {len(ids) - len(connected):,} shown members have no edge to another member."
        nodes = [{"data": {"id": f, "label": (m.at[f, "display_name"] or "")[:24] if isinstance(m.at[f, "display_name"], str) else "",
                           "size": 10 + 14 * max(float(m.at[f, "kME"]) if pd.notna(m.at[f, "kME"]) else 0, 0),
                           "dtype": m.at[f, "dtype"], "ann": "yes" if m.at[f, "is_annotated"] else "no"}}
                 for f in ids]
        els = nodes + [{"data": {"source": s, "target": t, "width": 1.0, "color": th.chrome(theme)["muted"]}}
                       for s, t in sub[["source", "target"]].itertuples(index=False)]
        ss = th.cytoscape_stylesheet(theme) + [
            {"selector": f'[dtype = "{d}"]', "style": {"background-color": th.dtype_color(theme, d)}} for d in b.dtypes
        ] + [{"selector": '[ann = "no"]', "style": {"background-opacity": 0.25, "border-width": 2,
                                                    "border-color": th.chrome(theme)["ink2"]}},
             {"selector": "node", "style": {"min-zoomed-font-size": 14, "font-size": 10}}]
        legend = html.Div([
            *[html.Span([html.Span(className="legend-dot", style={"background": th.dtype_color(theme, d)}), d],
                        className="me-3") for d in b.dtypes],
            html.Span("hollow = unannotated · size = kME · zoom in to read names · click a node to open the feature",
                      className="text-secondary"),
        ], className="small mb-1")
        return html.Div([html.Div(caption, className="small text-secondary mb-1"), legend,
                         cyto.Cytoscape(id="gr-within-cyto", elements=els, stylesheet=ss,
                                        layout={"name": "cose", "animate": False, "numIter": 600},
                                        style={"width": "100%", "height": "520px"}, wheelSensitivity=0.2)])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("gr-within-cyto", "tapNodeData"),
                  prevent_initial_call=True)
    def tap_feature(data):
        return ui.href("/feature", id=data["id"]) if data else no_update

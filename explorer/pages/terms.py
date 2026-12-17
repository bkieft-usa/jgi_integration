"""Knowledge Groups, in three subtabs: every Knowledge Group and annotation type (Group Table), one Knowledge
Group's project statistics (Group Highlight), and the coherence leaderboard (do a Knowledge Group's features move
together?). Whether its grouped features are concentrated in one Data Group, the enrichment test, is on the Data
Groups tab."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import term_tests as kt
from explorer import theme as th
from explorer.pages.groups import set_test_table
from tools.explorer_bundle import covariation as cov

SHARED = "__shared__"   # browse option: terms whose features come from more than one data type, of every type
MAX_RANGES = 25         # Knowledge Groups drawn in the coherence leaderboard's chart; its table lists them all


def _selected(search):
    return parse_qs((search or "").lstrip("?")).get("term", [None])[0]


def _browse_options(b):
    shared = [{"label": "Shared across data types (every annotation type)", "value": SHARED}] \
        if len(b.dtypes) > 1 else []
    return shared + [{"label": a["label"], "value": a["key"]} for a in b.ann_types]


SUBTABS = ("table", "highlight", "coherence")


def layout(b, params):
    term = params.get("term")
    opts = [{"label": b.term_label(term, 120), "value": term}] if term else []
    table = [
        html.Div([
            ui.labeled("Annotation type", ui.dropdown(
                "tm-browse", _browse_options(b), params.get("browse"), clearable=True,
                placeholder="All annotation types", style={"minWidth": "320px"})),
            ui.spanning_switch("tm-spanning", b, "Only Knowledge Groups spanning data types"),
        ], className="controls"),
        html.Div(id="tm-table"),
        html.Div(_annotation_types_card(), className="mt-3"),
    ]
    highlight = [
        html.Div(ui.labeled("Knowledge Group", ui.dropdown(
            "tm-pick", opts, term, placeholder="Scroll or type to search Knowledge Groups…", clearable=True,
            searchable=True, style={"minWidth": "520px"})), className="controls"),
        html.Div(id="tm-body"),
    ]
    leaderboard = [
        html.Div(ui.spanning_switch("tm-lb-spanning", b, "Only Knowledge Groups spanning data types"),
                 className="controls"),
        html.Div(id="tm-leaderboard"),
    ]
    return html.Div([
        ui.page_header("Knowledge Groups",
                       "Group Table: every Knowledge Group (pathway, module, reaction, KO, EC number, COG, compound "
                       "class, ...) with its features per data type, coherence test, and enrichment test, and what "
                       "each annotation type covers. Pick \"Shared across data types\" to list the Knowledge Groups "
                       "that link features of different omic layers through shared IDs (e.g. a KEGG reaction with "
                       "both its enzyme's transcripts and its metabolites). Group Highlight: one Knowledge Group: "
                       "whether its features move together (the coherence test), how they split across Data Groups, "
                       "whether it changes across your metadata, and which features carry it; clicking a Knowledge "
                       "Group anywhere opens it here. Coherence Leaderboard: the Knowledge Groups whose features "
                       "move together more than random features. Whether a Knowledge Group's grouped features are "
                       "concentrated in one Data Group is a different test, the enrichment test, on the Data Groups "
                       "tab."),
        ui.subtabs("tm-subtabs", [("table", "Group Table", table), ("highlight", "Group Highlight", highlight),
                                  ("coherence", "Coherence Leaderboard", leaderboard)],
                   ui.subtab_for(params, SUBTABS, {"term": "highlight", "browse": "table"}, otherwise="table")),
    ])


def kg_table_rows(b, browse=None, spanning=False, fdr=0.05):
    """The Group Table's Knowledge Groups: every one, those of one annotation type (``browse``), or (``SHARED``)
    those with features of more than one data type; ``spanning`` keeps only the latter in any case.
    ``co-varies``: coherence padj < ``fdr``; ``enriched_in``: the Data Group the enrichment test places it in."""
    t = b.terms.reset_index()
    if browse == SHARED or spanning:
        t = t[t["n_dtypes"] > 1]
    if browse and browse != SHARED:
        t = t[t["ann_type"] == browse]
    t = t.assign(annotation=t["ann_type"].map(b.ann_label)).sort_values(["n_dtypes", "n_features"], ascending=False)
    t["co-varies"] = t["coherence_padj"].map(lambda q: "" if pd.isna(q) else ("yes" if q < fdr else "no"))
    t["enriched_in"] = kt.enriched_in(t, fdr)
    return t


def _kg_table(b, browse=None, spanning=False, fdr=0.05):
    """The Group Table card: the Knowledge Groups of ``kg_table_rows``; a click opens one in Group Highlight."""
    t = kg_table_rows(b, browse, spanning, fdr)
    if browse == SHARED:
        title = f"{len(t):,} Knowledge Groups shared across data types"
    else:
        title = (f"{len(t):,} {b.ann_label.get(browse, browse)} Knowledge Groups" if browse else
                 f"{len(t):,} Knowledge Groups") + (" spanning data types" if spanning else "")
    cols = [("entity_id", "Knowledge Group", None, 160)] + \
        ([("annotation", "type", None, 170)] if not browse or browse == SHARED else []) + \
        [("term_name", "name", None, 260), ("n_features", "features", "int", 100)] + b.composition_columns() + \
        [("n_dtypes", "data types", "int", 100), ("coherence", "coherence", "num", 100),
         ("coherence_padj", "coherence padj", "p", 120), ("co-varies", "co-varies", None, 100),
         ("n_grouped", "grouped", "int", 100), ("enriched_in", "enriched in", None, 140),
         ("best_contrast", "strongest design response", None, 220), ("best_padj", "set test padj", "p", 110)]
    caption = ("Features per data type (columns tx, mx, ...; sort by one to find the Knowledge Groups richest in "
               "it): a Knowledge Group with more than one links features of different omic layers through a "
               "shared ID. Coherence: mean correlation between the Knowledge Group's features, tested against random "
               "sets of features with the same data types and annotation type; co-varies = coherence padj < "
               f"{fdr} (blank: too few features). Grouped: its features in a Data Group. Enriched in: the Data "
               "Group where the enrichment test, a different question answered on the Data Groups tab, finds its "
               f"grouped features concentrated (enrichment padj < {fdr}). Strongest design response: the "
               "comparison with the smallest padj of its competitive set test. Click a Knowledge Group to open it in "
               "Group Highlight.")
    name = f"knowledge_groups_{browse.strip('_')}" if browse else "knowledge_groups"
    return ui.card(title, [html.Div(caption, className="small text-secondary mb-1"),
                           ui.grid("tm-table-grid", t, cols, height=560, export_name=name, pin=1)])


def annotation_types(b, fdr: float) -> pd.DataFrame:
    """Per annotation type: the data types whose features carry it (``scope``), annotated features, Knowledge
    Groups, those with features of more than one data type, those with a coherence test, the distinct feature
    sets among them (identical Knowledge Groups once) and the share of those sets that co-vary more than random
    features at ``fdr`` (coherence test), and the distinct grouped feature sets concentrated in one Data Group at
    ``fdr`` (enrichment test)."""
    rows = []
    cov_by_type = kt.type_summary(b, fdr).set_index("ann_type")
    for a in b.ann_types:
        at = a["key"]
        tt = b.terms[b.terms["ann_type"] == at]
        sc = cov_by_type.loc[at] if at in cov_by_type.index else None
        rows.append({"ann_type": at, "annotation": a["label"],
                     "scope": "; ".join(th.DTYPE_LABEL.get(d, d) for d in b.ann_type_dtypes.get(at, [])) or "–",
                     "n_features": int(b.ann.loc[b.ann["ann_type"] == at, "feature_id"].nunique()),
                     "n_terms": len(tt), "n_shared": int((tt["n_dtypes"] > 1).sum()) if "n_dtypes" in tt else 0,
                     "n_scored": int(sc["n_terms"]) if sc is not None else 0,
                     "n_sets": int(sc["n_sets"]) if sc is not None else 0,
                     "pct_covary": round(100 * float(sc["share"])) if sc is not None else None,
                     "n_enriched": kt.n_enriched(tt, fdr)})
    return pd.DataFrame(rows)


def _annotation_types_card():
    return ui.card("Annotation types at a glance", [
        html.Div("For each annotation type: the data types whose features carry it, how many features carry it, how "
                 "many of its Knowledge Groups have features of more than one data type (shared IDs linking omic "
                 "layers), the share of its scored Knowledge Groups whose features co-vary more than random features "
                 "(coherence test), and how many have their grouped features concentrated in one Data Group "
                 "(enrichment test, Data Groups tab), both at the sidebar FDR. Knowledge Groups with identical "
                 "features count once, and large Knowledge Groups pass the coherence test more easily than small "
                 "ones: the chart by size on the Coherence Leaderboard splits the share. Click a row to see where "
                 "that type's features fall.", className="small text-secondary mb-2"),
        html.Div(id="tm-anntypes"),
        html.Div(id="tm-anntype-panel", className="mt-3", children=ui.note(
            "Click an annotation type in the table to see how its features divide among the Data Groups.")),
    ])


def leaderboard(b, fdr: float, spanning: bool = False) -> pd.DataFrame:
    """Coherence leaderboard: Knowledge Groups whose features co-vary more than random features (coherence padj
    < ``fdr``), one row per distinct feature set: the smallest coherence p first, then the highest coherence
    (p does not depend on how many Knowledge Groups an annotation type has; padj does); ``spanning`` keeps the
    Knowledge Groups with features of more than one data type."""
    t = kt.scored_terms(b, fdr, spanning=spanning)
    t = kt.distinct_sets(t[t["covaries"]]).reset_index()
    t = t.assign(annotation=t["ann_type"].map(b.ann_label))
    t = t.sort_values(["coherence_p", "coherence"], ascending=[True, False],
                      kind="mergesort").reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def _coherence_leaderboard(b, fdr: float, spanning: bool, theme):
    """The coherence leaderboard: its chart (the leading Knowledge Groups against random sets) and table."""
    t = leaderboard(b, fdr, spanning)
    which = "Knowledge Groups spanning data types" if spanning else "Knowledge Groups"
    title = f"Coherence leaderboard: {which} whose features move together"
    other = [kt.EITHER, " The enrichment test is on the ", html.A("Data Groups", href="/groups?tab=enrichment"), " tab."]
    if t.empty:
        return ui.card(title, ui.note([f"No Knowledge Group{' spanning data types' if spanning else ''} co-varies "
                                       f"more than random features at FDR < {fdr}. "] + other), kt.COHERENCE_TEST)
    cv = b.term_covariation
    pct = int(cv.get("percentile", 95))
    caption = (f"{len(t):,} distinct feature sets ({int(t['n_same_members'].sum()):,} Knowledge Groups) whose "
               f"features co-vary more than random features at FDR < {fdr}. Coherence: the mean correlation between "
               "all of the Knowledge Group's features across samples (one per compound), grouped or not; the Data "
               "Groups play no part. Coherence p: the share of random sets of features, with the same number per "
               "data type and the same annotation type, that are at least as "
               f"coherent ({int(cv.get('n_random_sets', 1000)):,} drawn, up to "
               f"{int(cv.get('max_random_sets', 100_000)):,} for the most coherent); BH within each annotation type "
               "over distinct feature sets. Knowledge Groups with identical features are one row. Ranked by "
               "coherence p, then coherence: Knowledge Groups that no random set reached share the smallest p, and "
               "coherence orders them. Large Knowledge Groups pass at smaller correlations than small ones. ")
    top = t.head(MAX_RANGES)
    others = top["n_same_members"].astype(int) - 1
    top = top.assign(label=[b.term_label(e, 48) + (f" (+{n} with the same features)" if n else "")
                            for e, n in zip(top["entity_id"], others)])
    chart = (f"Chart: the {'top ' + str(len(top)) if len(top) < len(t) else str(len(top))} by rank. Dot: the "
             "Knowledge Group's coherence; grey bar: random sets of the same composition, from their median to "
             f"their {pct}th percentile. Click a dot or a Knowledge Group to open it.")
    cols = [("rank", "#", "int", 64), ("entity_id", "Knowledge Group", None, 150), ("term_name", "name"),
            ("annotation", "type", None, 170), ("n_scored", "features", "int", 100)] + b.composition_columns() + \
        [("coherence", "coherence", "num", 110), ("coherence_random", "random (median)", "num", 120),
         ("coherence_random_95", f"random ({pct}th pct)", "num", 120), ("coherence_p", "coherence p", "p", 110),
         ("coherence_padj", "coherence padj", "p", 120),
         ("n_same_members", "Knowledge Groups with these features", "int", 150)]
    fig = fg.coherence_ranges(top, theme, pct)
    return ui.card(title, [
        html.Div([caption, chart, " "] + other, className="small text-secondary mb-1"),
        ui.graph("tm-ranges", int(fig.layout.height), figure=fig),
        ui.grid("tm-leaderboard-grid", t, cols, height=min(560, 120 + 42 * len(t)),
                export_name="knowledge_group_coherence")], kt.COHERENCE_TEST)


def _size_card(b, fdr: float, spanning: bool, theme):
    """Per annotation type, the share of distinct feature sets that co-vary, one panel per Knowledge Group size."""
    s = kt.band_summary(b, fdr, spanning)
    title = "Coherence test by annotation type and Knowledge Group size"
    if s.empty:
        return ui.card(title, ui.note("No Knowledge Group has enough features to score" +
                                      (" among Knowledge Groups spanning data types." if spanning else ".")))
    n_types = s["ann_type"].nunique()
    fig = fg.covariation_size_panels(s, theme, fdr, [band for band, _, _ in cov.SIZE_BANDS], kt.MIN_BAND_SETS)
    return ui.card(title, [
        ui.graph("tm-types", max(240, 26 * n_types + 110), figure=fig),
        html.Div("Share of each annotation type's distinct feature sets that co-vary more than random features "
                 f"(coherence padj < {fdr}); Knowledge Groups with identical features count once. One panel per "
                 "Knowledge Group size: random sets of many features vary little, so a large Knowledge Group passes "
                 "at a much lower coherence than a small one, and a type of large Knowledge Groups would otherwise "
                 "look more coherent than a type of small ones. Compare bars within a panel. "
                 f"n < {kt.MIN_BAND_SETS}: too few sets for a share. Counts in the hover; click a bar to browse that "
                 "type's Knowledge Groups.", className="small text-secondary")])


def _coherence_card(b, r, fdr: float):
    """This Knowledge Group's coherence test: its coherence, the verdict, and (chart) the random range."""
    cv = b.term_covariation
    pct = int(cv.get("percentile", 95))
    if pd.isna(r.get("coherence")):
        body = [html.Div("–", className="stat-value"),
                html.Div(f"Not tested: fewer than {cv.get('min_set_size', 3)} features (one per compound), or "
                         "excluded from set tests.", className="small")]
        return ui.card("Coherence test", body, kt.COHERENCE_TEST)
    yes = r["coherence_padj"] < fdr
    same = int(r["n_same_members"]) - 1 if pd.notna(r.get("n_same_members")) else 0
    text = [html.Div(f"{r['coherence']:.2f}", className="stat-value"),
            html.Div(("Co-varies more than random features" if yes else "Not more than random features") +
                     f" (coherence p {ui.fmt_p(r['coherence_p'])}, padj {ui.fmt_p(r['coherence_padj'])}, FDR "
                     f"{fdr}).", className="small fw-semibold"),
            html.Div(f"Coherence: the mean correlation between its {int(r['n_scored']):,} features across samples "
                     "(one per compound), grouped or not. Random sets of features with the same number per data type "
                     f"and the same annotation type: median {r['coherence_random']:.2f}, {pct}% below "
                     f"{r['coherence_random_95']:.2f}. Coherence p: the share of "
                     f"{int(r['coherence_n_random']):,} random sets at least as coherent; BH within the annotation "
                     "type." + (f" {same} other Knowledge Group{'s have' if same > 1 else ' has'} exactly these "
                                f"features and share{'' if same > 1 else 's'} this result." if same else ""),
                     className="small text-secondary")]
    return ui.card("Coherence test", dbc.Row([dbc.Col(text, lg=5), dbc.Col(ui.graph("tm-coherence", 170), lg=7)]),
                   kt.COHERENCE_TEST)


def _enrichment_line(b, r, fdr: float):
    """One line: where the enrichment test (Data Groups tab) places this Knowledge Group."""
    head = [html.Span("Enrichment test", className="fw-semibold"), " (",
            html.A("Data Groups", href="/groups?tab=enrichment"), " tab): "]
    if pd.isna(r.get("enrichment_padj")):
        tail = [f"not tested: fewer than {int(b.term_enrichment.get('min_grouped', 3))} of its features (one per "
                "compound) are in Data Groups."]
    elif r["enrichment_padj"] < fdr:
        g = r["enrichment_group"]
        tail = ["enriched in ", html.A(g, href=ui.href("/groups", group=g)),
                f", {int(r['enrichment_k'])} of its {int(r['enrichment_n'])} grouped features (enrichment padj "
                f"{ui.fmt_p(r['enrichment_padj'])})."]
    else:
        tail = [f"not concentrated in one Data Group (enrichment padj {ui.fmt_p(r['enrichment_padj'])})."]
    return html.Div(head + tail, className="small mb-1")


def register(app, b):
    @app.callback(Output("tm-pick", "value"), Output("tm-pick", "options"), Input("url", "search"),
                  Input("tm-pick", "search_value"), State("tm-pick", "value"), State("url", "pathname"))
    def options(search, query, current, pathname):
        """The picker shows the Knowledge Group the URL opens (a click anywhere changes only the URL); it searches
        every Knowledge Group. Value and options go out together: the dropdown drops a value its options lack."""
        if pathname != "/terms":
            return no_update, no_update
        value = no_update
        if ui.trigger() in (None, "url"):
            value = current = _selected(search)
        if query:
            opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                    for o in b.search(query, kinds=["term"], limit=300)]
        else:   # the most common Knowledge Groups of every type
            opts = b.default_options(["term"], limit=b.DEFAULT_LIMIT, strip_kind=True)
        return value, b.with_current(opts, current)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-pick", "value"), State("url", "search"),
                  prevent_initial_call=True)
    def pick(value, search):
        if not value or value == _selected(search):
            return no_update
        return ui.href("/terms", term=value)

    @app.callback(Output("tm-table", "children"), Input("tm-browse", "value"), Input("tm-spanning", "value"),
                  Input("filters", "data"))
    def kg_table(browse, spanning, filters):
        return _kg_table(b, browse, bool(spanning), (filters or {}).get("fdr", b.fdr))

    @app.callback(Output("tm-body", "children"), Input("url", "search"), Input("filters", "data"))
    def body(search, filters):
        term = _selected(search)
        fdr = (filters or {}).get("fdr", b.fdr)
        if not term or term not in b.terms.index:
            return ui.note("Pick a Knowledge Group above, or click one in the Group Table or the Coherence "
                           "Leaderboard.")
        r = b.terms.loc[term]
        members = b.term_members(term)
        held = members.loc[members["group"].notna() & ~members["is_noise"].fillna(False).astype(bool), "group"]
        stats = ui.stat_row([
            ui.stat("Features", f"{int(r['n_features']):,}", r["composition"]),
            ui.stat("In Data Groups", f"{int(r['n_grouped']):,}"),
            ui.stat("Data Groups holding them", f"{held.nunique():,}"),
        ])
        name = r["term_name"] if isinstance(r["term_name"], str) and r["term_name"] != r["term_id"] else ""
        params = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        header = html.Div([
            html.Div([html.H5([r["term_id"], html.Span(f"  {name}", className="text-secondary")], className="mb-0"),
                      ui.bait_button("term", term)], className="d-flex align-items-center flex-wrap gap-3"),
            html.Div(b.ann_label.get(r["ann_type"], r["ann_type"]), className="small text-secondary mb-2"),
        ])
        return html.Div([
            header, stats, _coherence_card(b, r, fdr),
            dbc.Row([
                dbc.Col(ui.card("(a) How the Knowledge Group divides among Data Groups",
                                [_enrichment_line(b, r, fdr), ui.graph("tm-groups", 420),
                                 html.Div(id="tm-groups-note", className="small text-secondary")]), lg=6),
                dbc.Col(ui.card("(b) Knowledge Group response to the design", [
                    ui.profile_controls(b, "tm", params),
                    ui.graph("tm-profile", 330), html.Div(id="tm-assoc")]), lg=6),
            ]),
            ui.card("(c) Features in this Knowledge Group", ui.grid(
                "tm-members", members.reset_index().sort_values(["group", "kME"], ascending=[True, False]),
                [("feature_id", None, None, 220), ("dtype", None, None, 70), ("display_name", "name"),
                 ("group", "Data Group", None, 130), ("kME", "kME", "num", 90), ("is_selected", "selected", None, 100)],
                height=420, export_name=f"{r['term_id']}_features")),
        ])

    ui.register_subtabs(app, "tm-subtabs")

    @app.callback(Output("tm-subtabs", "active_tab"), Input("url", "search"), Input("tm-browse", "value"),
                  State("url", "pathname"))
    def subtab(search, browse, pathname):
        """A Knowledge Group opened from anywhere (a table row, a leaderboard dot, a link) shows in Group Highlight;
        an annotation type picked (e.g. a bar of the chart by size) shows its Knowledge Groups in the Group Table."""
        if pathname != "/terms":
            return no_update
        if ui.trigger() == "tm-browse":
            return "table" if browse else no_update
        return ui.subtab_for(search, SUBTABS, {"term": "highlight", "browse": "table"})

    @app.callback(Output("tm-leaderboard", "children"), Input("filters", "data"), Input("tm-lb-spanning", "value"),
                  Input("theme", "data"))
    def leaderboard_card(filters, spanning, theme):
        fdr = (filters or {}).get("fdr", b.fdr)
        return html.Div([_coherence_leaderboard(b, fdr, bool(spanning), theme),
                         _size_card(b, fdr, bool(spanning), theme)])

    @app.callback(Output("tm-anntypes", "children"), Input("filters", "data"))
    def anntypes(filters):
        t = annotation_types(b, (filters or {}).get("fdr", b.fdr))
        if t.empty:
            return ui.note("No annotation types in this run.")
        return ui.grid("tm-anntypes-grid", t, [("annotation", "Annotation type", "wrap", 150),
                                               ("scope", "data types", "wrap", 170),
                                               ("n_features", "features", "int", 100),
                                               ("n_terms", "Knowledge Groups", "int", 120),
                                               ("n_shared", "Knowledge Groups shared across data types", "int", 120),
                                               ("n_scored", "Knowledge Groups scored", "int", 120),
                                               ("n_sets", "distinct feature sets", "int", 110),
                                               ("pct_covary", "% of sets co-varying", "num", 120),
                                               ("n_enriched", "enriched in a Data Group", "int", 120)],
                       height=min(560, 90 + 62 * len(t)), export_name="annotation_types", row_id="ann_type")

    @app.callback(Output("tm-anntype-panel", "children"),
                  Input({"type": "nav-grid", "id": "tm-anntypes-grid"}, "cellClicked"), Input("filters", "data"),
                  Input("theme", "data"), prevent_initial_call=True)
    def anntype_panel(cell, filters, theme):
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
        terms["enriched_in"] = kt.enriched_in(terms, (filters or {}).get("fdr", b.fdr))
        stats = ui.stat_row([
            ui.stat("Annotated features", f"{len(feats):,}", f"{len(f):,} in Data Groups"),
            ui.stat("Data Groups containing them", f"{len(counts):,}"),
            ui.stat("Knowledge Groups", f"{len(terms):,}"),
        ])
        return ui.card(f"{label}: where its features fall", [
            stats,
            ui.graph("tm-anntype-groups", max(220, 18 * min(len(counts), 25) + 70),
                     figure=fg.type_group_bars(counts.head(25), theme)),
            html.Div("Bars: grouped features annotated with this type in each Data Group (largest 25). "
                     "Click a bar to open the Data Group. Table: each Knowledge Group's grouped features, its "
                     "coherence test, and the Data Group the enrichment test places it in (blank: not enriched).",
                     className="small text-secondary mb-2"),
            ui.grid("tm-anntype-terms", terms, [("entity_id", "Knowledge Group", None, 120), ("term_name", "name"),
                                                ("n_grouped", "grouped features", "int", 120),
                                                ("coherence", "coherence", "num", 100),
                                                ("coherence_padj", "coherence padj", "p", 120),
                                                ("enriched_in", "enriched in", None, 130)],
                    height=320, export_name=f"{at}_terms"),
        ])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-anntype-groups", "clickData"),
                  prevent_initial_call=True)
    def open_anntype_group(click):
        if not click:
            return no_update
        return ui.href("/groups", group=click["points"][0]["y"])

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-ranges", "clickData"),
                  prevent_initial_call=True)
    def open_ranked(click):
        cd = (click or {}).get("points", [{}])[0].get("customdata")
        return ui.href("/terms", term=cd[0]) if isinstance(cd, list) and cd else no_update

    @app.callback(Output("tm-browse", "value"), Input("tm-types", "clickData"), prevent_initial_call=True)
    def browse_type(click):
        cd = (click or {}).get("points", [{}])[0].get("customdata")
        return cd[2] if isinstance(cd, list) and len(cd) > 2 else no_update

    @app.callback(Output("tm-coherence", "figure"), Input("url", "search"), Input("filters", "data"),
                  Input("theme", "data"))
    def coherence_fig(search, filters, theme):
        term = _selected(search)
        if not term or term not in b.terms.index or pd.isna(b.terms.at[term, "coherence"]):
            return th.empty_figure(theme, "")
        fdr = (filters or {}).get("fdr", b.fdr)
        r = b.terms.loc[[term]].reset_index()
        r = r.assign(label=r["term_id"], covaries=(r["coherence_padj"] < fdr).to_numpy())
        fig = fg.coherence_ranges(r, theme, int(b.term_covariation.get("percentile", 95)), height=170)
        fig.update_yaxes(showticklabels=False)          # the card is about this one Knowledge Group
        return fig.update_layout(margin=dict(l=16, r=16, t=40, b=48))

    @app.callback(Output("tm-groups", "figure"), Output("tm-groups-note", "children"),
                  Input("url", "search"), Input("filters", "data"), Input("theme", "data"))
    def groups_fig(search, filters, theme):
        term = _selected(search)
        if not term or term not in b.terms.index:
            return th.empty_figure(theme, ""), None
        members = b.term_members(term)
        counts = members["group"].dropna()
        if not (filters or {}).get("include_noise"):
            counts = counts[~members.loc[counts.index, "is_noise"].astype(bool)]
        counts = counts.value_counts().rename("k").rename_axis("group").reset_index()
        if counts.empty:
            return th.empty_figure(theme, "None of this Knowledge Group's features are in Data Groups"), None
        fdr = (filters or {}).get("fdr", b.fdr)
        r = b.terms.loc[term]
        enriched_in = r["enrichment_group"] if pd.notna(r.get("enrichment_padj")) and r["enrichment_padj"] < fdr \
            else None
        counts = counts.sort_values(["k", "group"], ascending=[False, True])
        top = counts[(np.arange(len(counts)) < 25) | (counts["group"] == enriched_in).to_numpy()]
        ungrouped = int(len(members) - members["group"].notna().sum())
        note = f"{ungrouped:,} of the Knowledge Group's features were not selected for grouping. " if ungrouped else ""
        note += ("Bars are counts; the label is the share of the Knowledge Group's features in that Data Group. " +
                 (f"Coloured: {enriched_in}, where the enrichment test finds its grouped features concentrated. "
                  if enriched_in else "") +
                 "A pathway rarely sits in one Data Group: its features can co-vary and still spread. Click a bar "
                 "to open the Data Group.")
        return fg.term_group_bars(top, theme, len(members), enriched_in), note

    @app.callback(Output("tm-profile", "figure"), Output("tm-assoc", "children"),
                  Input("url", "search"), Input("tm-var", "value"), Input("tm-split", "value"), Input("theme", "data"))
    def profile(search, var, split, theme):
        term = _selected(search)
        if not term or not var:
            return th.empty_figure(theme, ""), None
        table = set_test_table(b, "term", term, (var, split), "tm-assoc-grid", "term_set_tests")
        if term not in b.term_eig.index:
            return th.empty_figure(theme, "Not tested as a set (too few features, a KEGG global map, or one of "
                                          "the largest Knowledge Groups)"), table
        fig = fg.profile_strip(b.term_eig.loc[term], b.samples, var, b.levels(var), theme,
                               "Knowledge Group eigengene (display only, SD)", split=split,
                               split_levels=b.levels(split) if split else None)
        return fig, table

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-groups", "clickData"),
                  prevent_initial_call=True)
    def click_group(click):
        if not click:
            return no_update
        return ui.href("/groups", group=click["points"][0]["y"])

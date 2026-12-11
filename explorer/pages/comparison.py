"""Knowledge-to-Data Comparison (question 5): do knowledge-driven terms co-vary in the data, and how do
their features spread over the data-driven groups? Descriptive only: no test, no FDR."""
from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th

MAX_RANGES = 40   # terms drawn in the coherence panel; the table lists every scored term


def _settings(b):
    cv = b.term_covariation
    return int(cv.get("n_random_sets", 1000)), int(cv.get("percentile", 95)), int(cv.get("min_set_size", 3))


def scored_terms(b, ann_type=None, spanning: bool = False) -> pd.DataFrame:
    """Terms with a coherence score (optionally of one annotation type, or spanning data types only), with
    ``covaries`` as a plain bool."""
    t = b.terms
    if "coherence" not in t:
        return t.iloc[0:0]
    t = t[t["coherence"].notna()]
    if ann_type:
        t = t[t["ann_type"] == ann_type]
    if spanning:
        t = t[t["n_dtypes"] > 1]
    return t.assign(covaries=t["covaries"].fillna(False).astype(bool))


def type_summary(b, spanning: bool = False) -> pd.DataFrame:
    """Per annotation type: terms scored, terms that co-vary more than random features, and their share."""
    t = scored_terms(b, spanning=spanning)
    rows = []
    for a in b.ann_types:
        g = t[t["ann_type"] == a["key"]]
        if len(g):
            rows.append({"ann_type": a["key"], "annotation": a["label"], "n_scored": len(g),
                         "n_covary": int(g["covaries"].sum()), "share": float(g["covaries"].mean())})
    return pd.DataFrame(rows, columns=["ann_type", "annotation", "n_scored", "n_covary", "share"])


def layout(b, params):
    n_random, pct, min_size = _settings(b)
    summary = type_summary(b)
    opts = [{"label": f"{r.annotation} ({r.n_scored:,} terms)", "value": r.ann_type}
            for r in summary.itertuples(index=False)]
    default = params.get("ann_type") if params.get("ann_type") in set(summary["ann_type"]) else \
        (summary.sort_values("n_scored", ascending=False)["ann_type"].iloc[0] if len(summary) else None)
    help_text = (f"Do the knowledge-driven terms (pathways, modules, reactions, compound classes, ...) show up in the "
                 f"data? For every term with at least {min_size} features (one per compound): its coherence, the "
                 f"average correlation between its features across samples, against {n_random:,} random sets of "
                 "features with the same number of each data type, drawn from the features carrying the same "
                 f"annotation type. A term co-varies more than random features when its coherence is above "
                 f"{pct}% of the random sets. Its grouped features' spread over the data-driven groups is compared "
                 "with random features in the same way. Descriptive: no p-values.")
    return html.Div([
        ui.page_header("Knowledge-to-Data Comparison", help_text),
        ui.note(f"About {100 - pct}% of terms land above the random range by chance alone, so compare each annotation "
                f"type's share with that {100 - pct}% and treat a single term near the edge with care."),
        ui.note("A pathway seldom sits in one data-driven group. Its enzymes and metabolites can respond in different "
                "directions and at different times, a metabolite takes part in many pathways, and a feature belongs "
                "to one group only. A term can co-vary clearly and still spread over many groups; spanning fewer "
                "groups than random features means the grouping pulled its features together. Terms over-represented "
                "in one group are listed on that group's page (Data-Driven Groupings)."),
        html.Div([ui.spanning_switch("kc-spanning", b, "Only terms spanning data types")], className="controls"),
        ui.card("Terms whose features co-vary more than random features", [
            ui.graph("kc-types", max(200, 24 * len(summary) + 80)),
            html.Div(f"Share of each annotation type's scored terms whose coherence is above {pct}% of random sets "
                     f"(counts in the hover). Dashed line: the {100 - pct}% expected by chance. Click a bar to list "
                     "that type's terms below.", className="small text-secondary"),
        ]),
        html.Div([ui.labeled("Annotation type", ui.dropdown("kc-anntype", opts, default,
                                                            style={"minWidth": "320px"}))], className="controls"),
        dbc.Row([
            dbc.Col(ui.card("(a) Coherence of each term against random sets", [
                ui.graph("kc-ranges", 560), html.Div(id="kc-ranges-note", className="small text-secondary")]), lg=7),
            dbc.Col(ui.card("(b) Spread over data-driven groups against random features", [
                ui.graph("kc-spread", 460), html.Div(id="kc-spread-note", className="small text-secondary")]), lg=5),
        ]),
        ui.card("Terms", html.Div(id="kc-table")),
    ])


def register(app, b):
    n_random, pct, _ = _settings(b)

    @app.callback(Output("kc-types", "figure"), Input("kc-spanning", "value"), Input("theme", "data"))
    def types(spanning, theme):
        s = type_summary(b, bool(spanning))
        if s.empty:
            return th.empty_figure(theme, "No term has enough features to score"
                                   + (" among terms spanning data types" if spanning else ""))
        return fg.covariation_type_bars(s, theme, (100 - pct) / 100)

    @app.callback(Output("kc-anntype", "value"), Input("kc-types", "clickData"), prevent_initial_call=True)
    def pick_type(click):
        if not click:
            return no_update
        return click["points"][0]["customdata"][2]

    @app.callback(Output("kc-ranges", "figure"), Output("kc-ranges-note", "children"),
                  Output("kc-spread", "figure"), Output("kc-spread-note", "children"), Output("kc-table", "children"),
                  Input("kc-anntype", "value"), Input("kc-spanning", "value"), Input("theme", "data"))
    def detail(at, spanning, theme):
        t = scored_terms(b, at, bool(spanning)) if at else scored_terms(b).iloc[0:0]
        if t.empty:
            empty = th.empty_figure(theme, "No scored terms for this selection")
            return empty, None, empty, None, ui.note("Pick an annotation type with scored terms.")
        t = t.reset_index()
        t["label"] = t["entity_id"].map(lambda e: b.term_label(e, 48))
        t["excess"] = t["coherence"] - t["coherence_random_95"]
        top = t.sort_values(["random_percentile", "excess"], ascending=False).head(MAX_RANGES)
        ranges = fg.coherence_ranges(top, theme, pct)
        n_cov = int(t["covaries"].sum())
        ranges_note = (f"{n_cov:,} of {len(t):,} terms ({n_cov / len(t):.0%}) co-vary more than random features; "
                       f"showing the {len(top)} highest. Dot: the term's coherence. Grey bar: {n_random:,} random sets "
                       f"of the same composition, from their median to their {pct}th percentile; small terms have "
                       "wide bars. Members that move in opposite directions cancel, so a term split into two "
                       "opposite camps scores low even when it responds (see its profile). Click a dot to open the "
                       "term.")
        sp = t[t["n_groups"].notna() & t["n_groups_random"].notna() & (t["n_grouped"] >= 2)]
        if sp.empty:
            spread, spread_note = th.empty_figure(theme, "No scored term has two grouped features"), None
        else:
            spread = fg.spread_scatter(sp, theme)
            fewer = int((sp["n_groups"] < sp["n_groups_random"]).sum())
            spread_note = (f"Terms with at least two grouped features. {fewer:,} of {len(sp):,} span fewer groups "
                           "than random features of the same data types and annotation type (below the dashed "
                           "line): the grouping kept their features closer together than chance, even where no "
                           "single group holds most of them. Click a point to open the term.")
        t["co-varies"] = t["covaries"].map({True: "yes", False: "no"})
        cols = [("entity_id", None, None, 140), ("term_name", "name"), ("n_scored", "features", "int", 90)] + \
            b.composition_columns() + [
            ("coherence", "coherence", "num", 100), ("coherence_random", "random (median)", "num", 130),
            ("coherence_random_95", f"random ({pct}th pct)", "num", 130),
            ("random_percentile", "above % of random sets", "num", 160), ("co-varies", "co-varies", None, 100),
            ("n_grouped", "grouped", "int", 90), ("n_groups", "groups spanned", "int", 120),
            ("n_groups_random", "random features span", "num", 150),
            ("concentration", "largest share in one group", "num", 170), ("top_group", "that group", None, 120)]
        table = html.Div([
            html.Div("Every scored term of this type. Coherence: mean correlation between the term's features "
                     "(one per compound). Random: sets of the same number of features per data type, from features "
                     "with this annotation type. Click a term to open it, or a group to open the group.",
                     className="small text-secondary mb-1"),
            ui.grid("kc-grid", t.sort_values(["random_percentile", "excess"], ascending=False), cols, height=480,
                    export_name=f"term_coherence_{at}"),
        ])
        return ranges, ranges_note, spread, spread_note, table

    @app.callback(Output("url", "href", allow_duplicate=True), Input("kc-ranges", "clickData"),
                  Input("kc-spread", "clickData"), prevent_initial_call=True)
    def open_term(click_ranges, click_spread):
        fired = ui.trigger()
        click = {"kc-ranges": click_ranges, "kc-spread": click_spread}.get(fired, click_ranges or click_spread)
        if not click:
            return no_update
        cd = click["points"][0].get("customdata")
        return ui.href("/terms", term=cd[0]) if isinstance(cd, list) and cd else no_update

"""Knowledge terms: look up a pathway / KO / EC / COG / compound class and see its project statistics."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer.pages.groups import set_test_table


SHARED = "__shared__"   # browse option: terms whose features come from more than one data type, of every type


def _selected(search):
    return parse_qs((search or "").lstrip("?")).get("term", [None])[0]


def _browse_options(b):
    shared = [{"label": "Shared across data types (every annotation type)", "value": SHARED}] \
        if len(b.dtypes) > 1 else []
    return shared + [{"label": a["label"], "value": a["key"]} for a in b.ann_types]


def layout(b, params):
    term = params.get("term")
    opts = [{"label": b.term_label(term, 120), "value": term}] if term else []
    return html.Div([
        ui.page_header("Knowledge-Driven Groupings",
                       "Type a pathway, module, reaction, KO, EC number, COG, or compound class to see how its "
                       "features split across data-driven groups, whether it changes across your metadata, and which "
                       "features carry it. Browse \"Shared across data types\" to list the terms that link features "
                       "of different omics through shared IDs (e.g. a KEGG reaction with both its enzyme's transcripts "
                       "and its metabolites)."),
        html.Div([
            ui.labeled("Term", ui.dropdown("tm-pick", opts, term, placeholder="Search terms…", clearable=True,
                                           searchable=True, style={"minWidth": "520px"})),
            ui.labeled("Browse by annotation type", ui.dropdown(
                "tm-browse", _browse_options(b), params.get("browse"), clearable=True,
                placeholder="(optional) list terms of one type", style={"minWidth": "320px"})),
            ui.spanning_switch("tm-spanning", b, "Only terms spanning data types"),
        ], className="controls"),
        html.Div(id="tm-body"),
    ])


def _browse(b, browse, spanning=False):
    """All terms of one annotation type, or (``SHARED``) every term with features of more than one data type;
    ``spanning`` keeps only the latter in either case."""
    t = b.terms.reset_index()
    if browse == SHARED or spanning:
        t = t[t["n_dtypes"] > 1]
    if browse == SHARED:
        title = f"{len(t):,} terms shared across data types"
    else:
        t = t[t["ann_type"] == browse]
        title = f"{len(t):,} {b.ann_label.get(browse, browse)} terms" + (" spanning data types" if spanning else "")
    t = t.assign(annotation=t["ann_type"].map(b.ann_label)).sort_values(["n_dtypes", "n_features"], ascending=False)
    if "covaries" in t:
        t["co-varies"] = t["covaries"].map({True: "yes", False: "no"})
    cols = [("entity_id", None, None, 160)] + ([("annotation", "type", None, 170)] if browse == SHARED else []) + \
        [("term_name", "name"), ("n_features", "features", "int", 100)] + b.composition_columns() + \
        [("n_dtypes", "data types", "int", 100), ("coherence", "coherence", "num", 100),
         ("random_percentile", "above % of random sets", "num", 160), ("co-varies", "co-varies", None, 100),
         ("n_grouped", "grouped", "int", 100), ("n_groups", "groups spanned", "int", 130),
         ("n_groups_random", "random features span", "num", 150),
         ("concentration", "largest share in one group", "num", 180),
         ("best_contrast", "strongest design response", None, 220), ("best_padj", "camera padj", "p", 110)]
    caption = ("Features per data type (columns tx, mx, ...; sort by one to find the terms richest in it): a term "
               "with more than one links features of different omics through a shared ID. Coherence: mean "
               "correlation between the term's features; co-varies = above "
               f"{b.term_covariation.get('percentile', 95)}% of random sets of features with the same data types and "
               "annotation type (blank: too few features). Groups spanned against random features: fewer means the "
               "grouping kept the term's features together. Strongest design response: the comparison with the "
               "smallest camera padj.")
    return ui.card(title, [html.Div(caption, className="small text-secondary mb-1"),
                           ui.grid("tm-browse-grid", t, cols, height=560, export_name=f"terms_{browse.strip('_')}")])


def _coherence_stat(b, r):
    """Coherence of the term (mean correlation between its features) and how it compares with random sets."""
    pct = b.term_covariation.get("percentile", 95)
    if pd.isna(r.get("coherence")):
        return ui.stat("Coherence", "–", f"not scored (fewer than {b.term_covariation.get('min_set_size', 3)} "
                                         "features, or excluded from set tests)")
    n = int(b.term_covariation.get("n_random_sets", 1000))
    above = f"above all {n:,} random sets" if r["random_percentile"] >= 100 else \
        f"above {r['random_percentile']:.0f}% of random sets"
    verdict = (f"co-varies more than random features ({above})" if bool(r.get("covaries"))
               else f"within the random range ({above})")
    return ui.stat("Coherence", f"{r['coherence']:.2f}",
                   f"{verdict}; random sets: median {r['coherence_random']:.2f}, {pct}% below "
                   f"{r['coherence_random_95']:.2f}")


def register(app, b):
    @app.callback(Output("tm-pick", "options"), Output("tm-pick", "placeholder"), Input("tm-pick", "search_value"),
                  Input("tm-browse", "value"), Input("tm-spanning", "value"), State("tm-pick", "value"))
    def options(query, browse, spanning, current):
        spanning = bool(spanning) or browse == SHARED
        browse = None if browse == SHARED else browse
        which = "terms spanning data types" if spanning else "terms"
        placeholder = f"Scroll or type to search {b.ann_label.get(browse, browse)} {which}…" if browse \
            else f"Scroll or type to search {which}…"
        if query:
            opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                    for o in b.search(query, kinds=["term"], limit=300, ann_type=browse, spanning=spanning)]
        else:  # a browsed type lists all its terms; otherwise the most common terms of every type
            opts = b.default_options(["term"], ann_type=browse, limit=10_000 if browse else b.DEFAULT_LIMIT,
                                     strip_kind=True, spanning=spanning)
        return b.with_current(opts, current), placeholder

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-pick", "value"), State("url", "search"),
                  prevent_initial_call=True)
    def pick(value, search):
        if not value or value == _selected(search):
            return no_update
        return ui.href("/terms", term=value)

    @app.callback(Output("tm-body", "children"), Input("url", "search"), Input("tm-browse", "value"),
                  Input("tm-spanning", "value"))
    def body(search, browse, spanning):
        term = _selected(search)
        if browse and not term:
            return _browse(b, browse, bool(spanning))
        if term and ui.trigger() == "tm-spanning":      # the switch only filters the term lists
            return no_update
        if not term or term not in b.terms.index:
            return ui.note("Search for a term above, or pick an annotation type to browse its terms.")
        r = b.terms.loc[term]
        members = b.term_members(term)
        stats = ui.stat_row([
            ui.stat("Features", f"{int(r['n_features']):,}", r["composition"]),
            _coherence_stat(b, r),
            ui.stat("In data-driven groups", f"{int(r['n_grouped']):,}"),
            ui.stat("Groups spanned", int(r["n_groups"]) if pd.notna(r.get("n_groups")) else "–",
                    f"random features: {r['n_groups_random']:.0f}" if pd.notna(r.get("n_groups_random")) else None),
            ui.stat("Largest share in one group", f"{r['concentration']:.0%}" if pd.notna(r.get("concentration")) else "–",
                    f"in {r['top_group']}" if isinstance(r.get("top_group"), str) else None),
        ])
        name = r["term_name"] if isinstance(r["term_name"], str) and r["term_name"] != r["term_id"] else ""
        params = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        header = html.Div([
            html.Div([html.H5([r["term_id"], html.Span(f"  {name}", className="text-secondary")], className="mb-0"),
                      ui.bait_button("term", term)], className="d-flex align-items-center flex-wrap gap-3"),
            html.Div(b.ann_label.get(r["ann_type"], r["ann_type"]), className="small text-secondary mb-2"),
        ])
        return html.Div([
            header, stats,
            dbc.Row([
                dbc.Col(ui.card("(a) How the term divides among data-driven groups",
                                [ui.graph("tm-groups", 420), html.Div(id="tm-groups-note",
                                                                      className="small text-secondary")]), lg=6),
                dbc.Col(ui.card("(b) Term response to the design", [
                    ui.profile_controls(b, "tm", params),
                    ui.graph("tm-profile", 330), html.Div(id="tm-assoc")]), lg=6),
            ]),
            ui.card("(c) Features with this term", ui.grid(
                "tm-members", members.reset_index().sort_values(["group", "kME"], ascending=[True, False]),
                [("feature_id", None, None, 220), ("dtype", None, None, 70), ("display_name", "name"),
                 ("group", None, None, 130), ("kME", "kME", "num", 90), ("is_selected", "selected", None, 100)],
                height=420, export_name=f"{r['term_id']}_features")),
        ])

    @app.callback(Output("tm-groups", "figure"), Output("tm-groups-note", "children"),
                  Input("url", "search"), Input("filters", "data"), Input("theme", "data"))
    def groups_fig(search, filters, theme):
        term = _selected(search)
        fdr = (filters or {}).get("fdr", b.fdr)
        if not term or term not in b.terms.index:
            return th.empty_figure(theme, ""), None
        members = b.term_members(term)
        counts = members["group"].dropna()
        if not (filters or {}).get("include_noise"):
            counts = counts[~members.loc[counts.index, "is_noise"].astype(bool)]
        counts = counts.value_counts().rename("k").rename_axis("group").reset_index()
        if counts.empty:
            return th.empty_figure(theme, "None of this term's features are in data-driven groups"), None
        e = b.enrichment_for_term(term)[["group", "n", "fold", "padj"]]
        counts = counts.merge(e, on="group", how="left")
        top = counts.sort_values(["k", "padj"], ascending=[False, True]).head(25)
        ungrouped = int(len(members) - members["group"].notna().sum())
        note = f"{ungrouped:,} of the term's features were not selected for grouping. " if ungrouped else ""
        r = b.terms.loc[term]
        if pd.notna(r.get("n_groups_random")):
            note += (f"Random features of the same data types and annotation type would span about "
                     f"{r['n_groups_random']:.0f} groups. ")
        note += ("A pathway rarely sits in one group: its features can co-vary and still spread. Blue bars: the term "
                 "is over-represented in that group (stratified hypergeometric test). Click a bar to open the group.")
        return fg.term_group_bars(top, theme, fdr), note

    @app.callback(Output("tm-profile", "figure"), Output("tm-assoc", "children"),
                  Input("url", "search"), Input("tm-var", "value"), Input("tm-split", "value"), Input("theme", "data"))
    def profile(search, var, split, theme):
        term = _selected(search)
        if not term or not var:
            return th.empty_figure(theme, ""), None
        table = set_test_table(b, "term", term, (var, split), "tm-assoc-grid", "term_set_tests")
        if term not in b.term_eig.index:
            return th.empty_figure(theme, "Not tested as a set (too few features, a KEGG global map, or one of "
                                          "the largest terms)"), table
        fig = fg.profile_strip(b.term_eig.loc[term], b.samples, var, b.levels(var), theme,
                               "Term eigengene (display only, SD)", split=split,
                               split_levels=b.levels(split) if split else None)
        return fig, table

    @app.callback(Output("url", "href", allow_duplicate=True), Input("tm-groups", "clickData"),
                  prevent_initial_call=True)
    def click_group(click):
        if not click:
            return no_update
        return ui.href("/groups", group=click["points"][0]["y"])

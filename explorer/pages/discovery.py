"""Unannotated feature discovery: features that may take part in a biological process but carry no
database annotation, found through the data-driven groupings ("guilt by association")."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, ctx, dcc, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from tools.explorer_bundle import network as net

MAX_GRAPH = 160
UNANNOTATED = [{"label": "no annotation of any type", "value": "any"},
               {"label": "not annotated with this annotation type", "value": "type"}]
LINKS = [{"label": "directly connected in the network", "value": "direct"},
         {"label": "in the same data-driven group", "value": "group"}]


def _param(search, key):
    return parse_qs((search or "").lstrip("?")).get(key, [None])[0]


def layout(b, params):
    term, fid = params.get("term"), params.get("feature")
    ann_type = params.get("type") or (term.split("::", 1)[0] if term else None)
    tab = params.get("tab") or ("feature" if fid else "term")
    return html.Div([
        ui.page_header("Unannotated Feature Discovery",
                       "Features with no database annotation can still be placed in a biological process by the "
                       "company they keep: if a feature's network neighbours or group-mates share an annotation, that "
                       "annotation is a hypothesis for the feature. These are hypotheses to test, not annotations."),
        dbc.Tabs([
            dbc.Tab(label="Start from an annotation", tab_id="term", children=html.Div([
                html.P("Pick an annotation type to scroll through all of its terms (most common first) or type to "
                       "filter them; with no type chosen, type to search terms of every type. Unannotated features "
                       "linked to the features that carry the chosen term are listed as candidates.",
                       className="small mt-2"),
                html.Div([
                    ui.labeled("Annotation type", ui.dropdown(
                        "dc-type", [{"label": a["label"], "value": a["key"]} for a in b.ann_types],
                        ann_type, clearable=True, placeholder="All types",
                        style={"minWidth": "240px"})),
                    ui.labeled("Annotation term", ui.dropdown(
                        "dc-term", [{"label": b.term_label(term, 120), "value": term}] if term else [], term,
                        placeholder="Search terms…", clearable=True, searchable=True,
                        style={"minWidth": "460px"})),
                    ui.labeled("Unannotated means", ui.dropdown("dc-unann", UNANNOTATED, params.get("unann", "any"),
                                                                style={"minWidth": "290px"})),
                    ui.labeled("Linked by", ui.dropdown("dc-link", LINKS, params.get("link", "direct"), style={"minWidth": "290px"})),
                ], className="controls"),
                html.Div(id="dc-term-body"),
            ])),
            dbc.Tab(label="Start from a feature", tab_id="feature", children=html.Div([
                html.P("Pick any feature (annotated or not) to see the annotations of the features closest to it, and "
                       "how strongly they agree.", className="small mt-2"),
                html.Div([ui.labeled("Feature", ui.dropdown(
                    "dc-feature", [{"label": b.feature_label(fid), "value": fid}] if fid else [], fid,
                    placeholder="Search a feature ID or name…", clearable=True, searchable=True,
                    style={"minWidth": "460px"}))], className="controls"),
                html.Div(id="dc-feature-body"),
            ])),
            dbc.Tab(label="All candidates", tab_id="all", children=html.Div([
                html.P("Every feature lacking an annotation type whose direct network neighbours carry one of that "
                       "type's terms more often than expected (neighbour-voting test, FDR within each annotation "
                       "type). The last column shows whether the term is also enriched in the feature's group.",
                       className="small mt-2"),
                html.Div([
                    ui.labeled("Annotation type", ui.dropdown(
                        "dc-all-type", [{"label": "All", "value": "all"}] +
                        [{"label": a["label"], "value": a["key"]} for a in b.ann_types], params.get("all_type", "all"),
                        style={"minWidth": "240px"})),
                    ui.labeled("Data type", ui.dropdown("dc-all-dtype", [{"label": "All", "value": "all"}] +
                                                        [{"label": th.DTYPE_LABEL.get(d, d), "value": d} for d in b.dtypes],
                                                        params.get("all_dtype", "all"))),
                    dbc.Switch(id="dc-all-strict", label="Only features with no annotation of any type",
                               value=params.get("strict", "1") != "0",
                               className="mb-1 small"),
                ], className="controls"),
                html.Div(id="dc-all-body"),
            ])),
        ], id="dc-tabs", active_tab=tab, className="mt-1"),
    ])


def _annotated_ids(b, mode, ann_type):
    if mode == "type":
        return set(b.ann.loc[b.ann["ann_type"] == ann_type, "feature_id"])
    return set(b.features.index[b.features["is_annotated"]])


def _scope(b, ann_type):
    return next((a.get("dtype_scope") for a in b.ann_types if a["key"] == ann_type), None)


def _term_candidates(b, term, mode, link):
    """Candidate table and the term's network features for one term."""
    at, tid = term.split("::", 1)
    term_feats = b.term_members(term)
    in_net = term_feats.index.intersection(b.network_nodes)
    annotated = _annotated_ids(b, mode, at)
    scope = _scope(b, at) if mode == "type" else None
    f = b.features
    votes = b.votes[(b.votes["ann_type"] == at) & (b.votes["term_id"] == tid)].set_index("feature_id") \
        if len(b.votes) else pd.DataFrame()
    genr = b.enrich[(b.enrich["ann_type"] == at) & (b.enrich["term_id"] == tid)].set_index("group")["padj"]
    if link == "direct":
        e = b.neighbors_of_set(in_net)
        e = e[~e["neighbor"].isin(annotated)]
        if scope:
            e = e[f.loc[e["neighbor"], "dtype"].to_numpy() == scope]
        if e.empty:
            return pd.DataFrame(), in_net
        c = e.groupby("neighbor").agg(term_neighbors=("feature_id", "nunique"), max_r=("weight", "max"))
        c["degree"] = f.loc[c.index, "degree"].to_numpy()
    else:
        groups = f.loc[in_net, "group"].dropna()
        groups = groups[~groups.map(b.groups["is_noise"]).fillna(False).astype(bool)]
        counts = groups.value_counts()
        members = f[f["group"].isin(counts.index) & ~f.index.isin(annotated)]
        if scope:
            members = members[members["dtype"] == scope]
        if members.empty:
            return pd.DataFrame(), in_net
        c = pd.DataFrame(index=members.index)
        c["term_in_group"] = members["group"].map(counts).to_numpy()
    c = c.rename_axis("feature_id")
    c["dtype"] = f.loc[c.index, "dtype"].to_numpy()
    c["display_name"] = f.loc[c.index, "display_name"].to_numpy()
    c["group"] = f.loc[c.index, "group"].to_numpy()
    c["kME"] = f.loc[c.index, "kME"].to_numpy()
    c["group_padj"] = c["group"].map(genr)
    if len(votes):
        c["vote_k"] = votes["k"].reindex(c.index)
        c["vote_n"] = votes["n"].reindex(c.index)
        c["vote_padj"] = votes["padj"].reindex(c.index)
    sort = ["vote_padj", "term_neighbors"] if link == "direct" and "vote_padj" in c else \
        (["term_neighbors"] if link == "direct" else ["group_padj", "kME"])
    asc = [True, False] if sort == ["vote_padj", "term_neighbors"] else ([False] if sort == ["term_neighbors"] else [True, False])
    return c.sort_values(sort, ascending=asc, na_position="last").reset_index(), in_net


def _node_hover(b, fid, lines) -> str:
    """Hover text for one network node: ID, name, data type, data-driven group, then ``lines``."""
    r = b.features.loc[fid]
    name = r["display_name"] if isinstance(r["display_name"], str) and r["display_name"] else ""
    group = r["group"] if isinstance(r["group"], str) else None
    if group and r.get("is_noise"):
        group_text = f"not in a data-driven group ({group})"
    else:
        group_text = f"data-driven group: {group}" if group else "not in a data-driven group"
    parts = [f"<b>{fid}</b>"] + ([fg.wrap_label(name, 80)] if name else []) + \
        [th.DTYPE_LABEL.get(r["dtype"], r["dtype"]), group_text] + lines
    return "<br>".join(parts)


def _subgraph(b, term, term_ids, cand, mode, theme):
    """The annotation's network features and the top candidates, with hover details on every node."""
    if cand.empty:
        return None
    cand = cand.head(MAX_GRAPH).set_index("feature_id")
    e = b.adj[b.adj["feature_id"].isin(term_ids) & b.adj["neighbor"].isin(cand.index)]
    members = pd.Index(e["feature_id"].unique())
    edges = e.rename(columns={"feature_id": "source", "neighbor": "target"})[["source", "target", "weight"]]
    pos = net.layout(list(members) + list(cand.index), edges)
    at = term.split("::", 1)[0]
    ann_text = f"knowledge-driven group: {b.ann_label.get(at, at)} · {fg.wrap_label(b.term_label(term, 10_000), 80)}"
    missing = f"no {b.ann_label.get(at, at)} annotation" if mode == "type" else "no annotation of any type"
    links = e.groupby("neighbor")["feature_id"].nunique()

    def cand_lines(fid):
        r = cand.loc[fid]
        out = [missing, f"connected to {int(links.get(fid, 0))} feature(s) in this knowledge-driven group"]
        if pd.notna(r.get("vote_padj")):
            out.append(f"neighbor-vote padj {r['vote_padj']:.2g}")
        return out

    rows = [(f, "member", _node_hover(b, f, [ann_text])) for f in members] + \
           [(f, "candidate", _node_hover(b, f, cand_lines(f))) for f in cand.index]
    nodes = pd.DataFrame(rows, columns=["feature_id", "kind", "hover"]).set_index("feature_id").join(pos)
    caption = html.Div(f"Top {min(len(cand), MAX_GRAPH)} candidates and the annotated features they connect to. "
                       "Hover a node for its details; click it to open the feature.",
                       className="small text-secondary mb-1")
    return html.Div([caption, ui.graph("dc-net", 460, figure=fg.discovery_network(nodes, edges, theme))])


def _votes_table(b, grid_id, votes, fdr, caption):
    if votes.empty:
        return ui.note(caption + " None of them carries an annotation.")
    v = votes.assign(entity_id=votes["ann_type"] + "::" + votes["term_id"],
                     annotation=votes["ann_type"].map(b.ann_label),
                     support=votes["k"].astype(str) + " of " + votes["n"].astype(str))
    return html.Div([html.Div(caption, className="small text-secondary mb-1"),
                     ui.grid(grid_id, v, [("annotation", "type", None, 150), ("entity_id", None, None, 120),
                                          ("term_name", "name", None, 200),
                                          ("support", "carrying it", None, 110),
                                          ("supporting", "feature IDs carrying it"),
                                          ("share", "share", "num", 80), ("p", "p", "p", 90)],
                             height=320, export_name=grid_id)])


def register(app, b):
    term_lists = {}

    def type_options(at):
        """Every term of one annotation type, most common first (the dropdown filters these as you type)."""
        if at not in term_lists:
            t = b.terms[b.terms["ann_type"] == at].sort_values(["n_features", "term_id"], ascending=[False, True])
            term_lists[at] = [{"label": f"{b.term_label(e, 110)}  ({n:,} features)", "value": e}
                              for e, n in zip(t.index, t["n_features"])]
        return term_lists[at]

    @app.callback(Output("dc-term", "options"), Output("dc-term", "value"), Output("dc-term", "placeholder"),
                  Input("dc-type", "value"), Input("dc-term", "search_value"), State("dc-term", "value"))
    def term_options(at, query, current):
        if at:
            try:
                trigger = ctx.triggered_id
            except Exception:  # called outside a request (tests)
                trigger = None
            if trigger == "dc-term":                # typing: the dropdown filters the full list itself
                return no_update, no_update, no_update
            opts = type_options(at)
            keep = current if current and current.startswith(f"{at}::") else None
            return opts, keep, f"Scroll or type to filter {len(opts):,} {b.ann_label.get(at, at)} terms…"
        opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                for o in b.search(query, kinds=["term"], limit=300)] if query else \
            b.default_options(["term"], strip_kind=True)
        return b.with_current(opts, current), no_update, "Scroll or type to search terms of every type…"

    @app.callback(Output("url", "search", allow_duplicate=True),
                  Input("dc-tabs", "active_tab"), Input("dc-type", "value"), Input("dc-term", "value"),
                  Input("dc-unann", "value"), Input("dc-link", "value"), Input("dc-feature", "value"),
                  Input("dc-all-type", "value"), Input("dc-all-dtype", "value"), Input("dc-all-strict", "value"),
                  State("url", "pathname"), prevent_initial_call=True)
    def keep_in_url(tab, at, term, unann, link, fid, all_type, all_dtype, strict, pathname):
        """The selections live in the URL, so the tab reopens as it was left (e.g. after opening a
        feature from the network) and links can be shared."""
        if pathname != "/discovery":
            return no_update
        q = ui.href("", tab=tab if tab != "term" else None, type=at, term=term,
                    unann=unann if unann != "any" else None, link=link if link != "direct" else None,
                    feature=fid, all_type=all_type if all_type != "all" else None,
                    all_dtype=all_dtype if all_dtype != "all" else None, strict=None if strict else "0")
        return q  # "" when every control is at its default, so a stale query is cleared

    @app.callback(Output("dc-feature", "options"), Input("dc-feature", "search_value"), State("dc-feature", "value"))
    def feature_options(query, current):
        opts = [{"label": o["label"], "value": o["value"].split(":", 1)[1]}
                for o in b.search(query, kinds=["feature"], limit=300)] if query else \
            b.default_options(["feature"], strip_kind=True)
        return b.with_current(opts, current)

    @app.callback(Output("dc-term-body", "children"), Input("dc-term", "value"), Input("dc-unann", "value"),
                  Input("dc-link", "value"), Input("filters", "data"), Input("theme", "data"))
    def term_body(term, mode, link, filters, theme):
        fdr = (filters or {}).get("fdr", b.fdr)
        if not term or term not in b.terms.index:
            return ui.note("Search for an annotation term above.")
        at = term.split("::", 1)[0]
        cand, in_net = _term_candidates(b, term, mode, link)
        n_all = len(b.term_members(term))
        stats = ui.stat_row([
            ui.stat("Features with the term", f"{n_all:,}", f"{len(in_net):,} in the network"),
            ui.stat("Candidates", f"{len(cand):,}",
                    "directly connected" if link == "direct" else "in the same groups"),
            ui.stat("With neighbour-vote FDR < " + f"{fdr:g}",
                    f"{int((cand.get('vote_padj', pd.Series(dtype=float)) < fdr).sum()):,}" if len(cand) else "0")
            if link == "direct" else
            ui.stat(f"In groups enriched for the term (FDR < {fdr:g})",
                    f"{int((cand['group_padj'] < fdr).sum()):,}" if len(cand) else "0"),
        ])
        notes = []
        if link == "direct" and b.bipartite:
            notes.append(ui.note("This network only links features of different data types (bipartite: e.g. genes to "
                                 "metabolites), so direct candidates are always of the other data type. Switch "
                                 "'Linked by' to 'same data-driven group' to find same-data-type candidates."))
        if cand.empty:
            return html.Div([stats, *notes, ui.note("No candidates for this term with these settings.")])
        if link == "direct":
            cols = [("feature_id", None, None, 220), ("dtype", None, None, 60), ("display_name", "name"),
                    ("group", None, None, 120), ("term_neighbors", "neighbours with term", "int", 160),
                    ("max_r", "strongest r", "num", 110)]
            if "vote_padj" in cand:
                cols += [("vote_padj", "neighbour-vote padj", "p", 160)]
            cols += [("group_padj", "group enrichment padj", "p", 170)]
            explain = ("Neighbours with term: how many features carrying the term are directly connected to the "
                       "candidate. Neighbour-vote padj: is the term over-represented among all the candidate's "
                       "annotated neighbours (hypergeometric, FDR)? Group enrichment padj: is the term enriched in "
                       "the candidate's group?")
            graph = _subgraph(b, term, set(in_net), cand, mode, theme)
            body = dbc.Row([dbc.Col(ui.grid("dc-term-grid", cand, cols, height=460,
                                            export_name=f"candidates_{term.replace('::', '_')}"), lg=7),
                            dbc.Col(graph, lg=5)])
        else:
            cols = [("feature_id", None, None, 220), ("dtype", None, None, 60), ("display_name", "name"),
                    ("group", None, None, 120), ("term_in_group", "group members with term", "int", 180),
                    ("kME", "kME", "num", 80), ("group_padj", "group enrichment padj", "p", 170)]
            explain = ("Unannotated members of every group that contains features with the term. Group enrichment "
                       "padj: is the term enriched in that group (hypergeometric, FDR)? kME: how typical the "
                       "candidate is of its group.")
            body = ui.grid("dc-term-grid", cand, cols, height=460, export_name=f"candidates_{term.replace('::', '_')}")
        return html.Div([stats, *notes, html.Div(explain, className="small text-secondary mb-2"), body])

    @app.callback(Output("dc-feature-body", "children"), Input("dc-feature", "value"), Input("filters", "data"))
    def feature_body(fid, filters):
        fdr = (filters or {}).get("fdr", b.fdr)
        if not fid or fid not in b.features.index:
            return ui.note("Search for a feature above.")
        r = b.features.loc[fid]
        group = r["group"] if isinstance(r["group"], str) else None
        own = b.feature_annotations(fid)
        head = html.Div([
            html.H6([html.A(fid, href=ui.href("/feature", id=fid)),
                     html.Span(f"  {r['display_name']}" if r["display_name"] else "", className="text-secondary")]),
            html.Div([f"{th.DTYPE_LABEL.get(r['dtype'], r['dtype'])} · ",
                      html.A(group, href=ui.href("/groups", group=group)) if group else "not grouped",
                      f" · {len(own):,} annotations of its own" if len(own) else " · no annotation of any type"],
                     className="small text-secondary mb-2"),
        ])
        panels = []
        nb = b.neighbors(fid)
        if len(nb):
            w = dict(zip(nb["neighbor"], nb["weight"]))
            v = net.votes_from_neighbors(nb["neighbor"], b.ann, b.vote_bg, weights=w)
            nb_tab = b.features.loc[nb["neighbor"], ["dtype", "display_name", "group", "is_annotated", "n_terms"]] \
                .assign(r=nb["weight"].to_numpy()).rename_axis("feature_id").reset_index() \
                .sort_values("r", ascending=False)
            panels.append(ui.card("Annotations of its direct network neighbours", [
                _votes_table(b, "dc-nb-votes", v, fdr,
                             f"{len(nb):,} directly connected features. For each annotation term: how many of the "
                             "neighbours annotated with that type carry it, which ones (with their correlation r), "
                             "and the neighbour-voting p-value (hypergeometric)."),
                html.Div("The directly connected features:", className="small text-secondary mt-2 mb-1"),
                ui.grid("dc-nb-feats", nb_tab, [("feature_id", None, None, 220), ("dtype", None, None, 60),
                                                ("display_name", "name"), ("group", None, None, 120),
                                                ("r", "r", "num", 70), ("is_annotated", "annotated", None, 100),
                                                ("n_terms", "terms", "int", 70)],
                        height=260, export_name=f"{fid}_neighbours"),
            ]))
        pool = b.group_members(group).index if group else b.network_nodes
        pool = [p for p in pool if p != fid and b.features.at[p, "is_annotated"]]
        corr = b.correlated_features(fid, pool, top=10)
        if len(corr):
            v = net.votes_from_neighbors(corr.index, b.ann, b.vote_bg, weights=corr.to_dict())
            where = f"in its group ({group})" if group else "in the network"
            panels.append(ui.card(f"Annotations of the 10 most correlated annotated features {where}", [
                _votes_table(b, "dc-corr-votes", v, fdr,
                             "Same test on the 10 annotated features whose profiles correlate best with this one. "
                             "Useful when direct neighbours are of another data type."),
                html.Div("Those features:", className="small text-secondary mt-2 mb-1"),
                ui.grid("dc-corr-feats", b.features.loc[corr.index, ["dtype", "display_name", "group"]]
                        .assign(r=corr.to_numpy()).rename_axis("feature_id").reset_index(),
                        [("feature_id", None, None, 220), ("dtype", None, None, 60), ("display_name", "name"),
                         ("r", "r", "num", 70)], height=240, export_name=f"{fid}_correlated"),
            ]))
        if group:
            e = b.enrichment_for_group(group)
            e = e[e["padj"] < fdr].sort_values("padj").head(30).assign(
                entity_id=lambda d: d["ann_type"] + "::" + d["term_id"], annotation=lambda d: d["ann_type"].map(b.ann_label))
            panels.append(ui.card(f"Terms enriched in its group ({group})", ui.grid(
                "dc-group-enr", e, [("annotation", "type", None, 160), ("entity_id", None, None, 130),
                                    ("term_name", "name"), ("k", "k", "int", 60), ("fold", "fold", "num", 70),
                                    ("padj", "padj", "p", 80)], height=260, export_name=f"{group}_enrichment")
                if len(e) else ui.note(f"No term is enriched in {group} at FDR < {fdr}.")))
        return html.Div([head, *panels])

    @app.callback(Output("dc-all-body", "children"), Input("dc-all-type", "value"), Input("dc-all-dtype", "value"),
                  Input("dc-all-strict", "value"), Input("filters", "data"))
    def all_body(at, dtype, strict, filters):
        fdr = (filters or {}).get("fdr", b.fdr)
        v = b.votes[b.votes["padj"] < fdr] if len(b.votes) else b.votes
        if v.empty:
            return ui.note(f"No neighbour-voting result reaches FDR < {fdr}.")
        if at and at != "all":
            v = v[v["ann_type"] == at]
        f = b.features
        v = v.assign(dtype=f.loc[v["feature_id"], "dtype"].to_numpy(),
                     display_name=f.loc[v["feature_id"], "display_name"].to_numpy(),
                     group=f.loc[v["feature_id"], "group"].to_numpy(),
                     any_annotation=f.loc[v["feature_id"], "is_annotated"].to_numpy())
        if dtype and dtype != "all":
            v = v[v["dtype"] == dtype]
        if strict:
            v = v[~v["any_annotation"]]
        e = b.enrich.set_index(["ann_type", "term_id", "group"])["padj"]
        v = v.assign(group_padj=pd.MultiIndex.from_frame(v[["ann_type", "term_id", "group"]]).map(e.to_dict()),
                     entity_id=v["ann_type"] + "::" + v["term_id"], annotation=v["ann_type"].map(b.ann_label),
                     term_name=[b.terms["term_name"].get(f"{a}::{t}", "") for a, t in zip(v["ann_type"], v["term_id"])],
                     support=v["k"].astype(str) + " of " + v["n"].astype(str)).sort_values("padj")
        return ui.card(f"{v['feature_id'].nunique():,} features, {len(v):,} feature–term hypotheses", ui.grid(
            "dc-all-grid", v, [("feature_id", None, None, 210), ("dtype", None, None, 60), ("display_name", "name"),
                               ("group", None, None, 110), ("annotation", "type", None, 150),
                               ("entity_id", "term ID", None, 120), ("term_name", "term name"),
                               ("support", "neighbours with term", None, 150), ("padj", "vote padj", "p", 100),
                               ("group_padj", "group enrichment padj", "p", 160)],
            height=620, export_name="discovery_candidates"))

    @app.callback(Output("url", "href", allow_duplicate=True), Input("dc-net", "clickData"),
                  prevent_initial_call=True)
    def tap(click):
        cd = (click or {}).get("points", [{}])[0].get("customdata")
        return ui.href("/feature", id=cd[0]) if cd else no_update

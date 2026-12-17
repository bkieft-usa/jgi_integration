"""Shared UI building blocks."""
from __future__ import annotations

from typing import Dict, List, Optional
from urllib.parse import parse_qs, quote

import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, ctx, dcc, html, no_update

# Columns whose cells navigate when clicked: column -> (route, query key)
NAV_COLUMNS = {
    "feature_id": ("/feature", "id"),
    "group": ("/groups", "group"),
    "enrichment_group": ("/groups", "group"),
    "enriched_in": ("/groups", "group"),
    "entity_id": ("/terms", "term"),
    "factor": ("/factors", "factor"),
}
DEFAULT_HEADERS = {"group": "Data Group", "dtype": "data type"}   # when a column spec gives none
TERM_COLUMNS = {"entity_id"}   # term keys ann_type::term_id, shown as the term ID
# Columns whose cells start an action in their page when clicked (styled like links)
ACTION_COLUMNS = {"context"}
# What a bait / search kind is called in the UI
KIND_LABEL = {"feature": "feature", "group": "Data Group", "term": "Knowledge Group"}


def href(route: str, **params) -> str:
    q = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in params.items() if v not in (None, ""))
    return f"{route}?{q}" if q else route


def page_header(title: str, help_text: str, extra=None) -> html.Div:
    """Page title and help, with a "Reset tab" button that restores this tab's default view
    (the tab otherwise remembers its last selections for the browser session)."""
    reset = dbc.Button("Reset tab", id="reset-tab", size="sm", color="secondary", outline=True, className="ms-auto",
                       title="Forget this tab's selections and show its default view")
    return html.Div([
        html.Div([html.H4(title, className="mb-1"), extra, reset], className="d-flex align-items-baseline gap-3"),
        html.P(help_text, className="text-secondary small mb-3", style={"maxWidth": "980px"}),
    ])


# ---- subtabs: the views of one tab, under its title and help ---------------------------------------------
# A plot drawn while its subtab is hidden has no size to fit and no text to measure (its width falls back to
# 700 px and its legend and margins are placed wrongly). When a subtab comes into view, each such plot (its drawn
# width differs from its container's) is resized and redrawn; plots drawn in view are left alone.
_RESIZE_SHOWN_PLOTS = """
function(active) {
    setTimeout(function () {
        if (!window.Plotly) { return; }
        document.querySelectorAll('.tab-pane.active .js-plotly-plot').forEach(function (g) {
            const drawn = g._fullLayout && g._fullLayout.width;
            if (drawn && Math.abs(g.getBoundingClientRect().width - drawn) > 1) {
                window.Plotly.Plots.resize(g).then(function () { window.Plotly.redraw(g); });
            }
        });
    }, 30);
    return window.dash_clientside.no_update;
}
"""


def subtabs(id_: str, tabs: List[tuple], active: str) -> dbc.Tabs:
    """A tab's views as subtabs: ``tabs`` = ``[(tab_id, label, children), ...]``; ``active`` opens first. The
    active subtab is remembered for the session; each page also opens the subtab that the URL asks for
    (``tab=<tab_id>``) or that shows the item it opens (see ``subtab_for``)."""
    return dbc.Tabs([dbc.Tab(children, label=label, tab_id=tid) for tid, label, children in tabs],
                    id=id_, active_tab=active, className="subtabs mb-3")


def subtab_for(query, tab_ids, opens: Optional[Dict[str, str]] = None, otherwise=no_update):
    """The subtab a URL query (the search string, or its parsed parameters) opens: ``tab=<id>`` when it names one
    of ``tab_ids``; else the subtab of the first query key in ``opens`` (``{key: tab_id}``, e.g.
    ``{"group": "viz"}``) that has a value; else ``otherwise`` (by default no change: the remembered subtab)."""
    params = query if isinstance(query, dict) else \
        {k: v[0] for k, v in parse_qs((query or "").lstrip("?")).items()}
    if params.get("tab") in tab_ids:
        return params["tab"]
    for key, tab in (opens or {}).items():
        if params.get(key):
            return tab
    return otherwise


def register_subtabs(app, id_: str) -> None:
    """Resize the plots of a subtab when it comes into view."""
    app.clientside_callback(_RESIZE_SHOWN_PLOTS, Output(id_, "className"), Input(id_, "active_tab"))


# Controls remember their values for the browser session (Dash persistence); "Reset tab" clears them.
# Discover Relationships keeps its selections in the URL instead (restored when the tab is reopened):
# a remembered edit would otherwise replace the bait that a "Use this … as bait" button sends.
PERSIST = {"persistence": True, "persistence_type": "session"}
NOT_PERSISTED = {"global-search", "reset-tab", "dc-type", "dc-bait", "dc-show", "dc-dtype", "dc-abs", "dc-var"}


def persist_tree(component) -> None:
    """Turn on session persistence for every control in a page layout that supports it."""
    if isinstance(component, (list, tuple)):
        for c in component:
            persist_tree(c)
        return
    if not hasattr(component, "_prop_names"):
        return
    cid = getattr(component, "id", None)
    if isinstance(cid, str) and cid not in NOT_PERSISTED and "persistence" in component._prop_names \
            and getattr(component, "persistence", None) in (None, False):
        component.persistence = True
        component.persistence_type = "session"
    persist_tree(getattr(component, "children", None))


def bait_button(kind: str, key: str) -> dbc.Button:
    """'Use this feature / grouping as bait': opens Discover Relationships with ``kind:key``
    (feature, group or term) as the bait."""
    return dbc.Button(f"Use this {KIND_LABEL.get(kind, kind)} as bait", href=href("/discovery", bait=f"{kind}:{key}"),
                      size="sm", color="primary", outline=True, className="text-nowrap",
                      title="Open Discover Relationships with this as the bait: rank every feature by how closely "
                            "it follows this profile")


def card(title, body, subtitle: Optional[str] = None, className: str = "") -> dbc.Card:
    head = [html.Div(title, className="card-title-text")]
    if subtitle:
        head.append(html.Div(subtitle, className="text-secondary small"))
    return dbc.Card([dbc.CardHeader(head), dbc.CardBody(body)], className=f"mb-3 viz-card {className}")


def stat(label: str, value, note: Optional[str] = None) -> html.Div:
    return html.Div([
        html.Div(label, className="stat-label"),
        html.Div(value, className="stat-value"),
        html.Div(note, className="stat-note") if note else None,
    ], className="stat-tile")


def stat_row(items: List) -> html.Div:
    return html.Div(items, className="stat-row")


def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def _col_def(field: str, header: Optional[str] = None, kind: Optional[str] = None, width: Optional[int] = None) -> Dict:
    d: Dict = {"field": field, "headerName": header or DEFAULT_HEADERS.get(field, field.replace("_", " ")),
               "filter": True}
    if kind == "p":
        d.update(valueFormatter={"function": "params.value == null ? '' : (params.value < 0.001 ? "
                                             "d3.format('.1e')(params.value) : d3.format('.3f')(params.value))"},
                 filter="agNumberColumnFilter", type="numericColumn", minWidth=90)
    elif kind == "num":
        d.update(valueFormatter={"function": "params.value == null ? '' : d3.format('.3~f')(params.value)"},
                 filter="agNumberColumnFilter", type="numericColumn")
    elif kind == "pct":
        d.update(valueFormatter={"function": "params.value == null ? '' : d3.format('.0%')(params.value)"},
                 filter="agNumberColumnFilter", type="numericColumn")
    elif kind == "int":
        d.update(filter="agNumberColumnFilter", type="numericColumn")
    elif kind == "wrap":            # long text wraps within the cell and the row grows, instead of being cut
        d.update(wrapText=True, autoHeight=True, cellStyle={"lineHeight": "1.4", "paddingTop": "8px",
                                                            "paddingBottom": "8px", "wordBreak": "normal"})
    if field in NAV_COLUMNS or field in ACTION_COLUMNS:
        d["cellClass"] = "nav-cell"
        if field in TERM_COLUMNS:
            d["valueFormatter"] = {"function": "params.value ? params.value.split('::').slice(1).join('::') : ''"}
            d["headerName"] = header or "Knowledge Group"
    # wide enough for the header's longest word (a very short header whole) beside the filter icon, so long
    # headers wrap between words
    head = str(d["headerName"])
    word = int(7.5 * max(max((len(w) for w in head.split()), default=0), len(head) if len(head) <= 6 else 0) + 56)
    if isinstance(width, (int, float)) and width:
        d["width"] = max(int(width), word)
    else:
        d["flex"] = 1
        d["minWidth"] = max(110, word)
    return d


def grid(grid_id: str, df: pd.DataFrame, columns: List, height: int = 420, export_name: str = "table",
         row_id: Optional[str] = None, select_header: Optional[str] = None,
         selectable: Optional[str] = None, pin: int = 0) -> html.Div:
    """Sortable/filterable table. ``columns``: ``field`` or ``(field, header, kind[, width])`` tuples; ``kind``
    is ``p``, ``num``, ``pct``, ``int`` (number formats), ``wrap`` (text that wraps) or None.
    ``row_id``: a column of unique keys (sent with the data, not shown) that ``cellClicked`` reports as
    ``rowId``, so a callback can tell which row was clicked whatever the sort order.
    ``select_header``: adds a first, pinned column of checkboxes with this header; the ticked rows are
    the grid's ``selectedRows`` (kept through sorting and paging; clicking elsewhere in a row does not tick it).
    ``selectable``: a boolean column (sent, not shown); a row where it is False has its checkbox greyed out.
    ``pin``: the first ``pin`` columns stay in view when a wide table scrolls sideways.

    Clicking a cell in a navigable column (``NAV_COLUMNS``: feature, group, term, factor) opens its page.
    """
    defs = []
    for c in columns:
        if isinstance(c, str):
            defs.append(_col_def(c))
        else:
            defs.append(_col_def(*c))
    for d in defs[:pin]:
        d["pinned"] = "left"
    fields = list(dict.fromkeys([d["field"] for d in defs] + [f for f in (row_id, selectable) if f]))
    data = df[[f for f in fields if f in df.columns]].replace({np.nan: None}).to_dict("records") if len(df) else []
    extra = {"getRowId": f"params.data.{row_id}"} if row_id else {}
    options = {"pagination": True, "paginationPageSize": 50, "animateRows": False, "tooltipShowDelay": 300,
               "enableCellTextSelection": True}
    if select_header:
        selection = {"mode": "multiRow", "checkboxes": True, "headerCheckbox": False, "enableClickSelection": False}
        if selectable:
            selection["isRowSelectable"] = {"function": f"!params.data || params.data.{selectable} !== false"}
        options.update(rowSelection=selection,
                       selectionColumnDef={"headerName": select_header, "width": 108, "pinned": "left",
                                           "sortable": False, "resizable": False, "suppressHeaderMenuButton": True})
    return html.Div([
        html.Div([
            html.Span(f"{len(df):,} rows", className="text-secondary small"),
            dbc.Button("Download CSV", id={"type": "grid-export", "id": grid_id}, size="sm", color="link",
                       className="p-0 ms-auto"),
        ], className="d-flex align-items-center mb-1"),
        dag.AgGrid(
            id={"type": "nav-grid", "id": grid_id},
            rowData=data, columnDefs=defs,
            defaultColDef={"sortable": True, "resizable": True, "floatingFilter": False,
                           "wrapHeaderText": True, "autoHeaderHeight": True},   # long headers wrap, not cut
            dashGridOptions=options,
            csvExportParams={"fileName": f"{export_name}.csv"},
            style={"height": f"{height}px"},
            className="ag-theme-quartz",
            **extra,
        ),
    ])


DROPDOWN_HEIGHT = 240  # search box + five 37-px options; scroll for the rest


def dropdown(id_, options, value=None, placeholder=None, clearable=False, multi=False, style=None, **kw):
    opts = [o if isinstance(o, dict) else {"label": str(o), "value": o} for o in options]
    kw.setdefault("maxHeight", DROPDOWN_HEIGHT)
    if id_ not in NOT_PERSISTED:
        kw.setdefault("persistence", True)  # a string token scopes the memory (a new token = fresh default)
        kw.setdefault("persistence_type", "session")
    return dcc.Dropdown(id=id_, options=opts, value=value, placeholder=placeholder, clearable=clearable, multi=multi,
                        style=style or {"minWidth": "200px"}, **kw)


PROFILE_CONTROL_PX = 180


def profile_controls(b, prefix: str, params: Optional[Dict] = None, extra: Optional[List] = None) -> html.Div:
    """"Metadata variable" and "Split by" dropdowns (``<prefix>-var``, ``<prefix>-split``) for a profile
    plot, then any ``extra`` controls in the same row (so all sit on one line). ``params`` (the URL query)
    may preset both, e.g. when an interaction is opened from the Experimental Design Significance tab, so the two
    factors are seen together."""
    params = params or {}
    opts = b.plot_variable_options()
    vals = [o["value"] for o in opts]
    var = params.get("var") if params.get("var") in vals else (vals[0] if vals else None)
    sopts = b.split_variable_options()
    split = params.get("split") if params.get("split") in {o["value"] for o in sopts} else None
    narrow = {"minWidth": f"{PROFILE_CONTROL_PX}px"}     # three fit in one row of a half-width card
    return html.Div([
        labeled("Metadata variable", dropdown(f"{prefix}-var", opts, var, style=narrow)),
        labeled("Split by (a second variable)", dropdown(f"{prefix}-split", sopts, split, clearable=True,
                                                         placeholder="none", style=narrow)),
        *(extra or []),
    ], className="controls")


def labeled(label: str, control) -> html.Div:
    return html.Div([html.Label(label, className="form-label small text-secondary mb-1"), control],
                    className="control")


def trigger():
    """The ID of the input that fired the current callback (None when called outside a request, e.g. in tests)."""
    try:
        return ctx.triggered_id
    except Exception:
        return None


def spanning_switch(id_: str, b, label: str, value: bool = False) -> html.Div:
    """Switch that keeps only the groups and terms with features of more than one data type. Hidden (and
    off) when the run has one data type."""
    return html.Div(dbc.Switch(id=id_, label=label, value=value and len(b.dtypes) > 1, className="mb-1 small"),
                    title="A Data Group or Knowledge Group spans data types when its features come from more than one "
                          "data type; the features per data type are shown next to its name.",
                    style={} if len(b.dtypes) > 1 else {"display": "none"})


def note(text: str, kind: str = "info") -> html.Div:
    return dbc.Alert(text, color="light" if kind == "info" else "warning", className="small py-2 mb-2")


def graph(id_, height: int = 380, **kw) -> dcc.Graph:
    return dcc.Loading(dcc.Graph(id=id_, style={"height": f"{height}px"},
                                 config={"displaylogo": False, "toImageButtonOptions": {"format": "svg"}}, **kw),
                       type="dot", delay_show=300)


# ---- context panel (display only): molecular family (mx) or genome neighbourhood (tx/px) ----------------
FORMULA_SOURCE_LABEL = {
    "buddy_confidence_score_le_0.01": "BUDDY, estimated FDR ≤ 1%",
    "buddy_confidence_score_le_0.05": "BUDDY, estimated FDR ≤ 5%",
    "one_hop_network_consensus": "consensus of its molecular-network neighbours",
    "standard_library": "library match",
}


def formula_text(r) -> Optional[str]:
    """``C6H12O6 (BUDDY, estimated FDR ≤ 1%)`` for a feature row with a predicted formula, else None."""
    f = r.get("formula") if hasattr(r, "get") else None
    if not isinstance(f, str) or not f:
        return None
    src = r.get("formula_source")
    return f"{f} ({FORMULA_SOURCE_LABEL.get(src, src)})" if isinstance(src, str) and src else f


def _legend(theme, items, extra: str) -> html.Div:
    from explorer import figures as fg
    dots = [html.Span([html.Span(className="legend-dot", style={"background": fg.locus_role_color(theme, role)}), text],
                      className="me-3") for role, text in items]
    return html.Div([*dots, html.Span(extra, className="text-secondary")], className="small mb-1")


def _r_text(r: Optional[pd.Series], fid) -> Optional[float]:
    if r is None or fid not in r.index or pd.isna(r[fid]):
        return None
    return float(r[fid])


def context_panel(b, fid: str, highlight, theme, prefix: str, r: Optional[pd.Series] = None,
                  highlight_label: str = "bait members") -> html.Div:
    """A feature's surroundings: its molecular family (mx; Cytoscape view + neighbour table) or the
    genes around it on its sequence (tx/px; locus track + gene table). ``highlight``: features drawn in
    the highlight hue (bait or group members); ``r``: correlation with the bait, shown when given.
    Component ids start with ``prefix`` (``<prefix>-ctx-cyto`` opens a feature when a node is tapped)."""
    kind = b.context_kind(fid)
    if kind == "molecular":
        return _molecular_panel(b, fid, set(highlight), theme, prefix, r, highlight_label)
    if kind == "genomic":
        return _locus_panel(b, fid, set(highlight), theme, prefix, r, highlight_label)
    dtype = b.features.at[fid, "dtype"] if fid in b.features.index else ""
    if dtype == "mx":
        return note("Not in the molecular network: no spectral-similarity edge to another feature of the analysis "
                    "(or no network file was supplied)." if b.has_molecular_context else
                    "This run has no molecular network (datasets.mx: filtered_pairs.tsv).")
    return note("No genome coordinates for this feature (no GFF, or the gene is not in it)." if dtype in ("tx", "px")
                else "No context for this feature.")


def _molecular_panel(b, fid, highlight, theme, prefix, r, highlight_label) -> html.Div:
    import dash_cytoscape as cyto
    from explorer import figures as fg
    from explorer import theme as th

    members, edges, n_total = b.molecular_family(fid)
    f = b.features.reindex(members)
    fam = b.features.at[fid, "mol_family"]
    c = th.chrome(theme)

    def role(m):
        return "focus" if m == fid else ("highlight" if m in highlight else "data")

    def label(m):
        name = f.at[m, "display_name"] if isinstance(f.at[m, "display_name"], str) else ""
        formula = f.at[m, "formula"] if "formula" in f.columns and isinstance(f.at[m, "formula"], str) else ""
        text = (name if len(name) <= 24 else name[:23] + "…") if name else formula
        return f"{m}\n{text}" if text else m

    nodes = [{"data": {"id": m, "label": label(m), "size": 18 if m == fid else 12,
                       "color": fg.locus_role_color(theme, role(m)),
                       "ann": "yes" if bool(f.at[m, "is_annotated"]) else "no"},
              "classes": "selected" if m == fid else ""} for m in members]
    els = nodes + [{"data": {"source": s, "target": t, "width": 1 + 5 * max(min((w - 0.7) / 0.3, 1), 0),
                             "color": c["muted"]}} for s, t, w in edges.itertuples(index=False)]
    ss = th.cytoscape_stylesheet(theme) + [
        {"selector": "node", "style": {"text-wrap": "wrap", "font-size": 10, "min-zoomed-font-size": 6,
                                       "text-background-color": c["surface"], "text-background-opacity": 0.85,
                                       "text-background-padding": "1px", "text-background-shape": "roundrectangle"}},
        {"selector": '[ann = "no"]', "style": {"background-opacity": 0.25, "border-width": 2,
                                               "border-color": "data(color)"}},
        {"selector": ".selected", "style": {"border-width": 3, "border-color": c["ink"], "font-weight": "bold"}},
    ]
    caption = (f"Molecular family {fam}: {n_total} features of the analysis joined by GNPS2 spectral-similarity "
               "edges (modified cosine; thicker = more similar).")
    if n_total > len(members):
        caption += f" Showing the {len(members)} nearest to {fid} (fewest network hops)."
    mz0 = b.features.at[fid, "mz"] if "mz" in b.features.columns else np.nan
    direct = {}
    for s, t, w in edges.itertuples(index=False):
        if fid in (s, t):
            direct[t if s == fid else s] = w
    tab = pd.DataFrame({"feature_id": [m for m in members if m != fid]})
    if len(tab):
        sub = b.features.reindex(tab["feature_id"])
        tab["display_name"] = sub["display_name"].to_numpy()
        tab["formula"] = sub["formula"].to_numpy() if "formula" in sub.columns else None
        tab["delta_mz"] = (sub["mz"] - mz0).to_numpy() if "mz" in sub.columns else np.nan
        tab["cosine"] = tab["feature_id"].map(direct)
        tab["group"] = sub["group"].to_numpy()
        tab["annotated"] = np.where(sub["is_annotated"].to_numpy(dtype=bool), "yes", "")
        tab[highlight_label] = np.where(tab["feature_id"].isin(highlight), "yes", "")
        if r is not None:
            tab["r"] = r.reindex(tab["feature_id"]).to_numpy()
        tab = tab.assign(_direct=tab["cosine"].notna()).sort_values(["_direct", "cosine"], ascending=[False, False])
    cols = [("feature_id", None, None, 190), ("display_name", "name"), ("formula", "predicted formula", None, 130),
            ("delta_mz", "Δm/z", "num", 90), ("cosine", "cosine (direct)", "num", 120), ("group", "Data Group", None, 110),
            ("annotated", None, None, 95), (highlight_label, None, None, 120)] + ([("r", "rho", "num", 70)] if r is not None
                                                                                  else [])
    legend = _legend(theme, [("highlight", highlight_label), ("data", "other features")],
                     f"ringed = {fid} · hollow = unannotated · Δm/z relative to {fid} · click a node to open it")
    return html.Div([
        html.Div(caption, className="small text-secondary mb-1"), legend,
        cyto.Cytoscape(id=f"{prefix}-ctx-cyto", elements=els, stylesheet=ss,
                       layout={"name": "cose", "animate": False, "numIter": 1500, "idealEdgeLength": 45,
                               "nodeRepulsion": 60000, "nodeOverlap": 20, "gravity": 0.5, "padding": 16,
                               "randomize": False},
                       style={"width": "100%", "height": "420px"}, wheelSensitivity=0.2),
        grid(f"{prefix}-ctx-grid", tab, cols, height=260, export_name=f"{fid}_molecular_family")
        if len(tab) else None,
    ])


def _locus_panel(b, fid, highlight, theme, prefix, r, highlight_label) -> html.Div:
    from explorer import figures as fg

    genes = b.locus_window(fid).copy()
    focus = genes[genes["feature_id"] == fid].iloc[0]
    in_data = genes["in_data"].astype(bool)
    f = b.features.reindex(genes["feature_id"].where(in_data))
    genes["group"] = f["group"].to_numpy()
    genes["annotated"] = f["is_annotated"].eq(True).to_numpy()
    genes["role"] = np.select([genes["feature_id"] == fid, genes["feature_id"].isin(highlight) & in_data, in_data],
                              ["focus", "highlight", "data"], "other")
    genes["offset"] = genes["rank"].astype(int) - int(focus["rank"])
    if r is not None:
        genes["r"] = r.reindex(genes["feature_id"]).where(in_data.to_numpy()).to_numpy()

    def hover(g):
        bits = [f"<b>{g.feature_id if g.in_data else g.gene_id}</b>", str(g.label),
                f"{g.seqid}:{int(g.start):,}–{int(g.end):,} ({g.strand})"]
        if g.in_data:
            bits.append(f"Data Group: {g.group}" if isinstance(g.group, str) else "not grouped")
            bits.append("annotated" if g.annotated else "unannotated")
            if r is not None and pd.notna(getattr(g, "r", np.nan)):
                bits.append(f"rho with bait: {g.r:.2f}")
        else:
            bits.append("not in the analysed data")
        return "<br>".join(bits)
    genes["hover"] = [hover(g) for g in genes.itertuples(index=False)]
    fig = fg.locus_track(genes, theme, str(focus["seqid"]))
    tab = genes.assign(feature=genes["feature_id"].where(in_data, ""),
                       gene=genes["gene_id"], annotated=np.where(genes["annotated"] & in_data, "yes", ""),
                       in_data=np.where(in_data, "yes", ""))
    tab[highlight_label] = np.where(genes["role"] == "highlight", "yes", "")
    tab = tab.drop(columns=["feature_id"]).rename(columns={"feature": "feature_id"})
    cols = [("offset", "genes from it", "int", 110), ("feature_id", None, None, 170), ("gene", "gene ID", None, 150),
            ("label", "name / product"), ("strand", None, None, 75), ("start", None, "int", 105),
            ("end", None, "int", 105), ("in_data", "in data", None, 85), ("group", "Data Group", None, 110),
            ("annotated", None, None, 95), (highlight_label, None, None, 120)] + \
        ([("r", "rho", "num", 70)] if r is not None else [])
    w = b.genomic_window
    caption = (f"{w} genes either side of {fid} on {focus['seqid']}, from the GFF (every gene, measured or not). "
               "Arrows point along the strand; names come from the annotation tables, else the GFF product.")
    legend = _legend(theme, [("highlight", highlight_label), ("data", "other features of the data"),
                             ("other", "not in the analysed data")],
                     f"ringed = {fid} · hollow = unannotated · hover a gene for details")
    return html.Div([
        html.Div(caption, className="small text-secondary mb-1"), legend,
        graph(f"{prefix}-ctx-locus", 340, figure=fig),
        grid(f"{prefix}-ctx-grid", tab, cols, height=260, export_name=f"{fid}_genome_neighbourhood"),
    ])

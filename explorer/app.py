"""Dash application factory for the integration explorer."""
from __future__ import annotations

import json
import os
from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html, no_update

from explorer import components as ui
from explorer.data import Bundle
from explorer.pages import associations, discovery, factors, feature, groups, methods, overview, terms

PAGES = {
    "/": ("Overview", overview),
    "/associations": ("Experimental Design Significance", associations),
    "/groups": ("Data Groups", groups),
    "/terms": ("Knowledge Groups", terms),
    "/factors": ("Latent Factors", factors),
    "/discovery": ("Discover Relationships", discovery),
    "/methods": ("Methods", methods),
    "/feature": ("Features", feature),
}
# Component IDs on each tab start with its prefix (used to clear one tab's remembered values).
PAGE_ID_PREFIX = {"/": "ov-", "/associations": "as-", "/feature": "ft-", "/groups": "gr-", "/terms": "tm-",
                  "/factors": "lf-", "/discovery": "dc-", "/methods": "me-"}
# in the order of the questions the explorer answers (Methods: "What each page answers")
NAV_ORDER = ["/", "/associations", "/feature", "/groups", "/terms", "/factors", "/discovery", "/methods"]


def _navbar(b: Bundle) -> html.Div:
    links = [dbc.NavLink(PAGES[p][0], href=p, id=f"nav-{p.strip('/') or 'home'}", active="exact") for p in NAV_ORDER]
    return html.Div([
        html.Div([
            html.Div(html.Span(b.title, className="run-id text-secondary"), className="d-flex flex-column"),
            dcc.Dropdown(id="global-search",
                         placeholder="Search features, Data Groups, and Knowledge Groups (pathways, KO, EC, COG, …)",
                         options=[], searchable=True, clearable=True, className="global-search",
                         maxHeight=240),
            dbc.Switch(id="theme-switch", label="Dark", value=False, className="mb-0 ms-2 theme-switch"),
        ], className="topbar-row"),
        dbc.Nav(links, pills=True, className="mainnav"),
    ], className="topbar")


def _fact(label: str, value) -> html.Div:
    """One line of the run summary: label on the left, value on the right."""
    return html.Div([html.Span(label, className="fact-label"), html.Span(value, className="fact-value")],
                    className="fact")


def _details(label: str, count: int, items: list) -> html.Details:
    """A run-summary line that opens a list: label and count always shown, the items on click."""
    return html.Details([html.Summary([html.Span(label, className="fact-label"),
                                       html.Span(f"{count:,}", className="fact-value")], className="fact"),
                         html.Div(items, className="details-list")], className="sidebar-details")


def _list_row(name, count=None) -> html.Div:
    return html.Div([html.Span(name) if isinstance(name, str) else name,
                     html.Span(f"{int(count):,}", className="list-count") if count is not None else None],
                    className="list-row")


def _design(design: dict):
    """The design as its model terms, one per line (interactions as a × b), and the block."""
    if not design:
        return None
    terms = ([*design.get("factors", []), *design.get("continuous", [])]
             + [" × ".join(t) for t in design.get("interactions", [])])
    block = design.get("block") or []
    return html.Div([
        html.Div("Design", className="fact-label"),
        html.Div([html.Div(t) for t in terms] or "intercept only", className="design-terms"),
        html.Div("Block", className="fact-label") if block else None,
        html.Div(" + ".join(block), className="design-terms") if block else None,
    ], className="fact-block", title=design.get("formula", ""))


def _sidebar(b: Bundle) -> html.Div:
    return html.Div([
        html.Div("Global filters", className="sidebar-title"),
        ui.labeled("False discovery rate", dcc.Dropdown(
            id="flt-fdr", options=[{"label": f"{v:g}", "value": v} for v in (0.001, 0.01, 0.05, 0.1, 0.25)],
            value=b.fdr, clearable=False)),
        dbc.Switch(id="flt-noise", label="Include noise / unassigned features", value=False, className="mt-2 small"),
        html.Hr(),
        html.Div("This run", className="sidebar-title"),
        html.Div([
            _fact("Grouping", (b.manifest.get("grouping_method") or "unknown").replace("_", " ").capitalize()),
            _fact("Integrated features", f"{b.manifest.get('n_features'):,}"),
            _details("Conditions" if b.manifest.get("replicate_pairing") == "unpaired" else "Samples",
                     b.manifest.get("n_samples"),
                     [_list_row(sid) for sid in b.manifest.get("sample_ids", b.samples.index.tolist())]),
            _details("Data Groups", b.manifest.get("n_groups"),
                     [html.Div("features", className="list-head")]
                     + [_list_row(html.A(g, href=ui.href("/groups", group=g)), n) for g, n in b.groups["size"].items()]),
            _details("Annotation types", len(b.ann_types),
                     [html.Div("Knowledge Groups", className="list-head")]
                     + [_list_row(html.A(a["label"], href=ui.href("/terms", browse=a["key"])),
                                  (b.terms["ann_type"] == a["key"]).sum()) for a in b.ann_types]),
        ], className="small sidebar-facts"),
        *([html.Hr(), html.Div("Experiment", className="sidebar-title"),
           html.Div(_design(b.design), className="small sidebar-facts")] if b.design else []),
    ], className="sidebar")


def create_app(bundle_dir: str) -> Dash:
    b = Bundle(bundle_dir)
    app = Dash(__name__, assets_folder=os.path.join(os.path.dirname(__file__), "assets"),
               suppress_callback_exceptions=True, title="Integration Explorer", update_title=None)
    app.layout = html.Div([
        dcc.Location(id="url", refresh="callback-nav"),
        dcc.Store(id="theme", storage_type="local", data="light"),
        dcc.Store(id="filters", storage_type="session"),
        dcc.Store(id="last-search", storage_type="session", data={}),  # each tab's last URL query
        html.Div(id="reset-dummy", style={"display": "none"}),
        html.Div(id="theme-dummy", style={"display": "none"}),
        _navbar(b),
        html.Div([_sidebar(b), html.Main(id="page", className="page")], className="shell"),
    ])

    @app.callback(Output("page", "children"), Output("url", "search"), Input("url", "pathname"),
                  State("url", "search"), State("last-search", "data"))
    def route(pathname, search, memory):
        """Render a tab. Opening a tab without a query (e.g. from the top navigation) restores the
        query it had last time (selected group, term, feature), so the tab looks as it was left."""
        restored = no_update
        if not search and (memory or {}).get(pathname):
            search = restored = memory[pathname]
        params = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        _, module = PAGES.get(pathname or "/", PAGES["/"])
        page = module.layout(b, params)
        ui.persist_tree(page)  # controls remember their values for the session
        return page, restored

    @app.callback(Output("last-search", "data"), Input("url", "search"), State("url", "pathname"),
                  State("last-search", "data"))
    def remember(search, pathname, memory):
        if pathname not in PAGES:
            return no_update
        memory = dict(memory or {})
        if memory.get(pathname) == (search or ""):
            return no_update
        memory[pathname] = search or ""
        return memory

    # "Reset tab": forget this tab's remembered control values and URL, then reload it at its defaults.
    app.clientside_callback(
        """
        function(n, pathname) {
            if (!n) { return window.dash_clientside.no_update; }
            const prefixes = %s;
            const prefix = prefixes[pathname];
            if (prefix) {
                Object.keys(window.sessionStorage)
                    .filter(k => k.startsWith('_dash_persistence.' + prefix))
                    .forEach(k => window.sessionStorage.removeItem(k));
            }
            try {
                const memory = JSON.parse(window.sessionStorage.getItem('last-search') || '{}');
                delete memory[pathname];
                window.sessionStorage.setItem('last-search', JSON.stringify(memory));
            } catch (e) {}
            window.location.href = pathname;
            return '';
        }
        """ % json.dumps(PAGE_ID_PREFIX),
        Output("reset-dummy", "children"), Input("reset-tab", "n_clicks"), State("url", "pathname"),
        prevent_initial_call=True)

    @app.callback(Output("filters", "data"), Input("flt-fdr", "value"), Input("flt-noise", "value"))
    def set_filters(fdr, noise):
        return {"fdr": fdr or b.fdr, "include_noise": bool(noise)}

    @app.callback(Output("theme-switch", "value"), Output("theme", "data"),
                  Input("theme-switch", "value"), Input("theme", "data"))
    def sync_theme(switch, stored):
        if ctx.triggered_id == "theme-switch":
            return no_update, "dark" if switch else "light"
        return stored == "dark", no_update

    app.clientside_callback(
        "function(t){document.documentElement.setAttribute('data-bs-theme', t || 'light'); return '';}",
        Output("theme-dummy", "children"), Input("theme", "data"))

    @app.callback(Output("global-search", "options"), Input("global-search", "search_value"),
                  State("global-search", "value"))
    def search_options(query, current):
        opts = b.search(query, limit=300) if query else b.default_options()
        return b.with_current(opts, current)

    @app.callback(Output("url", "href", allow_duplicate=True), Output("global-search", "value"),
                  Input("global-search", "value"), prevent_initial_call=True)
    def search_nav(value):
        if not value:
            return no_update, no_update
        kind, key = value.split(":", 1)
        target = {"feature": ui.href("/feature", id=key), "group": ui.href("/groups", group=key),
                  "term": ui.href("/terms", term=key)}[kind]
        return target, None

    @app.callback(Output("url", "href", allow_duplicate=True),
                  Input({"type": "nav-grid", "id": ALL}, "cellClicked"), prevent_initial_call=True)
    def grid_nav(_):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update
        cell = ctx.triggered[0]["value"]
        col, value = cell.get("colId"), cell.get("value")
        if col not in ui.NAV_COLUMNS or value in (None, ""):
            return no_update
        route, key = ui.NAV_COLUMNS[col]
        return ui.href(route, **{key: value})

    @app.callback(Output({"type": "nav-grid", "id": MATCH}, "exportDataAsCsv"),
                  Input({"type": "grid-export", "id": MATCH}, "n_clicks"), prevent_initial_call=True)
    def export_grid(n):
        return bool(n)

    for _, module in PAGES.values():
        module.register(app, b)
    app.bundle = b
    return app

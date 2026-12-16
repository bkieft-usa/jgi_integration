"""Latent Factors: shared and data-type-specific axes of variation (MOFA+), and what they mean."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer.data import and_list

HELP = ("MOFA+ summarizes all data types with a few latent factors: axes of variation across samples, each a weighted "
        "combination of features. A shared factor moves features of several data types together (a process seen in "
        "more than one omic layer); a specific factor moves one data type only. Overview: every factor at a glance; "
        "click one to open it in Factor Highlight: its scores across samples, whether the design explains it, and "
        "the features with the largest weights.")
TOP_WEIGHTS = 50
SUBTABS = ("overview", "highlight")


def _selected(b, search):
    f = parse_qs((search or "").lstrip("?")).get("factor", [None])[0]
    names = b.factor_names
    return f if f in names else (names[0] if names else None)


def _unavailable(b):
    lf = b.latent
    if lf.get("skipped"):
        return ui.note(f"Latent factors were not fitted for this run: {lf['skipped']}.", "warn")
    return ui.note("Latent factors were not fitted for this run: the workflow's latent_factors stage (settings: "
                   "latent_factors in analysis.yml) has not run for this analysis. Run it, then rebuild the bundle "
                   "(jgi-integrate build-explorer --force).")


def _pct(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{100 * v:.0f}%"


def _fit_note(b):
    """The fit in a few numbers: factors kept (shared, unstable), samples, input features per data type (the most
    variable selected features, up to ``latent_factors.max_features_per_view``), and variance explained.
    Settings and the factor-vs-design test are described on the Methods tab."""
    lf = b.latent
    tr, st = lf.get("training", {}), lf.get("settings", {})
    selected = b.features.loc[b.features["is_selected"].fillna(False).astype(bool), "dtype"].value_counts()
    cap = st.get("max_features_per_view")
    inputs = []
    for ds, n in tr.get("features_per_view", {}).items():
        of = int(selected.get(ds, 0))
        inputs.append(f"{th.DTYPE_LABEL.get(ds, ds)} {n:,} of {of:,}" if of > n else f"{th.DTYPE_LABEL.get(ds, ds)} "
                      f"all {n:,}")
    total = and_list(f"{_pct(v)} of {ds}" for ds, v in tr.get("r2_total", {}).items())
    summary = b.factor_summary()
    stable_min = tr.get("stable_min", 0.8)
    n_unstable = int((summary["stability"] < stable_min).sum()) if "stability" in summary else 0
    kept = (f"MOFA+ kept {tr.get('n_factors')} factors ({tr.get('n_shared', 0)} shared across data types"
            + (f", {n_unstable} unstable across restarts" if n_unstable else "") + f"), fitted to {tr.get('n_samples')} "
            "samples. ")
    used = (f"Input features: {and_list(inputs)} selected features"
            + (f" (the most variable, at most {cap:,} per data type: latent_factors.max_features_per_view in "
               "analysis.yml)" if cap and any(" of " in i for i in inputs) else "") + ". ")
    return ui.note([kept, used, f"All factors together explain {total} variance. Details on the ",
                    html.A("Methods", href="/methods"), " tab."])


def layout(b, params):
    header = ui.page_header("Latent Factors", HELP)
    if not b.factors_available:
        return html.Div([header, _unavailable(b)])
    names = b.factor_names
    factor = params.get("factor") if params.get("factor") in names else names[0]
    var = b.plot_variables[0] if b.plot_variables else None
    summary = b.factor_summary()
    dtypes = b.latent.get("dtypes", [])
    cols = [("factor", None, None, 80), ("factor_class", "class", None, 110), ("stability", None, "num", 90)] + \
           [(f"r2_{ds}", f"% var {ds}", "num", 90) for ds in dtypes] + \
           [("design_r2", "design R²", "num", 100), ("best_association", "strongest design comparison", None, 220),
            ("best_padj", "padj", "p", 90)]
    table = summary.copy()
    for c in [f"r2_{ds}" for ds in dtypes]:
        table[c] = 100 * table[c]
    overview = [
        _fit_note(b),
        dbc.Row([
            dbc.Col(ui.card("Variance explained per data type", ui.graph("lf-r2", max(220, 34 * len(names) + 90)),
                            subtitle="MOFA+ R² (% of each data type's variance). Click a factor to open it."), lg=5),
            dbc.Col(ui.card("All factors", ui.grid("lf-summary", table, cols, height=max(200, 34 * len(names) + 80),
                                                   export_name="latent_factors"),
                            subtitle="Click a factor to open it. Design R²: share of the factor's variance explained "
                                     "by the design (descriptive)."), lg=7),
        ]),
    ]
    highlight = [
        html.Div([
            ui.labeled("Factor", ui.dropdown("lf-factor", b.factor_options(), factor, style={"minWidth": "220px"})),
            ui.labeled("Metadata variable", ui.dropdown("lf-var", b.plot_variable_options(), var,
                                                        style={"minWidth": "200px"})),
        ], className="controls"),
        html.Div(id="lf-head"),
        dbc.Row([
            dbc.Col(ui.card("Factor scores across samples", ui.graph("lf-scores", 340),
                            subtitle="One point per sample; the line is the level mean."), lg=7),
            dbc.Col(ui.card("Variance of the factor explained by the design", ui.graph("lf-design", 260),
                            subtitle="All model terms together, each model term's unique share (dropping a factor also "
                                     "drops its interactions), and the block beyond the design (gray). Descriptive "
                                     "(least squares)."), lg=5),
        ]),
        ui.card("Factor vs the design", html.Div(id="lf-assoc"),
                subtitle="GLS of the factor scores on the design, one test per comparison; BH across factors within "
                         "each comparison."),
        ui.card("Features with the largest weights", html.Div(id="lf-weights"),
                subtitle=f"Top {TOP_WEIGHTS} per data type by |weight|. A positive weight: the feature is higher in "
                         "samples with high factor scores. Standardized weight = weight / SD of the data type's "
                         "weights."),
    ]
    return html.Div([
        header,
        ui.subtabs("lf-subtabs", [("overview", "Overview", overview), ("highlight", "Factor Highlight", highlight)],
                   ui.subtab_for(params, SUBTABS, {"factor": "highlight"}, otherwise="overview")),
    ])


def _assoc_table(b, factor, fdr):
    a = b.associations_for("factor", factor)
    if a.empty:
        return ui.note("No design comparisons were tested for the factors.")
    sig = int((a["padj"] < fdr).sum())
    caption = f"{sig} of {len(a)} comparisons significant at FDR < {fdr}."
    variable = a.iloc[0]["variable"]
    link = html.A("Compare all factors on Experimental Design Significance →",
                  href=ui.href("/associations", entity="factor", variable=variable))
    return html.Div([
        html.Div([html.Span(caption, className="me-3"), link], className="small text-secondary mb-1"),
        ui.grid("lf-assoc-grid", a, [("variable", None, None, 130), ("comparison", None, None, 220),
                                     ("test", None, None, 80), ("effect", "score difference", "num", 130),
                                     ("statistic", "t / F", "num", 80), ("p", "p", "p", 90), ("padj", "padj", "p", 90),
                                     ("unit", "unit", None, 100)], height=260, export_name=f"{factor}_design_tests")])


def _weights(b, factor):
    w = b.factor_weights_for(factor, top=TOP_WEIGHTS)
    if w.empty:
        return ui.note("No weights stored for this factor.")
    w = w.assign(display_name=w["feature_id"].map(b.features["display_name"]),
                 group=w["feature_id"].map(b.features["group"]))
    cols = []
    width = 12 // max(1, len(b.latent.get("dtypes", [])))
    for ds in b.latent.get("dtypes", []):
        sub = w[w["dtype"] == ds]
        if sub.empty:
            continue
        cols.append(dbc.Col([html.Div(th.DTYPE_LABEL.get(ds, ds), className="small fw-semibold mb-1"),
                             ui.grid(f"lf-w-{ds}", sub, [("rank", "#", "int", 60), ("feature_id", None, None, 190),
                                                         ("display_name", "name"), ("group", "Data Group", None, 110),
                                                         ("weight", None, "num", 90),
                                                         ("weight_std", "standardized", "num", 110)],
                                     height=380, export_name=f"{factor}_{ds}_weights")], lg=width))
    return dbc.Row(cols)


def register(app, b):
    if not b.factors_available:
        return

    ui.register_subtabs(app, "lf-subtabs")

    @app.callback(Output("lf-subtabs", "active_tab"), Input("url", "search"), State("url", "pathname"))
    def subtab(search, pathname):
        """A factor opened from the Overview (a heatmap cell or a table row) or a link shows in Factor Highlight."""
        return ui.subtab_for(search, SUBTABS, {"factor": "highlight"}) if pathname == "/factors" else no_update

    @app.callback(Output("lf-r2", "figure"), Input("theme", "data"))
    def r2_heatmap(theme):
        return fg.factor_r2_heatmap(b.factor_summary(), b.latent.get("dtypes", []), theme)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("lf-r2", "clickData"),
                  prevent_initial_call=True)
    def heat_click(click):
        """The clicked row's label ("LF2 · shared") names the factor: Dash drops a heatmap point's customdata."""
        y = (click or {}).get("points", [{}])[0].get("y")
        factor = str(y).split(" · ", 1)[0] if y else None
        return ui.href("/factors", factor=factor) if factor in b.factor_names else no_update

    @app.callback(Output("url", "href", allow_duplicate=True), Input("lf-factor", "value"), State("url", "search"),
                  State("url", "pathname"), prevent_initial_call=True)
    def pick(value, search, pathname):
        if pathname != "/factors" or not value or value == _selected(b, search):
            return no_update
        return ui.href("/factors", factor=value)

    @app.callback(Output("lf-factor", "value"), Input("url", "search"), State("url", "pathname"))
    def sync(search, pathname):
        return _selected(b, search) if pathname == "/factors" else no_update

    @app.callback(Output("lf-head", "children"), Output("lf-scores", "figure"), Output("lf-design", "figure"),
                  Output("lf-assoc", "children"), Output("lf-weights", "children"),
                  Input("url", "search"), Input("lf-var", "value"), Input("filters", "data"), Input("theme", "data"))
    def factor_view(search, var, filters, theme):
        fdr = (filters or {}).get("fdr", b.fdr)
        f = _selected(b, search)
        info = b.factor_info(f)
        tests = b.latent.get("tests", {})
        stable_min = b.latent.get("training", {}).get("stable_min", 0.8)
        stab = info.get("stability")
        rho = (tests.get("block_correlation") or {}).get(f)
        head = html.Div([
            ui.stat_row([
                ui.stat("Factor", f, info.get("factor_class")),
                ui.stat("Stability", "–" if stab is None else f"{stab:.2f}",
                        None if stab is None else ("stable across restarts" if stab >= stable_min
                                                   else "unstable: interpret with care")),
                *[ui.stat(f"Variance of {ds}", _pct(v)) for ds, v in info.get("r2", {}).items()],
                ui.stat("Design R²", _pct(info.get("design_r2")), "share of the factor's variance"),
                *([ui.stat(f"Within-{tests.get('unit')} correlation", f"{rho:.2f}")] if rho is not None else []),
            ]),
            *([ui.note("This factor is not stable across restarts: a different random start gives a different "
                       "factor. Do not interpret it.", "warn")] if stab is not None and stab < stable_min else []),
        ])
        scores = b.factor_scores[f] if f in b.factor_scores.columns else pd.Series(dtype=float)
        if var:
            meta = b.sample_meta if var in b.sample_meta.columns else b.samples
            scores_fig = fg.profile_strip(scores, meta, var, b.levels(var, meta), theme, f"{f} score")
        else:
            scores_fig = th.empty_figure(theme, "Choose a metadata variable")
        d = b.factor_design_for(f)
        design_fig = fg.design_r2_bars(d, theme) if len(d) else th.empty_figure(theme, "Not computed", 260)
        return head, scores_fig, design_fig, _assoc_table(b, f, fdr), _weights(b, f)

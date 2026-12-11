"""Latent Factors: shared and data-type-specific axes of variation (MOFA+), and what they mean."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer.data import JOINT

HELP = ("MOFA+ summarizes all data types with a few latent factors: axes of variation across samples, each a weighted "
        "combination of features. A shared factor moves features of several data types together (a process seen in "
        "more than one omic); a specific factor moves one data type only. Pick a factor to see its scores across "
        "samples, whether the design explains it, the features with the largest weights and the groups and terms "
        "that load on it.")
TOP_WEIGHTS = 50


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


def _training_text(b):
    lf = b.latent
    tr, st, tests = lf.get("training", {}), lf.get("settings", {}), lf.get("tests", {})
    feats = ", ".join(f"{ds} {n:,}" for ds, n in tr.get("features_per_view", {}).items())
    total = ", ".join(f"{ds} {_pct(v)}" for ds, v in tr.get("r2_total", {}).items())
    restarts = st.get("n_restarts")
    lines = [
        html.Div([html.Span("Model ", className="text-secondary"),
                  f"{tr.get('method', 'MOFA+')}: {tr.get('n_factors')} factors kept (from {st.get('n_factors')}; "
                  f"factors explaining < {_pct(st.get('drop_r2'))} of every data type dropped) · "
                  f"{tr.get('n_samples')} samples · features per data type (most variable): {feats} · "
                  f"variance explained in total: {total}"]),
        html.Div(f"Best of {restarts} restarts; stability = median best |r| of a factor with the factors of the other "
                 f"restarts (≥ {tr.get('stable_min', 0.8):.2f} = stable). Shared = explains ≥ "
                 f"{_pct(st.get('shared_min_r2'))} of two or more data types." if restarts else ""),
    ]
    if tests:
        unit = tests.get("unit")
        lines.append(html.Div(
            f"Factor vs design: GLS on {tests.get('n_samples')} samples" +
            (f" with a within-{unit} correlation per factor; factors that vary between {unit} units are tested on "
             f"{tests.get('df_between')} df (between units), others on {tests.get('df_within')} df (within units)"
             if unit and unit != "sample" else f", {tests.get('df_within')} residual df") + "."))
    return lines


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
            ("best_padj", "padj", "p", 90), ("n_terms_significant", "terms loading", "int", 110)]
    table = summary.copy()
    for c in [f"r2_{ds}" for ds in dtypes]:
        table[c] = 100 * table[c]
    set_kinds = [{"label": "Data-driven groups", "value": "group"}] + \
                [{"label": a["label"], "value": a["key"]} for a in b.ann_types
                 if len(b.factor_sets) and b.factor_sets["entity_id"].str.startswith(a["key"] + "::").any()]
    set_dtypes = sorted(set(b.factor_sets["dtype"]) | set(b.factor_groups.get("dtype", [])),
                        key=lambda d: (d != JOINT, d)) if len(b.factor_sets) or len(b.factor_groups) else []
    return html.Div([
        header,
        html.Div(_training_text(b), className="small model-header mb-2"),
        dbc.Row([
            dbc.Col(ui.card("Variance explained per data type", ui.graph("lf-r2", max(220, 34 * len(names) + 90)),
                            subtitle="MOFA+ R² (% of each data type's variance). Click a factor to open it."), lg=5),
            dbc.Col(ui.card("All factors", ui.grid("lf-summary", table, cols, height=max(200, 34 * len(names) + 80),
                                                   export_name="latent_factors"),
                            subtitle="Click a factor to open it. Design R²: share of the factor's variance explained "
                                     "by the design (descriptive). Terms loading: annotation terms whose features "
                                     "load on the factor (camera, significant)."), lg=7),
        ]),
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
                            subtitle="All terms together, each term's unique share (dropping a factor also drops "
                                     "its interactions), and the block beyond the design (gray). Descriptive (least "
                                     "squares)."), lg=5),
        ]),
        ui.card("Factor vs the design", html.Div(id="lf-assoc"),
                subtitle="GLS of the factor scores on the design, one test per comparison; BH across factors within "
                         "each comparison."),
        ui.card("Features with the largest weights", html.Div(id="lf-weights"),
                subtitle=f"Top {TOP_WEIGHTS} per data type by |weight|. A positive weight: the feature is higher in "
                         "samples with high factor scores. Standardized weight = weight / SD of the data type's "
                         "weights."),
        ui.card("Groups and terms that load on the factor", [
            html.Div([
                ui.labeled("Sets", ui.dropdown("lf-set-kind", set_kinds, "group", style={"minWidth": "240px"})),
                ui.labeled("Data type", ui.dropdown(
                    "lf-set-dtype", [{"label": "All (each set in its scope)", "value": "all"}] +
                    [{"label": "joint (sets spanning data types)" if d == JOINT else th.DTYPE_LABEL.get(d, d),
                      "value": d} for d in set_dtypes], "all", style={"minWidth": "240px"})),
            ], className="controls"),
            html.Div(id="lf-sets"),
        ], subtitle="Terms: camera on the factor's weights (competitive, allowing for a small correlation between "
                    "members), one test per term: jointly when the term spans the data types where the factor is "
                    "active, otherwise in its data type. Up = the members' weights are larger than other features' "
                    "(they rise with the factor), Down = smaller. Data-driven groups: described, not tested (r = "
                    "correlation of the group's eigengene with the factor scores); groups and factors both come from "
                    "the same co-variation, so a p-value would be circular."),
    ])


def _inactive_note(b, f, dtype):
    """Why a factor has no sets in a data type (it is not active there, or only in one), or None."""
    r2 = b.factor_info(f).get("r2", {})
    thr = b.latent.get("settings", {}).get("shared_min_r2")
    if dtype in r2 and thr is not None and r2[dtype] < thr:
        return ui.note(f"{f} explains {_pct(r2[dtype])} of the {dtype} variance (below the {_pct(thr)} at which a "
                       f"factor counts as active), so its {dtype} weights are not interpreted.")
    if dtype == JOINT:
        return ui.note(f"{f} is active in one data type only, so no set spans its data types.")
    return None


def _group_table(b, f, dtype):
    """Data-driven groups on one factor: correlation of each group's eigengene with the factor scores
    and the members' mean standardized weight. Descriptive: no p-values."""
    g = b.factor_groups_for(f, dtype)
    if g.empty:
        return _inactive_note(b, f, dtype) or ui.note("No group had enough features among the factor inputs.")
    g = g.assign(group=g["entity_id"],
                 **{c: b.groups[c].reindex(g["entity_id"]).to_numpy() for c in [f"n_{d}" for d in b.dtypes]})
    strong = int((g["r"].abs() >= 0.7).sum())
    caption = (f"{len(g):,} groups, strongest |r| first; {strong:,} with |r| ≥ 0.7. Descriptive: a group that "
               "tracks a factor shares its pattern across samples, not an independent finding.")
    return html.Div([html.Div(caption, className="small text-secondary mb-1"),
                     ui.grid("lf-sets-grid", g, [("group", None, None, 120)] +
                             b.composition_columns() + [
                                 ("n", "features with weights", "int", 150), ("dtype", "scope", None, 80),
                                 ("r", "r (eigengene vs factor)", "num", 170),
                                 ("effect", "mean standardized weight", "num", 180)], height=380,
                             export_name=f"{f}_groups")])


def _assoc_table(b, factor, fdr):
    a = b.associations_for("factor", factor)
    if a.empty:
        return ui.note("No design comparisons were tested for the factors.")
    sig = int((a["padj"] < fdr).sum())
    caption = f"{sig} of {len(a)} comparisons significant at FDR < {fdr}."
    variable = a.iloc[0]["variable"]
    link = html.A("Compare all factors on Feature-Metadata Associations →",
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
                                                         ("display_name", "name"), ("group", None, None, 100),
                                                         ("weight", None, "num", 90),
                                                         ("weight_std", "standardized", "num", 110)],
                                     height=380, export_name=f"{factor}_{ds}_weights")], lg=width))
    return dbc.Row(cols)


def register(app, b):
    if not b.factors_available:
        return

    @app.callback(Output("lf-r2", "figure"), Input("theme", "data"))
    def r2_heatmap(theme):
        return fg.factor_r2_heatmap(b.factor_summary(), b.latent.get("dtypes", []), theme)

    @app.callback(Output("url", "href", allow_duplicate=True), Input("lf-r2", "clickData"),
                  prevent_initial_call=True)
    def heat_click(click):
        if not click:
            return no_update
        cd = click["points"][0].get("customdata")
        return ui.href("/factors", factor=cd[0]) if cd else no_update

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

    @app.callback(Output("lf-sets", "children"), Input("url", "search"), Input("lf-set-kind", "value"),
                  Input("lf-set-dtype", "value"), Input("filters", "data"))
    def sets(search, kind, dtype, filters):
        fdr = (filters or {}).get("fdr", b.fdr)
        f = _selected(b, search)
        dtype = None if dtype in (None, "all") else dtype
        if kind == "group":
            return _group_table(b, f, dtype)
        if b.factor_sets.empty:
            return ui.note("No term tests: no term had enough features among the factor inputs.")
        s = b.factor_sets_for(f, dtype, entity_type="term", ann_type=kind)
        s = s.assign(term_name=s["entity_id"].map(b.terms["term_name"]))
        id_cols = [("entity_id", None, None, 200), ("term_name", "name")]
        if s.empty:
            return _inactive_note(b, f, dtype) or ui.note("No terms of this kind were tested for this data type.")
        s = s.assign(**{c: b.terms[c].reindex(s["entity_id"]).to_numpy() for c in [f"n_{d}" for d in b.dtypes]})
        sig = s[s["padj"] < fdr]
        shown = sig if len(sig) else s.head(100)
        caption = (f"{len(sig):,} of {len(s):,} terms significant at FDR < {fdr}" if len(sig)
                   else f"None of {len(s):,} terms significant at FDR < {fdr}; showing the 100 smallest p-values")
        return html.Div([html.Div(caption, className="small text-secondary mb-1"),
                         ui.grid("lf-sets-grid", shown, id_cols + b.composition_columns() + [
                             ("n", "features tested", "int", 120), ("dtype", "scope", None, 80),
                             ("direction", None, None, 90),
                             ("effect", "mean standardized weight", "num", 180), ("statistic", "camera t", "num", 100),
                             ("p", "p", "p", 90), ("padj", "padj", "p", 90)], height=380,
                             export_name=f"{f}_sets")])

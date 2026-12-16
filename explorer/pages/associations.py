"""Experimental Design Significance: which features, Data Groups, Knowledge Groups, or latent factors respond to the design
(feature and group associations with metadata)."""
from __future__ import annotations

from urllib.parse import parse_qs

import dash_bootstrap_components as dbc
from dash import Input, Output, State, html, no_update

from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th
from explorer.data import JOINT, SET_TEST_OF, contrast_label, reverse_label
from tools.design import INTERACTION_SEP

ENTITIES = [{"label": "Features", "value": "feature"}, {"label": "Data Groups", "value": "group"},
            {"label": "Knowledge Groups", "value": "term"}]
HELP = {
    "feature": "Each feature is tested on its per-sample log2 abundance with a linear model of the experimental design "
               "(limma; moderated t for one comparison, moderated F for several). Effect = log2 fold change of a "
               "level over the reference level (pH9 vs pH7 = pH9 minus pH7) between estimated marginal means: the "
               "level means predicted by the model, averaged over the other factors, so each comparison is adjusted "
               "for them. padj: BH within the comparison and data type.",
    "group": "Each Data Group is tested once per comparison with a self-contained set test on the same model "
             "(do the members move together, up or down?). A Data Group spanning data types is tested jointly "
             "across them in paired runs; otherwise in each data type. Effect = mean member log2 FC.",
    "term": "Each Knowledge Group (such as a pathway, KO, or compound class) is tested once per comparison with a "
            "competitive set test on the same model (do its features respond more than the other features of their "
            "data type, allowing for a small correlation among members?). A Knowledge Group spanning data types is "
            "tested jointly across them in paired runs; otherwise in each data type. Effect = mean member log2 FC.",
    "factor": "Each shared latent factor (MOFA+, see the Latent Factors tab) is tested on its per-sample scores: one "
              "generalized least squares fit of the design per factor, with the factor's own within-block "
              "correlation, and ordinary t / F tests whose degrees of freedom count blocks for comparisons between "
              "blocks (between-within df). BH across factors within each comparison. Effect = difference in "
              "estimated marginal mean factor score.",
}
SET_ENTITIES = ("group", "term")


def _entities(b):
    return ENTITIES + ([{"label": "Latent factors", "value": "factor"}] if b.factors_available else [])


def layout(b, params):
    entity = params.get("entity", "feature")
    if entity not in {e["value"] for e in _entities(b)}:
        entity = "feature"
    variable = params.get("variable", b.variables[0] if b.variables else None)
    at_opts = [{"label": a["label"], "value": a["key"]} for a in b.ann_types]
    return html.Div([
        ui.page_header("Feature and Group Associations with Metadata",
                       "Pick a design variable and a comparison to list the features, Data Groups, or "
                       "Knowledge Groups that respond significantly. Click a point or a row to open it."),
        html.Div(_model_header(b), className="mb-2"),
        html.Div([
            ui.labeled("Test", ui.dropdown("as-entity", _entities(b), entity, style={"minWidth": "210px"})),
            ui.labeled("Design variable", ui.dropdown("as-variable", b.variable_options(), variable,
                                                      style={"minWidth": "220px"})),
            ui.labeled("Comparison", ui.dropdown("as-cmp", [], None, style={"minWidth": "300px"})),
            html.Div(dbc.Switch(id="as-flip", label="Reverse direction", value=params.get("flip") == "1",
                                className="mb-1 small"), id="as-flip-wrap"),
            html.Div(ui.labeled("Annotation type", ui.dropdown("as-anntype", at_opts,
                                                               params.get("ann_type", at_opts[0]["value"] if at_opts else None),
                                                               style={"minWidth": "220px"})), id="as-anntype-wrap"),
            ui.labeled("Data type", ui.dropdown("as-dtype", [], None, style={"minWidth": "150px"})),
            html.Div(ui.spanning_switch("as-spanning", b, "Only sets spanning data types",
                                        params.get("spanning") == "1"), id="as-spanning-wrap"),
        ], className="controls"),
        html.Div(id="as-help", className="small text-secondary mb-2"),
        html.Div(id="as-note"),
        ui.card("Results", ui.graph("as-plot", 470)),
        ui.card("Significant results", html.Div(id="as-table")),
    ])


def _model_header(b):
    """The design formula, then warnings: design notes, problems with a data type's fit (within-block
    correlation, prior df), and comparisons that could not be estimated."""
    d = b.design
    body = [html.Div([html.Span("Model ", className="text-secondary"), html.Code(d.get("formula", "–")),
                      html.Span(" (automatic: no design in project.yml)" if d.get("source") == "auto" else "",
                                className="text-secondary")])]
    warn = [ui.note(n, "warn") for n in d.get("notes", []) + b.model_warnings()]
    skipped = b.manifest.get("skipped_comparisons", [])
    if skipped:
        warn.append(ui.note("Not estimable from the sampled combinations (not tested): " + "; ".join(skipped), "warn"))
    return [html.Div(body, className="small model-header mb-2"), *warn]


def _short(text: str, n: int = 70) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _dtype_options(b, entity):
    if entity == "factor":
        return [{"label": "joint (all data types)", "value": JOINT}]
    if entity == "feature":
        return [{"label": "All", "value": "all"}] + [{"label": th.DTYPE_LABEL.get(d, d), "value": d} for d in b.dtypes]
    return [{"label": "All (each set in its scope)", "value": "all"}] + \
        [{"label": "joint (sets spanning data types)" if d == JOINT else th.DTYPE_LABEL.get(d, d), "value": d}
         for d in b.set_dtypes()]


def register(app, b):
    @app.callback(Output("as-cmp", "options"), Output("as-cmp", "value"), Output("as-help", "children"),
                  Output("as-anntype-wrap", "style"), Output("as-dtype", "options"), Output("as-dtype", "value"),
                  Output("as-spanning-wrap", "style"),
                  Input("as-entity", "value"), Input("as-variable", "value"),
                  State("as-cmp", "value"), State("as-dtype", "value"), State("url", "search"))
    def controls(entity, variable, current, dtype, search):
        hide, show = {"display": "none"}, {}
        q = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        opts = b.comparison_options(variable) if variable else []
        values = [o["value"] for o in opts]
        cmp_value = next((v for v in (current, q.get("cmp")) if v in values), values[0] if values else None)
        dopts = _dtype_options(b, entity)
        dvals = [o["value"] for o in dopts]
        dtype = next((v for v in (dtype, q.get("dtype")) if v in dvals), dvals[0] if dvals else None)
        return opts, cmp_value, HELP.get(entity, ""), show if entity == "term" else hide, dopts, dtype, \
            show if entity in SET_ENTITIES else hide

    @app.callback(Output("as-flip-wrap", "style"), Input("as-variable", "value"), Input("as-cmp", "value"))
    def flip_visible(variable, cmp):
        return {} if variable and cmp and b.is_pairwise(variable, cmp) else {"display": "none"}

    @app.callback(Output("url", "search", allow_duplicate=True),
                  Input("as-entity", "value"), Input("as-variable", "value"), Input("as-cmp", "value"),
                  Input("as-flip", "value"), Input("as-anntype", "value"),
                  Input("as-dtype", "value"), Input("as-spanning", "value"), State("url", "pathname"),
                  prevent_initial_call=True)
    def keep_in_url(entity, variable, cmp, flip, ann_type, dtype, spanning, pathname):
        """The selections live in the URL, so the tab reopens as it was left (and links can be shared)."""
        if pathname != "/associations":
            return no_update
        return ui.href("", entity=entity, variable=variable, cmp=cmp, flip="1" if flip else None,
                       ann_type=ann_type if entity == "term" else None,
                       dtype=dtype if dtype not in (None, "all") else None,
                       spanning="1" if spanning and entity in SET_ENTITIES else None)

    @app.callback(Output("as-plot", "figure"), Output("as-table", "children"), Output("as-note", "children"),
                  Input("as-entity", "value"), Input("as-variable", "value"), Input("as-cmp", "value"),
                  Input("as-flip", "value"), Input("as-anntype", "value"),
                  Input("as-dtype", "value"), Input("as-spanning", "value"), Input("filters", "data"),
                  Input("theme", "data"))
    def results(entity, variable, cmp, flip, ann_type, dtype, spanning, filters, theme):
        fdr = (filters or {}).get("fdr", b.fdr)
        if not variable or not cmp:
            return th.empty_figure(theme, "Choose a design variable and a comparison"), html.Div(), None
        info = b.comparison(variable, cmp) or {"kind": "t", "df": 1}
        notes = []
        if entity in SET_ENTITIES and info["kind"] == "F":
            notes.append(ui.note("Set tests (self-contained for Data Groups, competitive for Knowledge Groups) "
                                 "are run for one-degree-of-freedom comparisons only: pick a pairwise comparison, a slope, a simple "
                                 "effect, or a named contrast."))
            return th.empty_figure(theme, "No set tests for multi-df comparisons"), html.Div(), notes
        sign = -1 if flip and b.is_pairwise(variable, cmp) else 1
        label = reverse_label(cmp) if sign == -1 else cmp
        notes += [ui.note(n) for n in b.comparison_notes(variable, cmp, sign, entity)]
        kw = {"sign": sign}
        if entity == "term":
            kw["ann_type"] = ann_type
        if entity in SET_ENTITIES:
            kw["test"] = SET_TEST_OF[entity]
        if dtype and dtype != "all":
            kw["dtype"] = dtype
        df = b.association_table(entity, variable, cmp, **kw)
        if entity in SET_ENTITIES and len(df):      # features per data type of each set (the whole set)
            table = b.groups if entity == "group" else b.terms
            comp = table.reindex(df["entity_id"].to_numpy())
            for c in [f"n_{d}" for d in b.dtypes] + ["n_dtypes", "composition"]:
                df[c] = comp[c].to_numpy()
            if spanning:
                df = df[df["n_dtypes"].fillna(0) > 1]
            df["hover_count"] = df["composition"].fillna("") + "; " + df["n"].map(lambda n: f"{int(n):,}") + " tested"
        if entity in SET_ENTITIES and dtype in (JOINT, "all") and b.set_info.get("joint"):
            notes.append(ui.note("Each set is tested once, in one scope: a set with features of several data types "
                                 "jointly (dtype 'joint': all its features together; the self-contained test puts "
                                 "every feature on the scale of its own residual standard deviation, and the "
                                 "competitive test compares the set with the other features of its own data types), "
                                 "every other set in its own data type."))
        if df.empty:
            return th.empty_figure(theme, "No tests for this selection"), html.Div(), notes
        if entity == "feature":
            df["full_name"] = df["entity_id"].map(b.feature_label)
            df["name"] = df["full_name"].map(_short)
            df["group"] = df["entity_id"].map(b.features["group"])
            df["display_name"] = df["entity_id"].map(b.features["display_name"])
            id_col, extra = "feature_id", [("display_name", "name"), ("dtype", None, None, 70),
                                           ("group", "Data Group", None, 120)]
        elif entity == "group":
            df["full_name"] = df["entity_id"] + "  (" + df["entity_id"].map(b.groups["composition"]).fillna("") + ")"
            df["name"] = df["entity_id"]
            id_col, extra = "group", b.composition_columns() + [("n", "features tested", "int", 120),
                                                                 ("dtype", None, None, 70)]
        elif entity == "factor":
            df["full_name"] = df["entity_id"].map(b.factor_label)
            df["name"] = df["full_name"]
            df["factor_class"] = df["entity_id"].map(lambda f: b.factor_info(f).get("factor_class"))
            id_col, extra = "factor", [("factor_class", "class", None, 120), ("unit", "unit", None, 110)]
        else:
            df["full_name"] = df["entity_id"].map(lambda e: b.term_label(e, 10_000))
            df["name"] = df["full_name"].map(_short)
            df["term_name"] = df["entity_id"].map(b.terms["term_name"])
            id_col, extra = "entity_id", [("term_name", "name")] + b.composition_columns() + \
                [("n", "features tested", "int", 120), ("dtype", None, None, 70)]
        df[id_col] = df["entity_id"]
        if info["kind"] == "F":
            top = df.sort_values("p").head(40)
            fig = fg.ranked_bars(top, theme, fdr, "statistic", "name",
                                 "GLS F" if entity == "factor" else "moderated F")
            effect_cols = [("statistic", "F", "num", 90)]
        else:
            xlab = b.effect_axis_label(entity, variable, label)
            fig = fg.volcano(df, theme, fdr, xlab, detail_col="hover_count" if entity in SET_ENTITIES else None)
            stat_name = {"feature": "moderated t", "group": "set test t (self-contained)", "factor": "GLS t",
                         "term": "set test t (competitive)"}
            effect_header = {"feature": "log2 FC", "factor": "score difference"}.get(entity, "mean log2 FC")
            effect_cols = [("effect", effect_header, "num", 120), ("statistic", stat_name[entity], "num", 110)]
        sig = df[df["padj"] < fdr].sort_values("p")
        shown = sig if len(sig) else df.sort_values("p").head(200)
        name = contrast_label(label)
        caption = f"{name}: {len(sig):,} of {len(df):,} significant at FDR < {fdr}" if len(sig) else \
            f"{name}: none significant at FDR < {fdr}; showing the 200 smallest p-values"
        cols = [(id_col, "Data Group" if id_col == "group" else None, None, 230)] + extra + effect_cols + \
            [("p", "p", "p", 90), ("padj", "padj", "p", 90)]
        table = html.Div([html.Div(caption, className="small text-secondary mb-1"),
                          ui.grid("as-grid", shown, cols, height=460, export_name=f"associations_{variable}")])
        return fig, table, notes

    @app.callback(Output("url", "href", allow_duplicate=True), Input("as-plot", "clickData"), State("as-entity", "value"),
                  State("as-variable", "value"), prevent_initial_call=True)
    def click(click, entity, variable):
        if not click:
            return no_update
        cd = click["points"][0].get("customdata")
        if cd is None:
            return no_update
        key = cd[0]
        return {"feature": ui.href("/feature", id=key, **_profile_params(variable)),
                "group": ui.href("/groups", group=key, **_profile_params(variable)),
                "term": ui.href("/terms", term=key, **_profile_params(variable)),
                "factor": ui.href("/factors", factor=key)}[entity]


def _profile_params(variable):
    """For an interaction (or its simple effects), open the profile plot by the first factor split by the
    second, so the two factors are seen together."""
    if variable and INTERACTION_SEP in variable:
        a, c = variable.split(INTERACTION_SEP, 1)
        return {"var": a.strip(), "split": c.strip()}
    return {"var": variable} if variable and variable != "contrast" else {}

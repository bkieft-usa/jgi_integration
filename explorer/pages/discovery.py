"""Bait -> co-varying features: which features, annotated or not, follow a biological process?

The bait is a knowledge-driven term of any annotation type, a data-driven group or a single
feature; every integrated feature is ranked by the correlation of its profile with the bait's (``explorer.bait``). Unannotated
features near the top are candidates for taking part in the bait's process ("guilt by association")."""
from __future__ import annotations

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, State, html, no_update

from explorer import bait as bt
from explorer import components as ui
from explorer import figures as fg
from explorer import theme as th

MAX_ROWS = 1000      # ranked rows sent to the table
N_OVERLAY = 5        # top candidates drawn with the bait profile
DEFAULT_PLOT_VAR = "group"   # "Plot by" starts here when the samples have it (the conditions), else the first
MAX_ADDED = 20       # features the user can add to that plot (ticked in the table), drawn grey
ADD_HEADER = "add to plot"
SHOW = [{"label": "unannotated features (no annotation of any type)", "value": "unannotated"},
        {"label": "features outside the bait (not in its Knowledge Group or Data Group)", "value": "not_term"},
        {"label": "all features", "value": "all"}]


def layout(b, params):
    bait = params.get("bait")
    ann_type = params.get("type") or (bait.split(":", 1)[1].split("::", 1)[0] if bait and bait.startswith("term:")
                                      else None)
    current = [{"label": b.option_label(bait), "value": bait}] if bait else []
    return html.Div([
        ui.page_header("Find co-varying features using a feature or group as bait",
                       "Pick a bait: a Knowledge Group of any annotation type (pathway, module, reaction, KO, EC, "
                       "compound class, ...), a Data Group, or a single feature. Every integrated feature, of every "
                       "data type and whether or not it is grouped, is ranked by how closely its profile across "
                       "samples follows the bait's (Pearson correlation, rho, with the bait's profile; for a Knowledge "
                       "Group or Data Group, the eigengene of its members). Unannotated features near the top are candidates for the "
                       "bait's process. Nothing is tested: for a Knowledge Group or Data Group, the yardstick shows how "
                       "closely its own members follow it."),
        html.Div([
            ui.labeled("Annotation type (narrows the Knowledge Group list)", ui.dropdown(
                "dc-type", [{"label": a["label"], "value": a["key"]} for a in b.ann_types], ann_type, clearable=True,
                placeholder="All types", style={"minWidth": "240px"})),
            ui.labeled("Bait: a Knowledge Group, Data Group, or feature", ui.dropdown(
                "dc-bait", current, bait, placeholder="Search Knowledge Groups, Data Groups, and features…",
                clearable=True, searchable=True, style={"minWidth": "480px"})),
            ui.spanning_switch("dc-spanning", b, "Only Knowledge Groups and Data Groups spanning data types"),
        ], className="controls"),
        html.Div([
            ui.labeled("Show", ui.dropdown("dc-show", SHOW, params.get("show", "unannotated"),
                                           style={"minWidth": "330px"})),
            ui.labeled("Data type", ui.dropdown("dc-dtype", [{"label": "All", "value": "all"}] +
                                                [{"label": th.DTYPE_LABEL.get(d, d), "value": d} for d in b.dtypes],
                                                params.get("dtype", "all"))),
            ui.labeled("Plot by", ui.dropdown("dc-var", _plot_options(b), params.get("var") or _default_var(b),
                                              style={"minWidth": "180px"})),
            dbc.Switch(id="dc-abs", label="Include anti-correlated features (rank by |rho|)",
                       value=params.get("abs") == "1", className="mb-1 small"),
        ], className="controls"),
        html.Div(id="dc-body"),
        dbc.Modal([dbc.ModalHeader(dbc.ModalTitle(id="dc-ctx-title")), dbc.ModalBody(id="dc-ctx-body")],
                  id="dc-ctx-modal", size="xl", is_open=False, scrollable=True),
    ])


def _plot_options(b):
    """Metadata variables of the integrated matrix's columns (samples, or conditions for unpaired runs)."""
    return [o for o in b.plot_variable_options() if o["value"] in b.samples.columns]


def _default_var(b):
    vals = [o["value"] for o in _plot_options(b)]
    return DEFAULT_PLOT_VAR if DEFAULT_PLOT_VAR in vals else (vals[0] if vals else None)


def _yardstick(bait, yard, absolute) -> list:
    """Stat tiles on how far a term's or group's own members follow it."""
    what = "|rho|" if absolute else "rho"
    if bait.kind == "feature":
        return [ui.stat("Bait", "one feature", "its own z-profile")]
    tiles = [ui.stat("Members in the integrated data", f"{len(bait.members):,}",
                     f"eigengene explains {bait.var_explained:.0%} of their variance"
                     if np.isfinite(bait.var_explained) and len(bait.members) > 1 else None)]
    if yard is None or not np.isfinite(yard["median"]):
        return tiles
    tiles += [ui.stat(f"Typical member {what}", f"{yard['median']:.2f}",
                      f"median over {yard['n_used']:,} members, each against the eigengene of the others"),
              ui.stat("Member recovery (AUROC)", f"{yard['auroc']:.2f}",
                      "held-out members vs all other features; 0.5 = no better than any feature")]
    return tiles


def _notes(b, bait, yard) -> list:
    notes = []
    if bait.kind in ("term", "group"):
        what = ui.KIND_LABEL[bait.kind]
        n_all = len(b.bait_members(bait.kind, bait.key))
        if n_all > len(bait.members):
            notes.append(ui.note(f"{n_all - len(bait.members):,} of the {what}'s {n_all:,} features are not in the "
                                 "integrated data (filtered as low-variance, or duplicate measurements of one "
                                 "compound) and do not shape its profile."))
        if len(bait.members) == 1:
            notes.append(ui.note(f"Only one of the {what}'s features is in the integrated data, so the bait is that "
                                 "feature's own profile and there is no yardstick."))
        elif yard is not None and np.isfinite(yard["auroc"]) and yard["auroc"] < bt.WEAK_AUROC:
            notes.append(ui.note(f"This {what}'s members barely co-vary: a held-out member is hardly closer to the "
                                 f"rest of the {what} than any other feature is. Features ranked against this bait "
                                 "are unreliable candidates.", "warn"))
    return notes


def _annotation_text(b, ids) -> pd.Series:
    """The first three annotations of each feature, as ``type: term (name)``."""
    a = b.ann[b.ann["feature_id"].isin(set(ids))]
    if a.empty:
        return pd.Series("", index=pd.Index(ids))
    a = a.assign(text=a["ann_type"].map(lambda t: b.ann_label.get(t, t)) + ": " + a["term_id"].astype(str) +
                 a["term_name"].fillna("").map(lambda n: f" ({n[:40]})" if n else ""))
    head = a.groupby("feature_id").head(3).groupby("feature_id")["text"].agg("; ".join)
    return head.reindex(ids).fillna("")


def _candidates(b, bait, ranking, show, dtype):
    f = b.features
    t = ranking[ranking["feature_id"] != bait.key] if bait.kind == "feature" else ranking
    if bait.kind in ("term", "group") and show != "all":
        t = t[~t["feature_id"].isin(set(b.bait_members(bait.kind, bait.key)))]
    if show == "unannotated":
        annotated = set(f.index[f["is_annotated"]])
        t = t[~t["feature_id"].isin(annotated)]
    t = t[~t["feature_id"].isin(b.duplicates)]
    if dtype and dtype != "all":
        t = t[t["feature_id"].map(f["dtype"]) == dtype]
    return t


CONTEXT_CELL = {"molecular": "view network", "genomic": "view locus"}


def _anchors(b, bait) -> list:
    """The features context links are counted against: the bait's members, or the bait feature."""
    return [bait.key] if bait.kind == "feature" else b.bait_members(bait.kind, bait.key)


def _table(b, bait, cand: pd.DataFrame) -> pd.DataFrame:
    f = b.features
    top = cand.head(MAX_ROWS)
    ids = top["feature_id"]
    cols = {c: f[c].reindex(ids).to_numpy() for c in ("dtype", "display_name", "group", "is_annotated", "n_terms",
                                                      "adduct_of", "formula") if c in f.columns}
    out = top.assign(**cols)
    out["annotations"] = _annotation_text(b, list(ids)).to_numpy()
    if bait.kind in ("term", "group"):
        out["member"] = np.where(ids.isin(set(b.bait_members(bait.kind, bait.key))), "yes", "")
    # context (display only): molecular-network / genome neighbours among the bait, annotated neighbours
    out["bait_links"] = b.context_links(ids, _anchors(b, bait)).to_numpy()
    out["annotated_context"] = b.annotated_context(ids).to_numpy()
    out["context"] = [CONTEXT_CELL.get(b.context_kind(i), "") for i in ids]
    # rows the plot already draws (the bait, the top candidates) cannot be added to it
    drawn = set(cand["feature_id"].head(N_OVERLAY)) | {bait.key}
    out["addable"] = ~ids.isin(drawn).to_numpy()
    return out


def _context_columns(b, table) -> tuple[list, list]:
    """Grid columns of the context (only those with content in this run): the links to the bait and the
    button that opens the view, shown first (right after "add to plot"), and the rest, shown last."""
    front, rest = [], []
    if b.has_formulas and "formula" in table:
        rest.append(("formula", "predicted formula", None, 130))
    if b.has_molecular_context or b.has_genomic_context:
        front = [("bait_links", "context links to bait", "int", 150), ("context", "context", None, 115)]
        rest.append(("annotated_context", "annotated context neighbours", None, 230))
    return front, rest


def register(app, b):
    term_lists = {}

    def type_options(at, spanning):
        """Every term of one annotation type, most common first (the dropdown filters these as you type);
        ``spanning``: only terms with features of more than one data type."""
        if (at, spanning) not in term_lists:
            t = b.terms[b.terms["ann_type"] == at].sort_values(["n_features", "term_id"], ascending=[False, True])
            if spanning:
                t = t[t["n_dtypes"] > 1]
            term_lists[(at, spanning)] = [{"label": f"{b.term_label(e, 110)}  ({c})", "value": f"term:{e}"}
                                          for e, c in zip(t.index, t["composition"])]
        return term_lists[(at, spanning)]

    @app.callback(Output("dc-bait", "options"), Output("dc-bait", "value"), Output("dc-bait", "placeholder"),
                  Input("dc-type", "value"), Input("dc-bait", "search_value"), Input("dc-spanning", "value"),
                  State("dc-bait", "value"))
    def bait_options(at, query, spanning, current):
        trigger = ui.trigger()
        spanning = bool(spanning)
        if at:
            if trigger == "dc-bait":                # typing: the dropdown filters the full list itself
                return no_update, no_update, no_update
            opts = type_options(at, spanning)
            keep = current if current and current.startswith(f"term:{at}::") else None
            which = "Knowledge Groups spanning data types" if spanning else "Knowledge Groups"
            return b.with_current(opts, keep), keep, \
                f"Scroll or type to filter {len(opts):,} {b.ann_label.get(at, at)} {which}…"
        opts = b.search(query, kinds=["term", "group", "feature"], limit=300, spanning=spanning) if query else \
            b.default_options(["term", "group", "feature"], spanning=spanning)
        return b.with_current(opts, current), no_update, \
            "Search Knowledge Groups of every type, Data Groups, or features…"

    @app.callback(Output("url", "search", allow_duplicate=True),
                  Input("dc-type", "value"), Input("dc-bait", "value"), Input("dc-show", "value"),
                  Input("dc-dtype", "value"), Input("dc-abs", "value"), Input("dc-var", "value"),
                  State("url", "pathname"), prevent_initial_call=True)
    def keep_in_url(at, bait, show, dtype, absolute, var, pathname):
        """The selections live in the URL, so the tab reopens as it was left and links can be shared."""
        if pathname != "/discovery":
            return no_update
        return ui.href("", type=at, bait=bait, show=show if show != "unannotated" else None,
                       dtype=dtype if dtype != "all" else None, abs="1" if absolute else None,
                       var=var if var != _default_var(b) else None)

    @app.callback(Output("dc-profiles", "figure"), Output("dc-profiles", "style"), Input("dc-bait", "value"),
                  Input("dc-show", "value"), Input("dc-dtype", "value"), Input("dc-abs", "value"),
                  Input("dc-var", "value"), Input({"type": "nav-grid", "id": "dc-grid"}, "selectedRows"),
                  Input("theme", "data"))
    def profiles(value, show, dtype, absolute, var, selected, theme):
        """The bait's profile, its top candidates and the rows ticked "add to plot" in the table (grey); the
        graph is as tall as the figure, which grows with its tick labels and legend."""
        if not value or value == "__more__":
            return no_update, no_update
        bait, ranking, _ = b.bait_ranking(value, bool(absolute))
        if bait is None:
            return no_update, no_update
        ids = list(_candidates(b, bait, ranking, show, dtype)["feature_id"].head(N_OVERLAY))
        picked = [r.get("feature_id") for r in (selected or []) if isinstance(r, dict)]
        added = [f for f in dict.fromkeys(picked) if f in b.z.index and f not in ids][:MAX_ADDED]
        label = "bait: " + (f"{ui.KIND_LABEL[bait.kind]} eigengene" if bait.kind != "feature" else bait.key)
        prof = pd.concat([pd.DataFrame([bait.profile], index=[label], columns=b.z.columns),
                          b.z.loc[ids + added].set_axis([b.feature_label(f)[:60] for f in ids + added])])
        fig = fg.bait_profiles(prof, b.samples, var, b.levels(var) if var else [], theme, added=added)
        return fig, {"height": f"{fig.layout.height}px"}

    @app.callback(Output("dc-body", "children"), Input("dc-bait", "value"), Input("dc-show", "value"),
                  Input("dc-dtype", "value"), Input("dc-abs", "value"), Input("theme", "data"))
    def body(value, show, dtype, absolute, theme):
        if not value or value == "__more__":
            return ui.note("Search for a Knowledge Group, a Data Group, or a feature above.")
        bait, ranking, yard = b.bait_ranking(value, bool(absolute))
        if bait is None:
            return ui.note("None of this bait's features is in the integrated data (they were filtered as "
                           "low-variance), so it has no profile to rank against.")
        what = "|rho|" if absolute else "rho"
        cand = _candidates(b, bait, ranking, show, dtype)
        score = cand["r"].abs() if absolute else cand["r"]
        bar = yard["median"] if yard is not None and np.isfinite(yard["median"]) else np.nan
        tiles = _yardstick(bait, yard, bool(absolute))
        tiles.append(ui.stat("Candidates", f"{len(cand):,}",
                             f"{int((score >= bar).sum()):,} at or above the typical member's {what}"
                             if np.isfinite(bar) else f"of {len(ranking):,} integrated features"))
        label = b.option_label(value)
        head = html.Div([html.H6(label), html.Div(
            ["Open the ", {"term": html.A("Knowledge Group", href=ui.href("/terms", term=bait.key)),
                           "group": html.A("Data Group", href=ui.href("/groups", group=bait.key)),
                           "feature": html.A("feature", href=ui.href("/feature", id=bait.key))}[bait.kind],
             " page."], className="small text-secondary")],
            className="mb-2")
        if cand.empty:
            return html.Div([head, ui.stat_row(tiles), *_notes(b, bait, yard),
                             ui.note("No feature matches these filters.")])
        table = _table(b, bait, cand)
        ctx_front, ctx_rest = _context_columns(b, table)
        cols = ctx_front + [("feature_id", None, None, 220), ("dtype", None, None, 60), ("display_name", "name"),
                ("r", "rho", "num", 70), ("rank", "rank", "int", 70), ("percentile", "percentile", "num", 100),
                ("group", "Data Group", None, 120), ("n_terms", "annotations", "int", 110)]
        if show == "all" and bait.kind != "feature":
            cols.append(("member", f"{ui.KIND_LABEL[bait.kind]} member", None, 180))
        if show != "unannotated":
            cols.append(("annotations", "its annotations (first three)"))
        if "adduct_of" in table and (table["adduct_of"].fillna("") != "").any():
            cols.append(("adduct_of", "likely adduct/isotope of", None, 190))
        cols += ctx_rest
        explain = (f"rho: Pearson correlation with the bait's profile across "
                   f"{'samples' if b.z.shape[1] > 1 else 'columns'} (integrated z-scores). Rank and percentile are "
                   "among all integrated features. " +
                   ("Context links: bait features that are molecular-network neighbours (spectral similarity) or "
                    f"genome neighbours (within {b.genomic_window} genes) of the candidate; click 'view network' / "
                    "'view locus' to see its surroundings. " if ctx_front else "") +
                   (f"Showing the top {MAX_ROWS:,}." if len(cand) > MAX_ROWS else ""))
        n_overlay = min(len(cand), N_OVERLAY)
        return html.Div([
            head, ui.stat_row(tiles), *_notes(b, bait, yard),
            dbc.Row([
                dbc.Col(html.Div([html.Div(explain, className="small text-secondary mb-1"),
                                  ui.grid("dc-grid", table, cols, height=520, row_id="feature_id",
                                          export_name=f"covarying_{bait.key.replace('::', '_')}",
                                          select_header=ADD_HEADER, selectable="addable")]), lg=7),
                dbc.Col(ui.card(f"The bait's profile and the top {n_overlay} candidates",
                                ui.graph("dc-profiles", 460),
                                subtitle=f"Tick “{ADD_HEADER}” in the table to draw more features, in grey "
                                         f"(up to {MAX_ADDED}; the top {n_overlay} are already drawn, so their "
                                         "boxes are greyed out)."), lg=5),
            ]),
        ])

    @app.callback(Output("dc-ctx-modal", "is_open"), Output("dc-ctx-title", "children"),
                  Output("dc-ctx-body", "children"),
                  Input({"type": "nav-grid", "id": "dc-grid"}, "cellClicked"), State("dc-bait", "value"),
                  State("dc-abs", "value"), State("theme", "data"), prevent_initial_call=True)
    def open_context(cell, value, absolute, theme):
        """'view network' / 'view locus': the candidate's molecular family or genome neighbourhood, bait
        features highlighted and every feature's rho with the bait."""
        if not cell or cell.get("colId") != "context" or not cell.get("value"):
            return no_update, no_update, no_update
        fid = cell.get("rowId")
        bait, ranking, _ = b.bait_ranking(value, bool(absolute))
        if bait is None or fid not in b.features.index:
            return no_update, no_update, no_update
        r = ranking.set_index("feature_id")["r"]
        what = {"molecular": "Molecular family", "genomic": "Genome neighbourhood"}.get(b.context_kind(fid), "Context")
        title = f"{what} of {b.feature_label(fid)[:80]}"
        return True, title, ui.context_panel(b, fid, _anchors(b, bait), theme, "dc", r=r,
                                             highlight_label=f"bait {'feature' if bait.kind == 'feature' else 'members'}")

    @app.callback(Output("url", "href", allow_duplicate=True), Input("dc-ctx-cyto", "tapNodeData"),
                  prevent_initial_call=True)
    def tap_context_node(data):
        return ui.href("/feature", id=data["id"]) if data else no_update

"""Plotly figure builders. Every function takes ``theme`` ('light' | 'dark')."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from explorer import theme as th

HOVER_BOX = dict(namelength=-1)


def _base(fig: go.Figure, theme, height: int, **layout) -> go.Figure:
    fig.update_layout(template=th.template(theme), height=height, **layout)
    return fig


def sample_scatter(samples: pd.DataFrame, x: str, y: str, color_var: Optional[str], theme, levels: List,
                   xlab: str, ylab: str, height: int = 420) -> go.Figure:
    fig = go.Figure()
    hover_cols = [c for c in samples.columns if not c.startswith(("PC", "UMAP"))][:8]
    def hover(df):
        return ["<br>".join([f"<b>{i}</b>"] + [f"{c}: {r[c]}" for c in hover_cols]) for i, r in df.iterrows()]
    if color_var and color_var in samples.columns and len(levels) <= 40:
        styles = th.category_style(theme, levels)
        for lv in levels:
            sub = samples[samples[color_var] == lv]
            col, sym = styles[lv]
            fig.add_trace(go.Scatter(x=sub[x], y=sub[y], mode="markers", name=str(lv),
                                     marker=dict(size=10, color=col, symbol=sym,
                                                 line=dict(width=1.5, color=th.chrome(theme)["surface"])),
                                     text=hover(sub), hovertemplate="%{text}<extra></extra>"))
    elif color_var and color_var in samples.columns:  # continuous
        fig.add_trace(go.Scatter(x=samples[x], y=samples[y], mode="markers", text=hover(samples),
                                 marker=dict(size=10, color=pd.to_numeric(samples[color_var], errors="coerce"),
                                             colorscale=th.sequential_scale(theme), showscale=True,
                                             colorbar=dict(title=color_var, thickness=10)),
                                 hovertemplate="%{text}<extra></extra>"))
    else:
        fig.add_trace(go.Scatter(x=samples[x], y=samples[y], mode="markers", text=hover(samples),
                                 marker=dict(size=10, color=th.cat(theme, 0)), hovertemplate="%{text}<extra></extra>"))
    return _base(fig, theme, height, xaxis_title=xlab, yaxis_title=ylab,
                 legend=dict(title=color_var, itemsizing="constant"))


def similarity_heatmap(sim: pd.DataFrame, theme, height: int = 480) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=sim.to_numpy(), x=sim.columns, y=sim.index, zmin=-1, zmax=1,
                               colorscale=th.diverging_scale(theme), colorbar=dict(title="r", thickness=10),
                               hovertemplate="%{y}<br>%{x}<br>r = %{z:.2f}<extra></extra>"))
    return _base(fig, theme, height, xaxis=dict(showticklabels=False, ticks=""),
                 yaxis=dict(showticklabels=len(sim) <= 60, tickfont=dict(size=8), autorange="reversed"),
                 margin=dict(l=8 if len(sim) > 60 else 160, r=8, t=8, b=8))


def type_group_bars(counts: pd.DataFrame, theme, height: Optional[int] = None) -> go.Figure:
    """Features of one annotation type per data-driven group (``group, k, size, share_of_group``)."""
    df = counts.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df["k"], y=df["group"], orientation="h", marker=dict(color=th.cat(theme, 0), cornerradius=4),
        customdata=np.stack([df["size"], df["share_of_group"]], axis=1),
        hovertemplate="%{y}<br>%{x} annotated features of %{customdata[0]} in the group "
                      "(%{customdata[1]:.0%})<extra></extra>"))
    return _base(fig, theme, height or max(220, 18 * len(df) + 70), xaxis_title="Annotated features in group",
                 yaxis=dict(tickfont=dict(size=10)), margin=dict(l=130, r=16, t=16, b=48), bargap=0.25)


def size_histogram(groups: pd.DataFrame, theme, height: int = 260) -> go.Figure:
    real = groups[~groups["is_noise"]]["size"]
    bins = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 1e9]
    labels = ["1", "2", "3–4", "5–9", "10–19", "20–49", "50–99", "100–199", "200–499", "500–999", "1k–2k", "2k–5k",
              "5k+"]
    counts = pd.cut(real, bins=bins, right=False, labels=labels).value_counts().reindex(labels).fillna(0)
    last = max((i for i, v in enumerate(counts) if v > 0), default=0)
    counts = counts.iloc[: last + 1]
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker=dict(color=th.cat(theme, 0), cornerradius=4),
                           hovertemplate="%{x} features: %{y} groups<extra></extra>"))
    return _base(fig, theme, height, xaxis_title="Group size (features)", yaxis_title="Groups", bargap=0.15)


def wrap_label(text, width: int = 100) -> str:
    """Hover text: the full label, broken onto a new line every ``width`` characters (at a space when possible)."""
    import textwrap
    text = "" if text is None else str(text)
    return "<br>".join(textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False)) or text


def _hover_parts(df: pd.DataFrame, name_col: str, full_col: Optional[str], detail_col: Optional[str]):
    full = (df[full_col] if full_col and full_col in df else df[name_col]).map(wrap_label)
    count = (df[detail_col].map(lambda t: f"<br>{t}" if isinstance(t, str) and t else "")
             if detail_col and detail_col in df else pd.Series("", index=df.index))
    return full, count


def volcano(df: pd.DataFrame, theme, fdr: float, effect_label: str, name_col: str = "name",
            height: int = 460, full_col: Optional[str] = "full_name", detail_col: Optional[str] = None) -> go.Figure:
    c = th.chrome(theme)
    df = df.assign(nlp=-np.log10(df["p"].clip(lower=1e-300)))
    full, count = _hover_parts(df, name_col, full_col, detail_col)
    df = df.assign(_hover=full, _count=count)
    sig = df["padj"] < fdr
    fig = go.Figure()
    for mask, nm, col, size in ((~sig, f"not significant (FDR ≥ {fdr})", c["neutral_mark"], 5),
                                (sig, f"FDR < {fdr}", th.cat(theme, 0), 6)):
        sub = df[mask]
        fig.add_trace(go.Scattergl(
            x=sub["effect"], y=sub["nlp"], mode="markers", name=f"{nm} ({mask.sum():,})",
            marker=dict(size=size, color=col, opacity=0.85 if col != c["neutral_mark"] else 0.6),
            customdata=np.stack([sub["entity_id"], sub["_hover"], sub["padj"], sub["_count"]], axis=1)
            if len(sub) else None,
            hovertemplate="<b>%{customdata[1]}</b>%{customdata[3]}<br>effect %{x:.2f}<br>p %{y:.1f} (−log10)"
                          "<br>padj %{customdata[2]:.2e}<extra></extra>"))
    return _base(fig, theme, height, xaxis_title=effect_label, yaxis_title="−log10 p",
                 legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), clickmode="event",
                 hoverlabel=dict(align="left"))


def ranked_bars(df: pd.DataFrame, theme, fdr: float, value_col: str, label_col: str, xlab: str,
                height: Optional[int] = None, full_col: Optional[str] = "full_name",
                detail_col: Optional[str] = None) -> go.Figure:
    """Horizontal bars, largest at the top. The axis shows ``label_col`` (short); the hover shows the
    full label (``full_col``, wrapped every 100 characters) and a line of text from ``detail_col`` when given."""
    c = th.chrome(theme)
    df = df.iloc[::-1]
    full, count = _hover_parts(df, label_col, full_col, detail_col)
    sig = df["padj"] < fdr
    fig = go.Figure(go.Bar(
        x=df[value_col], y=df[label_col], orientation="h",
        marker=dict(color=np.where(sig, th.cat(theme, 0), c["neutral_mark"]), cornerradius=4),
        customdata=np.stack([df["entity_id"], df["padj"], full, count], axis=1),
        hovertemplate="<b>%{customdata[2]}</b>%{customdata[3]}<br>" + xlab +
                      " %{x:.2f}<br>padj %{customdata[1]:.2e}<extra></extra>"))
    return _base(fig, theme, height or max(260, 20 * len(df) + 70), xaxis_title=xlab,
                 yaxis=dict(tickfont=dict(size=10), automargin=False),
                 margin=dict(l=440, r=16, t=16, b=48), bargap=0.25, hoverlabel=dict(align="left"))


def network_figure(nodes: pd.DataFrame, edges: pd.DataFrame, theme, color_by: str = "group",
                   colored_groups: Optional[List[str]] = None, selected_group: Optional[str] = None,
                   highlights: Optional[List[tuple]] = None, height: int = 640) -> go.Figure:
    """The full feature network: one point per feature at its precomputed layout position.

    ``highlights``: list of ``(label, feature_ids)``; when given, every other feature is drawn
    in neutral gray and each highlighted set gets a categorical color (in the order given).
    ``colored_groups``: the groups that get categorical colors when coloring by group (the rest
    are gray), fixed per bundle so colors never move with filters.
    """
    c = th.chrome(theme)
    f = nodes.dropna(subset=["x"])
    fig = go.Figure()
    if len(edges):
        pos = f[["x", "y"]]
        e = edges[edges["source"].isin(pos.index) & edges["target"].isin(pos.index)]
        sx, sy = pos.loc[e["source"], "x"].to_numpy(), pos.loc[e["source"], "y"].to_numpy()
        tx, ty = pos.loc[e["target"], "x"].to_numpy(), pos.loc[e["target"], "y"].to_numpy()
        nan = np.full(len(e), np.nan)
        fig.add_trace(go.Scattergl(x=np.column_stack([sx, tx, nan]).ravel(), y=np.column_stack([sy, ty, nan]).ravel(),
                                   mode="lines", line=dict(color=c["axis"], width=0.6), opacity=0.5,
                                   hoverinfo="skip", name=f"edges ({len(e):,})", showlegend=True))

    def custom(df):
        return np.stack([df.index, df["group"].fillna("–"), df["display_name"].fillna(""),
                         np.where(df["is_annotated"], "annotated", "no annotation")], axis=1)
    tmpl = "<b>%{customdata[0]}</b><br>%{customdata[2]}<br>group %{customdata[1]} · %{customdata[3]}<extra></extra>"

    def add(df, name, color, size=5, symbol="circle", line_color=None, opacity=0.9, legend=True):
        if df.empty:
            return
        fig.add_trace(go.Scattergl(
            x=df["x"], y=df["y"], mode="markers", name=name, showlegend=legend,
            marker=dict(size=size, color=color, symbol=symbol, opacity=opacity,
                        line=dict(width=1 if line_color else 0, color=line_color or c["surface"])),
            customdata=custom(df), hovertemplate=tmpl))

    colored = list(colored_groups or [])
    styles = th.category_style(theme, colored) if colored else {}

    def emphasize_selection():
        """Fade every feature drawn so far, then redraw the selected group on top at full strength
        (in its own group color when it has one), so a group opened from another page stands out."""
        if selected_group is None:
            return
        sel = f[f["group"] == selected_group]
        if sel.empty:
            return
        for t in fig.data:
            if t.mode == "markers":
                t.marker.opacity = (t.marker.opacity or 1) * 0.3
        col, sym = styles.get(selected_group, (c["ink"], "circle"))
        add(sel, f"selected: {selected_group} ({len(sel):,})", col, size=7, symbol=sym, line_color=c["surface"],
            opacity=1)

    if highlights:
        add(f, "other features", c["neutral_mark"], size=4, opacity=0.7)
        emphasize_selection()
        for i, (label, ids) in enumerate(highlights[:8]):
            sub = f[f.index.isin(ids)]
            add(sub, f"{label} ({len(sub):,})", th.cat(theme, i), size=9, line_color=c["surface"])
    else:
        if color_by == "dtype":
            for dt in sorted(f["dtype"].dropna().unique()):
                add(f[f["dtype"] == dt], th.DTYPE_LABEL.get(dt, dt), th.dtype_color(theme, dt))
        elif color_by == "annotation":
            add(f[f["is_annotated"]], "annotated", th.cat(theme, 0))
            add(f[~f["is_annotated"]], "no annotation of any type", th.cat(theme, 1))
        else:
            noise = f["is_noise"].fillna(False).astype(bool)
            rest = f[~f["group"].isin(colored) & ~noise]
            add(rest, "other groups" if colored else "features", c["neutral_mark"], size=4, opacity=0.8)
            add(f[noise], "noise / unassigned", c["muted"], size=3, opacity=0.5)
            for g in colored:
                col, sym = styles[g]
                add(f[f["group"] == g], g, col, symbol=sym, size=6)
        emphasize_selection()
    return _base(fig, theme, height, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                 legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, itemsizing="constant"),
                 margin=dict(l=8, r=8, t=40, b=8), dragmode="pan", clickmode="event", hovermode="closest")


def dendrogram(native: Dict, theme, selected_group: Optional[str] = None, height: int = 520) -> go.Figure:
    c = th.chrome(theme)
    ic, dc = np.array(native["icoord"]), np.array(native["dcoord"])
    xs, ys = [], []
    for xi, yi in zip(ic, dc):
        xs += list(xi) + [None]
        ys += list(yi) + [None]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c["muted"], width=1), hoverinfo="skip",
                               showlegend=False))
    leaves = native["leaf_groups"]
    lx = 5 + 10 * np.arange(len(leaves))
    is_sel = np.array([g == selected_group for g in leaves])
    # a group can sit on several branches (merged WGCNA modules, unassigned features): each leaf says its size
    text = [f"{g} · {n:,} feature{'s' if n != 1 else ''}" for g, n in zip(leaves, native["leaf_sizes"])]
    fig.add_trace(go.Scatter(x=lx, y=np.zeros(len(leaves)), mode="markers", showlegend=False,
                             marker=dict(size=np.where(is_sel, 12, 5),
                                         color=np.where(is_sel, th.cat(theme, 0), c["neutral_mark"])),
                             customdata=np.array(leaves), text=text, hovertemplate="%{text}<extra></extra>"))
    if native.get("cut_height"):
        fig.add_hline(y=native["cut_height"], line=dict(color=th.cat(theme, 1), width=1),
                      annotation_text="cut height", annotation_font_color=c["ink2"])
    return _base(fig, theme, height, xaxis=dict(visible=False), yaxis_title="Merge distance",
                 margin=dict(l=56, r=8, t=16, b=8), clickmode="event")


def hdbscan_icicle(native: Dict, theme, selected_group: Optional[str] = None, height: int = 520) -> go.Figure:
    """HDBSCAN condensed cluster tree: each cluster is a vertical segment from its birth to the λ where it
    splits; segment width grows with cluster size. Clusters HDBSCAN selected as groups are blue; the
    open group is orange. Higher λ = denser."""
    c = th.chrome(theme)
    df = pd.DataFrame(native["clusters"])
    df["node"] = df["node"].astype(int)
    df["parent"] = pd.to_numeric(df["parent"], errors="coerce")
    children = df.dropna(subset=["parent"]).groupby("parent")["node"].apply(list).to_dict()
    root = int(df.loc[df["parent"].isna(), "node"].iloc[0])
    birth = df.set_index("node")["lambda_birth"].to_dict()
    # a cluster ends where its children are born (or at its deepest descendant's birth for leaves)
    end = {n: min(birth[ch] for ch in children[n]) if n in children else None for n in df["node"]}
    leaf_end = df["lambda_birth"].max() * 1.05 if len(df) else 1.0
    xpos, counter = {}, [0]
    def place(n):
        kids = children.get(n, [])
        if not kids:
            xpos[n] = counter[0]; counter[0] += 1
        else:
            for k in sorted(kids, key=lambda k: -df.loc[df["node"] == k, "size"].iloc[0]):
                place(k)
            xpos[n] = float(np.mean([xpos[k] for k in kids]))
    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    place(root)
    rec = df.set_index("node")
    fig = go.Figure()
    lines_x, lines_y = [], []
    for n, kids in children.items():
        for k in kids:  # horizontal connector at the split λ
            lines_x += [xpos[n], xpos[k], None]
            lines_y += [birth[k], birth[k], None]
    fig.add_trace(go.Scatter(x=lines_x, y=lines_y, mode="lines", line=dict(color=c["axis"], width=1),
                             hoverinfo="skip", showlegend=False))
    max_size = max(rec["size"].max(), 1)
    for kind, mask, color in (("other clusters", ~rec["selected"].astype(bool), c["neutral_mark"]),
                              ("selected as groups", rec["selected"].astype(bool), th.cat(theme, 0))):
        sub = rec[mask]
        for n, r in sub.iterrows():
            y1 = end[n] if end[n] is not None else leaf_end
            is_open = r["group"] == selected_group and selected_group
            fig.add_trace(go.Scatter(
                x=[xpos[n], xpos[n]], y=[r["lambda_birth"], y1], mode="lines", showlegend=False,
                line=dict(color=th.cat(theme, 1) if is_open else color, width=1.5 + 10 * np.sqrt(r["size"] / max_size)),
                customdata=[[r["group"] or f"cluster {n}", r["size"], r["stability"], r["group"]]] * 2,
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} features<br>stability %{customdata[2]:.1f}"
                              "<extra></extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=th.cat(theme, 0), width=4),
                             name="selected as groups"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=c["neutral_mark"], width=4),
                             name="parent / unselected clusters"))
    return _base(fig, theme, height, xaxis=dict(visible=False), yaxis=dict(title="λ (density; higher = denser)",
                                                                            autorange="reversed"),
                 legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(l=56, r=8, t=36, b=8),
                 clickmode="event")


def profile_strip(values: pd.Series, samples: pd.DataFrame, variable: str, levels: List, theme, ylab: str,
                  height: int = 340, title: Optional[str] = None, split: Optional[str] = None,
                  split_levels: Optional[List] = None) -> go.Figure:
    """Per-sample values grouped by a metadata variable: points + level means. With ``split`` (a second,
    categorical variable), one colour per level of ``split`` and a line through its means (± SE) across the
    levels of ``variable``: non-parallel lines are what an interaction looks like."""
    c = th.chrome(theme)
    cols = [variable] + ([split] if split and split != variable and split in samples.columns else [])
    df = pd.DataFrame({"v": values}).join(samples[cols], how="inner").dropna()
    fig = go.Figure()
    if df.empty:
        return th.empty_figure(theme, "No samples with this metadata variable", height)
    continuous = pd.api.types.is_numeric_dtype(df[variable]) and df[variable].nunique() > 8
    split_on = len(cols) == 2
    if continuous:
        groups = df.groupby(split, sort=False) if split_on else [(None, df)]
        styles = th.category_style(theme, [str(lv) for lv in (split_levels or sorted(df[split].unique(), key=str))]) \
            if split_on else {}
        for i, (lv, sub) in enumerate(groups):
            col, sym = styles.get(str(lv), (th.cat(theme, 0), "circle"))
            fig.add_trace(go.Scatter(x=sub[variable], y=sub["v"], mode="markers", text=sub.index,
                                     name=f"{split}={lv}" if split_on else None, showlegend=split_on,
                                     marker=dict(size=8, color=col, symbol=sym),
                                     hovertemplate="%{text}<br>%{x}: %{y:.2f}<extra></extra>"))
    elif split_on:
        order = [lv for lv in levels if lv in set(df[variable])]
        pos = {lv: i for i, lv in enumerate(order)}
        slv = [lv for lv in (split_levels or sorted(df[split].unique(), key=str)) if lv in set(df[split])]
        styles = th.category_style(theme, [str(lv) for lv in slv])
        width = 0.5
        offs = {lv: (k - (len(slv) - 1) / 2) * (width / max(len(slv), 1)) for k, lv in enumerate(slv)}
        rng = np.random.default_rng(0)
        for lv in slv:
            sub = df[df[split] == lv]
            col, sym = styles[str(lv)]
            x = sub[variable].map(pos) + offs[lv]
            fig.add_trace(go.Scatter(x=x + rng.uniform(-0.04, 0.04, len(sub)), y=sub["v"], mode="markers",
                                     text=sub.index, legendgroup=str(lv), showlegend=False,
                                     marker=dict(size=6, color=col, symbol=sym, opacity=0.45),
                                     hovertemplate="%{text}<br>%{y:.2f}<extra></extra>"))
            agg = sub.groupby(variable)["v"].agg(["mean", "std", "count"]).reindex(order).dropna(subset=["mean"])
            se = (agg["std"] / np.sqrt(agg["count"])).fillna(0)
            fig.add_trace(go.Scatter(x=agg.index.map(pos) + offs[lv], y=agg["mean"], mode="lines+markers",
                                     name=f"{split}={lv}", legendgroup=str(lv),
                                     error_y=dict(type="data", array=se.to_numpy(), thickness=1.2, width=4, color=col),
                                     line=dict(color=col, width=2.5), marker=dict(size=10, color=col, symbol=sym),
                                     hovertemplate=f"{split}={lv}<br>%{{y:.2f}} (mean ± SE)<extra></extra>"))
        fig.update_xaxes(tickmode="array", tickvals=list(range(len(order))), ticktext=[str(o) for o in order],
                         tickangle=-35 if len(order) > 4 else 0)
    else:
        order = [lv for lv in levels if lv in set(df[variable])]
        pos = {lv: i for i, lv in enumerate(order)}
        rng = np.random.default_rng(0)
        x = df[variable].map(pos) + rng.uniform(-0.18, 0.18, len(df))
        fig.add_trace(go.Scatter(x=x, y=df["v"], mode="markers", text=df.index, showlegend=False,
                                 marker=dict(size=8, color=th.cat(theme, 0), opacity=0.85,
                                             line=dict(width=1, color=c["surface"])),
                                 hovertemplate="%{text}<br>%{y:.2f}<extra></extra>"))
        means = df.groupby(variable)["v"].mean().reindex(order)
        fig.add_trace(go.Scatter(x=list(range(len(order))), y=means.values, mode="markers", showlegend=False,
                                 marker=dict(symbol="line-ew-open", size=26, color=c["ink"],
                                             line=dict(width=2.5, color=c["ink"])),
                                 hovertemplate="%{text}<br>mean %{y:.2f}<extra></extra>",
                                 text=[str(o) for o in order]))
        fig.update_xaxes(tickmode="array", tickvals=list(range(len(order))), ticktext=[str(o) for o in order],
                         tickangle=-35 if len(order) > 4 else 0)
    legend = dict(orientation="h", y=1.02, yanchor="bottom", x=0) if split_on else None
    return _base(fig, theme, height, xaxis_title=variable, yaxis_title=ylab, title=title, legend=legend,
                 margin=dict(l=56, r=16, t=(36 if title else 16) + (28 if split_on else 0),
                             b=90 if len(levels) > 4 else 48))


def bait_profiles(prof: pd.DataFrame, samples: pd.DataFrame, variable: Optional[str], levels: List, theme,
                  height: int = 420, added: Optional[List[str]] = None) -> go.Figure:
    """A bait's profile (first row, drawn bold) and its top co-varying features (other rows), as mean
    integrated z-score per level of ``variable`` (or along ``variable`` when continuous). ``prof``: rows
    = series labels, columns = the integrated matrix's columns. ``added``: short labels of the last
    ``len(added)`` rows, features the user added; they are drawn grey and labelled at their line's end."""
    c = th.chrome(theme)
    cols = [s for s in prof.columns if s in samples.index] if variable and variable in samples.columns else []
    fig = go.Figure()
    if cols:
        meta = samples.loc[cols, variable]
        if pd.api.types.is_numeric_dtype(meta) and meta.nunique() > 8:
            order = meta.sort_values().index
            x, Y, xlab = meta.loc[order].to_numpy(), prof[order], variable
        else:
            lv = [v for v in levels if v in set(meta)]
            Y = prof[cols].T.groupby(meta.to_numpy()).mean().reindex(lv).T
            x, xlab = [str(v) for v in lv], f"{variable} (mean per level)"
    else:
        x, Y, xlab = [str(v) for v in prof.columns], prof, "sample"
    added = list(added or [])
    first_added = len(Y) - len(added)
    ends = []                     # (last y, its x, label) of each added line
    for i, (name, row) in enumerate(Y.iterrows()):
        first = i == 0
        y = row.to_numpy(dtype=float)
        if i >= first_added:      # added by the user: grey, labelled at the end of its line
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines+markers", name=str(name), line=dict(color=c["muted"], width=1.8),
                marker=dict(size=5), hovertemplate=f"{name} (added)<br>%{{x}}: %{{y:.2f}}<extra></extra>"))
            ok = np.flatnonzero(np.isfinite(y))
            if len(ok):
                ends.append((y[ok[-1]], x[ok[-1]], added[i - first_added]))
            continue
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=str(name),
            line=dict(color=c["ink"] if first else th.cat(theme, (i - 1) % 8), width=3.5 if first else 1.8),
            marker=dict(size=7 if first else 5), opacity=1 if first else 0.85,
            hovertemplate=f"{name}<br>%{{x}}: %{{y:.2f}}<extra></extra>"))
    if ends:                      # end labels spread apart vertically so close line ends stay readable
        vals = Y.to_numpy(dtype=float)
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        order = np.argsort([e[0] for e in ends], kind="stable")
        ys = _spread(np.array([ends[k][0] for k in order]), lo, hi, (hi - lo) * 14 / max(height - 136, 100))
        for k, ly in zip(order, ys):
            fig.add_annotation(x=ends[k][1], y=ly, text=ends[k][2], showarrow=False, xanchor="left", xshift=8,
                               font=dict(color=c["ink2"], size=10))
    right = 16 + (7 * max(len(t) for t in added) if added else 0)
    return _base(fig, theme, height, xaxis_title=xlab, yaxis_title="integrated z-score", hoverlabel=HOVER_BOX,
                 legend=dict(orientation="h", y=-0.25, yanchor="top", x=0), margin=dict(l=56, r=right, t=16, b=120))


def detection_bars(df: pd.DataFrame, theme, condition_label: str, height: Optional[int] = None) -> go.Figure:
    """Share of samples per condition in which a feature was detected."""
    c = th.chrome(theme)
    df = df.sort_values("condition", ascending=False)
    fig = go.Figure(go.Bar(x=df["rate"], y=df["condition"].astype(str), orientation="h",
                           marker=dict(color=np.where(df["rate"] > 0, th.cat(theme, 0), c["neutral_mark"]),
                                       cornerradius=4),
                           hovertemplate="%{y}: detected in %{x:.0%} of samples<extra></extra>"))
    return _base(fig, theme, height or max(200, 18 * len(df) + 70), xaxis=dict(title="detected in (share of samples)",
                                                                                range=[0, 1.02], tickformat=".0%"),
                 yaxis=dict(title=condition_label, tickfont=dict(size=10)), bargap=0.25)


def composition_bars(df: pd.DataFrame, theme, fdr: float, height: Optional[int] = None) -> go.Figure:
    """Top terms in a group: bar = features in the group, colored by enrichment significance."""
    c = th.chrome(theme)
    df = df.iloc[::-1]
    sig = df["padj"] < fdr
    fig = go.Figure(go.Bar(
        x=df["k"], y=df["label"], orientation="h",
        marker=dict(color=np.where(sig, th.cat(theme, 0), c["neutral_mark"]), cornerradius=4),
        customdata=np.stack([df["K"], df["fold"], df["padj"], df["entity_id"]], axis=1),
        hovertemplate="%{y}<br>%{x} features in group (of %{customdata[0]} in background)"
                      "<br>fold enrichment %{customdata[1]:.1f}<br>padj %{customdata[2]:.2e}<extra></extra>"))
    return _base(fig, theme, height or max(220, 22 * len(df) + 70), xaxis_title="Features in group with term",
                 margin=dict(l=280, r=16, t=16, b=48), bargap=0.25)


def term_group_bars(df: pd.DataFrame, theme, fdr: float, height: Optional[int] = None) -> go.Figure:
    c = th.chrome(theme)
    df = df.iloc[::-1]
    sig = df["padj"] < fdr
    fig = go.Figure(go.Bar(
        x=df["k"], y=df["group"], orientation="h",
        marker=dict(color=np.where(sig, th.cat(theme, 0), c["neutral_mark"]), cornerradius=4),
        customdata=np.stack([df["n"], df["fold"], df["padj"]], axis=1),
        hovertemplate="%{y}<br>%{x} of the term's features<br>group has %{customdata[0]} annotated features"
                      "<br>fold %{customdata[1]:.1f}, padj %{customdata[2]:.2e}<extra></extra>"))
    return _base(fig, theme, height or max(220, 22 * len(df) + 70), xaxis_title="Term features in group",
                 margin=dict(l=140, r=16, t=16, b=48), bargap=0.25)


def covariation_type_bars(df: pd.DataFrame, theme, chance: float, height: Optional[int] = None) -> go.Figure:
    """Per annotation type, the share of scored terms that co-vary more than random features.

    ``df``: ``ann_type, annotation, n_scored, n_covary, share``; ``chance``: the share expected by
    chance (dashed line). Clicking a bar returns the annotation type as ``customdata[2]``."""
    c = th.chrome(theme)
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["share"], y=d["annotation"], orientation="h", marker=dict(color=th.cat(theme, 0), cornerradius=4),
        customdata=np.stack([d["n_covary"], d["n_scored"], d["ann_type"]], axis=1),
        hovertemplate="%{y}<br>%{customdata[0]} of %{customdata[1]} terms (%{x:.0%}) co-vary more than random "
                      "features<extra></extra>"))
    fig.add_vline(x=chance, line=dict(color=c["ink2"], width=1, dash="dash"),
                  annotation=dict(text=f"chance ({chance:.0%})", font=dict(size=10, color=c["ink2"]),
                                  yanchor="bottom"), annotation_position="top right")
    xmax = max(float(d["share"].max()) if len(d) else 0, chance) * 1.15
    return _base(fig, theme, height or max(200, 24 * len(d) + 80),
                 xaxis=dict(title="Share of terms that co-vary more than random features", tickformat=".0%",
                            range=[0, min(1.0, xmax) if xmax > 0 else 1]),
                 yaxis=dict(tickfont=dict(size=11)), margin=dict(l=220, r=24, t=28, b=48), bargap=0.3,
                 clickmode="event")


def coherence_ranges(df: pd.DataFrame, theme, percentile: int, height: Optional[int] = None) -> go.Figure:
    """One row per term: its coherence (dot) against the coherence of random sets of the same composition
    (bar from their median to their ``percentile``-th percentile). ``df``: ``label, entity_id, coherence,
    coherence_random, coherence_random_95, covaries, n_scored, random_percentile``. Clicking a dot returns the
    entity_id as ``customdata[0]``."""
    c = th.chrome(theme)
    d = df.iloc[::-1]
    xs, ys = [], []
    for lo, hi, y in zip(d["coherence_random"], d["coherence_random_95"], d["label"]):
        xs += [lo, hi, None]
        ys += [y, y, None]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c["neutral_mark"], width=7),
                               name=f"random sets: median to {percentile}th percentile", hoverinfo="skip"))
    above = d["covaries"].fillna(False).astype(bool).to_numpy()
    for mask, name, color in ((above, "co-varies more than random features", th.cat(theme, 0)),
                              (~above, "within the random range", c["muted"])):
        sub = d[mask]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["coherence"], y=sub["label"], mode="markers", name=name,
            marker=dict(size=9, color=color, line=dict(width=1, color=c["surface"])),
            customdata=np.stack([sub["entity_id"], sub["n_scored"], sub["coherence_random"],
                                 sub["coherence_random_95"], sub["random_percentile"]], axis=1),
            hovertemplate="%{y}<br>coherence %{x:.2f} (%{customdata[1]} features)<br>random sets: median "
                          "%{customdata[2]:.2f}, " + f"{percentile}" + "th percentile %{customdata[3]:.2f}"
                          "<br>above %{customdata[4]:.0f}% of random sets<extra></extra>"))
    return _base(fig, theme, height or max(260, 20 * len(d) + 110),
                 xaxis=dict(title="Coherence: mean correlation between the term's features", zeroline=True),
                 yaxis=dict(tickfont=dict(size=10)), margin=dict(l=300, r=16, t=16, b=48),
                 legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), clickmode="event")


def spread_scatter(df: pd.DataFrame, theme, height: int = 420) -> go.Figure:
    """Groups a term's grouped features span (y) against the median for random sets of the same composition
    (x), log scales, with the diagonal. ``df``: ``label, entity_id, n_groups, n_groups_random, n_grouped,
    covaries``. Clicking a point returns the entity_id as ``customdata[0]``."""
    c = th.chrome(theme)
    fig = go.Figure()
    hi = float(max(df["n_groups"].max(), df["n_groups_random"].max(), 2)) if len(df) else 2.0
    fig.add_trace(go.Scatter(x=[1, hi * 1.1], y=[1, hi * 1.1], mode="lines", hoverinfo="skip",
                             line=dict(color=c["ink2"], width=1, dash="dash"), name="as many groups as random"))
    above = df["covaries"].fillna(False).astype(bool).to_numpy()
    rng = np.random.default_rng(0)       # a little jitter: many terms share small integer counts
    for mask, name, color, size in ((~above, "within the random range", c["neutral_mark"], 6),
                                    (above, "co-varies more than random features", th.cat(theme, 0), 8)):
        sub = df[mask]
        if sub.empty:
            continue
        jit = np.exp(rng.uniform(-0.04, 0.04, (2, len(sub))))
        fig.add_trace(go.Scatter(
            x=sub["n_groups_random"] * jit[0], y=sub["n_groups"] * jit[1], mode="markers", name=name,
            marker=dict(size=size, color=color, opacity=0.8, line=dict(width=0.5, color=c["surface"])),
            customdata=np.stack([sub["entity_id"], sub["label"], sub["n_groups"], sub["n_groups_random"],
                                 sub["n_grouped"]], axis=1),
            hovertemplate="%{customdata[1]}<br>%{customdata[4]} grouped features in %{customdata[2]} groups"
                          "<br>random features: %{customdata[3]:.0f} groups<extra></extra>"))
    return _base(fig, theme, height,
                 xaxis=dict(title="Groups spanned by random features (median)", type="log"),
                 yaxis=dict(title="Groups spanned by the term", type="log"),
                 legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), margin=dict(l=64, r=16, t=16, b=56),
                 clickmode="event")


def factor_r2_heatmap(summary: pd.DataFrame, dtypes: List[str], theme, height: Optional[int] = None) -> go.Figure:
    """Variance of each data type explained by each latent factor (MOFA+ R2, %), one row per factor.

    ``summary``: ``factor, factor_class, stability, r2_<dtype>``. Clicking a cell returns the factor as
    ``customdata[0]``."""
    z = np.column_stack([summary[f"r2_{ds}"].astype(float).to_numpy() * 100 for ds in dtypes])
    ylab = [f"{f} · {c}" for f, c in zip(summary["factor"], summary["factor_class"])]
    stab = summary["stability"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    custom = np.stack([np.repeat(summary["factor"].to_numpy()[:, None], len(dtypes), axis=1),
                       np.repeat(stab.to_numpy()[:, None], len(dtypes), axis=1)], axis=-1)
    fig = go.Figure(go.Heatmap(
        z=z, x=[th.DTYPE_LABEL.get(d, d) for d in dtypes], y=ylab, zmin=0, colorscale=th.sequential_scale(theme),
        xgap=2, ygap=2, colorbar=dict(title="% variance", thickness=10), customdata=custom,
        texttemplate="%{z:.1f}", hovertemplate="%{y}<br>%{x}: %{z:.1f}% of the variance<br>stability across "
                                                "restarts %{customdata[1]}<extra></extra>"))
    return _base(fig, theme, height or max(220, 34 * len(summary) + 90),
                 xaxis=dict(side="top", showgrid=False, ticks=""), yaxis=dict(autorange="reversed", showgrid=False),
                 margin=dict(l=170, r=16, t=40, b=16), clickmode="event")


def design_r2_bars(df: pd.DataFrame, theme, height: Optional[int] = None) -> go.Figure:
    """Share of a factor's variance explained by the design (``term, r2``): all terms, each term's
    unique share (with its interactions), and the block beyond the design."""
    c = th.chrome(theme)
    df = df.iloc[::-1]
    colors = [c["neutral_mark"] if t == "block" else th.cat(theme, 0) for t in df["term"]]
    terms = df["term"].str.replace(" (with its interactions)", "<br>(with its interactions)", regex=False)
    fig = go.Figure(go.Bar(x=df["r2"] * 100, y=terms, orientation="h", marker=dict(color=colors, cornerradius=4),
                           hovertemplate="%{y}: %{x:.1f}% of the factor's variance<extra></extra>"))
    return _base(fig, theme, height or max(200, 30 * len(df) + 80), xaxis=dict(title="% of the factor's variance",
                                                                               rangemode="tozero"),
                 margin=dict(l=150, r=16, t=16, b=48), bargap=0.3)


LOCUS_ROLES = ("focus", "highlight", "data", "other")


def locus_role_color(theme, role: str) -> str:
    """Fill hue of a gene in the locus track: highlighted features (bait or group members), other
    integrated features, genes outside the data (neutral). The focus gene takes the data hue and an ink ring."""
    c = th.chrome(theme)
    return {"highlight": th.cat(theme, 1), "data": th.cat(theme, 0), "focus": th.cat(theme, 0)}.get(role, c["neutral_mark"])


def _spread(xs: np.ndarray, lo: float, hi: float, gap: float) -> np.ndarray:
    """Sorted label positions moved apart to at least ``gap``, staying within [lo, hi] and as close to
    ``xs`` as a forward-then-backward sweep allows (``len(xs) * gap`` must fit in the range)."""
    out = np.asarray(xs, dtype=float).copy()
    if not len(out):
        return out
    gap = min(gap, (hi - lo) / max(len(out) - 1, 1))
    out[0] = max(out[0], lo)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    out[-1] = min(out[-1], hi)
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] - gap)
    return out


def locus_track(genes: pd.DataFrame, theme, seqid: str, height: int = 340, label_len: int = 28) -> go.Figure:
    """Genes along a stretch of one sequence, drawn as arrows pointing by strand.

    ``genes``: ``start``, ``end``, ``strand``, ``label``, ``role`` (``LOCUS_ROLES``), ``annotated``
    (bool; unannotated features of the data are hollow) and ``hover`` (tooltip text)."""
    c = th.chrome(theme)
    fig = go.Figure()
    if genes.empty:
        return th.empty_figure(theme, "No genes", height)
    lo, hi = float(genes["start"].min()), float(genes["end"].max())
    span = max(hi - lo, 1.0)
    body, head = 0.16, 0.3
    genes = genes.assign(mid_x=(genes["start"].astype(float) + genes["end"].astype(float)) / 2).sort_values("mid_x")
    label_x = _spread(genes["mid_x"].to_numpy(), lo, hi, span / max(len(genes), 18))
    tick_y, label_y = head + 0.22, head + 0.5
    leaders_x, leaders_y = [], []
    for g, lx in zip(genes.itertuples(index=False), label_x):
        s, e = float(g.start), float(g.end)
        h = min(0.4 * (e - s), 0.025 * span)
        if g.strand == "+":
            xs = [s, e - h, e - h, e, e - h, e - h, s, s]
            ys = [-body, -body, -head, 0, head, body, body, -body]
        elif g.strand == "-":
            xs = [e, s + h, s + h, s, s + h, s + h, e, e]
            ys = [-body, -body, -head, 0, head, body, body, -body]
        else:
            xs, ys = [s, e, e, s, s], [-body, -body, body, body, -body]
        color = locus_role_color(theme, g.role)
        hollow = g.role != "other" and not bool(g.annotated)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", fill="toself", hoveron="fills", hoverinfo="text", text=g.hover,
            fillcolor=color, opacity=1.0,
            line=dict(color=c["ink"] if g.role == "focus" else (color if hollow else c["surface"]),
                      width=3 if g.role == "focus" else (2 if hollow else 1)),
            showlegend=False))
        if hollow:   # hollow = unannotated: a faint fill inside the coloured outline
            fig.data[-1].fillcolor = _with_alpha(color, 0.22)
        label = str(g.label)
        label = label if len(label) <= label_len else label[:label_len - 1] + "…"
        # labels sit in their own lane, spread apart and joined to their gene by a thin leader line
        leaders_x += [g.mid_x, g.mid_x, lx, None]
        leaders_y += [head + 0.04, tick_y, label_y - 0.04, None]
        fig.add_annotation(x=lx, y=label_y, text=f"<b>{label}</b>" if g.role == "focus" else label,
                           showarrow=False, textangle=-45, xanchor="left", yanchor="bottom",
                           font=dict(size=10, color=c["ink"] if g.role == "focus" else c["ink2"]))
    fig.add_trace(go.Scatter(x=leaders_x, y=leaders_y, mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(color=c["axis"], width=1)))
    pad = 0.02 * span
    return _base(fig, theme, height, hoverlabel=HOVER_BOX, showlegend=False,
                 xaxis=dict(title=f"{seqid} (bp)", range=[lo - pad, hi + pad], tickformat=",d", showgrid=False),
                 yaxis=dict(visible=False, range=[-0.5, 2.9], fixedrange=True),
                 margin=dict(l=24, r=24, t=8, b=48))


def _with_alpha(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

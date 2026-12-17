"""Explorer app: builds from a synthetic bundle and the main callbacks return without errors."""
import numpy as np
import pytest

pytest.importorskip("dash")

from tests.explorer_fixtures import make_run, run_info  # noqa: E402
from tools.explorer_bundle.build import build_explorer_bundle  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = make_run(str(tmp_path_factory.mktemp("app")), "network_modules")
    out = build_explorer_bundle(a, run_info=run_info("network_modules"), force=True)
    from explorer.app import create_app
    return create_app(out)


@pytest.fixture(scope="module")
def lf_app(tmp_path_factory):
    """A run with shared latent factors: lineage tested with organisms as the block."""
    a = make_run(str(tmp_path_factory.mktemp("lf_app")), "network_modules", latent_factors=True)
    out = build_explorer_bundle(a, design_config={"factors": ["lineage"], "block": ["organism"]},
                                run_info=run_info("network_modules"), force=True)
    from explorer.app import create_app
    return create_app(out)


def _cb(app, output_prefix, input_id=None):
    """The undecorated function of the callback whose outputs start with ``output_prefix`` (and, when
    given, that has an input on component ``input_id``)."""
    for key, val in app.callback_map.items():
        if not key.lstrip(".").startswith(output_prefix):
            continue
        if input_id is None or any(input_id in str(i["id"]) for i in val["inputs"]):
            return val["callback"].__wrapped__
    raise KeyError(output_prefix)


def _dropdowns(page):
    from dash import dcc
    found = {}

    def walk(c):
        if isinstance(c, (list, tuple)):
            for x in c:
                walk(x)
        elif hasattr(c, "_prop_names"):
            if isinstance(c, dcc.Dropdown):
                found[c.id] = c
            walk(getattr(c, "children", None))
    walk(page)
    return found


FILTERS = {"fdr": 0.05, "include_noise": False}


def _find(tree, id_):
    """The component with ``id_`` in a Dash component tree, or None."""
    if isinstance(tree, (list, tuple)):
        for x in tree:
            hit = _find(x, id_)
            if hit is not None:
                return hit
    elif hasattr(tree, "_prop_names"):
        if getattr(tree, "id", None) == id_:
            return tree
        return _find(getattr(tree, "children", None), id_)
    return None



def _find_stat(tree, label):
    """The stat tile whose label is ``label``."""
    if isinstance(tree, (list, tuple)):
        for x in tree:
            hit = _find_stat(x, label)
            if hit is not None:
                return hit
    elif hasattr(tree, "_prop_names"):
        kids = getattr(tree, "children", None)
        if getattr(tree, "className", None) == "stat-tile" and getattr(kids[0], "children", None) == label:
            return tree
        return _find_stat(kids, label)
    return None

def test_all_pages_render(app):
    from explorer.app import PAGES
    route = _cb(app, "page.children")
    for path in PAGES:
        page, restored = route(path, "?group=group_1&term=kegg_module%3A%3AM00001&id=tx_g0f0", {})
        assert page is not None


def test_search_finds_terms_groups_and_features(app):
    b = app.bundle
    assert any(o["value"] == "term:kegg_module::M00001" for o in b.search("glycolysis"))
    assert any(o["value"] == "group:group_1" for o in b.search("group_1"))
    assert any(o["value"].startswith("feature:tx_g0f0") for o in b.search("tx_g0f0"))
    assert b.search("glyco module") == b.search("module glyco")  # token order does not matter


def test_group_detail_callbacks(app):
    b = app.bundle
    detail = _cb(app, "gr-summary.children")
    summary, tabs = detail("?group=group_1", FILTERS)
    assert tabs is not None
    assert b.groups.at["group_1", "composition"] in str(summary)          # features per data type
    hint, below = detail("", FILTERS)                                    # no Data Group open: a pointer
    assert "Pick a Data Group" in str(hint) and below is None
    # the Group Table: every Data Group with its features per data type, design response, and enriched Knowledge Groups
    table = _cb(app, "gr-table.children")
    full = str(table(False, FILTERS))
    assert all(f"n_{d}" in full for d in b.dtypes) and "n_dtypes" in full and "gr-table-grid" in full
    from explorer.pages import groups as groups_page
    rows = groups_page.group_table_rows(b, False, 0.05).set_index("group")
    assert rows.at["group_1", "n_enriched"] >= 1                         # the planted module is enriched there
    assert rows["response"].str.contains(" · ").any()
    spanning = b.groups.index[(b.groups["n_dtypes"] > 1) & ~b.groups["is_noise"]]
    single = b.groups.index[(b.groups["n_dtypes"] == 1) & ~b.groups["is_noise"]]
    assert len(spanning) and len(single)
    only = str(table(True, FILTERS))
    assert f"'{spanning[0]}'" in only and f"'{single[0]}'" not in only
    # the Data Group picker of Group Highlight follows the URL, with the opened Data Group among its options
    sync = _cb(app, "gr-pick.value")
    value, opts = sync("?group=group_1", "/groups")
    assert value == "group_1" and "group_1" in {o["value"] for o in opts}
    assert all(f"({b.groups.at[o['value'], 'composition']})" in o["label"] for o in opts)
    assert sync("", "/groups")[0] is None and sync("?group=nope", "/groups")[0] is None
    assert sync("?group=group_1", "/terms") == (no_update_sentinel(),) * 2
    assert _cb(app, "url.href", "gr-pick")("group_2", "?group=group_1", "/groups") == "/groups?group=group_2"
    comp = _cb(app, "gr-comp.figure")
    fig, style, note, table = comp("?group=group_1", "kegg_module", FILTERS, "light")
    assert style == {"height": f"{fig.layout.height}px"}                 # responsive graph: height via style
    assert "gr-knowledge-grid" in str(table) and "Enriched here" in str(table)
    # the planted module is enriched here (enrichment test): its own coloured trace, named in the note, listed first
    hit = [t for t in fig.data if t.name.startswith("enriched here")]
    assert len(hit) == 1 and list(hit[0].customdata[:, 3]) == ["kegg_module::M00001"]
    assert "Enrichment test: " in str(note) and "/terms?term=kegg_module%3A%3AM00001" in str(note)
    rows = table.children[1].children[1].rowData
    assert rows[0]["entity_id"] == "kegg_module::M00001" and rows[0]["enriched_here"] == "yes"
    assert all(r["enriched_here"] == "" for r in rows if r["entity_id"] == "kegg_module::M00099")
    fig2, _, none_note, _ = comp("?group=group_2", "kegg_module", FILTERS, "light")
    assert "No Knowledge Group of any annotation type is enriched in group_2" in str(none_note)
    assert fig2.layout.showlegend is False and {t.name for t in fig2.data} == {"not enriched here"}
    # the tab opens on the annotation type of a Knowledge Group enriched here
    assert "'value': 'kegg_module'" in str(tabs) or "value='kegg_module'" in str(tabs)
    held = b.term_groups_in("group_1").set_index("entity_id")
    m1 = held.loc["kegg_module::M00001"]                                 # planted: 12 here, 2 elsewhere
    assert m1["k"] == 12 and m1["K"] == 14 and m1["share"] == 12 / 14 and m1["elsewhere"]
    assert m1["ungrouped"] + 12 + sum(int(x.split("(")[1].rstrip(")")) for x in m1["elsewhere"].split(", ")) == 14
    within = _cb(app, "gr-within.children")
    assert within("?group=group_1", "dark") is not None
    # the enrichment leaderboard (landing view): Knowledge Groups whose grouped features are concentrated in one
    # Data Group, one row per distinct grouped feature set
    from explorer import term_tests as kt
    from explorer.pages import groups
    enr = groups.enrichment_board(b, 0.05)
    assert len(enr) and (enr["enrichment_padj"] < 0.05).all() and not enr["enrichment_set"].duplicated().any()
    assert enr.set_index("entity_id").at["kegg_module::M00001", "enrichment_group"] == "group_1"
    assert "kegg_module::M00099" not in set(enr["entity_id"])
    ranked = list(zip(enr["enrichment_p"], -enr["enrichment_share"]))
    assert ranked == sorted(ranked) and list(enr["rank"]) == list(range(1, len(enr) + 1))
    assert (groups.enrichment_board(b, 0.05, spanning=True)["enrichment_group"].map(b.groups["n_dtypes"]) > 1).all()
    board = _cb(app, "gr-leaderboard.children")(FILTERS, False, "light")
    text = str(board)
    assert "gr-enrichment-grid" in text and kt.ENRICHMENT_TEST in text and kt.COHERENCE_TEST not in text
    assert kt.EITHER in text and "/terms" in text                        # points to the other test's tab
    bars = _find(board, "gr-enrichment-fig").figure
    assert [t.name for t in bars.data[:2]] == ["grouped features in that Data Group", "in other Data Groups"]
    assert "group_1" in list(bars.data[0].y[0]) and np.allclose(bars.data[0].x + bars.data[1].x, 1)
    assert _cb(app, "url.href", "gr-enrichment-fig")({"points": [{"customdata": list(bars.data[0].customdata[0])}]}) \
        == f"/groups?group={bars.data[0].customdata[0][0]}"
    empty = str(_cb(app, "gr-leaderboard.children")({**FILTERS, "fdr": 0}, False, "light"))
    assert "No Knowledge Group has its grouped features concentrated" in empty
    net = _cb(app, "gr-net.figure")
    fig, assoc = _cb(app, "gr-profile.figure")("?group=group_1", "organism", None, FILTERS, "light")
    assert "set test (self-contained)" in str(assoc) and "display only" in fig.layout.yaxis.title.text
    assert "fry" not in str(assoc)                                      # the test's plain name, not limma's
    split, _ = _cb(app, "gr-profile.figure")("?group=group_1", "organism", "lineage", FILTERS, "light")
    assert len(split.data) > len(fig.data)                              # one line per lineage
    fig, summary = net(["term:kegg_module::M00001", "feature:tx_g0f0"], "group", [], True, FILTERS, "light")
    names = [t.name for t in fig.data]
    assert any(n and n.startswith("M00001") for n in names) and any(n and n.startswith("tx_g0f0") for n in names)
    assert summary is not None
    fig, summary = net([], "annotation", [], False, FILTERS, "dark")
    assert summary is None and len(fig.data) >= 1
    fig, _ = net([], "every", [], False, FILTERS, "light")            # every group gets its own trace
    assert {"group_1", "group_2", "group_3"} <= {t.name for t in fig.data}
    fig, _ = net([], "chosen", ["group_4"], False, FILTERS, "light")
    assert "group_4" in [t.name for t in fig.data] and "group_1" not in [t.name for t in fig.data]
    # Data Groups can be highlighted like Knowledge Groups and features: picked, or opened (from the URL)
    n2 = int((b.features.loc[b.network_nodes, "group"] == "group_2").sum())
    fig, summary = net(["open:group_2", "group:group_3", "feature:tx_g0f0"], "group", [], False, FILTERS, "light")
    names = [t.name for t in fig.data]
    assert f"group_2 ({n2:,})" in names and any(n.startswith("group_3 (") for n in names)
    assert "group_2" in str(summary) and not any(n.startswith("selected:") for n in names)
    from explorer.pages.groups import opened_highlights
    hl = _cb(app, "gr-highlight.value")
    picked = ["term:kegg_module::M00001"]

    def opened(search, current):
        value, opts = hl(search, None, current)
        if value is not no_update_sentinel():   # the dropdown drops a value missing from its options
            assert {v for v in value} <= {o["value"] for o in opts}
        return value
    assert opened("?group=group_1", picked) == picked + ["open:group_1"]                 # the user's stay
    assert opened("?group=group_2", picked + ["open:group_1"]) == picked + ["open:group_2"]   # replaces it
    assert opened("?group=group_2", picked + ["open:group_2"]) is no_update_sentinel()   # already there
    assert opened("?group=group_3", ["group:group_3", "open:group_1"]) == ["group:group_3"]   # picked already
    assert opened("", picked) is no_update_sentinel() and opened("?group=nope", picked) is no_update_sentinel()
    assert opened_highlights(b, [], "group_1") == ["open:group_1"]
    _, opts = hl("", None, ["open:group_1"])
    assert opts[0] == {"label": b.option_label("group:group_1"), "value": "open:group_1"}
    assert "group:group_1" not in {o["value"] for o in opts} and "group:group_2" in {o["value"] for o in opts}
    assert any(o["value"] == "group:group_2" for o in hl("", "group_2", [])[1])        # searchable by ID


def test_association_and_term_callbacks(app):
    b = app.bundle
    controls = _cb(app, "as-cmp.options")
    opts, value, help_text, *_, spanning_style = controls("feature", "organism", None, None, "")
    assert value == "omnibus" and any(o["value"] == "o1 vs o0" for o in opts)
    assert spanning_style == {"display": "none"}                         # sets only
    _, _, help_text, anntype_style, dtype_opts, dtype_value, spanning_style = controls("term", "organism", None,
                                                                                       None, "")
    assert dtype_value == "all" and {"all", "joint", "tx", "mx"} <= {o["value"] for o in dtype_opts}
    assert anntype_style == {} and "competitive set test" in str(help_text) and spanning_style == {}
    assert "camera" not in str(help_text)
    results = _cb(app, "as-plot.figure")
    fig, table, notes = results("feature", "organism", "o1 vs o0", False, None, "all", False, FILTERS, "light")
    assert len(fig.data) == 2 and "log2 FC" in fig.layout.xaxis.title.text
    fwd = b.association_table("feature", "organism", *b.resolve_pair("feature", "organism", "o1", "o0"))
    rev = b.association_table("feature", "organism", *b.resolve_pair("feature", "organism", "o0", "o1"))
    assert np.allclose(fwd.set_index("entity_id")["effect"], -rev.set_index("entity_id")["effect"])
    assert set(rev["contrast"]) == {"o0 vs o1"}
    fig_rev, _, _ = results("feature", "organism", "o1 vs o0", True, None, "all", False, FILTERS, "light")
    assert "o0 vs o1" in fig_rev.layout.xaxis.title.text
    fig, table, notes = results("feature", "organism", "omnibus", False, None, "tx", False, FILTERS, "dark")
    assert len(fig.data) == 1                                           # ranked F statistics
    fig, table, notes = results("group", "organism", "o1 vs o0", False, None, "joint", False, FILTERS, "light")
    hover = fig.data[-1].customdata[0][3]
    assert " tx" in hover and " mx" in hover and "tested" in hover       # features per data type in the hover
    assert "set test t (self-contained)" in str(table) and "one scope" in str(notes)           # explains the scope of each set
    assert "n_tx" in str(table) and "n_mx" in str(table)
    fig2, table2, _ = results("term", "organism", "o1 vs o0", False, "kegg_module", "all", False, FILTERS, "light")
    assert len(fig2.data) == 2 and "mean member log2 FC" in fig2.layout.xaxis.title.text
    assert "set test t (competitive)" in str(table2) and "M00001" in str(table2)
    all_groups = results("group", "organism", "o1 vs o0", False, None, "all", False, FILTERS, "light")[1]
    spanning_only = results("group", "organism", "o1 vs o0", False, None, "all", True, FILTERS, "light")[1]
    single = b.groups.index[(b.groups["n_dtypes"] == 1) & ~b.groups["is_noise"]][0]
    assert f"'{single}'" in str(all_groups) and f"'{single}'" not in str(spanning_only)
    _, _, notes = results("group", "organism", "omnibus", False, None, "joint", False, FILTERS, "light")
    assert "one-degree-of-freedom" in str(notes)                         # no set tests for F comparisons
    assert _cb(app, "as-flip-wrap.style")("organism", "o1 vs o0") == {}
    assert _cb(app, "as-flip-wrap.style")("organism", "omnibus") == {"display": "none"}
    body = _cb(app, "tm-body.children")
    text = str(body("?term=kegg_module%3A%3AM00001", FILTERS))
    assert "Use this Knowledge Group as bait" in text and "/discovery?bait=term%3Akegg_module%3A%3AM00001" in text
    assert b.terms.at["kegg_module::M00001", "composition"] in text
    assert "Pick a Knowledge Group" in str(body("", FILTERS))              # none open: a pointer
    # the Group Table: every Knowledge Group, one annotation type, or those shared across data types
    kg_table = _cb(app, "tm-table.children")
    everything = str(kg_table(None, False, FILTERS))
    assert "tm-table-grid" in everything and f"{len(b.terms):,} Knowledge Groups" in everything
    assert "'annotation'" in everything                                   # every type: a type column
    shared = str(kg_table("__shared__", False, FILTERS))
    assert f"{int((b.terms['n_dtypes'] > 1).sum()):,} Knowledge Groups shared across data types" in shared
    browse_all, browse_spanning = str(kg_table("kegg_module", False, FILTERS)), str(kg_table("kegg_module", True, FILTERS))
    km = b.terms[b.terms["ann_type"] == "kegg_module"]
    one_type = km.index[km["n_dtypes"] == 1]
    assert len(one_type) and f"'{one_type[0]}'" in browse_all and f"'{one_type[0]}'" not in browse_spanning
    assert all(f"n_{d}" in browse_all for d in b.dtypes)
    fig, table = _cb(app, "tm-profile.figure")("?term=kegg_module%3A%3AM00001", "organism", None, "light")
    assert "set test (competitive)" in str(table) and "self-contained" not in str(table)
    assert "camera" not in str(table) and "display only" in fig.layout.yaxis.title.text
    # the term page reports its coherence test, and the enrichment test (Data Groups tab) in one line
    from explorer import term_tests as kt
    text = str(body("?term=kegg_module%3A%3AM00001", FILTERS))
    assert kt.COHERENCE_TEST in text and kt.ENRICHMENT_TEST not in text and "Data Groups holding them" in text
    assert "Co-varies more than random features" in text and "coherence p " in text
    assert "Enrichment test" in text and "enriched in " in text and "/groups?group=group_1" in text
    rnd = str(body("?term=kegg_module%3A%3AM00099", FILTERS))
    assert "not concentrated in one Data Group" in rnd and "Not more than random features" in rnd
    coherence = _cb(app, "tm-coherence.figure")("?term=kegg_module%3A%3AM00001", FILTERS, "light")
    assert [t.name for t in coherence.data][1:] == ["co-varies more than random features"]
    assert list(coherence.data[1].y) == ["M00001"]                     # one row: this Knowledge Group
    fig, note = _cb(app, "tm-groups.figure")("?term=kegg_module%3A%3AM00001", FILTERS, "light")
    hit = [t for t in fig.data if t.name.startswith("enriched")]
    assert len(hit) == 1 and list(hit[0].y) == ["group_1"] and "Coloured: group_1" in note
    fig, note = _cb(app, "tm-groups.figure")("?term=kegg_module%3A%3AM00099", FILTERS, "light")
    assert not fig.layout.showlegend and "Coloured" not in note
    browse = str(kg_table("kegg_module", False, FILTERS))
    assert "enriched_in" in browse and "n_groups" not in browse and "enrichment_padj" not in browse


def test_experimental_design_header_warns_only_on_fit_problems(app, monkeypatch):
    """The Experimental Design Significance tab states the model formula; it warns about the within-block correlation and the
    prior df only when they look wrong, and no longer lists each data type's model."""
    from explorer import data as dm
    from explorer.pages import associations
    b = app.bundle
    page = str(_cb(app, "page.children")("/associations", "", {})[0])
    assert "Feature and Group Associations with Metadata" in page
    head = str(associations._model_header(b))
    assert b.design["formula"] in head and "limma-trend" not in head and "prior df" not in head
    assert b.model_warnings() == []                                       # a sound fit: nothing to say
    sound = {"method": "limma-trend", "block": "culture", "n_blocks": 6, "block_correlation": 0.3,
             "df_prior": 4.0, "df_prior_infinite": False}
    cases = {"none": ({"block_correlation": None}, "could not be estimated"),
             "neg": ({"block_correlation": -0.1}, "no more alike"),
             "high": ({"block_correlation": dm.RHO_HIGH}, "near copies"),
             "small": ({"df_prior": 0.5}, "almost nothing is borrowed"),
             "inf": ({"df_prior": None, "df_prior_infinite": True}, "prior df is infinite")}
    monkeypatch.setattr(b, "models", {ds: {**sound, **change} for ds, (change, _) in cases.items()})
    warnings = b.model_warnings()
    assert len(warnings) == len(cases) and all(w.startswith(f"{ds}: ") and text in w
                                                for w, (ds, (_, text)) in zip(warnings, cases.items()))
    assert "near copies" in str(associations._model_header(b))
    monkeypatch.setattr(b, "models", {"tx": {**sound, "block": None}})
    assert b.model_warnings() == []                                       # no block: no correlation to check
    # the effect note says what the effect is; how a comparison is replicated is not repeated per comparison
    notes = b.comparison_notes("organism", "o1 vs o0")
    assert notes and notes[0].startswith("Effect = ") and not any("replicated by" in n for n in notes)

def test_discovery_and_methods(app):
    b = app.bundle
    body = _cb(app, "dc-body.children")
    text = str(body("term:kegg_module::M00001", "not_term", "all", False, "light"))
    assert "Member recovery (AUROC)" in text and "dc-grid" in text
    assert "Knowledge Group member" in str(body("term:kegg_module::M00001", "all", "all", False, "light"))
    # the only unannotated features are tx_extra1..4 (integrated, not grouped)
    unannotated = str(body("term:kegg_module::M00001", "unannotated", "all", False, "light"))
    rows = lambda f: f"'feature_id': '{f}'"   # noqa: E731  (a row of the grid; names appear in other columns)
    assert rows("tx_extra1") in unannotated and rows("tx_extra0") not in unannotated
    assert rows("tx_g0f0") not in unannotated
    assert "dc-grid" in str(body("feature:tx_g0f0", "all", "tx", True, "dark"))
    assert "Search for a Knowledge Group" in str(body(None, "unannotated", "all", False, "light"))
    # correlations read "rho" (not "r", which could be taken for R²); rows the plot already draws (the top
    # candidates) cannot be added to it: their "add to plot" boxes are greyed out
    shown = body("term:kegg_module::M00001", "all", "all", False, "light")
    grid = _find(shown, {"type": "nav-grid", "id": "dc-grid"})
    assert {"field": "r", "headerName": "rho"}.items() <= next(c for c in grid.columnDefs if c["field"] == "r").items()
    assert "addable" in grid.dashGridOptions["rowSelection"]["isRowSelectable"]["function"]
    addable = [r["addable"] for r in grid.rowData]
    n_top = min(len(addable), 5)
    assert addable[:n_top] == [False] * n_top and all(addable[n_top:])
    assert "Typical member rho" in str(shown) and "|rho|" in str(body("term:kegg_module::M00001", "all", "all",
                                                                      True, "light"))
    # a data-driven group as the bait: its members are excluded unless every feature is shown
    text = str(body("group:group_1", "not_term", "all", False, "light"))
    assert "Member recovery (AUROC)" in text and "/groups?group=group_1" in text and "Data Group member" not in text
    assert "Data Group member" in str(body("group:group_1", "all", "all", False, "light"))
    summary, _ = _cb(app, "gr-summary.children")("?group=group_1", FILTERS)
    assert "Use this Data Group as bait" in str(summary) and "/discovery?bait=group%3Agroup_1" in str(summary)
    # the bait a button sends wins: the tab's controls follow the URL, not a remembered earlier edit
    from explorer import components as ui
    from explorer.pages import discovery
    page = discovery.layout(b, {"bait": "group:group_1"})
    assert "Find co-varying features using a feature or group as bait" in str(page)
    ui.persist_tree(page)
    controls = {}

    def walk(c):
        if isinstance(c, (list, tuple)):
            for x in c:
                walk(x)
        elif hasattr(c, "_prop_names"):
            if isinstance(getattr(c, "id", None), str):
                controls[c.id] = c
            walk(getattr(c, "children", None))
    walk(page)
    assert controls["dc-bait"].value == "group:group_1" and not getattr(controls["dc-bait"], "persistence", None)
    assert controls["dc-spanning"].persistence                            # not in the URL: still remembered
    bait, ranking, yard = b.bait_ranking("term:kegg_module::M00001")
    assert len(ranking) == len(b.z) and yard["auroc"] > 0.8               # a coherent term: members co-vary
    top = ranking[~ranking["feature_id"].isin(bait.members)].head(10)["feature_id"]
    assert top.map(b.features["group"]).eq("group_1").mean() > 0.5       # its neighbours share its profile
    from explorer import theme as th
    profiles = _cb(app, "dc-profiles.figure")
    fig, style = profiles("term:kegg_module::M00001", "all", "all", False, "organism", None, "light")
    assert fig.data and "bait" in fig.data[0].name and len(fig.data) == 6           # bait + top 5
    assert style == {"height": f"{fig.layout.height}px"}                            # the graph follows the figure
    # rows ticked "add to plot" in the table join the plot in grey, labelled at their line's end; a top-5
    # candidate ticked again is not drawn twice
    picked = ranking.iloc[[40, 41]]["feature_id"].tolist()
    top5 = [t.name for t in fig.data[1:]]
    fig, _ = profiles("term:kegg_module::M00001", "all", "all", False, "organism",
                      [{"feature_id": f} for f in picked] + [{"feature_id": picked[0]}], "light")
    grey = [t for t in fig.data if t.line.color == th.chrome("light")["muted"]]
    assert len(fig.data) == 8 and len(grey) == 2 and [t.name for t in fig.data[1:6]] == top5
    assert all(t.showlegend is False for t in grey)                                 # labelled at the line end
    assert sorted(a.text for a in fig.layout.annotations) == sorted(picked)       # each grey line labelled
    assert "add to plot" in str(body("term:kegg_module::M00001", "all", "all", False, "light"))
    from explorer.pages import methods
    text = str(methods.layout(app.bundle, {}))
    assert "pairwise" in text and "fry" in text and "camera" in text and "VST" not in text
    assert "| Depends on the grouping | No | Yes |" in text and "Westfall" in text
    assert "One BH across all annotation types" in text and "Knowledge-to-Data Comparison" not in text
    assert "Knowledge Groups tab: the coherence leaderboard" in text and "Data Groups tab: the enrichment" in text
    assert "block: [organism]" in text                                    # lineage dropped as nested, with advice


def test_features_tab_overview_panel_and_scoped_term_search(app):
    b = app.bundle
    detail = _cb(app, "ft-detail-row.style")
    style, empty, head, ann = detail("?id=tx_g0f0")
    assert style == {} and empty == {"display": "none"} and head is not None
    # the picker shows the feature the URL opens, with its option (the dropdown drops a value its options lack)
    picker = _cb(app, "ft-pick.value")
    value, opts = picker("?id=tx_g0f0", None, None, "/feature")
    assert value == "tx_g0f0" and "tx_g0f0" in {o["value"] for o in opts}
    assert picker("", None, "tx_g0f0", "/feature")[0] is None
    assert picker("?id=nope", None, None, "/feature")[0] is None
    assert picker("?id=tx_g0f0", None, None, "/terms") == (no_update_sentinel(),) * 2
    assert "Use this feature as bait" in str(head) and "/discovery?bait=feature%3Atx_g0f0" in str(head)
    style, empty, *_ = detail("")
    assert style == {"display": "none"} and empty == {}                  # "pick a feature" instead
    fig, assoc = _cb(app, "ft-profile.figure")("?id=tx_g0f0", "organism", None, "log", "light")
    assert fig is not None and "o1 vs o0" in str(assoc)
    _, _, head, *_ = detail("?id=mx_014_hilic_pos")
    assert "Same compound as" in str(head) and "mx_013_hilic_pos" in str(head)
    _, _, head, *_ = detail("?id=mx_008_hilic_pos")
    assert "mx_009_hilic_pos" in str(head) and "m/z" in str(head)
    assert _cb(app, "ft-detection.children")("?id=mx_008_hilic_pos", "light") is not None
    assert _cb(app, "ft-detection.children")("?id=tx_g0f0", "light") is None   # always detected
    # integrated but not selected for grouping (no group): the feature view still works on both scales
    style, _, head, *_ = detail("?id=tx_extra0")
    assert style == {} and head is not None
    for scale in ("log", "z"):
        fig, assoc = _cb(app, "ft-profile.figure")("?id=tx_extra0", "organism", None, scale, "light")
        assert len(fig.data) and "o1 vs o0" in str(assoc)
    route = _cb(app, "page.children")
    from explorer.app import PAGES
    for path in PAGES:
        assert route(path, "?id=tx_extra0", {})[0] is not None
    # annotation types at a glance: on the Knowledge Groups tab, each type naming the data types that carry it
    panel = str(_cb(app, "tm-anntype-panel.children")({"rowId": "kegg_module"}, FILTERS, "light"))
    assert "where its features fall" in panel and "enriched_in" in panel and "n_groups_random" not in panel
    types = str(_cb(app, "tm-anntypes.children")(FILTERS))
    assert "Knowledge Groups shared across data types" in types and "agreement" not in types.lower()
    assert "'scope': 'Transcripts (tx); Metabolites (mx)'" in types and "'scope': 'shared" not in types
    assert _cb(app, "url.href", "tm-anntype-groups")({"points": [{"y": "group_1"}]}) == "/groups?group=group_1"
    # term search limited to the browsed annotation type
    hits = b.search("glycolysis", kinds=["term"], ann_type="kegg_pathway")
    assert hits and all(h["value"].startswith("term:kegg_pathway::") for h in hits)
    # the Group Highlight picker searches every Knowledge Group
    picker = _cb(app, "tm-pick.value")
    _, opts = picker("", "glyco", None, "/terms")
    assert any(o["value"] == "kegg_module::M00001" for o in opts)
    _, opts = picker("", None, None, "/terms")
    assert opts                                                         # opens with a list
    # a Knowledge Group opened by the URL (e.g. a leaderboard dot) shows in the picker, with its option
    from urllib.parse import urlencode
    term = b.terms.index[0]
    value, opts = picker("?" + urlencode({"term": term}), None, None, "/terms")
    assert value == term and term in {o["value"] for o in opts}
    assert picker("?tab=coherence", None, term, "/terms")[0] is None
    assert picker("?term=x", None, None, "/groups") == (no_update_sentinel(),) * 2


def test_overview_counts_raw_features_and_terms_leaderboard(app):
    from explorer import term_tests as kt
    from explorer.pages import overview, terms
    from tests.explorer_fixtures import RAW_EXTRA
    b = app.bundle
    page = str(overview.layout(b, {}))
    # the Knowledge Groups card: distinct Knowledge Groups with at least one feature, no subtext
    assert overview.n_knowledge_groups(b) == b.terms.index[b.terms["n_features"] > 0].nunique() == len(b.terms)
    card = _find_stat(overview.layout(b, {}), "Knowledge Groups")
    assert f"{len(b.terms):,}" in str(card) and "stat-note" not in str(card) and "set test" not in page
    types = str(_find_stat(overview.layout(b, {}), "Annotation types"))       # two lines, not one with a comma
    assert "Div('2 across data types'), Div('3 within one data type')" in types
    assert "/terms?tab=coherence" in page and "/groups?tab=enrichment" in page   # question 5: the leaderboards
    assert "ov-types" not in page                                           # the table moved to Knowledge Groups
    for d in ("tx", "mx"):          # each data type's card: integrated features, then raw features (share kept)
        n = int((b.features["dtype"] == d).sum())
        assert f"{n + RAW_EXTRA[d]:,} in raw data ({n / (n + RAW_EXTRA[d]):.0%})" in page
    # question 5 is answered on two tabs, one test each
    assert "Knowledge Groups (coherence test)" in page and "Data Groups (enrichment test)" in page
    assert "/comparison" not in page
    # the annotation types sit in the Group Table; the opened Knowledge Group and the leaderboard have their own
    # subtabs
    page = _cb(app, "page.children")("/terms", "", {})[0]
    table_tab = str(_find(page, "tm-subtabs").children[0])
    assert "tm-anntypes" in table_tab and "tm-table" in table_tab and "tm-leaderboard" not in table_tab
    assert "tm-anntypes" not in str(_cb(app, "tm-body.children")("?term=kegg_module%3A%3AM00001", FILTERS))
    # the coherence leaderboard: Knowledge Groups whose features co-vary more than random features, one row per
    # feature set
    board = terms.leaderboard(b, 0.05)
    scored = kt.distinct_sets(kt.scored_terms(b, 0.05))
    assert len(board) == int(scored["covaries"].sum()) > 0 and (board["coherence_padj"] < 0.05).all()
    assert "kegg_module::M00001" in set(board["entity_id"])                                     # planted
    assert "kegg_module::M00099" not in set(board["entity_id"])                                 # spread at random
    assert not board["member_set"].duplicated().any()
    ranked = list(zip(board["coherence_p"], -board["coherence"]))
    assert ranked == sorted(ranked) and list(board["rank"]) == list(range(1, len(board) + 1))
    landing = _cb(app, "tm-leaderboard.children")(FILTERS, False, "light")
    card = str(landing)
    assert "tm-leaderboard-grid" in card and "co-vary more than random features" in card
    assert kt.COHERENCE_TEST in card and kt.ENRICHMENT_TEST not in card and "tm-enrichment-grid" not in card
    assert kt.EITHER in card and "/groups" in card                     # points to the other test's tab
    ranges = _find(landing, "tm-ranges").figure                         # the leaderboard's chart
    assert "kegg_module::M00001" in str(ranges.data)
    assert _cb(app, "url.href", "tm-ranges")({"points": [{"customdata": ["kegg_module::M00001"]}]}) \
        == "/terms?term=kegg_module%3A%3AM00001"
    types = _find(landing, "tm-types").figure                           # shares by type and size
    assert len(types.data) and not types.layout.shapes
    assert _cb(app, "tm-browse.value")({"points": [{"customdata": [1, 5, "kegg_module", 5]}]}) == "kegg_module"
    summary = kt.type_summary(b, 0.05)
    assert summary.set_index("ann_type").at["kegg_module", "n_covary"] >= 1
    assert kt.type_summary(b, 0).set_index("ann_type").at["kegg_module", "n_covary"] == 0   # sidebar FDR
    spanning = terms.leaderboard(b, 0.05, spanning=True)
    assert (spanning["entity_id"].map(b.terms["n_dtypes"]) > 1).all()
    empty = str(_cb(app, "tm-leaderboard.children")({**FILTERS, "fdr": 0}, False, "light"))
    assert "No Knowledge Group co-varies more than random features" in empty
    types = terms.annotation_types(b, 0.05).set_index("ann_type")
    assert types.at["kegg_module", "n_enriched"] >= 1
    assert types.at["kegg_module", "scope"] == "Transcripts (tx); Metabolites (mx)"
    assert types.at["metacyc_pathway", "scope"] == "Transcripts (tx)"


def test_covariation_shares_count_distinct_sets_by_size(app, monkeypatch):
    """Terms with identical scored features count once; the shares are split by term size, one panel each."""
    import pandas as pd

    from explorer import term_tests as kt
    from explorer.pages import terms as terms_page
    from tools.explorer_bundle import covariation as cov
    b = app.bundle
    before = kt.type_summary(b, 0.05).set_index("ann_type").loc["kegg_module"]
    twin = b.terms.loc[["kegg_module::M00001"]].rename(index={"kegg_module::M00001": "kegg_module::M00001x"})
    terms = pd.concat([b.terms, twin])
    terms.loc[["kegg_module::M00001", "kegg_module::M00001x"], "n_same_members"] = 2
    monkeypatch.setattr(b, "terms", terms)
    after = kt.type_summary(b, 0.05).set_index("ann_type").loc["kegg_module"]
    assert after["n_terms"] == before["n_terms"] + 1 and after["n_sets"] == before["n_sets"]
    assert after["n_covary"] == before["n_covary"]
    bands = kt.band_summary(b, 0.05)
    km = bands[bands["ann_type"] == "kegg_module"]
    assert list(km["band"]) == [band for band, _, _ in cov.SIZE_BANDS]
    assert km["n_sets"].sum() == after["n_sets"] and km["n_terms"].sum() == after["n_terms"]
    assert km.loc[km["n_sets"] < kt.MIN_BAND_SETS, "share"].isna().all()
    landing = _cb(app, "tm-leaderboard.children")(FILTERS, False, "light")
    fig = _find(landing, "tm-types").figure
    assert {"xaxis", "xaxis2", "xaxis3"} <= set(fig.layout.to_plotly_json())     # one panel per size band
    assert any(tr.type == "scatter" and "1 set, too few" in str(tr.text) for tr in fig.data)   # no bar
    assert all(cd[2] == "kegg_module" for tr in fig.data for cd in tr.customdata)      # click opens the type
    ranges = _find(landing, "tm-ranges").figure
    assert "distinct feature sets" in str(landing)
    labels = {str(y) for tr in ranges.data for y in tr.y}                         # range bar and dot share a label
    assert sum("M00001" in y for y in labels) == 1 and any("+1 with the same features" in y for y in labels)
    ov = terms_page.annotation_types(b, 0.05).set_index("ann_type").loc["kegg_module"]
    assert ov["n_scored"] == after["n_terms"] and ov["n_sets"] == after["n_sets"]


def test_profile_plot_keeps_ticks_title_and_legend_apart():
    """Long level names are turned 45 degrees and the legend sits below the axis title, in its own room: the
    figure grows by what sits below the plot area, which keeps its height."""
    import pandas as pd

    from explorer import figures as fg
    levels = [f"pH7.2-Light-{h}h" for h in range(10, 120, 10)]
    samples = pd.DataFrame({"group": levels * 2}, index=[f"s{i}" for i in range(22)])
    prof = pd.DataFrame(np.random.default_rng(0).normal(size=(6, 22)), columns=samples.index,
                        index=["bait"] + [f"candidate {i}" for i in range(5)])
    fig = fg.bait_profiles(prof, samples, "group", levels, "light", height=280)
    m = fig.layout.margin
    tick_h = int(max(map(len, levels)) * fg.TICK_CHAR_PX * 0.71) + 14
    assert fig.layout.xaxis.tickangle == -45 and m.b >= tick_h + 26 + fg.LEGEND_ROW_PX * 6
    assert fig.layout.height == 280 + m.t + m.b                                    # the plot area keeps 280 px
    assert fig.layout.legend.yref == "container" and fig.layout.legend.y == 0 and fig.layout.legend.orientation == "v"
    short = fg.bait_profiles(prof, samples.assign(group=["a", "b"] * 11), "group", ["a", "b"], "light", height=280)
    assert short.layout.xaxis.tickangle == 0 and short.layout.margin.b < m.b         # short names stay level


def test_feature_scale_shares_the_profile_controls_row(app):
    """The Scale dropdown is in the same row as Metadata variable and Split by, so all three line up."""
    from explorer.pages import feature
    page = feature.layout(app.bundle, {"id": "tx_g0f0"})
    rows = []

    def walk(c):
        if isinstance(c, (list, tuple)):
            for x in c:
                walk(x)
        elif hasattr(c, "_prop_names"):
            if getattr(c, "className", None) == "controls":
                rows.append(c)
            walk(getattr(c, "children", None))
    walk(page)
    row = next(r for r in rows if "ft-var" in str(r))
    ids = [ctl.children[1].id for ctl in row.children]
    assert ids == ["ft-var", "ft-split", "ft-scale"]


def test_tabs_split_their_views_into_subtabs(app, lf_app):
    """Data Groups, Knowledge Groups, Features, and Latent Factors show their views as subtabs under the title; the
    subtab follows what the URL opens, and ``tab=`` opens one by name."""
    route = _cb(app, "page.children")
    expected = {"/groups": ("gr-subtabs", ["Groups Visualization", "Group Table", "Group Highlight",
                                           "Enrichment Leaderboard"]),
                "/terms": ("tm-subtabs", ["Group Table", "Group Highlight", "Coherence Leaderboard"]),
                "/feature": ("ft-subtabs", ["Feature List", "Feature Highlight"])}
    for path, (tabs_id, labels) in expected.items():
        tabs = _find(route(path, "", {})[0], tabs_id)
        assert [t.label for t in tabs.children] == labels and tabs.persistence    # remembered for the session
    lf_tabs = _find(_cb(lf_app, "page.children")("/factors", "", {})[0], "lf-subtabs")
    assert [t.label for t in lf_tabs.children] == ["Overview", "Factor Highlight"] and lf_tabs.active_tab == "overview"
    # what a page opens with: the item the URL names, a named subtab, or the default
    assert _find(route("/groups", "?tab=enrichment", {})[0], "gr-subtabs").active_tab == "enrichment"
    assert _find(route("/groups", "?group=group_1", {})[0], "gr-subtabs").active_tab == "highlight"
    assert _find(route("/groups", "", {})[0], "gr-subtabs").active_tab == "viz"
    assert _find(route("/groups", "?tab=table", {})[0], "gr-subtabs").active_tab == "table"
    assert _find(route("/terms", "?term=kegg_module%3A%3AM00001", {})[0], "tm-subtabs").active_tab == "highlight"
    assert _find(route("/terms", "", {})[0], "tm-subtabs").active_tab == "table"
    assert _find(route("/terms", "?tab=coherence", {})[0], "tm-subtabs").active_tab == "coherence"
    assert _find(route("/terms", "?browse=kegg_module", {})[0], "tm-subtabs").active_tab == "table"
    assert _find(route("/feature", "", {})[0], "ft-subtabs").active_tab == "list"
    assert _find(route("/feature", "?id=tx_g0f0", {})[0], "ft-subtabs").active_tab == "highlight"
    assert _find(_cb(lf_app, "page.children")("/factors", "?factor=LF2", {})[0], "lf-subtabs").active_tab == \
        "highlight"
    # and while it is open: a click that opens an item moves to the subtab that shows it
    gr, tm = _cb(app, "gr-subtabs.active_tab"), _cb(app, "tm-subtabs.active_tab")
    ft, lf = _cb(app, "ft-subtabs.active_tab"), _cb(lf_app, "lf-subtabs.active_tab")
    assert gr("?group=group_2", "/groups") == "highlight" and gr("", "/groups") is no_update_sentinel()
    assert gr("?group=group_2", "/terms") is no_update_sentinel()                 # another page's URL
    assert tm("?term=kegg_module%3A%3AM00001", None, "/terms") == "highlight" and tm("", None, "/terms") is \
        no_update_sentinel()
    assert tm("?browse=kegg_module", None, "/terms") == "table"
    assert ft("?id=tx_g0f0", "/feature") == "highlight" and ft("", "/feature") == "list"
    assert lf("?factor=LF3", "/factors") == "highlight" and lf("", "/factors") is no_update_sentinel()
    # each leaderboard has its own "spanning data types" switch
    assert any("gr-lb-spanning" in str(i["id"]) for i in app.callback_map[next(
        k for k in app.callback_map if k.startswith("gr-leaderboard"))]["inputs"])
    assert any("tm-lb-spanning" in str(i["id"]) for i in app.callback_map[next(
        k for k in app.callback_map if k.startswith("tm-leaderboard"))]["inputs"])


def test_top_bar_and_sidebar(app):
    """No product name in the top bar (the run's identity stays); the design sits under its own "Experiment"
    heading in the sidebar."""
    shell = str(app.layout)
    assert "Integration Explorer" not in shell and app.bundle.title in shell
    assert "children='This run'" in shell and "children='Experiment'" in shell
    assert shell.index("children='Experiment'") < shell.index("children='Design'")

def test_long_labels_wrap_in_hover():
    from explorer.figures import wrap_label
    text = "word " * 60
    assert all(len(line) <= 100 for line in wrap_label(text).split("<br>"))
    assert wrap_label(text).replace("<br>", " ").split() == text.split()


def test_discovery_bait_options_and_url(app):
    b = app.bundle
    opts, value, placeholder = _cb(app, "dc-bait.options")("kegg_module", None, False, None)
    assert opts and all(o["value"].startswith("term:kegg_module::") for o in opts)
    assert len(opts) == int((b.terms["ann_type"] == "kegg_module").sum())    # the full list, not a search
    t = b.terms.loc[opts[0]["value"][5:]]
    assert opts[0]["label"].endswith(f"({t['composition']})")              # features per data type
    spanning, _, _ = _cb(app, "dc-bait.options")("kegg_module", None, True, None)
    km = b.terms[b.terms["ann_type"] == "kegg_module"]
    assert len(spanning) == int((km["n_dtypes"] > 1).sum()) < len(opts)
    opts, _, _ = _cb(app, "dc-bait.options")(None, "tx_g0f0", False, None)
    assert any(o["value"] == "feature:tx_g0f0" for o in opts)
    groups, _, _ = _cb(app, "dc-bait.options")(None, None, True, None)
    gvals = [o["value"][6:] for o in groups if o["value"].startswith("group:")]
    assert gvals and all(b.groups.at[g, "n_dtypes"] > 1 for g in gvals)
    assert any(o["value"].startswith("feature:") for o in groups)       # features are never filtered out
    keep = _cb(app, "url.search", "dc-bait")
    assert keep(None, "feature:tx_g0f0", "all", "all", True, "group", "/discovery") == \
        "?bait=feature%3Atx_g0f0&show=all&abs=1"                       # "Plot by" starts at group: not in the URL
    assert keep(None, "feature:tx_g0f0", "all", "all", True, "organism", "/discovery").endswith("&var=organism")
    route = _cb(app, "page.children")
    dd = _dropdowns(route("/discovery", "?bait=term%3Akegg_module%3A%3AM00001&show=all", {})[0])
    assert dd["dc-bait"].value == "term:kegg_module::M00001" and dd["dc-type"].value == "kegg_module"
    assert dd["dc-show"].value == "all" and dd["dc-var"].value == "group"


def test_tabs_remember_state_and_dropdowns_start_with_a_list(app):
    from dash import dcc
    b = app.bundle
    route = _cb(app, "page.children")
    # opening a tab without a query restores its last query
    page, restored = route("/groups", "", {"/groups": "?group=group_3"})
    assert restored == "?group=group_3"
    page, restored = route("/groups", "?group=group_2", {"/groups": "?group=group_3"})
    assert restored is no_update_sentinel()
    # every control on the page is persisted, except the global search
    found = []

    def walk(c):
        if isinstance(c, (list, tuple)):
            for x in c:
                walk(x)
        elif hasattr(c, "_prop_names"):
            if isinstance(c, dcc.Dropdown):
                found.append(c)
            walk(getattr(c, "children", None))
    walk(page)
    assert found and all(d.persistence for d in found)
    # arriving with a group leaves the colour and the highlights as the user set them (a callback adds the group to
    # the highlights): the layout's values never depend on the URL, so the session's remembered values return
    color = next(d for d in found if d.id == "gr-color")
    chosen = next(d for d in found if d.id == "gr-color-groups")
    highlight = next(d for d in found if d.id == "gr-highlight")
    assert color.value == "dtype" and chosen.value == [] and highlight.value == []   # colour by data type first
    # search dropdowns open with a browsable list and readable labels for remembered values
    opts = b.default_options(["term", "feature"])
    assert len(opts) > 5 and opts[0]["value"].startswith("term:")
    labelled = b.with_current([], ["term:kegg_module::M00001", "feature:tx_g0f0"])
    assert "M00001" in labelled[0]["label"] and "::" not in labelled[0]["label"].split(" · ", 1)[0]
    assert len(b.default_options(["term"], ann_type="kegg_module", limit=10_000, strip_kind=True)) == \
        int((b.terms["ann_type"] == "kegg_module").sum())


def no_update_sentinel():
    from dash import no_update
    return no_update


# ---- shared latent factors ----------------------------------------------------------------------
CMP = "lineage||L2 vs L1"


def test_pages_are_registered_consistently():
    from explorer.app import NAV_ORDER, PAGE_ID_PREFIX, PAGES
    assert set(PAGES) == set(PAGE_ID_PREFIX) == set(NAV_ORDER)
    assert PAGES["/factors"][0] == "Latent Factors" and PAGE_ID_PREFIX["/factors"] == "lf-"
    assert "/coupling" not in PAGES and NAV_ORDER.index("/discovery") > NAV_ORDER.index("/terms")
    assert "/comparison" not in PAGES      # question 5 is answered on the Knowledge Groups and Data Groups tabs
    assert NAV_ORDER == ["/", "/associations", "/feature", "/groups", "/terms", "/factors", "/discovery", "/methods"]
    assert PAGES["/associations"][0] == "Experimental Design Significance"
    assert PAGES["/discovery"][0] == "Discover Relationships"


def test_runs_without_the_analyses_explain_why(app):
    b = app.bundle
    assert not b.factors_available
    route = _cb(app, "page.children")
    text = str(route("/factors", "", {})[0])
    assert "not fitted" in text and "latent_factors" in text
    assert not any(k.startswith("lf-") for k in app.callback_map)
    assert _cb(app, "ft-factors.children")("?id=tx_g0f0") is None
    entities = _dropdowns(route("/associations", "?entity=factor", {})[0])["as-entity"]
    assert entities.value == "feature" and "factor" not in {o["value"] for o in entities.options}
    from explorer.pages import methods
    text = str(methods.layout(b, {}))
    assert "Not fitted for this run" in text


def test_all_pages_render_with_latent_factors(lf_app):
    from explorer.app import PAGES
    route = _cb(lf_app, "page.children")
    for path in PAGES:
        assert route(path, "?factor=LF2&id=tx_g0f0", {})[0] is not None


def test_latent_factor_page(lf_app):
    b = lf_app.bundle
    names = b.factor_names
    assert b.factors_available and names[0] == "LF1" and len(names) >= 2
    w = b.factor_weights_for("LF1", "tx", top=5)
    assert list(w["rank"]) == [1, 2, 3, 4, 5] and w["weight"].abs().is_monotonic_decreasing
    page = _cb(lf_app, "page.children")("/factors", "?factor=LF2", {})[0]
    dd = _dropdowns(page)
    assert dd["lf-factor"].value == "LF2" and all(d.persistence for d in dd.values())
    fig = _cb(lf_app, "lf-r2.figure")("light")
    assert fig.data[0].type == "heatmap" and fig.data[0].z.shape == (len(names), 2)
    heat_click = _cb(lf_app, "url.href", "lf-r2")
    # what Dash sends for a heatmap click: the cell's labels, no customdata
    assert heat_click({"points": [{"x": "Metabolites<br>(mx)", "y": "LF3 · mx-specific", "z": 4.9}]}) == \
        "/factors?factor=LF3"
    assert heat_click({"points": [{"y": "nope · shared"}]}) is no_update_sentinel() and \
        heat_click(None) is no_update_sentinel()
    sync = _cb(lf_app, "lf-factor.value")
    assert sync("?factor=LF3", "/factors") == "LF3" and sync("?factor=nope", "/factors") == "LF1"
    head, scores, design, assoc, weights = _cb(lf_app, "lf-head.children")("?factor=LF1", "lineage", FILTERS,
                                                                           "dark")
    assert len(scores.data) == 2 and "LF1 score" in scores.layout.yaxis.title.text
    assert {"design (all model terms)", "lineage", "block"} == set(design.data[0].y)
    assert "GLS t" in str(assoc) and "organism" in str(assoc)
    # the fit in a note: factors kept, samples, input features of each data type, and variance explained
    text = str(page)
    tr = b.latent["training"]
    assert f"MOFA+ kept {tr['n_factors']} factors" in text and f"fitted to {tr['n_samples']} samples" in text
    assert "Input features: " in text and "All factors together explain " in text and "/methods" in text
    assert "Best of" not in text and "mofapy2" not in text and "GLS on" not in text
    assert "lf-w-tx" in str(weights) and "lf-w-mx" in str(weights)
    assert "lf-sets" not in str(page) and "load on" not in str(page)


def test_associations_of_latent_factors(lf_app):
    page = _cb(lf_app, "page.children")("/associations", "?entity=factor", {})[0]
    assert _dropdowns(page)["as-entity"].value == "factor"
    controls = _cb(lf_app, "as-cmp.options")
    opts, value, help_text, anntype_style, dtype_opts, dtype_value, _ = controls("factor", "lineage", None, None, "")
    assert value == "L2 vs L1" and "between-within" in help_text and anntype_style == {"display": "none"}
    assert [o["value"] for o in dtype_opts] == ["joint"] and dtype_value == "joint"
    results = _cb(lf_app, "as-plot.figure")
    fig, table, notes = results("factor", "lineage", "L2 vs L1", False, None, "joint", False, FILTERS, "light")
    assert "factor score difference: L2 vs L1" in fig.layout.xaxis.title.text
    assert "Effect = L2 minus L1" in str(notes)
    assert "GLS t" in str(table) and "score difference" in str(table)
    fig, _, _ = results("factor", "lineage", "L2 vs L1", True, None, "joint", False, FILTERS, "light")
    assert "L1 vs L2" in fig.layout.xaxis.title.text
    click = _cb(lf_app, "url.href", "as-plot")
    assert click({"points": [{"customdata": ["LF2", "", 0.5, ""]}]}, "factor", "lineage") == "/factors?factor=LF2"
    assert click({"points": [{"customdata": ["group_1"]}]}, "group", "lineage") == "/groups?group=group_1&var=lineage"
    from explorer.pages.associations import _profile_params
    assert _profile_params("a × c") == {"var": "a", "split": "c"}           # interactions open a split plot


def test_feature_page_factor_card(lf_app):
    cards = _cb(lf_app, "ft-factors.children")
    assert "ft-factor-grid" in str(cards("?id=tx_g0f0"))
    assert "Not a latent-factor input" in str(cards("?id=tx_extra0"))       # not selected: not a factor input


def test_methods_describe_latent_factors(lf_app):
    from explorer.pages import methods
    text = str(methods.layout(lf_app.bundle, {}))
    assert "MOFA+" in text and "between-within" in text and "[15,16]" in text
    assert "oupling" not in text
    factors = (methods._factor_section(lf_app.bundle) + methods._factor_paragraph(lf_app.bundle)).lower()
    assert "permutation" not in factors and "loading test" not in factors    # factors are described, not tested


def test_network_views_draw_the_strongest_edges_and_say_so(app, monkeypatch):
    from explorer.pages import groups as groups_page
    from tools.explorer_bundle.network import strongest_edges
    b = app.bundle
    assert b.drawn_edges_text() == "" and len(b.drawn_edges) == len(b.feature_edges)   # small network: all
    monkeypatch.setattr(b, "drawn_edges", strongest_edges(b.feature_edges, 50))
    fig, _ = _cb(app, "gr-net.figure")([], "group", [], True, FILTERS, "light")
    assert any(t.name == "edges (50)" for t in fig.data)
    caption = str(_cb(app, "gr-net-wrap.style")("network")[2])
    assert f"draws 50 of the {len(b.feature_edges):,} edges" in caption and "use all edges" in caption
    assert len(b.adj) == 2 * len(b.feature_edges)                       # neighbours and degree: every edge
    monkeypatch.setattr(groups_page, "MAX_WITHIN_EDGES", 20)
    within = str(_cb(app, "gr-within.children")("?group=group_1", "light"))
    assert "Drawing 20 of their" in within and within.count("'source'") == 20


def test_discovery_context_links_and_view(app):
    from dash import no_update

    from explorer.pages import discovery
    b = app.bundle
    bait, ranking, _ = b.bait_ranking("group:group_1", False)
    t = discovery._table(b, bait, discovery._candidates(b, bait, ranking, "all", "all")).set_index("feature_id")
    assert t.loc["tx_extra1", "bait_links"] == 3 and t.loc["tx_extra2", "bait_links"] == 0   # 2-4 genes vs 23
    assert t.loc["tx_extra1", "context"] == "view locus" and t.loc["tx_g3f0", "context"] == ""
    assert t.loc["mx_203_hilic_pos", "context"] == "view network" and t.loc["mx_203_hilic_pos", "bait_links"] == 1
    assert "compound 3" in t.loc["mx_203_hilic_pos", "annotated_context"]      # its annotated network neighbour
    body = str(_cb(app, "dc-body.children")("group:group_1", "unannotated", "all", False, "light"))
    assert "context links to bait" in body and "view locus" in body
    view = _cb(app, "dc-ctx-modal.is_open")
    is_open, title, panel = view({"colId": "context", "value": "view locus", "rowId": "tx_extra1"},
                                 "group:group_1", False, "light")
    assert is_open and title.startswith("Genome neighbourhood") and "dc-ctx-locus" in str(panel)
    is_open, title, panel = view({"colId": "context", "value": "view network", "rowId": "mx_203_hilic_pos"},
                                 "group:group_1", False, "light")
    assert title.startswith("Molecular family") and "dc-ctx-cyto" in str(panel) and "mx_204_hilic_pos" in str(panel)
    assert view({"colId": "r", "value": 0.5, "rowId": "tx_extra1"}, "group:group_1", False, "light")[0] is no_update


def test_locus_window_and_track(app):
    from explorer import figures as fg
    b = app.bundle
    w = b.locus_window("tx_extra1")
    assert w["rank"].tolist() == list(range(0, 15))                 # 10 genes either side, cut at the contig start
    assert b.locus_window("tx_extra3")["feature_id"].tolist() == ["tx_g1f0", "tx_extra3"]
    genes = w.assign(role="data", annotated=True, hover="")
    fig = fg.locus_track(genes, "light", "chr1")
    assert len(fig.data) == 16 and fig.layout.xaxis.title.text == "chr1 (bp)"     # 15 genes + leader lines
    # crowded labels are moved apart (at least the gap), stay in range and keep their order
    x = fg._spread(np.array([0.0, 1.0, 1.5, 2.0, 9.9]), 0.0, 10.0, 2.0)
    assert np.all(np.diff(x) >= 2.0 - 1e-9) and x[0] >= 0 and x[-1] <= 10.0
    assert fg._spread(np.array([1.0, 5.0]), 0.0, 10.0, 2.0).tolist() == [1.0, 5.0]   # no crowding: no move


def test_feature_page_context_card(app):
    card = _cb(app, "ft-context.children")
    assert "ft-ctx-locus" in str(card("?id=tx_extra1", "light"))
    assert "ft-ctx-cyto" in str(card("?id=mx_003_hilic_pos", "light"))
    assert "Not in the molecular network" in str(card("?id=mx_004_hilic_pos", "light"))
    assert "No genome coordinates" in str(card("?id=tx_g3f0", "light"))


def test_methods_describe_the_context(app):
    from explorer.pages import methods
    text = str(methods.layout(app.bundle, {}))
    assert "Context for unannotated features" in text and "[20]" in text and "within 10 genes" in text
    assert "Molecular family" in text and "Genome neighbourhood" in text

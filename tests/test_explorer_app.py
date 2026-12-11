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


FILTERS = {"fdr": 0.05, "min_group_size": 2, "include_noise": False}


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
    summary, tabs = detail("?group=group_1", False)
    assert tabs is not None
    assert b.groups.at["group_1", "composition"] in str(summary)          # features per data type
    hint, _ = detail("", False)                                          # the list of groups
    assert all(f"n_{d}" in str(hint) for d in b.dtypes) and "n_dtypes" in str(hint)
    spanning = b.groups.index[(b.groups["n_dtypes"] > 1) & ~b.groups["is_noise"]]
    single = b.groups.index[(b.groups["n_dtypes"] == 1) & ~b.groups["is_noise"]]
    assert len(spanning) and len(single)
    only, _ = detail("", True)
    assert spanning[0] in str(only) and single[0] not in str(only)
    pick = _cb(app, "gr-color-groups.options")
    assert {o["value"] for o in pick(True, [])} == set(spanning)
    assert {o["value"] for o in pick(True, [single[0]])} == set(spanning) | {single[0]}   # a chosen group stays
    assert all(f"({b.groups.at[o['value'], 'composition']})" in o["label"] for o in pick(False, []))
    comp = _cb(app, "gr-comp.figure")
    fig, table = comp("?group=group_1", "kegg_module", FILTERS, "light")
    assert len(fig.data) == 1
    within = _cb(app, "gr-within.children")
    assert within("?group=group_1", "dark") is not None
    net = _cb(app, "gr-net.figure")
    fig, assoc = _cb(app, "gr-profile.figure")("?group=group_1", "organism", None, FILTERS, "light")
    assert "fry" in str(assoc) and "display only" in fig.layout.yaxis.title.text
    split, _ = _cb(app, "gr-profile.figure")("?group=group_1", "organism", "lineage", FILTERS, "light")
    assert len(split.data) > len(fig.data)                              # one line per lineage
    fig, summary = net("?group=group_1", ["term:kegg_module::M00001", "feature:tx_g0f0"], "group", [], True, FILTERS,
                       "light")
    names = [t.name for t in fig.data]
    assert any(n and n.startswith("M00001") for n in names) and any(n and n.startswith("tx_g0f0") for n in names)
    assert summary is not None
    fig, summary = net("", [], "annotation", [], False, FILTERS, "dark")
    assert summary is None and len(fig.data) >= 1
    # every group gets its own trace; a selected group is drawn on top at full strength, the rest faded
    fig, _ = net("?group=group_2", [], "every", [], False, FILTERS, "light")
    names = [t.name for t in fig.data]
    assert {"group_1", "group_3"} <= set(names) and names[-1].startswith("selected: group_2")
    assert all(t.marker.opacity < 0.5 for t in fig.data[:-1])
    fig, _ = net("", [], "chosen", ["group_4"], False, FILTERS, "light")
    assert "group_4" in [t.name for t in fig.data] and "group_1" not in [t.name for t in fig.data]


def test_association_and_term_callbacks(app):
    b = app.bundle
    controls = _cb(app, "as-cmp.options")
    opts, value, help_text, *_, spanning_style = controls("feature", "organism", None, None, "")
    assert value == "omnibus" and any(o["value"] == "o1 vs o0" for o in opts)
    assert spanning_style == {"display": "none"}                         # sets only
    _, _, help_text, anntype_style, dtype_opts, dtype_value, spanning_style = controls("term", "organism", None,
                                                                                       None, "")
    assert dtype_value == "all" and {"all", "joint", "tx", "mx"} <= {o["value"] for o in dtype_opts}
    assert anntype_style == {} and "camera" in str(help_text) and spanning_style == {}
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
    assert "fry t" in str(table) and "one scope" in str(notes)           # explains the scope of each set
    assert "n_tx" in str(table) and "n_mx" in str(table)
    fig2, table2, _ = results("term", "organism", "o1 vs o0", False, "kegg_module", "all", False, FILTERS, "light")
    assert len(fig2.data) == 2 and "mean member log2 FC" in fig2.layout.xaxis.title.text
    assert "camera t" in str(table2) and "M00001" in str(table2)
    all_groups = results("group", "organism", "o1 vs o0", False, None, "all", False, FILTERS, "light")[1]
    spanning_only = results("group", "organism", "o1 vs o0", False, None, "all", True, FILTERS, "light")[1]
    single = b.groups.index[(b.groups["n_dtypes"] == 1) & ~b.groups["is_noise"]][0]
    assert f"'{single}'" in str(all_groups) and f"'{single}'" not in str(spanning_only)
    _, _, notes = results("group", "organism", "omnibus", False, None, "joint", False, FILTERS, "light")
    assert "one-degree-of-freedom" in str(notes)                         # no set tests for F comparisons
    assert _cb(app, "as-flip-wrap.style")("organism", "o1 vs o0") == {}
    assert _cb(app, "as-flip-wrap.style")("organism", "omnibus") == {"display": "none"}
    body = _cb(app, "tm-body.children")
    text = str(body("?term=kegg_module%3A%3AM00001", None, False))
    assert "Use this grouping as bait" in text and "/discovery?bait=term%3Akegg_module%3A%3AM00001" in text
    assert b.terms.at["kegg_module::M00001", "composition"] in text
    shared = str(body("", "__shared__", False))
    assert "tm-browse-grid" in shared or "n_dtypes" in shared
    browse_all, browse_spanning = str(body("", "kegg_module", False)), str(body("", "kegg_module", True))
    km = b.terms[b.terms["ann_type"] == "kegg_module"]
    one_type = km.index[km["n_dtypes"] == 1]
    assert len(one_type) and f"'{one_type[0]}'" in browse_all and f"'{one_type[0]}'" not in browse_spanning
    assert all(f"n_{d}" in browse_all for d in b.dtypes)
    fig, table = _cb(app, "tm-profile.figure")("?term=kegg_module%3A%3AM00001", "organism", None, "light")
    assert "camera" in str(table) and "fry" not in str(table) and "display only" in fig.layout.yaxis.title.text
    # the term page reports coherence against random sets, and groups spanned against random features
    text = str(body("?term=kegg_module%3A%3AM00001", None, False))
    assert "Coherence" in text and "co-varies more than random features" in text and "random features:" in text
    # Knowledge-to-Data Comparison: share per annotation type, coherence ranges, spread, table
    from explorer.pages import comparison
    summary = comparison.type_summary(b)
    assert summary.set_index("ann_type").at["kegg_module", "n_covary"] >= 1
    types = _cb(app, "kc-types.figure")(False, "light")
    assert any(getattr(sh, "line", None) is not None for sh in types.layout.shapes)     # chance line
    ranges, note, spread, spread_note, table = _cb(app, "kc-ranges.figure")("kegg_module", False, "light")
    assert "co-vary more than random features" in note and "kc-grid" in str(table)
    assert "kegg_module::M00001" in str(ranges.data) and "fewer groups" in spread_note
    _, _, _, _, spanning = _cb(app, "kc-ranges.figure")("kegg_module", True, "light")
    km = comparison.scored_terms(b, "kegg_module")
    single = km.index[km["n_dtypes"] == 1]
    assert len(single) == 0 or f"'{single[0]}'" not in str(spanning)
    assert _cb(app, "url.href", "kc-ranges")({"points": [{"customdata": ["kegg_module::M00001"]}]}, None) \
        == "/terms?term=kegg_module%3A%3AM00001"


def test_discovery_and_methods(app):
    b = app.bundle
    body = _cb(app, "dc-body.children")
    text = str(body("term:kegg_module::M00001", "not_term", "all", False, "light"))
    assert "Member recovery (AUROC)" in text and "dc-grid" in text
    assert "term member" in str(body("term:kegg_module::M00001", "all", "all", False, "light"))
    # the only unannotated features are tx_extra1..4 (integrated, not grouped)
    unannotated = str(body("term:kegg_module::M00001", "unannotated", "all", False, "light"))
    rows = lambda f: f"'feature_id': '{f}'"   # noqa: E731  (a row of the grid; names appear in other columns)
    assert rows("tx_extra1") in unannotated and rows("tx_extra0") not in unannotated
    assert rows("tx_g0f0") not in unannotated
    assert "dc-grid" in str(body("feature:tx_g0f0", "all", "tx", True, "dark"))
    assert "Search for a term" in str(body(None, "unannotated", "all", False, "light"))
    # a data-driven group as the bait: its members are excluded unless every feature is shown
    text = str(body("group:group_1", "not_term", "all", False, "light"))
    assert "Member recovery (AUROC)" in text and "/groups?group=group_1" in text and "group member" not in text
    assert "group member" in str(body("group:group_1", "all", "all", False, "light"))
    summary, _ = _cb(app, "gr-summary.children")("?group=group_1", False)
    assert "Use this grouping as bait" in str(summary) and "/discovery?bait=group%3Agroup_1" in str(summary)
    # the bait a button sends wins: the tab's controls follow the URL, not a remembered earlier edit
    from explorer import components as ui
    from explorer.pages import discovery
    page = discovery.layout(b, {"bait": "group:group_1"})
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
    fig = profiles("term:kegg_module::M00001", "all", "all", False, "organism", None, "light")
    assert fig.data and "bait" in fig.data[0].name and len(fig.data) == 6           # bait + top 5
    # rows ticked "add to plot" in the table join the plot in grey, labelled at their line's end; a top-5
    # candidate ticked again is not drawn twice
    picked = ranking.iloc[[40, 41]]["feature_id"].tolist()
    top5 = [t.name for t in fig.data[1:]]
    fig = profiles("term:kegg_module::M00001", "all", "all", False, "organism",
                   [{"feature_id": f} for f in picked] + [{"feature_id": picked[0]}], "light")
    grey = [t for t in fig.data if t.line.color == th.chrome("light")["muted"]]
    assert len(fig.data) == 8 and len(grey) == 2 and [t.name for t in fig.data[1:6]] == top5
    assert sorted(a.text for a in fig.layout.annotations) == sorted(picked)       # each grey line labelled
    assert "add to plot" in str(body("term:kegg_module::M00001", "all", "all", False, "light"))
    from explorer.pages import methods
    text = str(methods.layout(app.bundle, {}))
    assert "pairwise" in text and "fry" in text and "camera" in text and "VST" not in text
    assert "block: [organism]" in text                                    # lineage dropped as nested, with advice


def test_features_tab_overview_panel_and_scoped_term_search(app):
    b = app.bundle
    detail = _cb(app, "ft-detail-row.style")
    style, head, ann, value = detail("?id=tx_g0f0")
    assert style == {} and value == "tx_g0f0" and head is not None
    assert "Use this feature as bait" in str(head) and "/discovery?bait=feature%3Atx_g0f0" in str(head)
    style, *_ = detail("")
    assert style == {"display": "none"}
    fig, assoc = _cb(app, "ft-profile.figure")("?id=tx_g0f0", "organism", None, "log", "light")
    assert fig is not None and "o1 vs o0" in str(assoc)
    _, head, *_ = detail("?id=mx_014_hilic_pos")
    assert "Same compound as" in str(head) and "mx_013_hilic_pos" in str(head)
    _, head, *_ = detail("?id=mx_008_hilic_pos")
    assert "mx_009_hilic_pos" in str(head) and "m/z" in str(head)
    assert _cb(app, "ft-detection.children")("?id=mx_008_hilic_pos", "light") is not None
    assert _cb(app, "ft-detection.children")("?id=tx_g0f0", "light") is None   # always detected
    # integrated but not selected for grouping (no group): the feature view still works on both scales
    style, head, *_ = detail("?id=tx_extra0")
    assert style == {} and head is not None
    for scale in ("log", "z"):
        fig, assoc = _cb(app, "ft-profile.figure")("?id=tx_extra0", "organism", None, scale, "light")
        assert len(fig.data) and "o1 vs o0" in str(assoc)
    route = _cb(app, "page.children")
    from explorer.app import PAGES
    for path in PAGES:
        assert route(path, "?id=tx_extra0", {})[0] is not None
    panel = _cb(app, "ov-type-panel.children")
    assert "where its features fall" in str(panel({"rowId": "kegg_module"}, FILTERS, "light"))
    types = str(_cb(app, "ov-types.children")(FILTERS))
    assert "terms shared across data types" in types and "agreement" not in types.lower()
    # term search limited to the browsed annotation type
    hits = b.search("glycolysis", kinds=["term"], ann_type="kegg_pathway")
    assert hits and all(h["value"].startswith("term:kegg_pathway::") for h in hits)
    opts, placeholder = _cb(app, "tm-pick.options")("glyco", "kegg_module", False, None)
    assert all(o["value"].startswith("kegg_module::") for o in opts) and "KEGG module" in placeholder
    opts, placeholder = _cb(app, "tm-pick.options")(None, "kegg_module", True, None)
    assert opts and all(b.terms.at[o["value"], "n_dtypes"] > 1 for o in opts if not o.get("disabled"))
    assert "spanning data types" in placeholder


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
    assert keep(None, "feature:tx_g0f0", "all", "all", True, "organism", "/discovery") == \
        "?bait=feature%3Atx_g0f0&show=all&abs=1"
    route = _cb(app, "page.children")
    dd = _dropdowns(route("/discovery", "?bait=term%3Akegg_module%3A%3AM00001&show=all", {})[0])
    assert dd["dc-bait"].value == "term:kegg_module::M00001" and dd["dc-type"].value == "kegg_module"
    assert dd["dc-show"].value == "all"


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
    # arriving with a group: color 'chosen' with that group selected
    color = next(d for d in found if d.id == "gr-color")
    chosen = next(d for d in found if d.id == "gr-color-groups")
    assert color.value == "chosen" and chosen.value == ["group_2"]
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
    assert PAGES["/discovery"][0] == "Find Co-varying Features"
    assert "/coupling" not in PAGES and NAV_ORDER.index("/discovery") > NAV_ORDER.index("/terms")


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
    assert heat_click({"points": [{"customdata": ["LF3", "1.00"]}]}) == "/factors?factor=LF3"
    sync = _cb(lf_app, "lf-factor.value")
    assert sync("?factor=LF3", "/factors") == "LF3" and sync("?factor=nope", "/factors") == "LF1"
    head, scores, design, assoc, weights = _cb(lf_app, "lf-head.children")("?factor=LF1", "lineage", FILTERS,
                                                                           "dark")
    assert len(scores.data) == 2 and "LF1 score" in scores.layout.yaxis.title.text
    assert {"design (all terms)", "lineage", "block"} == set(design.data[0].y)
    assert "GLS t" in str(assoc) and "organism" in str(assoc)
    assert "lf-w-tx" in str(weights) and "lf-w-mx" in str(weights)
    sets = _cb(lf_app, "lf-sets.children")
    assert "group_" in str(sets("?factor=LF1", "group", "joint", FILTERS))
    assert "lf-sets-grid" in str(sets("?factor=LF1", "kegg_module", "tx", FILTERS))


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
    assert "oupling" not in text and "permutation" not in text.lower()


def test_network_views_draw_the_strongest_edges_and_say_so(app, monkeypatch):
    from explorer.pages import groups as groups_page
    from tools.explorer_bundle.network import strongest_edges
    b = app.bundle
    assert b.drawn_edges_text() == "" and len(b.drawn_edges) == len(b.feature_edges)   # small network: all
    monkeypatch.setattr(b, "drawn_edges", strongest_edges(b.feature_edges, 50))
    fig, _ = _cb(app, "gr-net.figure")("", [], "group", [], True, FILTERS, "light")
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

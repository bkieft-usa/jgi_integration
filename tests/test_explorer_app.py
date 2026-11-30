"""Explorer app: builds from a synthetic bundle and the main callbacks return without errors."""
import numpy as np
import pytest

pytest.importorskip("dash")

from tests.explorer_fixtures import make_run, run_info  # noqa: E402
from tools.explorer_bundle.build import build_explorer_bundle  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = make_run(str(tmp_path_factory.mktemp("app")), "network_modules")
    out = build_explorer_bundle(a, explorer_config={"n_permutations": 19}, run_info=run_info("network_modules"),
                                force=True)
    from explorer.app import create_app
    return create_app(out)


def _cb(app, output_prefix):
    """The undecorated function of the callback whose outputs start with ``output_prefix``."""
    for key, val in app.callback_map.items():
        if key.lstrip(".").startswith(output_prefix):
            return val["callback"].__wrapped__
    raise KeyError(output_prefix)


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
    detail = _cb(app, "gr-summary.children")
    summary, tabs = detail("?group=group_1")
    assert tabs is not None
    comp = _cb(app, "gr-comp.figure")
    fig, table = comp("?group=group_1", "kegg_module", FILTERS, "light")
    assert len(fig.data) == 1
    within = _cb(app, "gr-within.children")
    assert within("?group=group_1", "dark") is not None
    net = _cb(app, "gr-net.figure")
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
    results = _cb(app, "as-plot.figure")
    fig, table, notes = results("feature", "organism", "o0", "o1", None, "all", FILTERS, "light")
    assert len(fig.data) == 2
    b = app.bundle
    fwd = b.association_table("feature", "organism", *b.resolve_pair("feature", "organism", "o0", "o1"))
    rev = b.association_table("feature", "organism", *b.resolve_pair("feature", "organism", "o1", "o0"))
    assert np.allclose(fwd.set_index("entity_id")["effect"], -rev.set_index("entity_id")["effect"])
    assert set(rev["contrast"]) == {"o1 vs o0"}
    fig, table, notes = results("term", "lineage", "L1", "L2", "kegg_module", None, FILTERS, "dark")
    assert notes  # lineage is nested over organism
    fig, table, notes = results("group", "group", "__all__", None, None, None, FILTERS, "light")
    assert "features" in fig.data[0].customdata[0][3]             # feature count in the bar hover
    fig2, _, _ = results("term", "organism", "__all__", None, "kegg_module", None, FILTERS, "light")
    assert "features" in fig2.data[0].customdata[0][3]
    assert any("exactly like" in str(n) for n in notes)                 # 'group' is an alias of 'organism'
    body = _cb(app, "tm-body.children")
    assert body("?term=kegg_module%3A%3AM00001", None, FILTERS) is not None
    heat = _cb(app, "en-heat.figure")
    fig, caption = heat("kegg_module", "nlp", 1, 20, FILTERS, "light")
    assert "significant" in caption


def test_discovery_and_methods(app):
    term_body = _cb(app, "dc-term-body.children")
    for link in ("direct", "group"):
        for mode in ("any", "type"):
            assert term_body("kegg_module::M00001", mode, link, FILTERS, "light") is not None
    assert _cb(app, "dc-feature-body.children")("tx_g0f0", FILTERS) is not None
    assert _cb(app, "dc-all-body.children")("all", "all", False, FILTERS) is not None
    from explorer.pages import methods
    assert "pairwise" in str(methods.layout(app.bundle, {}))


def test_features_tab_overview_panel_and_scoped_term_search(app):
    b = app.bundle
    detail = _cb(app, "ft-detail-row.style")
    style, head, ann, link, value = detail("?id=tx_g0f0")
    assert style == {} and value == "tx_g0f0" and head is not None
    style, *_ = detail("")
    assert style == {"display": "none"}
    assert _cb(app, "ft-profile.figure")("?id=tx_g0f0", "organism", "log", "light")[0] is not None
    panel = _cb(app, "ov-type-panel.children")
    label = b.ann_label["kegg_module"]
    assert "where its features fall" in str(panel({"points": [{"y": label}]}, FILTERS, "light"))
    # term search limited to the browsed annotation type
    hits = b.search("glycolysis", kinds=["term"], ann_type="kegg_pathway")
    assert hits and all(h["value"].startswith("term:kegg_pathway::") for h in hits)
    opts, placeholder = _cb(app, "tm-pick.options")("glyco", "kegg_module", None)
    assert all(o["value"].startswith("kegg_module::") for o in opts) and "KEGG module" in placeholder


def test_long_labels_wrap_in_hover():
    from explorer.figures import wrap_label
    text = "word " * 60
    assert all(len(line) <= 100 for line in wrap_label(text).split("<br>"))
    assert wrap_label(text).replace("<br>", " ").split() == text.split()


def test_discovery_type_scoped_terms_and_supporting_neighbours(app):
    from tools.explorer_bundle import network as net
    b = app.bundle
    opts, value, placeholder = _cb(app, "dc-term.options")("kegg_module", None, None)
    assert opts and all(o["value"].startswith("kegg_module::") for o in opts)
    assert len(opts) == int((b.terms["ann_type"] == "kegg_module").sum())    # the full list, not a search
    nb = b.neighbors("tx_g0f0")
    v = net.votes_from_neighbors(nb["neighbor"], b.ann, b.vote_bg, weights=dict(zip(nb["neighbor"], nb["weight"])))
    assert len(v) and v["supporting"].str.contains("(r ", regex=False).all()
    for _, row in v.iterrows():                                              # every listed feature carries the term
        ids = [s.split(" (r")[0] for s in row["supporting"].split("; ")]
        assert len(ids) == row["k"] and set(ids) <= set(nb["neighbor"])
    body = str(_cb(app, "dc-feature-body.children")("tx_g0f0", FILTERS))
    assert "feature IDs carrying it" in body and "dc-nb-feats" in body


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

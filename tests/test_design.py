"""Design specification, model matrix and estimated-marginal-mean contrasts."""
import numpy as np
import pandas as pd
import pytest

from tools import design as dz
from tools.explorer_bundle import stats as st


def porphyridium_like():
    """2 treatments x 3 cultures; AM on days 1-4 and PM on days 1-2 only (unbalanced)."""
    rows = []
    for trt, cultures in (("pH7", ["c1", "c2", "c3"]), ("pH9", ["c4", "c5", "c6"])):
        for rep, c in enumerate(cultures, 1):
            for tod, days in (("AM", [1, 2, 3, 4]), ("PM", [1, 2])):
                for d in days:
                    rows.append({"treatment": trt, "timeofday": tod, "day": d, "replicate": rep,
                                 "group": f"{trt}-{tod}-Day{d}", "unique_group": f"{trt}-{tod}-Day{d}-{rep}"})
    meta = pd.DataFrame(rows).set_index("unique_group", drop=False)
    meta.index.name = None
    return meta


CFG = {"factors": ["treatment", "timeofday", "day"], "interactions": [["treatment", "timeofday"]],
       "block": ["treatment", "replicate"],
       "contrasts": {"pH_AM": "treatment[pH9] - treatment[pH7] | timeofday=AM",
                     "pH_PM": "treatment[pH9] - treatment[pH7] | timeofday=PM",
                     "pH_x_time": "(treatment[pH9] - treatment[pH7] | timeofday=PM) - "
                                  "(treatment[pH9] - treatment[pH7] | timeofday=AM)"}}


def _labels(model):
    return {(c.variable, c.label): c for c in model.comparisons}


def test_build_model_comparisons_and_block():
    meta = porphyridium_like()
    spec = dz.spec_from_config(CFG, meta)
    model = dz.build_model(spec, meta, meta.index)
    assert model.n == 36 and model.p == 1 + 1 + 1 + 3 + 1
    assert len(set(model.block_ids)) == 6
    labels = _labels(model)
    for key in [("treatment", "pH9 vs pH7"), ("timeofday", "PM vs AM"), ("day", "omnibus"), ("day", "2 vs 1"),
                ("treatment × timeofday", "interaction"), ("treatment × timeofday", "pH9 vs pH7 | timeofday=AM"),
                ("contrast", "pH_AM"), ("contrast", "pH_x_time")]:
        assert key in labels, key
    assert labels[("day", "omnibus")].kind == "F" and labels[("day", "omnibus")].df == 3
    # every effect is level minus reference: the automatic simple effect equals the named pH9 - pH7 one
    np.testing.assert_allclose(labels[("contrast", "pH_AM")].L, labels[("treatment × timeofday", "pH9 vs pH7 | timeofday=AM")].L)
    # the 1-df interaction = PM simple effect - AM simple effect, the same sign as the pairwise effects
    inter = labels[("treatment × timeofday", "interaction")]
    np.testing.assert_allclose(inter.L, labels[("contrast", "pH_x_time")].L, atol=1e-12)
    np.testing.assert_allclose(labels[("contrast", "pH_x_time")].L,
                               labels[("contrast", "pH_PM")].L - labels[("contrast", "pH_AM")].L, atol=1e-12)
    assert inter.meaning == "(pH9 minus pH7 at timeofday=PM) minus (pH9 minus pH7 at timeofday=AM)"
    assert labels[("treatment", "pH9 vs pH7")].sides == ({"treatment": "pH9"}, {"treatment": "pH7"})
    # PM was sampled on days 1-2 only and the design has no timeofday x day interaction: say so
    notes = [n for n in model.spec.notes if "never sampled" in n]
    assert len(notes) == 1 and notes[0].startswith("timeofday=PM was never sampled at day=3, 4")
    assert spec.notes == []                               # the caller's spec is not changed


def test_reference_level_sets_the_direction():
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["treatment", "day"], "reference": {"treatment": "pH9", "day": 4}}, meta)
    model = dz.build_model(spec, meta, meta.index)
    labels = _labels(model)
    assert ("treatment", "pH7 vs pH9") in labels and ("day", "1 vs 4") in labels and ("day", "3 vs 1") in labels
    assert model.levels["day"] == ["4", "1", "2", "3"]
    assert "treatment[pH7]" in model.coef_names           # pH9 is the coding baseline too
    y = 3.0 * (meta["treatment"] == "pH7").to_numpy(float)
    fit = st.lm_fit(y[None, :] + 1e-9 * np.random.default_rng(1).normal(size=(1, 36)), model.X)
    assert (fit.coef @ labels[("treatment", "pH7 vs pH9")].L.T)[0, 0] == pytest.approx(3.0, abs=1e-6)
    with pytest.raises(ValueError, match="not a level"):
        dz.spec_from_config({"factors": ["treatment"], "reference": {"treatment": "pH8"}}, meta)
    with pytest.raises(ValueError, match="not a categorical factor"):
        dz.spec_from_config({"factors": ["treatment"], "reference": {"day": 1}}, meta)


def test_emm_recovers_cell_means_and_adjusts_day_for_timeofday():
    """Day effect is estimated within time of day: a pure AM/PM shift must not leak into day."""
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["treatment", "timeofday", "day"]}, meta)
    model = dz.build_model(spec, meta, meta.index)
    tod = (meta["timeofday"] == "PM").to_numpy(float)
    trt = (meta["treatment"] == "pH9").to_numpy(float)
    y = 5 + 2.0 * tod + 1.0 * trt                         # no day effect at all
    fit = st.lm_fit(y[None, :] + 1e-9 * np.random.default_rng(0).normal(size=(1, 36)), model.X)
    labels = _labels(model)
    eff = fit.coef @ labels[("day", "3 vs 1")].L.T
    assert abs(eff[0, 0]) < 1e-6                          # marginal (unadjusted) mean difference would be 2 * 3/... != 0
    naive = y[meta["day"] == 1].mean() - y[meta["day"] == 3].mean()
    assert naive > 0.5
    assert (fit.coef @ labels[("treatment", "pH9 vs pH7")].L.T)[0, 0] == pytest.approx(1.0, abs=1e-6)


def test_non_estimable_interaction_is_skipped_not_approximated():
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["timeofday", "day"], "interactions": [["timeofday", "day"]]}, meta)
    model = dz.build_model(spec, meta, meta.index)
    assert any("not estimable" in s for s in model.skipped)
    # the PM simple effects for days 3 and 4 cannot exist
    assert not any(c.label.endswith("| day=3") for c in model.comparisons)


def test_auto_spec_skips_bookkeeping_columns():
    meta = porphyridium_like()
    spec = dz.spec_from_config(None, meta)
    assert spec.factors == ["treatment", "timeofday", "day"]
    assert spec.source == "auto" and spec.notes == []


def test_auto_spec_drops_other_product_columns():
    meta = porphyridium_like().assign(condition=lambda m: m["treatment"] + "_" + m["timeofday"])
    spec = dz.spec_from_config(None, meta)
    assert spec.factors == ["treatment", "timeofday", "day"]
    assert any("condition" in n for n in spec.notes)


def test_auto_spec_without_study_variables_has_no_factors():
    meta = porphyridium_like()[["group", "replicate", "unique_group"]]
    spec = dz.spec_from_config(None, meta)
    assert spec.factors == [] and any("user_settings.design.factors" in n for n in spec.notes)
    model = dz.build_model(spec, meta, meta.index)
    assert model.p == 1 and model.comparisons == []


@pytest.mark.parametrize("text,msg", [
    ("treatment[pH9]", "sum to"),
    ("treatment[pH8] - treatment[pH7]", "level 'pH8'"),
    ("colour[red] - colour[blue]", "not a design factor"),
    ("treatment[pH9] - treatment[pH7] | timeofday", "factor=level"),
    ("(treatment[pH9] - treatment[pH7]", "missing '\\)'"),
])
def test_contrast_errors(text, msg):
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["treatment", "timeofday"], "contrasts": {"c": text}}, meta)
    with pytest.raises(ValueError, match=msg):
        dz.build_model(spec, meta, meta.index)


def test_contrast_arithmetic():
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["treatment", "day"], "contrasts": {
        "late_vs_early": "(day[3] + day[4])/2 - (day[1] + day[2])/2",
        "scaled": "0.5*day[4] - day[1]*0.5"}}, meta)
    model = dz.build_model(spec, meta, meta.index)
    lab = _labels(model)
    L = lab[("contrast", "late_vs_early")].L
    expected = (lab[("day", "3 vs 1")].L + lab[("day", "4 vs 1")].L + lab[("day", "3 vs 2")].L
                + lab[("day", "4 vs 2")].L) / 4
    np.testing.assert_allclose(L, expected, atol=1e-12)
    np.testing.assert_allclose(lab[("contrast", "scaled")].L, 0.5 * lab[("day", "4 vs 1")].L, atol=1e-12)


def test_config_validation():
    meta = porphyridium_like()
    with pytest.raises(ValueError, match="unknown keys"):
        dz.spec_from_config({"factors": ["treatment"], "blocks": ["replicate"]}, meta)
    with pytest.raises(ValueError, match="not in the link table"):
        dz.spec_from_config({"factors": ["treatment", "light"]}, meta)
    with pytest.raises(ValueError, match="not in design.factors"):
        dz.spec_from_config({"factors": ["treatment"], "interactions": [["treatment", "day"]]}, meta)


def test_continuous_factor_slope():
    meta = porphyridium_like()
    spec = dz.spec_from_config({"factors": ["treatment", "day"], "continuous": ["day"],
                                "interactions": [["treatment", "day"]]}, meta)
    model = dz.build_model(spec, meta, meta.index)
    lab = _labels(model)
    day = meta["day"].to_numpy(float)
    y = 1.0 + 0.5 * day + 0.25 * day * (meta["treatment"] == "pH9").to_numpy(float)
    fit = st.lm_fit(y[None, :].astype(float), model.X)
    assert (fit.coef @ lab[("day", "slope")].L.T)[0, 0] == pytest.approx(0.625)
    assert (fit.coef @ lab[("treatment × day", "slope of day | treatment=pH9")].L.T)[0, 0] == pytest.approx(0.75)
    assert (fit.coef @ lab[("treatment × day", "interaction")].L.T)[0, 0] == pytest.approx(0.25)


def test_design_is_validated_against_the_link_table_when_a_run_starts(tmp_path):
    import yaml
    from tools import objects as objs
    meta = porphyridium_like()
    meta.assign(tx=[f"s{i}" for i in range(len(meta))]).to_csv(tmp_path / "lt.csv", index=False)
    cfg = tmp_path / "config"
    cfg.mkdir()
    bad = {**CFG, "contrasts": {"oops": "treatment[pH8] - treatment[pH7]"}}
    (cfg / "project.yml").write_text(yaml.safe_dump({
        "user_settings": {"project_name": "P", "design": bad},
        "project": {"dataset_list": ["tx"], "PI_name": "x", "proposal_ID": 1, "results_path": str(tmp_path / "out"),
                    "raw_data_path": str(tmp_path), "link_table": str(tmp_path / "lt.csv")}}))
    (cfg / "data_processing.yml").write_text(yaml.safe_dump({"datasets": {"tx": {"dataset_dir": "transcriptomics"}}}))
    (cfg / "analysis.yml").write_text(yaml.safe_dump({"analysis": {"replicate_pairing": "paired"}}))
    project = objs.Project(config_dir=str(cfg))
    with pytest.raises(ValueError, match="user_settings.design.*level 'pH8'"):
        objs.Analysis(project)


def test_removed_config_keys_are_refused_with_their_replacement(tmp_path):
    import yaml
    from tools import objects as objs
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "project.yml").write_text(yaml.safe_dump({
        "user_settings": {"project_name": "P"},
        "project": {"dataset_list": ["tx"], "PI_name": "x", "proposal_ID": 1, "results_path": str(tmp_path / "out"),
                    "raw_data_path": str(tmp_path), "link_table": str(tmp_path / "lt.csv")}}))
    (cfg / "data_processing.yml").write_text(yaml.safe_dump({"datasets": {"tx": {
        "dataset_dir": "transcriptomics",
        "normalization_parameters": {"transformation_method": "auto", "replicate_handling": {"method": "sd"},
                                     "devariancing": {"method": "percent", "params": {"value": 25}}}}}}))
    (cfg / "analysis.yml").write_text(yaml.safe_dump({"analysis": {
        "replicate_pairing": "paired", "pathway_enrichment": {"background": "annotated"}}}))
    with pytest.raises(ValueError) as err:
        objs.Project(config_dir=str(cfg))
    msg = str(err.value)
    for key in ("datasets.tx.normalization_parameters.replicate_handling", "outlier_filter",
                "datasets.tx.normalization_parameters.transformation_method",
                "datasets.tx.normalization_parameters.devariancing", "feature_selection",
                "analysis.pathway_enrichment.background"):
        assert key in msg


def test_obsolete_heatmap_keys_only_warn(tmp_path, caplog):
    """Display-only keys of the removed enrich stage never changed a test: a config that still sets them
    runs, with a warning naming them."""
    import logging

    import yaml
    from tools import objects as objs
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "project.yml").write_text(yaml.safe_dump({
        "user_settings": {"project_name": "P"},
        "project": {"dataset_list": ["tx"], "PI_name": "x", "proposal_ID": 1, "results_path": str(tmp_path / "out"),
                    "raw_data_path": str(tmp_path), "link_table": str(tmp_path / "lt.csv")}}))
    (cfg / "data_processing.yml").write_text(yaml.safe_dump({"datasets": {"tx": {"dataset_dir": "transcriptomics"}}}))
    (cfg / "analysis.yml").write_text(yaml.safe_dump({"analysis": {
        "replicate_pairing": "paired", "pathway_enrichment": {"alpha": 0.05, "top_n": 75, "max_term_fraction": 0.25,
                                                              "min_features_per_group": 2}}}))
    with caplog.at_level(logging.WARNING):
        objs.Project(config_dir=str(cfg))
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "analysis.pathway_enrichment.alpha" in warned and "analysis.pathway_enrichment.top_n" in warned
    assert "analysis.pathway_enrichment.min_features_per_group" in warned     # of the removed term-in-group test
    assert "analysis.pathway_enrichment.max_term_fraction" not in warned       # still used

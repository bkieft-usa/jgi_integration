"""Bait -> co-varying features (explorer.bait): ranking against a term or feature profile, and the
leave-one-out yardstick of a term's members."""
import numpy as np
import pandas as pd

from explorer import bait as bt


def _matrix(seed=0, n_samples=24, n_members=12, n_random=300, noise=0.5):
    """A coherent term (members follow one profile), a planted unannotated feature that follows it,
    an anti-correlated one, a random 'term' and unrelated background features."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n_samples)
    rows, ids = [], []
    for i in range(n_members):
        rows.append(base + rng.normal(0, noise, n_samples))
        ids.append(f"tx_member{i}")
    rows.append(base + rng.normal(0, noise / 2, n_samples))
    ids.append("mx_planted")
    rows.append(-base + rng.normal(0, noise / 2, n_samples))
    ids.append("tx_anti")
    for i in range(n_random):
        rows.append(rng.normal(size=n_samples))
        ids.append(f"tx_bg{i}")
    z = pd.DataFrame(rows, index=ids)
    z = z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1), axis=0)
    members = [f"tx_member{i}" for i in range(n_members)]
    return z, members


def _background(z, ranking, members, absolute=False):
    bg = ranking.loc[~ranking["feature_id"].isin(members), "r"].to_numpy(dtype=float)
    return np.abs(bg) if absolute else bg


def test_planted_co_varying_feature_ranks_first_among_non_members():
    z, members = _matrix()
    bait = bt.set_bait(z, "kegg_module::M1", members)
    assert bait.kind == "term" and bait.members == members and 0 < bait.var_explained <= 1
    ranking = bt.rank_against_profile(z, bait.profile)
    assert list(ranking["rank"]) == list(range(1, len(z) + 1)) and ranking["r"].is_monotonic_decreasing
    others = ranking[~ranking["feature_id"].isin(members)]
    assert others.iloc[0]["feature_id"] == "mx_planted" and others.iloc[0]["r"] > 0.8
    assert ranking.set_index("feature_id").loc["tx_anti", "rank"] == len(z)     # most anti-correlated last
    # ranking by |r| brings the anti-correlated feature up with the planted one
    top = bt.rank_against_profile(z, bait.profile, absolute=True)
    top = top[~top["feature_id"].isin(members)]
    assert set(top["feature_id"].head(2)) == {"mx_planted", "tx_anti"}
    assert top.iloc[0]["percentile"] > 95


def test_held_out_yardstick_separates_coherent_from_random_terms():
    z, members = _matrix(seed=3)
    bait = bt.set_bait(z, "kegg_module::M1", members)
    ranking = bt.rank_against_profile(z, bait.profile)
    yard = bt.held_out_members(z, bait.members, bait.profile, _background(z, ranking, members))
    assert yard["n_used"] == len(members) and yard["auroc"] > 0.95 and yard["median"] > 0.6
    # a 'term' of unrelated features: a held-out member is no closer to the rest than any feature
    random_term = [f"tx_bg{i}" for i in range(40)]
    rb = bt.set_bait(z, "kegg_module::RND", random_term)
    rr = bt.rank_against_profile(z, rb.profile)
    ry = bt.held_out_members(z, rb.members, rb.profile, _background(z, rr, random_term))
    assert 0.35 < ry["auroc"] < 0.65 and abs(ry["median"]) < 0.2
    assert ry["auroc"] < bt.WEAK_AUROC


def test_feature_bait_cap_and_small_terms():
    z, members = _matrix(seed=5)
    fb = bt.feature_bait(z, "mx_planted")
    ranking = bt.rank_against_profile(z, fb.profile)
    assert ranking.iloc[0]["feature_id"] == "mx_planted" and np.isclose(ranking.iloc[0]["r"], 1.0)
    assert set(ranking["feature_id"].iloc[1:6]) <= set(members)
    assert bt.feature_bait(z, "not_there") is None and bt.set_bait(z, "x::y", ["not_there"]) is None
    # one member: the bait is that feature's profile and there is no yardstick
    one = bt.set_bait(z, "x::one", ["tx_member0", "not_there"])
    assert one.members == ["tx_member0"]
    y = bt.held_out_members(z, one.members, one.profile, np.zeros(10))
    assert y["n_used"] == 0 and np.isnan(y["auroc"]) and np.isnan(y["median"])
    # large terms use a seeded sample of members
    big = list(z.index[:40])
    ref = bt.set_bait(z, "x::big", big).profile
    a = bt.held_out_members(z, big, ref, np.zeros(10), cap=15, seed=1)
    b = bt.held_out_members(z, big, ref, np.zeros(10), cap=15, seed=1)
    assert a["n_used"] == 15 and a["held_out"].equals(b["held_out"])


def test_two_anti_correlated_camps_are_not_reported_as_anti_correlated_members():
    """A term whose members split into an up and a down camp (mean profile ~0): leaving one member out
    must not flip the sign of the rest's eigengene and make every member look anti-correlated."""
    rng = np.random.default_rng(11)
    base = rng.normal(size=30)
    rows = [base + rng.normal(0, 0.4, 30) for _ in range(5)] + [-base + rng.normal(0, 0.4, 30) for _ in range(5)]
    rows += [rng.normal(size=30) for _ in range(300)]
    ids = [f"tx_up{i}" for i in range(5)] + [f"tx_down{i}" for i in range(5)] + [f"tx_bg{i}" for i in range(300)]
    z = pd.DataFrame(rows, index=ids)
    members = ids[:10]
    bait = bt.set_bait(z, "kegg_reaction::R1", members)
    for absolute in (False, True):
        ranking = bt.rank_against_profile(z, bait.profile, absolute)
        y = bt.held_out_members(z, members, bait.profile, _background(z, ranking, members, absolute), absolute)
        held = y["held_out"]
        if absolute:
            assert y["auroc"] > 0.95                      # by |r| the term is coherent: one axis, two directions
        else:
            # one camp follows the bait, the other opposes it: about half the members, never nearly all, are negative
            assert 0.3 <= (held < 0).mean() <= 0.7 and 0.3 < y["auroc"] < 0.7

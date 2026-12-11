"""Experimental design for the metadata tests: factors, interactions, a repeated-measures
block and the comparisons (contrasts) to test.

The design is read from ``project.yml`` (``user_settings.design``)::

    design:
      factors: [treatment, timeofday, day]
      continuous: []                       # force numeric factors to be treated as slopes
      interactions: [[treatment, timeofday]]
      block: [treatment, replicate]        # repeated-measures unit (columns are combined)
      reference: {treatment: pH7}          # optional: the level other levels are compared with
      contrasts:
        pH_effect_AM: "treatment[pH9] - treatment[pH7] | timeofday=AM"

Every effect is a level minus the reference level (``pH9 vs pH7`` = pH9 - pH7): the reference
is the first level in sorted order unless ``reference`` names another. Every comparison is a
linear combination ``L @ beta`` of the model coefficients, built from
estimated marginal means (Searle, Speed & Milliken 1980): the model's predicted mean for a
factor level, averaged with equal weights over the levels of the factors not named and
conditioned on the factors after ``|``. Comparisons that the data cannot estimate (for
example cells that were never sampled, when an interaction asks for them) are reported and
skipped, never silently approximated. Level combinations that were never sampled for two
factors without an interaction are reported in the design notes, since their comparisons rest
on the model's additivity there.

When ``design`` is absent, an additive model of the study variables is used. The link table's
bookkeeping columns (``group``, ``replicate``, ``unique_group``) are not factors, nor are
columns that split the samples like an earlier column or that combine other columns.
"""
from __future__ import annotations

import itertools
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from tools import metadata as md

log = logging.getLogger(__name__)

INTERACTION_SEP = " × "
PAIR_SEP = " vs "


# ---- specification -----------------------------------------------------------------------

@dataclass
class DesignSpec:
    factors: List[str]
    continuous: List[str] = field(default_factory=list)
    interactions: List[Tuple[str, str]] = field(default_factory=list)
    block: List[str] = field(default_factory=list)
    contrasts: Dict[str, str] = field(default_factory=dict)
    source: str = "config"                      # config | auto
    notes: List[str] = field(default_factory=list)
    reference: Dict[str, str] = field(default_factory=dict)   # factor -> reference level

    def formula(self) -> str:
        terms = list(self.factors) + [f"{a}:{b}" for a, b in self.interactions]
        text = "~ " + " + ".join(terms) if terms else "~ 1"
        if self.block:
            text += f"  (block: {'+'.join(self.block)})"
        return text

    def to_dict(self) -> dict:
        return {"factors": list(self.factors), "continuous": list(self.continuous),
                "interactions": [list(i) for i in self.interactions], "block": list(self.block),
                "contrasts": dict(self.contrasts), "reference": dict(self.reference), "source": self.source,
                "formula": self.formula(), "notes": list(self.notes)}


def _as_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def spec_from_config(cfg: Optional[dict], metadata: pd.DataFrame, dataset_names: Iterable[str] = ()) -> DesignSpec:
    """Validate ``user_settings.design`` against the sample metadata, or build the automatic
    additive design when it is absent."""
    if cfg:
        unknown = set(cfg) - {"factors", "continuous", "interactions", "block", "contrasts", "reference"}
        if unknown:
            raise ValueError(f"design: unknown keys {sorted(unknown)}; allowed: factors, continuous, interactions, "
                             "block, contrasts, reference")
        factors = _as_list(cfg.get("factors"))
        if not factors:
            raise ValueError("design.factors must list at least one metadata column")
        continuous = _as_list(cfg.get("continuous"))
        interactions = []
        for pair in cfg.get("interactions") or []:
            pair = _as_list(pair)
            if len(pair) != 2:
                raise ValueError(f"design.interactions entries must be pairs of factors, got {pair}")
            interactions.append((pair[0], pair[1]))
        block = _as_list(cfg.get("block"))
        contrasts = {str(k): str(v) for k, v in (cfg.get("contrasts") or {}).items()}
        missing = [c for c in set(factors) | set(block) if c not in metadata.columns]
        if missing:
            raise ValueError(f"design refers to columns that are not in the link table: {sorted(missing)}")
        for a, b in interactions:
            for f in (a, b):
                if f not in factors:
                    raise ValueError(f"design.interactions uses '{f}', which is not in design.factors")
        for c in continuous:
            if c not in factors:
                raise ValueError(f"design.continuous lists '{c}', which is not in design.factors")
        reference = _reference_levels(cfg.get("reference"), factors, continuous, metadata)
        spec = DesignSpec(factors, continuous, interactions, block, contrasts, "config", reference=reference)
    else:
        spec = auto_spec(metadata, dataset_names)
    return spec


def _reference_levels(cfg, factors: Sequence[str], continuous: Sequence[str], metadata: pd.DataFrame) -> Dict[str, str]:
    """``design.reference``: ``{factor: level}``, each level matched to the link table's values."""
    if not cfg:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError("design.reference must map factors to their reference level, e.g. {treatment: pH7}")
    out: Dict[str, str] = {}
    for f, level in cfg.items():
        f = str(f)
        if f not in factors or f in continuous:
            raise ValueError(f"design.reference names '{f}', which is not a categorical factor in design.factors")
        levels = _sorted_levels(metadata[f])
        match = [lv for lv in levels if lv == str(level) or _same_number(lv, level)]
        if not match:
            raise ValueError(f"design.reference: '{level}' is not a level of '{f}'; levels are {levels}")
        out[f] = match[0]
    return out


def _same_number(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def auto_spec(metadata: pd.DataFrame, dataset_names: Iterable[str] = ()) -> DesignSpec:
    """Additive model of the study variables when no design is configured. The link table's
    bookkeeping columns (``md.BOOKKEEPING_COLUMNS``) are not factors."""
    variables = [v for v in md.infer_metadata_variables(metadata, dataset_names, None)
                 if v not in md.BOOKKEEPING_COLUMNS]
    notes: List[str] = []
    aliases = md.identical_variables(metadata, variables)
    variables = [v for v in variables if v not in aliases]
    products = [v for v in variables if is_product_column(metadata, v, [u for u in variables if u != v])]
    variables = [v for v in variables if v not in products]
    if products:
        notes.append(f"Not modelled as separate factors (they are combinations of other factors): {products}.")
    if not variables:
        notes.append("The link table has no study variables besides its bookkeeping columns "
                     f"({', '.join(sorted(md.BOOKKEEPING_COLUMNS))}), so no metadata tests are run. List the "
                     "factors to test in user_settings.design.factors.")
    for n in notes:
        log.warning(f"[design] {n}")
    return DesignSpec(variables, [], [], [], {}, "auto", notes)


def is_product_column(metadata: pd.DataFrame, v: str, others: Sequence[str]) -> bool:
    """True when ``v``'s levels are exactly the combinations of the coarser variables in ``others``."""
    sub = metadata[[v] + list(others)].dropna()
    if sub.empty or sub[v].nunique() < 2:
        return False
    coarser = [u for u in others if (sub.groupby(v)[u].nunique() <= 1).all() and sub[u].nunique() < sub[v].nunique()]
    if len(coarser) < 2:
        return False
    combo = sub[coarser].astype(str).agg("\x1f".join, axis=1)
    return combo.nunique() == sub[v].nunique() and (sub.groupby(v)[coarser].nunique() <= 1).all().all()


# ---- model ---------------------------------------------------------------------------------

@dataclass
class Comparison:
    """One test: a 1-df contrast (t) or a multi-df set of contrasts (F)."""
    variable: str          # factor name, "a × b" for interactions, or "contrast" for named ones
    label: str             # e.g. "pH9 vs pH7", "omnibus", "interaction", "pH9 vs pH7 | timeofday=AM", or a name
    L: np.ndarray          # q x p (reduced coefficients)
    kind: str              # "t" | "F"
    named: bool = False
    meaning: str = ""      # what the effect is, in words (e.g. "pH9 minus pH7")
    sides: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None   # level conditions of a two-level comparison

    @property
    def df(self) -> int:
        return int(self.L.shape[0])


@dataclass
class ModelDesign:
    spec: DesignSpec
    sample_ids: List[str]
    X: np.ndarray                    # n x p, full column rank
    coef_names: List[str]
    types: Dict[str, str]
    levels: Dict[str, List[str]]
    block_ids: Optional[np.ndarray]  # n, or None
    comparisons: List[Comparison]
    skipped: List[str]               # comparisons that were not estimable, with reasons
    meta: Optional[pd.DataFrame] = None   # factor and block columns of the samples

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def p(self) -> int:
        return self.X.shape[1]

    @property
    def df_residual(self) -> int:
        return self.n - self.p

    def block_label(self) -> str:
        return "+".join(self.spec.block) if self.block_ids is not None else ""


class _Coder:
    """Treatment coding of factors, centred continuous factors and pairwise interactions. The
    reference level of each factor (``spec.reference``, else the first sorted level) is the
    baseline."""

    def __init__(self, spec: DesignSpec, meta: pd.DataFrame, types: Dict[str, str]):
        self.spec = spec
        self.types = types
        self.levels: Dict[str, List[str]] = {}
        self.centres: Dict[str, float] = {}
        for f in spec.factors:
            if types[f] == "continuous":
                self.centres[f] = float(pd.to_numeric(meta[f], errors="coerce").mean())
            else:
                levels = _sorted_levels(meta[f])
                ref = spec.reference.get(f)
                if ref in levels:
                    levels = [ref] + [lv for lv in levels if lv != ref]
                self.levels[f] = levels
        self.columns: List[str] = ["(Intercept)"]
        self._main: Dict[str, List[int]] = {}
        for f in spec.factors:
            start = len(self.columns)
            if types[f] == "continuous":
                self.columns.append(f)
            else:
                self.columns += [f"{f}[{lv}]" for lv in self.levels[f][1:]]
            self._main[f] = list(range(start, len(self.columns)))
        self._inter: List[Tuple[str, str, List[Tuple[int, int]]]] = []
        for a, b in spec.interactions:
            pairs = []
            for i in self._main[a]:
                for j in self._main[b]:
                    pairs.append((i, j))
                    self.columns.append(f"{self.columns[i]}:{self.columns[j]}")
            self._inter.append((a, b, pairs))

    def row(self, values: Dict[str, object]) -> np.ndarray:
        x = np.zeros(len(self.columns))
        x[0] = 1.0
        for f in self.spec.factors:
            cols = self._main[f]
            if self.types[f] == "continuous":
                x[cols[0]] = float(values[f]) - self.centres[f]
            else:
                lv = str(values[f])
                if lv != self.levels[f][0]:
                    x[cols[self.levels[f].index(lv) - 1]] = 1.0
        k = len(self.columns) - sum(len(p) for _, _, p in self._inter)
        for _, _, pairs in self._inter:
            for i, j in pairs:
                x[k] = x[i] * x[j]
                k += 1
        return x

    def matrix(self, meta: pd.DataFrame) -> np.ndarray:
        if not self.spec.factors:  # intercept-only model: nothing to compare
            return np.ones((len(meta), 1))
        return np.vstack([self.row(r) for r in meta[self.spec.factors].to_dict("records")])


def _sorted_levels(s: pd.Series) -> List[str]:
    vals = s.dropna()
    num = pd.to_numeric(vals, errors="coerce")
    uniq = pd.unique(vals.astype(str))
    if num.notna().all():
        order = sorted(set(zip(num.to_numpy(), vals.astype(str).to_numpy())))
        out = []
        for _, lv in order:
            if lv not in out:
                out.append(lv)
        return out
    return sorted(uniq)


def factor_types(spec: DesignSpec, meta: pd.DataFrame) -> Dict[str, str]:
    types = md.infer_variable_types(meta, spec.factors, {c: "continuous" for c in spec.continuous})
    return types


def nested_factors(meta: pd.DataFrame, factors: Sequence[str]) -> Dict[str, str]:
    """``{coarse: fine}`` for categorical factors that are constant within each level of another
    factor (e.g. lineage within organism, or a relabelled copy of a factor)."""
    out: Dict[str, str] = {}
    for a in factors:
        for b in factors:
            if a == b or b in out or a in out:
                continue
            sub = meta[[a, b]].astype(str)
            if (sub.groupby(b)[a].nunique() <= 1).all():
                na, nb = sub[a].nunique(), sub[b].nunique()
                if na < nb or (na == nb and factors.index(a) > factors.index(b)):
                    out[a] = b
    return out


def _drop_nested_factors(spec: DesignSpec, meta: pd.DataFrame, types: Dict[str, str]) -> Tuple[DesignSpec, List[str]]:
    """Remove fixed factors that are constant within another fixed factor.

    Their columns lie in the span of the finer factor's columns, and a comparison of their
    levels would compare specific units of the finer factor (pseudo-replication). The way to
    test such a factor is to declare the finer factor as the block instead."""
    cat = [f for f in spec.factors if types.get(f) == "categorical"]
    nested = nested_factors(meta, cat)
    if not nested:
        return spec, []
    notes, skipped = list(spec.notes), []
    for a, b in nested.items():
        msg = (f"'{a}' is constant within each level of '{b}', so it is not tested as a separate fixed factor "
               f"(its comparisons would compare specific '{b}' levels). To test '{a}' across '{b}' levels, use "
               f"design: {{factors: [{a}, ...], block: [{b}]}} without '{b}' in factors.")
        log.warning(f"[design] {msg}")
        notes.append(msg)
    keep = [f for f in spec.factors if f not in nested]
    inter = [(x, y) for x, y in spec.interactions if x not in nested and y not in nested]
    contrasts = {}
    for name, text in spec.contrasts.items():
        if any(re.search(rf"(?<![\w.]){re.escape(a)}\s*(\[|=)", text) for a in nested):
            skipped.append(f"contrast: {name} (uses a factor removed as nested: {', '.join(nested)})")
        else:
            contrasts[name] = text
    new = replace(spec, factors=keep, continuous=[c for c in spec.continuous if c in keep], interactions=inter,
                  contrasts=contrasts, notes=notes,
                  reference={f: lv for f, lv in spec.reference.items() if f in keep})
    return new, skipped


def unsampled_combinations(spec: DesignSpec, meta: pd.DataFrame, types: Dict[str, str]) -> List[str]:
    """Plain-language notes on level combinations of two categorical factors, not declared as an
    interaction, that were never sampled. Their comparisons average over the model's predictions
    for those combinations, which assume the two factors' effects add up."""
    cat = [f for f in spec.factors if types.get(f) == "categorical"]
    declared = {frozenset(p) for p in spec.interactions}
    notes = []
    for a, b in itertools.combinations(cat, 2):
        if frozenset((a, b)) in declared:
            continue
        sub = meta[[a, b]].astype(str)
        seen = set(map(tuple, sub.to_numpy()))
        la, lb = _sorted_levels(meta[a]), _sorted_levels(meta[b])
        missing = [(x, y) for x in la for y in lb if (x, y) not in seen]
        if not missing:
            continue
        by_a: Dict[str, List[str]] = {}
        by_b: Dict[str, List[str]] = {}
        for x, y in missing:
            by_a.setdefault(x, []).append(y)
            by_b.setdefault(y, []).append(x)
        if len(by_a) <= len(by_b):
            parts = [f"{a}={x} was never sampled at {b}={', '.join(ys)}" for x, ys in by_a.items()]
        else:
            parts = [f"{b}={y} was never sampled at {a}={', '.join(xs)}" for y, xs in by_b.items()]
        notes.append(f"{'; '.join(parts)}. Comparisons of {a} and of {b} average over the model's prediction for "
                     f"these combinations, which assumes the {a} difference is the same at every {b} (the design "
                     f"has no {a} × {b} interaction).")
    return notes


def build_model(spec: DesignSpec, metadata: pd.DataFrame, sample_ids: Sequence[str]) -> ModelDesign:
    """Model matrix, block and comparisons for the given samples (rows of ``metadata``)."""
    sample_ids = [s for s in map(str, sample_ids) if s in set(metadata.index.astype(str))]
    meta = metadata.copy()
    meta.index = meta.index.astype(str)
    meta = meta.loc[sample_ids]
    used = list(spec.factors) + list(spec.block)
    keep = meta[used].notna().all(axis=1).to_numpy()
    if not keep.all():
        log.warning(f"[design] {int((~keep).sum())} samples lack a value for {used} and are not tested.")
    meta = meta.loc[keep]
    sample_ids = list(meta.index)
    types = factor_types(spec, meta)
    spec, dropped_contrasts = _drop_nested_factors(spec, meta, types)
    for f in spec.factors:
        if types[f] == "categorical" and meta[f].astype(str).nunique() < 2:
            raise ValueError(f"design factor '{f}' has a single level in these samples")
    for f, lv in spec.reference.items():
        if types[f] != "categorical":
            raise ValueError(f"design.reference names '{f}', which is continuous (a slope has no reference level)")
        if lv not in _sorted_levels(meta[f]):
            raise ValueError(f"design.reference: level '{lv}' of '{f}' is not among these samples")
    unsampled = unsampled_combinations(spec, meta, types)
    for n in unsampled:
        log.warning(f"[design] {n}")
    spec = replace(spec, notes=list(spec.notes) + unsampled)
    coder = _Coder(spec, meta, types)
    X_full = coder.matrix(meta)
    # drop aliased columns (e.g. interaction cells that were never sampled)
    _, R, piv = linalg.qr(X_full, mode="economic", pivoting=True)
    tol = np.abs(R[0, 0]) * max(X_full.shape) * np.finfo(float).eps * 100 if R.size else 0
    rank = int((np.abs(np.diag(R)) > tol).sum())
    kept = sorted(piv[:rank])
    if rank < X_full.shape[1]:
        dropped = [coder.columns[i] for i in sorted(piv[rank:])]
        log.warning(f"[design] model columns not estimable from these samples (dropped): {dropped}")
    X = X_full[:, kept]
    if X.shape[0] - X.shape[1] < 1:
        raise ValueError(f"design {spec.formula()} leaves no residual degrees of freedom "
                         f"({X.shape[0]} samples, {X.shape[1]} coefficients)")
    to_reduced = np.linalg.pinv(X_full) @ X           # L_full @ to_reduced = L on kept columns
    proj = np.linalg.pinv(X_full) @ X_full             # L estimable iff L @ proj == L
    block_ids = None
    if spec.block:
        block_ids = meta[spec.block].astype(str).agg("|".join, axis=1).to_numpy()
        sizes = pd.Series(block_ids).value_counts()
        if (sizes <= 1).all():
            log.warning(f"[design] every block ({'+'.join(spec.block)}) contains one sample: no repeated measures; "
                        "block ignored.")
            block_ids = None
        elif len(sizes) < 3:
            raise ValueError(f"design.block {spec.block} defines only {len(sizes)} blocks; at least 3 are needed")
    builder = _ComparisonBuilder(spec, coder, types, meta, proj, to_reduced)
    comparisons, skipped = builder.build()
    skipped = dropped_contrasts + skipped
    return ModelDesign(spec, sample_ids, X, [coder.columns[i] for i in kept], types, coder.levels, block_ids,
                       comparisons, skipped, meta[list(dict.fromkeys(used))].astype(str))


# ---- comparisons -----------------------------------------------------------------------------

class _ComparisonBuilder:
    def __init__(self, spec, coder: _Coder, types, meta, proj, to_reduced):
        self.spec, self.coder, self.types, self.meta = spec, coder, types, meta
        self.proj, self.to_reduced = proj, to_reduced
        self.cat = [f for f in spec.factors if types[f] == "categorical"]
        self.skipped: List[str] = []

    # estimated marginal mean (row vector in full coefficients)
    def emm(self, cond: Dict[str, str]) -> np.ndarray:
        for f, lv in cond.items():
            if f not in self.spec.factors:
                raise ValueError(f"contrast refers to '{f}', which is not a design factor")
            if self.types[f] == "categorical" and str(lv) not in self.coder.levels[f]:
                raise ValueError(f"contrast refers to level '{lv}' of '{f}'; levels are {self.coder.levels[f]}")
            if self.types[f] == "continuous":
                raise ValueError(f"'{f}' is continuous; it cannot be fixed at a level in a contrast")
        free = [f for f in self.cat if f not in cond]
        rows = []
        for combo in itertools.product(*[self.coder.levels[f] for f in free]) if free else [()]:
            values = dict(cond)
            values.update(dict(zip(free, combo)))
            for f in self.spec.factors:
                if self.types[f] == "continuous":
                    values[f] = self.coder.centres[f]
            rows.append(self.coder.row(values))
        return np.mean(rows, axis=0)

    def slope(self, f: str, cond: Dict[str, str]) -> np.ndarray:
        free = [g for g in self.cat if g not in cond]
        rows = []
        for combo in itertools.product(*[self.coder.levels[g] for g in free]) if free else [()]:
            values = dict(cond)
            values.update(dict(zip(free, combo)))
            for g in self.spec.factors:
                if self.types[g] == "continuous":
                    values[g] = self.coder.centres[g]
            hi = dict(values)
            hi[f] = self.coder.centres[f] + 1.0
            rows.append(self.coder.row(hi) - self.coder.row(values))
        return np.mean(rows, axis=0)

    def make(self, variable: str, label: str, L_full: np.ndarray, named: bool = False, meaning: str = "",
             sides=None) -> Optional[Comparison]:
        L_full = np.atleast_2d(L_full)
        if not np.allclose(L_full @ self.proj, L_full, atol=1e-8):
            self.skipped.append(f"{variable}: {label} (not estimable from the sampled combinations)")
            return None
        L = L_full @ self.to_reduced
        # drop linearly dependent rows (F tests)
        if L.shape[0] > 1:
            _, s, vt = np.linalg.svd(L, full_matrices=False)
            r = int((s > s[0] * 1e-10).sum()) if s.size and s[0] > 0 else 0
            if r == 0:
                self.skipped.append(f"{variable}: {label} (zero contrast)")
                return None
            if r < L.shape[0]:
                L = vt[:r] * s[:r, None]
        return Comparison(variable, label, L, "t" if L.shape[0] == 1 else "F", named, meaning, sides)

    def build(self) -> Tuple[List[Comparison], List[str]]:
        out: List[Comparison] = []

        def add(c):
            if c is not None:
                out.append(c)

        # every two-level effect is a later level minus an earlier one (the reference comes first)
        for f in self.spec.factors:
            if self.types[f] == "continuous":
                add(self.make(f, "slope", self.slope(f, {}), meaning=f"change per unit of {f}"))
                continue
            lv = self.coder.levels[f]
            means = [self.emm({f: a}) for a in lv]
            if len(lv) > 2:
                add(self.make(f, "omnibus", np.vstack([means[k] - means[0] for k in range(1, len(lv))]),
                              meaning=f"any difference among the {len(lv)} levels of {f}"))
            for i, j in itertools.combinations(range(len(lv)), 2):
                add(self.make(f, md_pair_label(lv[j], lv[i]), means[j] - means[i],
                              meaning=f"{lv[j]} minus {lv[i]}", sides=({f: lv[j]}, {f: lv[i]})))
        for a, b in self.spec.interactions:
            name = f"{a}{INTERACTION_SEP}{b}"
            ta, tb = self.types[a], self.types[b]
            if ta == "categorical" and tb == "categorical":
                la, lb = self.coder.levels[a], self.coder.levels[b]
                rows = []
                for i in range(1, len(la)):
                    for j in range(1, len(lb)):
                        rows.append(self.emm({a: la[i], b: lb[j]}) - self.emm({a: la[i], b: lb[0]})
                                    - self.emm({a: la[0], b: lb[j]}) + self.emm({a: la[0], b: lb[0]}))
                if len(rows) == 1:
                    meaning = (f"({la[1]} minus {la[0]} at {b}={lb[1]}) minus ({la[1]} minus {la[0]} at "
                               f"{b}={lb[0]})")
                else:
                    meaning = f"whether the {a} differences change with {b}"
                add(self.make(name, "interaction", np.vstack(rows), meaning=meaning))
                for bl in lb:  # simple effects of the first factor within each level of the second
                    for i, j in itertools.combinations(range(len(la)), 2):
                        add(self.make(name, f"{md_pair_label(la[j], la[i])} | {b}={bl}",
                                      self.emm({a: la[j], b: bl}) - self.emm({a: la[i], b: bl}),
                                      meaning=f"{la[j]} minus {la[i]} at {b}={bl}",
                                      sides=({a: la[j], b: bl}, {a: la[i], b: bl})))
            elif ta == "continuous" and tb == "continuous":
                k = self.coder.columns.index(f"{a}:{b}")
                e = np.zeros(len(self.coder.columns))
                e[k] = 1.0
                add(self.make(name, "interaction", e, meaning=f"change in the slope of {a} per unit of {b}"))
            else:
                c, f = (a, b) if ta == "continuous" else (b, a)
                lv = self.coder.levels[f]
                slopes = [self.slope(c, {f: x}) for x in lv]
                meaning = (f"slope of {c} at {f}={lv[1]} minus slope at {f}={lv[0]}" if len(lv) == 2
                           else f"whether the slope of {c} differs among the levels of {f}")
                add(self.make(name, "interaction", np.vstack([slopes[k] - slopes[0] for k in range(1, len(lv))]),
                              meaning=meaning))
                for x, s in zip(lv, slopes):
                    add(self.make(name, f"slope of {c} | {f}={x}", s, meaning=f"change per unit of {c} at {f}={x}"))
        for cname, text in self.spec.contrasts.items():
            L = parse_contrast(text, self)
            add(self.make("contrast", cname, L, named=True, meaning=text))
        return out, self.skipped


def md_pair_label(a: str, b: str) -> str:
    return f"{a}{PAIR_SEP}{b}"


# ---- contrast parser ------------------------------------------------------------------------

class ContrastSyntaxError(ValueError):
    pass


def parse_contrast(text: str, builder: _ComparisonBuilder) -> np.ndarray:
    """Parse ``factor[level]`` combinations with ``+ - * /``, numbers, parentheses and
    ``| factor=level, ...`` conditions into a full-coefficient row vector.

    The weights of the marginal means must sum to zero (a contrast)."""
    p = _Parser(text, builder)
    vec, wsum = p.parse()
    if abs(wsum) > 1e-9:
        raise ContrastSyntaxError(f"contrast '{text}': the weights of the means sum to {wsum:g}, not 0 "
                                  "(a contrast compares means, e.g. a[x] - a[y])")
    return vec


class _Parser:
    def __init__(self, text: str, builder: _ComparisonBuilder):
        self.s = text
        self.i = 0
        self.b = builder

    def error(self, msg):
        raise ContrastSyntaxError(f"contrast '{self.s}': {msg} (at position {self.i})")

    def ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def peek(self):
        self.ws()
        return self.s[self.i] if self.i < len(self.s) else ""

    def parse(self):
        vec, w = self.group({})
        if self.peek():
            self.error(f"unexpected '{self.peek()}'")
        return vec, w

    def group(self, cond):
        """sum ['|' conditions] — conditions apply to everything in the group."""
        start = self.i
        depth, j = 0, self.i
        bar = None
        while j < len(self.s):  # find a '|' at this nesting level
            ch = self.s[j]
            if ch == "(" or ch == "[":
                depth += 1
            elif ch == ")" or ch == "]":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "|" and depth == 0:
                bar = j
                break
            j += 1
        local = dict(cond)
        end = None
        if bar is not None:
            k = bar + 1
            depth = 0
            while k < len(self.s):
                if self.s[k] == "(":
                    depth += 1
                elif self.s[k] == ")":
                    if depth == 0:
                        break
                    depth -= 1
                k += 1
            local.update(self._conditions(self.s[bar + 1:k]))
            end = k
            sub = _Parser(self.s[start:bar], self.b)
            vec, w = sub.sum(local)
            if sub.peek():
                sub.error(f"unexpected '{sub.peek()}'")
            self.i = end
            return vec, w
        return self.sum(local)

    def _conditions(self, text):
        out = {}
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                self.error(f"condition '{part}' must look like factor=level")
            f, lv = (x.strip() for x in part.split("=", 1))
            out[f] = lv
        return out

    def sum(self, cond):
        vec, w = self.prod(cond)
        while self.peek() in ("+", "-"):
            op = self.s[self.i]
            self.i += 1
            v2, w2 = self.prod(cond)
            vec, w = (vec + v2, w + w2) if op == "+" else (vec - v2, w - w2)
        return vec, w

    def prod(self, cond):
        scale = 1.0
        if self.peek() and (self.peek().isdigit() or self.peek() == "."):
            scale = self.number()
            if self.peek() != "*":
                self.error("expected '*' after a number")
            self.i += 1
        vec, w = self.unary(cond)
        while self.peek() in ("*", "/"):
            op = self.s[self.i]
            self.i += 1
            num = self.number()
            scale = scale * num if op == "*" else scale / num
        return vec * scale, w * scale

    def number(self):
        self.ws()
        m = re.match(r"\d+(\.\d*)?|\.\d+", self.s[self.i:])
        if not m:
            self.error("expected a number")
        self.i += m.end()
        return float(m.group(0))

    def unary(self, cond):
        if self.peek() == "-":
            self.i += 1
            v, w = self.unary(cond)
            return -v, -w
        if self.peek() == "(":
            self.i += 1
            v, w = self.group(cond)
            if self.peek() != ")":
                self.error("missing ')'")
            self.i += 1
            return v, w
        return self.atom(cond)

    def atom(self, cond):
        self.ws()
        m = re.match(r"[A-Za-z_][\w.]*", self.s[self.i:])
        if not m:
            self.error("expected factor[level]")
        f = m.group(0)
        self.i += m.end()
        if self.peek() != "[":
            self.error(f"expected '[' after '{f}'")
        close = self.s.find("]", self.i)
        if close < 0:
            self.error("missing ']'")
        lv = self.s[self.i + 1:close].strip()
        self.i = close + 1
        local = dict(cond)
        if f in local and local[f] != lv:
            self.error(f"'{f}[{lv}]' conflicts with the condition {f}={local[f]}")
        local[f] = lv
        return self.b.emm(local), 1.0

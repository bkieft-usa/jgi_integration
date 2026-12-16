"""Read-only access to an explorer bundle (parquet files written by tools.explorer_bundle)."""
from __future__ import annotations

import json
import os
import re
import threading
from functools import lru_cache
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from explorer import bait as bt
from tools.design import INTERACTION_SEP, PAIR_SEP
from tools.explorer_bundle import network as net

SUPPORTED_SCHEMA = 9
JOINT = "joint"
# the one set test per kind of set (tools.explorer_bundle.build.SET_TEST)
SET_TEST_OF = {"group": "fry", "term": "camera"}
RHO_HIGH = 0.95       # a within-block correlation this high gets a warning (repeated samples are near copies)
MIN_DF_PRIOR = 1.0    # a prior df below this gets a warning (almost no variance information shared)
# what each set test is called in the explorer (the bundle stores limma's names, fry and camera)
SET_TEST_LABEL = {"fry": "set test (self-contained)", "camera": "set test (competitive)"}
ID_COLUMNS = {"sample_id", "unique_group"}


DTYPE_ORDER = ("tx", "px", "mx")   # genes, then proteins, then metabolites, wherever data types are listed
# the run's own network, by grouping method: (name used in captions, label of its edge weights)
OWN_NETWORKS = {"network_modules": ("correlation network", "r"),
                "leiden_knn": ("cosine-similarity nearest-neighbour graph", "cosine")}


def _read(bundle_dir: str, name: str, index: Optional[str] = None) -> pd.DataFrame:
    path = os.path.join(bundle_dir, f"{name}.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if index and index in df.columns:
        df = df.set_index(index)
    return df


MAX_FAMILY_NODES = 150   # molecular-family view: the members nearest the feature (network hops) past this
CONTEXT_COLUMNS = ["feature_id", "neighbor", "kind", "cosine", "gene_distance", "bp_gap", "same_strand"]


def _context_adjacency(edges: pd.DataFrame) -> pd.DataFrame:
    """Both directions of every context edge (molecular network, genome neighbourhood)."""
    if edges is None or edges.empty:
        return pd.DataFrame(columns=CONTEXT_COLUMNS)
    fwd = edges.rename(columns={"source": "feature_id", "target": "neighbor"})
    rev = edges.rename(columns={"target": "feature_id", "source": "neighbor"})
    return pd.concat([fwd, rev], ignore_index=True)[CONTEXT_COLUMNS]


def contrast_label(contrast: str) -> str:
    """Readable name of a stored comparison label."""
    if contrast == "omnibus":
        return "all levels (F test)"
    if contrast == "interaction":
        return "interaction"
    return contrast


def _group_list(groups, counts, top: int = 3) -> str:
    """'g1 (4), g2 (2), +3 more': Data Groups with their counts, the first ``top`` named."""
    items = [f"{g} ({int(k)})" for g, k in zip(groups, counts)]
    return ", ".join(items[:top]) + (f", +{len(items) - top} more" if len(items) > top else "")


def and_list(items) -> str:
    """``a``, ``a and b``, ``a, b, and c``: a list of items for display (serial comma from three items).
    Empty items are left out."""
    items = [str(i) for i in items if i != "" and i is not None]
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def reverse_label(label: str) -> str:
    """``"a vs b | f=x"`` -> ``"b vs a | f=x"``."""
    head, sep, cond = label.partition(" | ")
    a, b = head.split(PAIR_SEP, 1)
    return f"{b}{PAIR_SEP}{a}" + (f"{sep}{cond}" if sep else "")


class Bundle:
    """All bundle tables in memory, except associations, which are queried with DuckDB."""

    def __init__(self, bundle_dir: str):
        self.dir = os.path.abspath(bundle_dir)
        with open(os.path.join(self.dir, "manifest.json")) as fh:
            self.manifest: Dict = json.load(fh)
        if self.manifest.get("schema_version") != SUPPORTED_SCHEMA:
            raise ValueError(f"Bundle schema {self.manifest.get('schema_version')} is not supported by this explorer "
                             f"(expects {SUPPORTED_SCHEMA}); rebuild it with `jgi-integrate build-explorer --force`.")
        d = self.dir
        self.samples = _read(d, "samples", "sample_id")
        self.sample_meta = _read(d, "sample_metadata", "sample_id")
        self.similarity = _read(d, "sample_similarity", "sample_id")
        self.features = _read(d, "features", "feature_id")
        self.z = _read(d, "abundance_z", "feature_id")
        self.logab = _read(d, "abundance_log", "feature_id")
        self.ann = _read(d, "annotations_long")
        self.terms = _read(d, "terms", "entity_id")
        self.groups = _read(d, "groups", "group")
        self.eig = _read(d, "group_eigengenes", "group")
        self.term_eig = _read(d, "term_eigengenes", "entity_id")
        self.term_groups = _read(d, "term_groups")
        self.feature_edges = _read(d, "feature_edges")
        native_path = os.path.join(d, "native_structure.json")
        self.native = json.load(open(native_path)) if os.path.exists(native_path) else None
        self._assoc_path = os.path.join(d, "associations.parquet")
        self._db = duckdb.connect(database=":memory:")
        self._db.execute(f"CREATE VIEW assoc AS SELECT * FROM read_parquet('{self._assoc_path}')")
        self._lock = threading.Lock()

        self.ann_types: List[Dict] = self.manifest.get("annotation_types", [])
        self.ann_label = {a["key"]: a["label"] for a in self.ann_types}
        self.detection = _read(d, "detection")
        self._detection_by_feature = self.detection.groupby("feature_id") if len(self.detection) else None
        # experimental design and the models fitted to it
        self.design: Dict = self.manifest.get("design", {})
        self.factor_types: Dict[str, str] = self.manifest.get("factor_types", {})
        self.variables: List[str] = self.manifest.get("variables", [])        # tested: factors, interactions, contrast
        self.comparisons: List[Dict] = self.manifest.get("comparisons", [])
        self.models: Dict[str, Dict] = self.manifest.get("models", {})
        self.set_info: Dict = self.manifest.get("set_tests", {})
        self.term_covariation: Dict = self.manifest.get("term_covariation", {})
        self.term_enrichment: Dict = self.manifest.get("term_enrichment", {})
        self.plot_variables: List[str] = self._plot_variables()
        present = set(self.features["dtype"].dropna())
        self.dtypes: List[str] = [d for d in DTYPE_ORDER if d in present] + sorted(present - set(DTYPE_ORDER))
        for table in (self.groups, self.terms):   # features per data type, the number of types and a label
            for ds in self.dtypes:
                table[f"n_{ds}"] = table[f"n_{ds}"].fillna(0).astype(int) if f"n_{ds}" in table else 0
            table["n_dtypes"] = (table[[f"n_{ds}" for ds in self.dtypes]] > 0).sum(axis=1) if len(table) else 0
            table["composition"] = self.composition(table)
        self.fdr = float(self.manifest.get("config", {}).get("fdr", 0.05))
        self._ann_by_feature = self.ann.groupby("feature_id") if not self.ann.empty else None
        # the data types whose features carry each annotation type, in data-type order
        pairs = self.ann[["ann_type", "feature_id"]].drop_duplicates() if not self.ann.empty else self.ann
        seen = pairs.assign(dtype=pairs["feature_id"].astype(str).str.split("_").str[0]) \
            .groupby("ann_type")["dtype"].unique() if len(pairs) else pd.Series(dtype=object)
        self.ann_type_dtypes: Dict[str, List[str]] = {
            a["key"]: [d for d in self.dtypes if d in set(seen.get(a["key"], []))] for a in self.ann_types}
        self._members = self.features.dropna(subset=["group"]).groupby("group").groups
        self._search = self._build_search_index()
        net_info = self.manifest.get("network", {})
        self.network_kind: str = net_info.get("kind", "knn")
        self.network_name, self.edge_weight_label = (
            OWN_NETWORKS.get(self.manifest.get("grouping_method"), ("network", "weight")) if self.network_kind == "real"
            else ("derived nearest-neighbour network", "r"))
        self.network_nodes = self.features.index[self.features["x"].notna()]
        self.adj = net.adjacency(self.feature_edges)                       # every edge: neighbours, degree
        self.drawn_edges = net.strongest_edges(self.feature_edges)            # the subset the network plot draws
        self._adj_by_feature = self.adj.groupby("feature_id") if len(self.adj) else None
        dup = self.features.get("duplicate_of", pd.Series("", index=self.features.index)).fillna("")
        self.duplicates = set(self.features.index[dup.astype(str) != ""])
        self.seed = int(self.manifest.get("config", {}).get("seed", 0))
        # shared latent factors (MOFA+)
        self.latent: Dict = self.manifest.get("latent_factors") or {"available": False}
        self.factor_scores = _read(d, "factors", "sample_id")
        self.factor_weights = _read(d, "factor_weights")
        self.factor_design = _read(d, "factor_design")
        self._weights_by_feature = self.factor_weights.groupby("feature_id") if len(self.factor_weights) else None
        # context, display only: molecular families (mx) and genome neighbourhoods (tx/px)
        self.context_edges = _read(d, "context_edges")
        self.gene_coords = _read(d, "gene_coords")
        self.genomic_window = int(self.manifest.get("config", {}).get("genomic_window", 10))
        self.ctx_adj = _context_adjacency(self.context_edges)
        self._ctx_by_feature = self.ctx_adj.groupby("feature_id") if len(self.ctx_adj) else None
        fam = self.features["mol_family"] if "mol_family" in self.features.columns else pd.Series(dtype=object)
        self._families = fam.dropna().groupby(fam.dropna()).groups if fam.notna().any() else {}
        self._gene_pos = (self.gene_coords.drop_duplicates("feature_id").set_index("feature_id")
                          if len(self.gene_coords) else pd.DataFrame())
        self._genes_by_seq = ({s: g.sort_values(["rank", "feature_id"]) for s, g in self.gene_coords.groupby("seqid")}
                              if len(self.gene_coords) else {})

    def _plot_variables(self) -> List[str]:
        """Sample metadata columns to plot by: the design factors first, then the other columns that
        describe samples (not IDs, not constant)."""
        out = [f for f in self.design.get("factors", []) if f in self.sample_meta.columns or f in self.samples.columns]
        n = len(self.sample_meta)
        for c in self.sample_meta.columns:
            if c in out or c in ID_COLUMNS or str(c).startswith("Unnamed"):
                continue
            nun = self.sample_meta[c].nunique(dropna=True)
            if nun < 2 or (n > 2 and nun == n and not pd.api.types.is_numeric_dtype(self.sample_meta[c])):
                continue
            out.append(c)
        return out

    # ---- identity ------------------------------------------------------------------------
    @property
    def title(self) -> str:
        m = self.manifest
        return f"{m.get('project_name', 'Project')}  ·  Dataset_Processing--{m.get('data_processing_hash')}  ·  " \
               f"Analysis--{m.get('analysis_hash')}"

    def term_label(self, entity_id: str, max_len: int = 70) -> str:
        if entity_id not in self.terms.index:
            return entity_id
        r = self.terms.loc[entity_id]
        name = r["term_name"] if isinstance(r["term_name"], str) and r["term_name"] and r["term_name"] != r["term_id"] \
            else ""
        text = f"{r['term_id']} ({name})" if name else str(r["term_id"])
        return text if len(text) <= max_len else text[: max_len - 1] + "…"

    def feature_label(self, fid: str) -> str:
        if fid in self.features.index:
            name = self.features.at[fid, "display_name"]
            if isinstance(name, str) and name:
                return f"{fid} ({name})"
        return fid

    # ---- search ----------------------------------------------------------------------------
    def _build_search_index(self) -> pd.DataFrame:
        parts = []
        f = self.features
        flabel = [f"Feature · {fid}" + (f" · {n}" if isinstance(n, str) and n else "")
                  for fid, n in zip(f.index, f["display_name"])]
        parts.append(pd.DataFrame({"value": "feature:" + f.index, "kind": "feature", "spans": True,
                                   "label": flabel, "hay": flabel}))
        t = self.terms
        if not t.empty:
            tlabel = [f"{self.ann_label.get(a, a)} · {tid}" + (f" · {n}" if isinstance(n, str) and n and n != tid
                                                              else "")
                      for a, tid, n in zip(t["ann_type"], t["term_id"], t["term_name"])]
            parts.append(pd.DataFrame({"value": "term:" + t.index, "kind": "term",
                                       "spans": (t["n_dtypes"] > 1).to_numpy(), "hay": tlabel,
                                       "label": [f"{lab}  ({c})" for lab, c in zip(tlabel, t["composition"])]}))
        g = self.groups      # groups are found by ID only: they are never named after a term
        parts.append(pd.DataFrame({"value": "group:" + g.index, "kind": "group",
                                   "spans": (g["n_dtypes"] > 1).to_numpy(),
                                   "label": [f"Data Group · {gid} ({c})" for gid, c in zip(g.index, g["composition"])],
                                   "hay": [f"Data Group · {gid}" for gid in g.index]}))
        idx = pd.concat(parts, ignore_index=True)
        idx["hay"] = idx["hay"].str.lower()     # searched without the per-data-type counts
        idx["rank"] = idx["kind"].map({"group": 0, "term": 1, "feature": 2})
        # browse order for the lists shown before typing
        size = pd.Series(np.nan, index=idx.index)
        is_g, is_t, is_f = idx["kind"] == "group", idx["kind"] == "term", idx["kind"] == "feature"
        size[is_g] = idx.loc[is_g, "value"].str[6:].map(g["size"]).to_numpy()
        if not t.empty:
            size[is_t] = idx.loc[is_t, "value"].str[5:].map(t["n_features"]).to_numpy()
        fk = idx.loc[is_f, "value"].str[8:]
        size[is_f] = (f["group"].notna().astype(float) * 2 + f["kME"].fillna(0)).reindex(fk).to_numpy()
        self._default_order = idx.assign(_size=size).sort_values(["rank", "_size", "label"],
                                                                ascending=[True, False, True])
        return idx

    def search(self, query: str, kinds: Optional[List[str]] = None, limit: int = 60,
               ann_type: Optional[str] = None, spanning: bool = False) -> List[Dict]:
        """Token search over features, groups and terms; ``ann_type`` restricts terms to one annotation type,
        ``spanning`` groups and terms to those with features of more than one data type."""
        if not query or len(query.strip()) < 2:
            return []
        q = query.strip().lower()
        idx = self._search if not kinds else self._search[self._search["kind"].isin(kinds)]
        if spanning:
            idx = idx[idx["spans"]]
        if ann_type:
            idx = idx[idx["value"].str.startswith(f"term:{ann_type}::")]
        mask = None
        for tok in q.split():  # every word must match, in any order
            m = idx["hay"].str.contains(tok, regex=False)
            mask = m if mask is None else mask & m
        hits = idx[mask]
        exact_id = hits["hay"].str.split(" · ").str[1].str.startswith(q)
        phrase = hits["hay"].str.contains(q, regex=False)
        hits = hits.assign(k1=~exact_id, k2=~phrase).sort_values(["k1", "k2", "rank", "label"]).head(limit)
        return [{"label": l, "value": v} for l, v in zip(hits["label"], hits["value"])]

    DEFAULT_LIMIT = 1000

    def default_options(self, kinds: Optional[List[str]] = None, ann_type: Optional[str] = None,
                        limit: int = DEFAULT_LIMIT, strip_kind: bool = False, spanning: bool = False) -> List[Dict]:
        """What a search dropdown shows before anything is typed: groups (largest first), terms (most
        features first) and features (grouped, most typical first), up to ``limit`` options, ending
        with a disabled hint when more can be found by typing. ``strip_kind`` returns bare values
        (``kegg_module::M00001`` rather than ``term:kegg_module::M00001``); ``spanning`` keeps only the
        groups and terms with features of more than one data type."""
        idx = self._default_order
        if kinds:
            idx = idx[idx["kind"].isin(kinds)]
        if spanning:
            idx = idx[idx["spans"]]
        if ann_type:
            idx = idx[idx["value"].str.startswith(f"term:{ann_type}::")]
        total = len(idx)
        top = idx.head(limit)
        opts = [{"label": l, "value": v.split(":", 1)[1] if strip_kind else v} for l, v in zip(top["label"], top["value"])]
        if total > limit:
            opts.append({"label": f"… {total - limit:,} more: type to search them", "value": "__more__",
                         "disabled": True})
        return opts

    def option_label(self, value: str) -> str:
        """Readable label for a dropdown value (``term:…``, ``feature:…``, ``group:…`` or bare)."""
        kind, key = value.split(":", 1) if value.split(":", 1)[0] in ("term", "feature", "group") else (None, value)
        if kind == "term" or (kind is None and "::" in key):
            return f"{self.ann_label.get(key.split('::', 1)[0], '')} · {self.term_label(key, 110)}".strip(" ·")
        if kind == "group" or (kind is None and key in self.groups.index):
            return f"Data Group · {key} ({self.groups.at[key, 'composition']})" if key in self.groups.index \
                else f"Data Group · {key}"
        return self.feature_label(key)

    def drawn_edges_text(self) -> str:
        """How many of the network's edges the plot draws, when it draws a subset ('' when it draws all)."""
        n, shown = len(self.feature_edges), len(self.drawn_edges)
        if shown >= n:
            return ""
        return (f" To keep the plot responsive it draws {shown:,} of the {n:,} edges: every feature's strongest edges "
                "first (its strongest, then its second strongest, ...). Positions, Data Groups, degree, and neighbours "
                "use all edges.")

    def composition(self, table: pd.DataFrame) -> pd.Series:
        """Features per data type of each row of a group or term table, e.g. '291 tx · 109 mx' (data types
        without features left out)."""
        cols = [f"n_{d}" for d in self.dtypes]
        if not len(table):
            return pd.Series(dtype=str, index=table.index)
        counts = table[cols].to_numpy(dtype=int)
        return pd.Series([" · ".join(f"{n:,} {d}" for d, n in zip(self.dtypes, row) if n > 0) for row in counts],
                         index=table.index)

    def composition_columns(self) -> List[tuple]:
        """Grid columns of the features per data type (``n_tx``, ``n_mx``, ...), sortable."""
        return [(f"n_{d}", d, "int", 70) for d in self.dtypes]

    def with_current(self, opts: List[Dict], current, strip_kind: bool = False) -> List[Dict]:
        """Make sure the selected value(s) are among the options, with readable labels."""
        values = [] if current is None else (current if isinstance(current, list) else [current])
        have = {o["value"] for o in opts}
        extra = [{"label": self.option_label(v), "value": v} for v in values if v and v not in have]
        return extra + opts

    # ---- members & annotations ----------------------------------------------------------------
    def group_members(self, group: str) -> pd.DataFrame:
        ids = self._members.get(group, [])
        return self.features.loc[list(ids)].rename_axis("feature_id")

    def feature_annotations(self, fid: str) -> pd.DataFrame:
        if self._ann_by_feature is None or fid not in self._ann_by_feature.groups:
            return pd.DataFrame(columns=["ann_type", "term_id", "term_name"])
        return self._ann_by_feature.get_group(fid)[["ann_type", "term_id", "term_name"]]

    def term_members(self, entity_id: str) -> pd.DataFrame:
        at, tid = entity_id.split("::", 1)
        ids = self.ann.loc[(self.ann["ann_type"] == at) & (self.ann["term_id"] == tid), "feature_id"].unique()
        return self.features.reindex(ids).dropna(how="all").rename_axis("feature_id")

    def term_groups_in(self, group: str) -> pd.DataFrame:
        """The Knowledge Groups with features in Data Group ``group`` (counts, no test; one feature per
        compound): ``entity_id, term_name, ann_type, annotation, k, k_<dtype>..., K, share`` (k / K, the share
        of the Knowledge Group's features held here), ``elsewhere`` (the other Data Groups holding its
        features, largest first) and ``ungrouped`` (its features in no Data Group), most features first."""
        tg = self.term_groups
        here = tg[tg["group"] == group]
        if here.empty:
            return here.assign(entity_id=[], term_name=[], annotation=[], share=[], elsewhere=[], ungrouped=[])
        keys = ["ann_type", "term_id"]
        rows = tg.merge(here[keys], on=keys)
        other = rows[rows["group"] != group].sort_values("k", ascending=False)
        text = other.groupby(keys).apply(lambda r: _group_list(r["group"], r["k"]), include_groups=False)
        out = here.copy()
        idx = pd.MultiIndex.from_frame(out[keys])
        out["elsewhere"] = text.reindex(idx).fillna("").to_numpy()
        out["ungrouped"] = (out["K"] - rows.groupby(keys)["k"].sum().reindex(idx).to_numpy()).astype(int)
        out["share"] = out["k"] / out["K"]
        out["entity_id"] = out["ann_type"] + "::" + out["term_id"].astype(str)
        out["term_name"] = out["entity_id"].map(self.terms["term_name"]).fillna("")
        out["annotation"] = out["ann_type"].map(self.ann_label)
        return out.sort_values(["k", "share"], ascending=False).reset_index(drop=True)

    def term_groups_of(self, entity_id: str) -> pd.DataFrame:
        """The Data Groups holding Knowledge Group ``entity_id``'s features (``group, k, k_<dtype>..., K,
        share``; one feature per compound), most features first."""
        at, tid = entity_id.split("::", 1)
        tg = self.term_groups
        out = tg[(tg["ann_type"] == at) & (tg["term_id"].astype(str) == tid)]
        return out.assign(share=out["k"] / out["K"]).sort_values("k", ascending=False).reset_index(drop=True)

    # ---- design ------------------------------------------------------------------------------
    def variable_label(self, variable: str) -> str:
        if variable == "contrast":
            return "named contrasts (design.contrasts)"
        if INTERACTION_SEP in variable:
            return f"{variable} (interaction)"
        if self.factor_types.get(variable) == "continuous":
            return f"{variable} (continuous)"
        return variable

    def variable_options(self) -> List[Dict]:
        """Tested design variables (factors, interactions, named contrasts)."""
        return [{"label": self.variable_label(v), "value": v} for v in self.variables]

    def plot_variable_options(self) -> List[Dict]:
        return [{"label": v, "value": v} for v in self.plot_variables]

    def split_variable_options(self, frame: Optional[pd.DataFrame] = None) -> List[Dict]:
        """Categorical metadata variables (2-12 levels) of ``frame`` (default: the integrated matrix's
        columns), to split a profile by a second variable."""
        frame = frame if frame is not None else self.samples
        out = []
        for v in self.plot_variables:
            if v not in frame.columns or self.factor_types.get(v) == "continuous":
                continue
            col = frame[v].dropna()
            n = col.nunique()
            if 2 <= n <= 12 and not (pd.api.types.is_numeric_dtype(col) and n > 8):
                out.append({"label": v, "value": v})
        return out

    def comparisons_for(self, variable: str) -> List[Dict]:
        return [c for c in self.comparisons if c["variable"] == variable]

    def comparison(self, variable: str, label: str) -> Optional[Dict]:
        return next((c for c in self.comparisons if c["variable"] == variable and c["label"] == label), None)

    def comparison_options(self, variable: str) -> List[Dict]:
        out = []
        for c in self.comparisons_for(variable):
            text = contrast_label(c["label"])
            if c["label"] == "interaction":
                text += (f": {c['meaning']}" if c["kind"] == "t" and c.get("meaning")
                         else f" (F test, {c['df']} df)")
            out.append({"label": text, "value": c["label"]})
        return out

    def comparison_notes(self, variable: str, label: str, sign: int = 1, entity: str = "feature") -> List[str]:
        """Plain-language note for one comparison: what the effect is."""
        c = self.comparison(variable, label)
        if not c:
            return []
        notes = []
        m = c.get("meaning") or ""
        inter = re.match(r"^\((.+) minus (.+) at (.+)\) minus \(.+ at (.+)\)$", m)
        if c.get("named"):
            pass
        elif inter:
            a, b, hi, lo = inter.groups()
            notes.append(f"Effect = {m}. Positive: the {a} minus {b} difference is larger at {hi} than at {lo}.")
        elif c["kind"] == "t" and " minus " in m:
            head, sep, cond = m.partition(" at ")
            a, b = head.split(" minus ", 1)
            if sign < 0:
                a, b = b, a
            scale = "factor score" if entity == "factor" else "log2 scale"
            notes.append(f"Effect = {a} minus {b}{' at ' + cond if sep else ''} ({scale}). Positive: higher in {a}.")
        elif m:
            notes.append(f"Effect = {m}.")
        return notes

    def is_pairwise(self, variable: str, label: str) -> bool:
        """A 1-df comparison of two levels whose direction can be reversed."""
        c = self.comparison(variable, label)
        return bool(c) and c["kind"] == "t" and variable != "contrast" and PAIR_SEP in label.partition(" | ")[0]

    def adjusted_for(self, variable: str) -> List[str]:
        """Design factors other than those in ``variable`` (comparisons are adjusted for them)."""
        own = set(variable.split(INTERACTION_SEP)) if variable != "contrast" else set(self.design.get("factors", []))
        return [f for f in self.design.get("factors", []) if f not in own]

    def effect_axis_label(self, entity_type: str, variable: str, label: str) -> str:
        if entity_type == "factor":
            base = "factor score slope (per unit)" if "slope" in label else "factor score difference"
        elif entity_type == "feature":
            base = "slope (log2 per unit)" if "slope" in label else "log2 FC"
        else:
            base = "mean member slope (log2 per unit)" if "slope" in label else "mean member log2 FC"
        adj = self.adjusted_for(variable)
        return f"{base}: {label}" + (f" (adjusted for {', '.join(adj)})" if adj else "")

    def model_warnings(self) -> List[str]:
        """Problems with a data type's model fit, one warning each (none when the fit looks sound):

        * within-block correlation not estimated, not positive (samples of one unit are no more alike than
          samples of different units: is the block right?), or at least ``RHO_HIGH`` (repeated samples of a
          unit are near copies, so comparisons between units rest on the number of units);
        * prior df below ``MIN_DF_PRIOR`` (the features' variances differ so much that almost nothing is
          borrowed between them) or infinite (they vary less than chance allows, so every feature gets the
          trend's variance: often a sign of imputation or scaling that made features alike)."""
        out = []
        for ds, m in self.models.items():
            label = ds
            if m.get("block"):
                rho = m.get("block_correlation")
                where = f"{label}: the within-block correlation (block {m['block']}, {m.get('n_blocks')} units)"
                if rho is None or not np.isfinite(rho):
                    out.append(f"{where} could not be estimated; samples were treated as independent.")
                elif rho <= 0:
                    out.append(f"{where} is {rho:.2f}: repeated samples of one unit are no more alike than samples of "
                               "different units. Check that the block names the unit that was sampled repeatedly.")
                elif rho >= RHO_HIGH:
                    out.append(f"{where} is {rho:.2f}: repeated samples of one unit are near copies, so comparisons "
                               f"between units rest on the {m.get('n_blocks')} units alone.")
            if m.get("df_prior_infinite"):
                out.append(f"{label}: the prior df is infinite. The features' variances vary less than chance alone "
                           "would make them, so every feature was given the variance of the abundance trend. This "
                           "often follows imputation, scaling, or filtering that made the features alike: check the "
                           "data processing.")
            elif m.get("df_prior") is not None and m["df_prior"] < MIN_DF_PRIOR:
                out.append(f"{label}: the prior df is {m['df_prior']:.2f}. The features' variances differ so much that "
                           "almost nothing is borrowed between them, so the tests rest on each feature's own "
                           "variance and have little power with few samples. Outlying samples or a mix of very "
                           "different features can cause this.")
        return out

    def set_dtypes(self) -> List[str]:
        """Data types of the set tests: ``joint`` first when the joint test was run."""
        return ([JOINT] if self.set_info.get("joint") else []) + list(self.models)

    # ---- associations (DuckDB) ----------------------------------------------------------------
    def _query(self, sql: str, params: list) -> pd.DataFrame:
        with self._lock:
            return self._db.execute(sql, params).fetchdf()

    @lru_cache(maxsize=64)
    def contrasts(self, entity_type: str, variable: str) -> List[str]:
        df = self._query("SELECT DISTINCT contrast FROM assoc WHERE entity_type = ? AND variable = ? ORDER BY contrast",
                         [entity_type, variable])
        return df["contrast"].tolist()

    def resolve_pair(self, entity_type: str, variable: str, a: str, b: str):
        """``(stored contrast, sign)``: pairwise comparisons are stored once per pair; ``sign = -1``
        when the request is the reverse of the stored direction."""
        cs = set(self.contrasts(entity_type, variable))
        if f"{a}{PAIR_SEP}{b}" in cs:
            return f"{a}{PAIR_SEP}{b}", 1
        if f"{b}{PAIR_SEP}{a}" in cs:
            return f"{b}{PAIR_SEP}{a}", -1
        return None, 1

    def associations_for(self, entity_type: str, entity_id: str) -> pd.DataFrame:
        df = self._query("SELECT * FROM assoc WHERE entity_type = ? AND entity_id = ? ORDER BY p",
                         [entity_type, entity_id])
        df["comparison"] = df["contrast"].map(contrast_label)
        return df

    def association_table(self, entity_type: str, variable: str, contrast: str, sign: int = 1,
                          test: Optional[str] = None, ann_type: Optional[str] = None,
                          dtype: Optional[str] = None) -> pd.DataFrame:
        sql = "SELECT * FROM assoc WHERE entity_type = ? AND variable = ? AND contrast = ?"
        params: list = [entity_type, variable, contrast]
        if test:
            sql += " AND test = ?"
            params.append(test)
        if ann_type:
            sql += " AND starts_with(entity_id, ?)"
            params.append(ann_type + "::")
        if dtype:
            sql += " AND dtype = ?"
            params.append(dtype)
        df = self._query(sql, params)
        if sign == -1 and len(df):
            df[["effect", "statistic"]] = -df[["effect", "statistic"]]
            df["contrast"] = reverse_label(contrast)
        return df

    # ---- shared latent factors -----------------------------------------------------------------
    @property
    def factors_available(self) -> bool:
        return bool(self.latent.get("available")) and not self.factor_scores.empty

    @property
    def factor_names(self) -> List[str]:
        return [f["factor"] for f in self.latent.get("factors", [])] if self.factors_available else []

    def factor_info(self, factor: str) -> Dict:
        return next((f for f in self.latent.get("factors", []) if f["factor"] == factor), {})

    def factor_label(self, factor: str) -> str:
        """``LF1 · shared`` (``LF3 · tx-specific``)."""
        cls = self.factor_info(factor).get("factor_class")
        return f"{factor} · {cls}" if cls else factor

    def factor_options(self) -> List[Dict]:
        return [{"label": self.factor_label(f), "value": f} for f in self.factor_names]

    def factor_summary(self) -> pd.DataFrame:
        """One row per factor: class, stability, variance explained per data type and in total, design
        R2 and strongest design association."""
        rows = []
        dtypes = self.latent.get("dtypes", [])
        for f in self.latent.get("factors", []) if self.factors_available else []:
            r2 = f.get("r2", {})
            best = (f"{f['best_variable']}: {contrast_label(f['best_contrast'])}"
                    if f.get("best_variable") else None)
            rows.append({"factor": f["factor"], "factor_class": f.get("factor_class"), "stability": f.get("stability"),
                         **{f"r2_{ds}": r2.get(ds) for ds in dtypes},
                         "r2_total": float(np.nansum([r2.get(ds, np.nan) for ds in dtypes])) if dtypes else None,
                         "design_r2": f.get("design_r2"), "best_association": best, "best_padj": f.get("best_padj")})
        return pd.DataFrame(rows)

    def factor_weights_for(self, factor: str, dtype: Optional[str] = None, top: Optional[int] = None) -> pd.DataFrame:
        """Weights of one factor, largest |weight| first (within each data type)."""
        w = self.factor_weights
        if w.empty:
            return w
        w = w[w["factor"] == factor]
        if dtype:
            w = w[w["dtype"] == dtype]
        w = w.sort_values(["dtype", "rank"])
        if top:
            w = w[w["rank"] <= top]
        return w

    def factor_design_for(self, factor: str) -> pd.DataFrame:
        d = self.factor_design
        return d[d["factor"] == factor] if len(d) else d

    def feature_factor_weights(self, fid: str) -> pd.DataFrame:
        """``factor, factor_class, weight, weight_std, rank`` of one feature (empty when it was not a
        MOFA+ input)."""
        if self._weights_by_feature is None or fid not in self._weights_by_feature.groups:
            return pd.DataFrame(columns=["factor", "factor_class", "weight", "weight_std", "rank"])
        w = self._weights_by_feature.get_group(fid)
        return w.assign(factor_class=w["factor"].map(lambda f: self.factor_info(f).get("factor_class")))

    # ---- features: detection ---------------------------------------------------------------------
    def detection_for(self, fid: str) -> pd.DataFrame:
        if self._detection_by_feature is None or fid not in self._detection_by_feature.groups:
            return pd.DataFrame(columns=["condition", "rate"])
        return self._detection_by_feature.get_group(fid)[["condition", "rate"]]

    # ---- bait -> co-varying features (computed live) ----------------------------------------------
    def bait(self, value: str) -> Optional[bt.Bait]:
        """``term:<entity_id>``, ``group:<group>`` or ``feature:<feature_id>``. Members of a term or group
        exclude duplicate measurements of one compound."""
        kind, _, key = (value or "").partition(":")
        if kind == "feature":
            return bt.feature_bait(self.z, key)
        if kind in ("term", "group"):
            members = self.bait_members(kind, key)
            return bt.set_bait(self.z, key, [f for f in members if f not in self.duplicates], kind)
        return None

    def bait_members(self, kind: str, key: str) -> List[str]:
        """Every feature of a term or group (duplicates and features outside the integrated data included)."""
        if kind == "term" and key in self.terms.index:
            return list(self.term_members(key).index)
        if kind == "group" and key in self.groups.index:
            return list(self.group_members(key).index)
        return []

    @lru_cache(maxsize=32)
    def bait_ranking(self, value: str, absolute: bool = False):
        """``(bait, ranking, yardstick)``: every integrated feature scored against the bait's profile
        (``explorer.bait.rank_against_profile``), and for a term or group the leave-one-out yardstick of
        its members against every feature that is neither a member nor a duplicate of another feature."""
        bait = self.bait(value)
        if bait is None:
            return None, None, None
        ranking = bt.rank_against_profile(self.z, bait.profile, absolute)
        yard = None
        if bait.kind in ("term", "group"):
            carriers = set(self.bait_members(bait.kind, bait.key)) | self.duplicates
            bg = ranking.loc[~ranking["feature_id"].isin(carriers), "r"].to_numpy(dtype=float)
            yard = bt.held_out_members(self.z, bait.members, bait.profile, np.abs(bg) if absolute else bg,
                                       absolute, seed=self.seed)
        return bait, ranking, yard

    # ---- network ---------------------------------------------------------------------------
    def neighbors(self, fid: str) -> pd.DataFrame:
        """Direct network neighbours of a feature: ``neighbor, weight``."""
        if self._adj_by_feature is None or fid not in self._adj_by_feature.groups:
            return pd.DataFrame(columns=["neighbor", "weight"])
        return self._adj_by_feature.get_group(fid)[["neighbor", "weight"]]

    # ---- context (display only): molecular network and genome neighbourhood ------------------------
    @property
    def has_molecular_context(self) -> bool:
        return bool(self._families)

    @property
    def has_genomic_context(self) -> bool:
        return len(self.gene_coords) > 0

    @property
    def has_formulas(self) -> bool:
        """Any metabolite has a predicted formula (missing text is '' in the bundle)."""
        return "formula" in self.features.columns and bool(self.features["formula"].fillna("").ne("").any())

    def context_kind(self, fid: str) -> Optional[str]:
        """'molecular' (in a molecular family), 'genomic' (has genome coordinates) or None."""
        if fid in self._gene_pos.index:
            return "genomic"
        if "mol_family" in self.features.columns and fid in self.features.index and \
                isinstance(self.features.at[fid, "mol_family"], str):
            return "molecular"
        return None

    def context_neighbors(self, fid: str, kind: Optional[str] = None) -> pd.DataFrame:
        """A feature's molecular-network neighbours and/or genome neighbours (within ``genomic_window`` genes)."""
        if self._ctx_by_feature is None or fid not in self._ctx_by_feature.groups:
            return pd.DataFrame(columns=CONTEXT_COLUMNS)
        nb = self._ctx_by_feature.get_group(fid)
        return nb[nb["kind"] == kind] if kind else nb

    def context_links(self, ids, anchors) -> pd.Series:
        """Per feature of ``ids``: how many ``anchors`` are its molecular-network or genome neighbours."""
        ids = pd.Index(ids)
        if not len(self.ctx_adj) or not len(ids):
            return pd.Series(0, index=ids, dtype=int)
        sub = self.ctx_adj[self.ctx_adj["feature_id"].isin(ids) & self.ctx_adj["neighbor"].isin(set(anchors))]
        return sub.groupby("feature_id")["neighbor"].nunique().reindex(ids).fillna(0).astype(int)

    def annotated_context(self, ids, limit: int = 3) -> pd.Series:
        """Per feature of ``ids``: its annotated molecular-network / genome neighbours, as names ('' when none)."""
        ids = pd.Index(ids)
        if not len(self.ctx_adj) or not len(ids):
            return pd.Series("", index=ids, dtype=object)
        sub = self.ctx_adj[self.ctx_adj["feature_id"].isin(ids)]
        sub = sub[sub["neighbor"].map(self.features["is_annotated"]).eq(True)]
        if sub.empty:
            return pd.Series("", index=ids, dtype=object)
        names = self.features["display_name"].reindex(sub["neighbor"]).fillna("").to_numpy()
        sub = sub.assign(name=[n if n else f for n, f in zip(names, sub["neighbor"])])
        sub = sub.sort_values(["feature_id", "kind", "gene_distance", "cosine"], ascending=[True, True, True, False])

        def text(g):
            vals = list(dict.fromkeys(g))
            return "; ".join(v[:40] for v in vals[:limit]) + (f" (+{len(vals) - limit})" if len(vals) > limit else "")
        return sub.groupby("feature_id")["name"].agg(text).reindex(ids).fillna("")

    def molecular_family(self, fid: str):
        """``(members, edges, n_total)`` of the feature's molecular family: past ``MAX_FAMILY_NODES`` members,
        those nearest the feature in network hops, and the network edges among the members drawn."""
        fam = self.features.at[fid, "mol_family"] if "mol_family" in self.features.columns else None
        if not isinstance(fam, str):
            return [], pd.DataFrame(columns=["source", "target", "cosine"]), 0
        members = list(self._families.get(fam, []))
        e = self.context_edges[(self.context_edges["kind"] == "molecular") &
                               self.context_edges["source"].isin(set(members))][["source", "target", "cosine"]]
        n_total = len(members)
        if n_total > MAX_FAMILY_NODES:
            nbrs: Dict[str, List[str]] = {}
            for a, c in e[["source", "target"]].itertuples(index=False):
                nbrs.setdefault(a, []).append(c)
                nbrs.setdefault(c, []).append(a)
            order, seen, frontier = [fid], {fid}, [fid]
            while frontier and len(order) < MAX_FAMILY_NODES:
                nxt = []
                for node in frontier:
                    for m in sorted(nbrs.get(node, [])):
                        if m not in seen:
                            seen.add(m)
                            order.append(m)
                            nxt.append(m)
                frontier = nxt
            members = order[:MAX_FAMILY_NODES]
            keep = set(members)
            e = e[e["source"].isin(keep) & e["target"].isin(keep)]
        return members, e.reset_index(drop=True), n_total

    def locus_window(self, fid: str, window: Optional[int] = None) -> pd.DataFrame:
        """The GFF genes within ``window`` genes (default ``genomic_window``) either side of a gene feature,
        on its sequence, in genome order (empty when the feature has no coordinates)."""
        if fid not in self._gene_pos.index:
            return pd.DataFrame(columns=self.gene_coords.columns)
        w = self.genomic_window if window is None else int(window)
        pos = self._gene_pos.loc[fid]
        seq = self._genes_by_seq[pos["seqid"]]
        r = int(pos["rank"])
        return seq[(seq["rank"] >= r - w) & (seq["rank"] <= r + w)].reset_index(drop=True)

    # ---- metadata helpers ------------------------------------------------------------------
    def levels(self, variable: str, frame: Optional[pd.DataFrame] = None) -> List:
        frame = frame if frame is not None else self.samples
        if variable not in frame.columns:
            return []
        s = frame[variable].dropna()
        try:
            return sorted(s.unique(), key=lambda v: float(v))
        except (TypeError, ValueError):
            return sorted(s.unique(), key=str)

"""Registry of knowledge-driven annotation types found in ``feature_annotation_table``.

The full annotation scope is always used: the two shared cross-omic layers derived by
``annotate_integrated_features`` (KEGG pathway/module/reaction; ModelSEED reaction, MetaCyc
pathway and SEED subsystem) plus every per-dataset annotation column that defines shareable
terms (KO, COG category/pathway/function, KEGG BRITE, EC, ClassyFire and NPClassifier
classes, ...).

Each type is parsed into a long table ``feature_id, ann_type, term_id, term_name`` with
normalized IDs, which the explorer bundle uses for every term test.

Term types are decided in this order (first match wins):

1. ``DENYLIST`` - bookkeeping columns (hit counts, coordinates, scores, GO namespace,
   free-text descriptions, measured m/z and RT...). They stay in the feature table for
   display but are never term types.
2. Explicit ID/name pairs (``EXPLICIT_ID_NAME_PAIRS``: GO, InterPro, protein domain, KOG)
   and explicit single ID columns (``EXPLICIT_ID_COLUMNS``: Phytozome-style ``GO``,
   ``Pfam``, ``KOG``). Their ID cells are split on ';;' *and* ','.
3. ``<X>_ACC`` + ``<X>`` pairs, the configured EC column.
4. Generic categorical label columns shared across features (ClassyFire, NPClassifier,
   ``KNOWN_LABELS``...). Numeric columns are never term types.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

# r"\n" is how a JGI '\N' (SQL NULL) cell compares after lower-casing
MISSING_TOKENS = {"", "unassigned", "nan", "none", "na", "n/a", "-", r"\n"}

# Explicit term types for the JGI portal annotation tables (raw column names, matched
# case-insensitively). id column -> (name column, label)
EXPLICIT_ID_NAME_PAIRS: Dict[str, Tuple[str, str]] = {
    "goacc": ("goName", "GO term"),
    "iprid": ("iprDesc", "InterPro"),
    "domainid": ("domainDesc", "Protein domain"),
    "kogid": ("kogdefline", "KOG"),
}
# Single-column ID types (Phytozome annotation_info style, e.g. 'GO:0005524,GO:0016887').
# A parallel '<column>_name' column, when present, supplies the names.
EXPLICIT_ID_COLUMNS: Dict[str, str] = {
    "go": "GO term",
    "pfam": "Protein domain",
    "kog": "KOG",
}
EXPLICIT_ID_SEPS = (";;", ",")
GO_LABEL = "GO term"
# Columns that are never term types (raw names, lower-case)
DENYLIST = {
    "numhits", "domaindb", "gotermtype", "gotermid", "score", "domainstarts", "domainends",
    "catalyticactivity", "cofactors", "associateddiseases", "definition", "transcriptid",
    "proteinid", "pathway_type",
    # per-feature measurement / identification metadata written for metabolomics
    "mz", "rt", "compound_key", "compound_hit", "compound_hit_rank", "library_score", "modelseed_match",
    "kegg_match",
    # source columns of the shared layers: their content is in the cross-omic
    # modelseed_reaction / kegg_* types (Phycocosm 'pathway' = KEGG map names per EC)
    "modelseed_rxn", "kegg_compound", "pathway",
    # predicted molecular formula (Everything Bagel): display only
    "predicted_formula", "formula_source",
}

# Columns that name a feature, in priority order (unprefixed; matched case-insensitively). The
# first non-missing value names the feature (explorer display name, genome-context labels).
NAME_COLUMNS = (
    "display_name", "Compound_Name", "KOfam", "COG24_FUNCTION", "product", "description", "kogdefline",
    "definition", "ko_name", "cog_name", "tigrfam_name", "arabi-defline", "pfam_name", "iprDesc",
)

# Cross-omic columns added by annotate_integrated_features (KEGG and ModelSEED layers)
DERIVED_TYPES = [
    ("kegg_pathway", "KEGG pathway", "kegg_pathway_name"),
    ("kegg_module", "KEGG module", "kegg_module_name"),
    ("kegg_reaction", "KEGG reaction", "kegg_reaction_name"),
    ("modelseed_reaction", "ModelSEED reaction", "modelseed_reaction_name"),
    ("metacyc_pathway", "MetaCyc pathway", "metacyc_pathway_name"),
    ("seed_subsystem", "SEED subsystem", "seed_subsystem_name"),
]

# Raw per-dataset term columns that duplicate a derived type or are not term-like
SKIP_RAW = {"KEGG_Module"}          # duplicated by the cross-omic kegg_module
LABEL_FROM_NAME = {"KEGG_Class"}     # its _ACC holds module IDs; the name holds the class path
BRITE = {"KEGG_BRITE"}

ID_LIKE_RE = re.compile(
    r"(smiles|inchi|formula|usi|display_name|compound_name|(^|_)name$|(^|_)id$|_acc$|mz|rt$|retention)",
    re.IGNORECASE,
)
KNOWN_LABELS = {
    "KOfam": "KEGG ortholog (KO)",
    "COG24_PATHWAY": "COG pathway",
    "COG24_CATEGORY": "COG category",
    "COG24_FUNCTION": "COG function",
    "KEGG_BRITE": "KEGG BRITE",
    "KEGG_Class": "KEGG module class",
    "superclass": "ClassyFire superclass",
    "class": "ClassyFire class",
    "subclass": "ClassyFire subclass",
    "npclassifier_pathway": "NPClassifier pathway",
    "npclassifier_superclass": "NPClassifier superclass",
    "npclassifier_class": "NPClassifier class",
    "kogClass": "KOG class",
    "kogGroup": "KOG group",
}


@dataclass
class AnnType:
    key: str                  # ann_type identifier, e.g. 'kegg_module', 'tx_COG24_PATHWAY'
    label: str                # human-readable name
    id_col: str               # column holding term IDs (or labels)
    name_col: Optional[str]   # parallel column holding term names, aligned by position
    sep: str                  # delimiter between multiple terms in one cell
    kind: str                 # 'id_name' | 'brite' | 'label'
    dtype_scope: Optional[str]  # dataset prefix the type applies to, or None (cross-omic)

    def to_dict(self) -> dict:
        return asdict(self)


def name_columns(columns: Iterable[str], prefix: str = "") -> List[str]:
    """The ``NAME_COLUMNS`` present in ``columns`` as ``<prefix><name>`` (case-insensitive), in priority order."""
    lookup = {}
    for c in columns:
        lookup.setdefault(str(c).casefold(), c)
    return [lookup[(prefix + n).casefold()] for n in NAME_COLUMNS if (prefix + n).casefold() in lookup]


def first_names(frame: pd.DataFrame, columns: List[str], max_len: int = 120) -> pd.Series:
    """Per row of ``frame``, the first non-missing value among ``columns`` (its first ';;' entry,
    at most ``max_len`` characters), else ''."""
    out = pd.Series("", index=frame.index, dtype=object)
    for col in columns:
        vals = frame[col].astype(str).str.strip()
        fill = (out == "") & frame[col].notna() & ~vals.str.lower().isin(MISSING_TOKENS)
        out[fill] = vals[fill].str.split(";;").str[0].str.strip().str[:max_len]
    return out


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().lower() in MISSING_TOKENS


def _shared_terms(series: pd.Series, sep: str) -> bool:
    """True when the column's terms are shared across features (a grouping, not an identifier)."""
    vals = series[~series.map(_is_missing)].astype(str)
    if len(vals) < 4:
        return False
    terms = vals.str.split(re.escape(sep)).explode().str.strip()
    return terms.nunique() <= 0.5 * len(vals)


def _ds_label(ds: str, raw: str) -> str:
    return f"{KNOWN_LABELS.get(raw, raw.replace('_', ' '))} ({ds})"


def explicit_id_types(columns: Iterable[str], ds: Optional[str] = None) -> List[Tuple[str, Optional[str], str]]:
    """``(id_col, name_col, label)`` for every explicit ID type among ``columns``.

    With ``ds`` only columns prefixed ``<ds>_`` are considered (feature annotation table);
    without it the raw annotation-file column names are matched. ``name_col`` is None
    when the parallel name column is absent.
    """
    prefix = f"{ds}_" if ds else ""
    by_raw = {str(c)[len(prefix):].lower(): c for c in columns if str(c).startswith(prefix)}
    out: List[Tuple[str, Optional[str], str]] = []
    for raw, (name_raw, label) in EXPLICIT_ID_NAME_PAIRS.items():
        if raw in by_raw:
            out.append((by_raw[raw], by_raw.get(name_raw.lower()), label))
    for raw, label in EXPLICIT_ID_COLUMNS.items():
        if raw in by_raw:
            out.append((by_raw[raw], by_raw.get(f"{raw}_name"), label))
    return out


def go_term_columns(columns: Iterable[str], dataset_names: Iterable[str]) -> List[Tuple[str, Optional[str]]]:
    """``(id_col, name_col)`` of every GO term column in the feature annotation table."""
    columns = list(columns)
    return [(i, n) for ds in dataset_names for i, n, label in explicit_id_types(columns, ds) if label == GO_LABEL]


def detect_annotation_types(
    annotation_df: pd.DataFrame,
    dataset_names: Iterable[str],
    datasets_config: Optional[dict] = None,
) -> List[AnnType]:
    """Find every annotation type present in ``annotation_df`` (the full scope)."""
    cols = set(annotation_df.columns)
    out: List[AnnType] = []

    for key, label, name_col in DERIVED_TYPES:
        if key in cols:
            out.append(AnnType(key, label, key, name_col if name_col in cols else None, ";", "id_name", None))

    datasets_config = datasets_config or {}
    for ds in dataset_names:
        prefix = f"{ds}_"
        ds_cols = [c for c in annotation_df.columns if str(c).startswith(prefix)]
        # Bookkeeping columns stay in the table for display but are never term types
        used = {c for c in ds_cols if c[len(prefix):].lower() in DENYLIST}
        # Explicit ID types (GO, InterPro, protein domain, KOG) win over the generic rules
        for id_col, name_col, label in explicit_id_types(ds_cols, ds):
            if id_col in used:
                continue
            used.update(c for c in (id_col, name_col) if c)
            out.append(AnnType(id_col, f"{label} ({ds})", id_col, name_col, ";;", "id_name", ds))
        # ID/name pairs: <ds>_<X>_ACC + <ds>_<X>
        for c in ds_cols:
            if c in used or not c.endswith("_ACC"):
                continue
            raw = c[len(prefix):-4]
            name_col = f"{prefix}{raw}"
            used.update({c, name_col})
            if raw in SKIP_RAW:
                continue
            if raw in LABEL_FROM_NAME and name_col in cols:
                out.append(AnnType(name_col, _ds_label(ds, raw), name_col, None, ";;", "label", ds))
            elif raw in BRITE:
                out.append(AnnType(name_col, _ds_label(ds, raw), c, name_col if name_col in cols else None,
                                   ";;", "brite", ds))
            else:
                out.append(AnnType(name_col, _ds_label(ds, raw), c, name_col if name_col in cols else None,
                                   ";;", "id_name", ds))
        # EC numbers from the dataset config
        ec_col = ((datasets_config.get(ds) or {}).get("annotation_columns") or {}).get("ec_number_col")
        if ec_col and f"{prefix}{ec_col}" in cols and f"{prefix}{ec_col}" not in used:
            c = f"{prefix}{ec_col}"
            used.add(c)
            out.append(AnnType(c, f"EC number ({ds})", c, None, ";;", "label", ds))
        # Remaining shareable categorical label columns (ClassyFire, NPClassifier...)
        for c in ds_cols:
            if c in used:
                continue
            raw = c[len(prefix):]
            s = annotation_df[c]
            present = s[~s.map(_is_missing)]
            if pd.api.types.is_numeric_dtype(s) or pd.to_numeric(present, errors="coerce").notna().all():
                continue  # numeric metrics (e.g. anvi'o homogeneity indices) are not terms
            if ID_LIKE_RE.search(raw) and raw not in KNOWN_LABELS:
                continue
            if raw not in KNOWN_LABELS and not _shared_terms(s, ";;"):
                continue
            out.append(AnnType(c, _ds_label(ds, raw), c, None, ";;", "label", ds))
    return out


def _split(cell, sep) -> List[str]:
    """Split a cell on ``sep`` (one separator, or a sequence applied in order)."""
    if _is_missing(cell):
        return []
    parts = [str(cell)]
    for s in ((sep,) if isinstance(sep, str) else sep):
        parts = [q for p in parts for q in p.split(s)]
    return [p.strip() for p in parts]


def _id_seps(ann: AnnType):
    """Explicit ID types also split comma-separated cells (Phytozome 'GO:1,GO:2', 'PF1,PF2')."""
    if ann.kind == "id_name" and ann.dtype_scope:
        raw = ann.id_col[len(ann.dtype_scope) + 1:].lower()
        if raw in EXPLICIT_ID_NAME_PAIRS or raw in EXPLICIT_ID_COLUMNS:
            return EXPLICIT_ID_SEPS
    return ann.sep


def normalize_term_id(ann: AnnType, term_id: str) -> str:
    if ann.key == "kegg_pathway" and term_id.startswith("path:"):
        return term_id[5:]
    return term_id


def explode_annotation_type(annotation_df: pd.DataFrame, ann: AnnType, id_col: str = "feature_id") -> pd.DataFrame:
    """Long table ``feature_id, ann_type, term_id, term_name`` for one annotation type."""
    fids = annotation_df[id_col].astype(str).to_numpy()
    ids = annotation_df[ann.id_col].to_numpy()
    names = annotation_df[ann.name_col].to_numpy() if ann.name_col else [None] * len(ids)
    id_seps = _id_seps(ann)
    rows = []
    for fid, cell, ncell in zip(fids, ids, names):
        terms = _split(cell, id_seps)
        if not terms:
            continue
        nlist = _split(ncell, ann.sep) if ncell is not None else []
        aligned = len(nlist) == len(terms)
        for i, t in enumerate(terms):
            if _is_missing(t):
                continue
            name = nlist[i] if aligned else ""
            if ann.kind == "brite":
                name = name.split(">>>")[0].strip() if name else ""
            elif ann.kind == "label":
                name = t
            if _is_missing(name):
                name = ""
            rows.append((fid, ann.key, normalize_term_id(ann, t), name))
    out = pd.DataFrame(rows, columns=["feature_id", "ann_type", "term_id", "term_name"])
    out = out.drop_duplicates(["feature_id", "term_id"])
    # One canonical name per term (first non-empty)
    if not out.empty:
        canon = out[out["term_name"] != ""].groupby("term_id")["term_name"].first()
        out["term_name"] = out["term_id"].map(canon).fillna("")
    return out.reset_index(drop=True)


def explode_all(annotation_df: pd.DataFrame, ann_types: List[AnnType], id_col: str = "feature_id") -> pd.DataFrame:
    frames = [explode_annotation_type(annotation_df, a, id_col=id_col) for a in ann_types]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["feature_id", "ann_type", "term_id", "term_name"])
    return pd.concat(frames, ignore_index=True)


def ann_types_summary(ann_types: List[AnnType]) -> List[Dict]:
    return [a.to_dict() for a in ann_types]

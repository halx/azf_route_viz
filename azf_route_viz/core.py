"""Shared core domain logic for AiZynthFinder route visualization and statistics.

This module is intentionally free of Jupyter/IPython/widget dependencies so it can be
shared cleanly by both the Jupytext notebook layer and the FastAPI web service.
"""

from __future__ import annotations

import functools
import gzip
import html
import io
import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem

DEFAULT_IN_STOCK_COLORS: dict[bool, str] = {True: "green", False: "orange"}

STATUS_ORDER: tuple[str, str, str] = ("solved", "partially solved", "unsolved")
STATUS_LABELS: dict[str, str] = {
    "solved": "Fully solved",
    "partially solved": "Partially solved",
    "unsolved": "Unsolved (0 steps)",
}
STATUS_COLORS: dict[str, str] = {
    "solved": "#15803d",
    "partially solved": "#d97706",
    "unsolved": "#b91c1c",
}
RESOLUTION_LABELS: dict[str, str] = {
    "solved": "Full route",
    "partially solved": "Partial route",
    "unsolved": "No route",
}
CAZP_ANNOTATION_COLUMNS: tuple[str, ...] = (
    "CAZP best route steps",
    "CAZP route resolution",
    "CAZP reaction SMARTS",
    "CAZP stocks",
    "CAZP all routes steps",
    "CAZP routes returned",
    "CAZP routes fully resolved",
    "CAZP routes partially resolved",
)


# ---------------------------------------------------------------------------
# Shared path & serialization utilities
# ---------------------------------------------------------------------------


def count_json_files(directory: str | Path) -> int:
    """Count ``*.json`` and ``*.json.gz`` files directly inside ``directory``."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return 0
    return sum(
        1
        for p in dir_path.iterdir()
        if p.is_file() and (p.name.endswith(".json.gz") or p.name.endswith(".json"))
    )


def detect_sibling_azf_dir(csv_path: str | Path) -> Optional[Path]:
    """Return a sibling ``reinvent-aizynthfinder-outputs`` directory if it exists."""
    p = Path(csv_path).expanduser()
    sibling = p.parent / "reinvent-aizynthfinder-outputs"
    return sibling if sibling.is_dir() else None


def pil_image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL Image as PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def figure_to_png_bytes(fig: Any, dpi: int = 120) -> bytes:
    """Render a matplotlib ``Figure`` to PNG bytes without touching pyplot state."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


def render_molecule_svg(
    smiles: str,
    width: int = 220,
    height: int = 150,
) -> str:
    """Render a 2D RDKit SVG depiction of ``smiles`` suitable for inline HTML embedding."""
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES string must not be empty.")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Strip leading XML declaration so the SVG embeds cleanly inside HTML5 documents.
    return re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", svg, count=1)


def _to_json_scalar(value: Any) -> Any:
    """Convert numpy/pandas/tuple scalars into strict JSON-serializable values."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return ", ".join(str(v) for v in value)
    if isinstance(value, list):
        return [_to_json_scalar(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_scalar(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if pd.isna(value):
        return None
    return value


def dataframe_to_table_payload(df: pd.DataFrame) -> dict[str, Any]:
    """Serialize a pandas DataFrame into ``{"columns": [...], "rows": [...]}``."""
    if df is None or df.empty:
        cols = [str(c) for c in df.columns] if df is not None else []
        return {"columns": cols, "rows": []}
    columns = [str(c) for c in df.columns]
    rows: list[dict[str, Any]] = []
    for record in df.to_dict(orient="records"):
        rows.append({str(k): _to_json_scalar(v) for k, v in record.items()})
    return {"columns": columns, "rows": rows}


# ---------------------------------------------------------------------------
# REINVENT CSV loading & filtering
# ---------------------------------------------------------------------------


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Return RDKit canonical SMILES, or None if the input cannot be parsed."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def load_top_molecules(
    csv_path: str | Path,
    top_n: int = 50,
    score_col: str = "Score",
    smiles_col: str = "SMILES",
    state_col: str = "SMILES_state",
) -> pd.DataFrame:
    """Load a REINVENT CSV, exclude invalid molecules, deduplicate, and take top N.

    Filtering pipeline:
    1. Drop rows with invalid SMILES (``SMILES_state == 0`` when ``state_col`` exists)
       or missing/blank ``SMILES`` / ``Score`` values.
    2. Sort by ``score_col`` descending (tie-broken by ``step`` ascending if present).
    3. Deduplicate by ``smiles_col`` using standard Pandas ``drop_duplicates``
       (keeping the highest-scoring occurrence).
    4. Select the top ``top_n`` rows and prepend a 1-based ``Rank`` column.
    """
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")

    path = Path(csv_path)
    df = pd.read_csv(path)

    missing = [c for c in (score_col, smiles_col) if c not in df.columns]
    if missing:
        raise KeyError(f"Required column(s) missing from {path}: {missing}")

    filtered = df.copy()
    if state_col in filtered.columns:
        filtered = filtered[filtered[state_col] != 0]

    filtered = filtered.dropna(subset=[smiles_col, score_col])
    filtered = filtered[filtered[smiles_col].astype(str).str.strip() != ""]

    sort_cols = [score_col]
    ascending = [False]
    if "step" in filtered.columns:
        sort_cols.append("step")
        ascending.append(True)

    filtered = filtered.sort_values(
        by=sort_cols, ascending=ascending, kind="mergesort"
    )
    deduped = filtered.drop_duplicates(subset=[smiles_col], keep="first")
    top_df = deduped.head(top_n).reset_index(drop=True)
    top_df.insert(0, "Rank", range(1, len(top_df) + 1))
    return top_df


def select_mols2grid_columns(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    score_col: str = "Score",
    max_tooltip_cols: int = 10,
) -> tuple[list[str], list[str]]:
    """Choose sensible ``subset`` and ``tooltip`` columns for molecule grid views."""
    subset: list[str] = ["img"]
    tooltip: list[str] = [smiles_col]

    if score_col in df.columns:
        for col in ("Rank", score_col, "CAZP (raw)", "CAZP", "step"):
            if col in df.columns and col not in subset:
                if col == "CAZP" and "CAZP (raw)" in subset:
                    continue
                subset.append(col)

        preferred_extras = [
            c
            for c in df.columns
            if c.endswith("(raw)")
            or c
            in (
                "route_signature (CAZP)",
                "starting_materials (CAZP)",
                "Input_Scaffold",
                "R-groups",
            )
        ]
        for col in preferred_extras:
            if col not in tooltip and len(tooltip) < max_tooltip_cols:
                tooltip.append(col)
    elif "top_score" in df.columns:
        for col in ("Rank", "top_score", "n_steps", "stock", "source_file"):
            if col in df.columns and col not in subset:
                subset.append(col)

        json_tooltip_cols = (
            "status",
            "top_score",
            "n_steps",
            "stock",
            "stock_availability",
            "n_routes_solved",
            "n_routes_total",
            "n_stored_trees",
            "first_solution_iteration",
            "search_time",
            "source_file",
        )
        for col in json_tooltip_cols:
            if col in df.columns and col not in tooltip and len(tooltip) < max_tooltip_cols:
                tooltip.append(col)
    else:
        for col in ("Rank", "step"):
            if col in df.columns and col not in subset:
                subset.append(col)

    return subset, tooltip


def load_molecules_from_json(
    source: str | Path | "AiZynthOutputIndex" | pd.DataFrame,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Load unique target molecules directly from AiZynthFinder batch JSON outputs.

    Parameters
    ----------
    source:
        Directory path containing AiZynthFinder JSON files, an
        :class:`AiZynthOutputIndex`, or a pre-collected ``stats_df`` DataFrame
        from :func:`collect_global_statistics`.
    top_n:
        Optional positive limit. When ``None`` (the default), all unique targets
        are returned.

    Returns
    -------
    pandas.DataFrame
        Targets sorted by ``top_score`` descending (tie-broken by natural batch
        file and record order), deduplicated by exact ``SMILES`` (keeping the
        highest-``top_score`` occurrence), with a 1-based ``Rank`` column.
    """
    if top_n is not None and int(top_n) <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")

    stats_df = (
        source.copy()
        if isinstance(source, pd.DataFrame)
        else collect_global_statistics(source)
    )

    columns = [
        "Rank",
        "SMILES",
        "top_score",
        "status",
        "n_steps",
        "stock",
        "source_file",
        "precursors_in_stock",
        "precursors_total",
        "stock_availability",
        "n_routes_solved",
        "n_routes_total",
        "n_stored_trees",
        "first_solution_iteration",
        "total_iterations",
        "search_time",
        "first_solution_time",
        "is_single_vendor",
    ]
    if stats_df.empty or "target" not in stats_df.columns:
        return pd.DataFrame(columns=columns)

    work = stats_df.dropna(subset=["target"]).copy()
    work["SMILES"] = work["target"].astype(str).str.strip()
    work = work[work["SMILES"] != ""].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)

    work["_orig_order"] = np.arange(len(work), dtype=int)
    work["top_score"] = (
        pd.to_numeric(work.get("state_score", 0.0), errors="coerce")
        .fillna(0.0)
        .astype(float)
    )
    work["n_steps"] = (
        pd.to_numeric(work.get("n_steps", 0), errors="coerce")
        .fillna(0)
        .astype(int)
    )
    work["precursors_in_stock"] = (
        pd.to_numeric(work.get("precursors_in_stock", 0), errors="coerce")
        .fillna(0)
        .astype(int)
    )
    work["precursors_total"] = (
        pd.to_numeric(work.get("precursors_total", 0), errors="coerce")
        .fillna(0)
        .astype(int)
    )
    work["stock"] = (
        work["precursors_in_stock"].astype(str)
        + "/"
        + work["precursors_total"].astype(str)
    )
    work["source_file"] = (
        work["source_file"].astype(str)
        if "source_file" in work.columns
        else ""
    )

    if "status" not in work.columns:
        work["status"] = "unsolved"
    if "stock_availability" not in work.columns:
        work["stock_availability"] = np.nan
    for int_col in (
        "n_routes_solved",
        "n_routes_total",
        "n_stored_trees",
        "first_solution_iteration",
        "total_iterations",
    ):
        work[int_col] = (
            pd.to_numeric(work.get(int_col, 0), errors="coerce")
            .fillna(0)
            .astype(int)
        )
    for float_col in ("search_time", "first_solution_time"):
        work[float_col] = (
            pd.to_numeric(work.get(float_col, 0.0), errors="coerce")
            .fillna(0.0)
            .astype(float)
        )
    work["is_single_vendor"] = (
        work["is_single_vendor"].astype(bool)
        if "is_single_vendor" in work.columns
        else False
    )

    work = work.sort_values(
        by=["top_score", "_orig_order"], ascending=[False, True], kind="mergesort"
    )
    deduped = work.drop_duplicates(subset=["SMILES"], keep="first")
    if top_n is not None:
        deduped = deduped.head(int(top_n))

    non_rank_cols = [c for c in columns if c != "Rank"]
    out = deduped[non_rank_cols].reset_index(drop=True)
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


# ---------------------------------------------------------------------------
# AiZynthFinder batch JSON inspection, indexing & lookup
# ---------------------------------------------------------------------------


def _open_json_file(path: Path) -> dict[str, Any]:
    """Load a plain ``.json`` or gzipped ``.json.gz`` AiZynthFinder output file."""
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _natural_sort_key(path: Path | str) -> list[tuple[int, Any]]:
    name = path.name if isinstance(path, Path) else str(path)
    return [
        (0, int(tok)) if tok.isdigit() else (1, tok.lower())
        for tok in re.split(r"(\d+)", name)
        if tok
    ]


def _batch_display_label(source_file: str) -> str:
    """Strip trailing ``.json.gz`` or ``.json`` from a batch filename for axis labels."""
    if source_file.endswith(".json.gz"):
        return source_file[: -len(".json.gz")]
    if source_file.endswith(".json"):
        return source_file[: -len(".json")]
    return source_file


def inspect_json_schema(file_path: str | Path) -> pd.DataFrame:
    """Return a DataFrame describing the embedded pandas-table JSON schema."""
    payload = _open_json_file(Path(file_path))
    schema = payload.get("schema", {})
    fields = schema.get("fields", [])
    return pd.DataFrame(fields)


@dataclass
class RouteLookupResult:
    """Container for a matched AiZynthFinder target record and its source metadata."""

    smiles: str
    matched_target: str
    match_type: str  # "exact" or "canonical"
    source_file: Path
    record: dict[str, Any]
    schema: dict[str, Any]

    @property
    def trees(self) -> list[dict[str, Any]]:
        return self.record.get("trees", []) or []

    @property
    def is_solved(self) -> bool:
        return bool(self.record.get("is_solved", False))


class AiZynthOutputIndex:
    """Fast-path + lazily cached lookup across multiple AiZynthFinder JSON files.

    REINVENT writes one AiZynthFinder output file per optimization batch (commonly
    ``output-<step>.json.gz``). When ``step_hint`` is provided, ``find()`` probes
    the expected batch file first (<10 ms). If not found there (or if no hint is
    given), it builds and caches an in-memory ``{target_smiles: filepath}`` index
    across all ``*.json.gz`` and ``*.json`` files in ``output_dir``, with optional
    RDKit canonical-SMILES fallback.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        if not self.output_dir.is_dir():
            raise FileNotFoundError(
                f"AiZynthFinder output directory not found: {self.output_dir}"
            )
        self._files: list[Path] = sorted(
            [
                p
                for p in self.output_dir.iterdir()
                if p.is_file()
                and (p.name.endswith(".json.gz") or p.name.endswith(".json"))
            ],
            key=_natural_sort_key,
        )
        self._lock = threading.Lock()
        self._target_to_file: Optional[dict[str, Path]] = None
        self._canonical_to_target: Optional[dict[str, tuple[str, Path]]] = None

    @property
    def files(self) -> list[Path]:
        return list(self._files)

    def _search_single_file(
        self,
        path: Path,
        query_smiles: str,
        canonical_query: Optional[str] = None,
    ) -> Optional[RouteLookupResult]:
        payload = _open_json_file(path)
        records = payload.get("data", [])
        schema = payload.get("schema", {})

        for rec in records:
            if rec.get("target") == query_smiles:
                return RouteLookupResult(
                    smiles=query_smiles,
                    matched_target=rec["target"],
                    match_type="exact",
                    source_file=path,
                    record=rec,
                    schema=schema,
                )

        if canonical_query is not None:
            for rec in records:
                tgt = rec.get("target", "")
                if canonicalize_smiles(tgt) == canonical_query:
                    return RouteLookupResult(
                        smiles=query_smiles,
                        matched_target=tgt,
                        match_type="canonical",
                        source_file=path,
                        record=rec,
                        schema=schema,
                    )
        return None

    def build_index(self) -> int:
        """Scan all JSON files once and cache ``{target_smiles: filepath}``."""
        with self._lock:
            return self._build_index_unlocked()

    def _build_index_unlocked(self) -> int:
        mapping: dict[str, Path] = {}
        for path in self._files:
            payload = _open_json_file(path)
            for rec in payload.get("data", []):
                tgt = rec.get("target")
                if tgt and tgt not in mapping:
                    mapping[tgt] = path
        self._target_to_file = mapping
        self._canonical_to_target = None
        return len(mapping)

    def _ensure_canonical_index(self) -> dict[str, tuple[str, Path]]:
        with self._lock:
            if self._target_to_file is None:
                self._build_index_unlocked()
            assert self._target_to_file is not None
            if self._canonical_to_target is None:
                canon_map: dict[str, tuple[str, Path]] = {}
                for tgt, path in self._target_to_file.items():
                    cs = canonicalize_smiles(tgt)
                    if cs and cs not in canon_map:
                        canon_map[cs] = (tgt, path)
                self._canonical_to_target = canon_map
            return self._canonical_to_target

    def find(
        self,
        smiles: str,
        step_hint: Optional[int] = None,
        source_file_hint: Optional[str | Path] = None,
        allow_canonical_fallback: bool = True,
    ) -> Optional[RouteLookupResult]:
        """Look up ``smiles`` across batch JSON outputs."""
        query = smiles.strip()
        if not query:
            return None

        canonical_query = (
            canonicalize_smiles(query) if allow_canonical_fallback else None
        )

        # 0. Direct fast path via known source batch filename (e.g. JSON-only dedup winner)
        if source_file_hint is not None:
            hint_name = Path(source_file_hint).name.strip()
            if hint_name:
                candidate = self.output_dir / hint_name
                if candidate.is_file():
                    hit = self._search_single_file(
                        candidate, query, canonical_query=canonical_query
                    )
                    if hit is not None:
                        return hit

        # 1. Fast path via REINVENT step -> output-{step}.json.gz / .json
        if step_hint is not None:
            step_int = int(step_hint)
            for candidate_name in (
                f"output-{step_int}.json.gz",
                f"output-{step_int}.json",
            ):
                candidate = self.output_dir / candidate_name
                if candidate.is_file():
                    hit = self._search_single_file(
                        candidate, query, canonical_query=canonical_query
                    )
                    if hit is not None:
                        return hit

        # 2. Cached exact index across all batch files
        with self._lock:
            if self._target_to_file is None:
                self._build_index_unlocked()
            assert self._target_to_file is not None
            target_path = self._target_to_file.get(query)

        if target_path is not None:
            return self._search_single_file(target_path, query)

        # 3. Canonical SMILES fallback (built from cached target keys, no extra disk scan)
        if allow_canonical_fallback and canonical_query is not None:
            canon_map = self._ensure_canonical_index()
            if canonical_query in canon_map:
                matched_tgt, path = canon_map[canonical_query]
                hit = self._search_single_file(path, matched_tgt)
                if hit is not None:
                    return RouteLookupResult(
                        smiles=query,
                        matched_target=matched_tgt,
                        match_type="canonical",
                        source_file=path,
                        record=hit.record,
                        schema=hit.schema,
                    )

        return None


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------


def _format_dict_inline(mapping: Any) -> str:
    if not isinstance(mapping, dict) or not mapping:
        return "-"
    return ", ".join(f"{k}: {v}" for k, v in mapping.items())


def _format_score_value(value: Any) -> str:
    """Format a score scalar or nested value for concise UI/notebook display."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return "-"
        return f"{fval:.4f}"
    if isinstance(value, dict):
        return _format_dict_inline(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_score_value(v) for v in value)
    return str(value)


def _count_tree_reactions(tree_dict: dict[str, Any]) -> int:
    """Return the number of reaction nodes in ``tree_dict``."""
    scores = tree_dict.get("scores", {}) or {}
    if isinstance(scores.get("number of reactions"), (int, float)):
        return int(scores["number of reactions"])
    count = 0

    def _walk(node: dict[str, Any]) -> None:
        nonlocal count
        if node.get("type") == "reaction":
            count += 1
        for ch in node.get("children") or []:
            _walk(ch)

    _walk(tree_dict)
    return count


def classify_route_status(tree_dict: dict[str, Any]) -> str:
    """Classify a stored reaction tree as ``'solved'``, ``'partially solved'``, or ``'unsolved (0 steps)'``."""
    meta = tree_dict.get("metadata", {}) or {}
    if bool(meta.get("is_solved", False)):
        return "solved"
    if _count_tree_reactions(tree_dict) > 0:
        return "partially solved"
    return "unsolved (0 steps)"


def classify_target_status(record: dict[str, Any]) -> str:
    """Classify a target record as ``'solved'``, ``'partially solved'``, or ``'unsolved'``."""
    if bool(record.get("is_solved", False)):
        return "solved"
    trees = record.get("trees") or []
    has_partial = False
    for tree in trees:
        tree_status = classify_route_status(tree)
        if tree_status == "solved":
            return "solved"
        if tree_status == "partially solved":
            has_partial = True
    return "partially solved" if has_partial else "unsolved"


def select_default_route_idx(trees: list[dict[str, Any]]) -> int:
    """Choose the best default route index to display.

    For unsolved targets where ``StateScorer`` ranks the unexpanded 0-step root
    molecule above 1+-step partial routes (e.g. ``0.0491 > 0.0476``), prefer the
    first ``'partially solved'`` route so partial routes are immediately shown.
    """
    if not trees:
        return 0
    if classify_route_status(trees[0]) != "unsolved (0 steps)":
        return 0
    for idx, tree in enumerate(trees):
        if classify_route_status(tree) == "solved":
            return idx
    for idx, tree in enumerate(trees):
        if classify_route_status(tree) == "partially solved":
            return idx
    return 0


def summarize_target_record(
    result: RouteLookupResult,
    csv_row: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Create a structured summary table of target-level AiZynthFinder & CSV metadata."""
    rec = result.record
    rows: list[tuple[str, Any]] = [
        ("Target SMILES", result.matched_target),
        ("Match Type", result.match_type),
        ("Source File", result.source_file.name),
    ]

    if csv_row is not None and any(
        c in csv_row.index for c in ("Score", "CAZP (raw)", "CAZP", "step")
    ):
        if "Rank" in csv_row.index and pd.notna(csv_row["Rank"]):
            rows.append(("REINVENT Rank", int(csv_row["Rank"])))
        if "Score" in csv_row.index and pd.notna(csv_row["Score"]):
            rows.append(("REINVENT Score", round(float(csv_row["Score"]), 5)))
        if "CAZP (raw)" in csv_row.index and pd.notna(csv_row["CAZP (raw)"]):
            rows.append(("REINVENT CAZP (raw)", round(float(csv_row["CAZP (raw)"]), 5)))
        elif "CAZP" in csv_row.index and pd.notna(csv_row["CAZP"]):
            rows.append(("REINVENT CAZP", round(float(csv_row["CAZP"]), 5)))
        if "step" in csv_row.index and pd.notna(csv_row["step"]):
            rows.append(("REINVENT Step", int(csv_row["step"])))

    is_solved = bool(rec.get("is_solved", False))
    n_partial = sum(
        1 for tr in result.trees if classify_route_status(tr) == "partially solved"
    )
    if is_solved:
        route_status = "solved"
    elif n_partial > 0:
        route_status = f"partially solved ({n_partial} partial route(s) stored)"
    else:
        route_status = "unsolved (no expansion steps)"

    n_prec = rec.get("number_of_precursors", 0)
    n_prec_stock = rec.get("number_of_precursors_in_stock", 0)
    rows.extend(
        [
            ("Route Status", route_status),
            ("Solved", is_solved),
            ("Top State Score", round(float(rec.get("top_score", 0.0)), 5)),
            ("Top Route Steps", rec.get("number_of_steps", 0)),
            ("Precursors in Stock", f"{n_prec_stock} / {n_prec}"),
            ("Precursors Availability", rec.get("precursors_availability", "") or "-"),
            (
                "Routes (Solved / Total / Stored)",
                f"{rec.get('number_of_solved_routes', 0)} / "
                f"{rec.get('number_of_routes', 0)} / {len(result.trees)}",
            ),
            ("Search Time (s)", round(float(rec.get("search_time", 0.0)), 3)),
            (
                "First Solution Time (s)",
                round(float(rec.get("first_solution_time", 0.0)), 3),
            ),
            (
                "First Solution Iteration",
                rec.get("first_solution_iteration", 0),
            ),
            ("Expanded Tree Nodes", rec.get("number_of_nodes", 0)),
            (
                "Max Transforms / Max Children",
                f"{rec.get('max_transforms', 0)} / {rec.get('max_children', 0)}",
            ),
            ("Policy Used Counts", _format_dict_inline(rec.get("policy_used_counts"))),
            ("Profiling", _format_dict_inline(rec.get("profiling"))),
        ]
    )
    return pd.DataFrame(rows, columns=["Field", "Value"])


def summarize_routes(record: dict[str, Any]) -> pd.DataFrame:
    """Summarize all stored reaction trees in ``record['trees']``."""
    trees = record.get("trees", []) or []
    summary_rows: list[dict[str, Any]] = []

    for idx, tree in enumerate(trees):
        scores = tree.get("scores", {}) or {}
        meta = tree.get("metadata", {}) or {}
        row: dict[str, Any] = {
            "route_idx": idx,
            "status": classify_route_status(tree),
            "is_solved": bool(meta.get("is_solved", False)),
            "state_score": scores.get("state score"),
            "stock_availability": scores.get("stock availability"),
            "n_reactions": scores.get("number of reactions"),
            "precursors_in_stock": scores.get("number of pre-cursors in stock"),
            "precursors_total": scores.get("number of pre-cursors"),
            "reaction_class_membership": scores.get("reaction class membership"),
            "created_at_iteration": meta.get("created_at_iteration"),
        }
        known = {
            "state score",
            "stock availability",
            "number of reactions",
            "number of pre-cursors in stock",
            "number of pre-cursors",
            "reaction class membership",
        }
        for k, v in scores.items():
            if k not in known:
                row[k] = v
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def extract_route_scores(tree_dict: dict[str, Any]) -> dict[str, Any]:
    """Return all computed per-route ``scores`` entries as JSON-serializable scalars."""
    raw_scores = tree_dict.get("scores") if isinstance(tree_dict, dict) else None
    if not isinstance(raw_scores, dict) or not raw_scores:
        return {}
    return {str(k): _to_json_scalar(v) for k, v in raw_scores.items()}


def extract_route_scores_table(tree_dict: dict[str, Any]) -> pd.DataFrame:
    """Extract all computed ``scores`` for a single route into a ``Score``/``Value`` DataFrame."""
    scores = extract_route_scores(tree_dict)
    if not scores:
        return pd.DataFrame(columns=["Score", "Value"])
    rows: list[dict[str, Any]] = []
    for k, v in scores.items():
        display_val: Any = _format_dict_inline(v) if isinstance(v, dict) else v
        rows.append({"Score": k, "Value": display_val})
    return pd.DataFrame(rows, columns=["Score", "Value"])


def extract_precursors_table(
    tree_dict: dict[str, Any],
    stock_info: Optional[dict[str, list[str]]] = None,
) -> pd.DataFrame:
    """Extract leaf (starting material) molecules from a tree with stock catalogs."""
    stock_map = stock_info if isinstance(stock_info, dict) else {}
    leaf_counts: dict[str, dict[str, Any]] = {}

    def _walk(node: dict[str, Any]) -> None:
        children = node.get("children") or []
        if node.get("type") == "mol" and not children:
            smi = node.get("smiles", "")
            in_stock = bool(node.get("in_stock", False))
            if smi not in leaf_counts:
                catalogs = stock_map.get(smi, [])
                leaf_counts[smi] = {
                    "smiles": smi,
                    "in_stock": in_stock,
                    "count": 1,
                    "stock_catalogs": ", ".join(catalogs) if catalogs else "Not in stock",
                }
            else:
                leaf_counts[smi]["count"] += 1
        else:
            for ch in children:
                _walk(ch)

    _walk(tree_dict)
    df = pd.DataFrame(list(leaf_counts.values()))
    if not df.empty:
        df = df.sort_values(
            by=["in_stock", "smiles"], ascending=[False, True]
        ).reset_index(drop=True)
    return df


def extract_route_stock_usage(
    tree_dict: dict[str, Any],
    stock_info: Optional[dict[str, list[str]]] = None,
) -> dict[str, tuple[str, ...]]:
    """Extract per-route stock catalog usage from leaf building blocks.

    Returns a dictionary with three sorted tuples of stock names:
    - ``"contributing"``: stocks supplying >= 1 leaf building block of the route.
    - ``"all_building_blocks"``: stocks supplying **all** leaf building blocks of the
      route (non-empty only when every leaf is in stock and at least one single
      vendor/catalog covers all of them).
    - ``"all_in_stock_building_blocks"``: stocks supplying all *in-stock* leaf building
      blocks of the route (identical to ``"all_building_blocks"`` for fully solved
      routes; for partially solved routes with >= 1 in-stock precursor, identifies
      vendors covering all available precursors).
    """
    stock_map = stock_info if isinstance(stock_info, dict) else {}
    leaf_stock_sets: list[set[str]] = []

    def _walk(node: dict[str, Any]) -> None:
        children = node.get("children") or []
        if node.get("type") == "mol" and not children:
            smi = node.get("smiles", "")
            in_stock = bool(node.get("in_stock", False))
            if in_stock:
                raw_cats = stock_map.get(smi) or []
                cats = {str(c) for c in raw_cats if c}
            else:
                cats = set()
            leaf_stock_sets.append(cats)
        else:
            for ch in children:
                _walk(ch)

    _walk(tree_dict)
    if not leaf_stock_sets:
        return {
            "contributing": (),
            "all_building_blocks": (),
            "all_in_stock_building_blocks": (),
        }

    contributing = tuple(sorted(set().union(*leaf_stock_sets)))
    all_building_blocks = tuple(sorted(set.intersection(*leaf_stock_sets)))
    in_stock_sets = [cats for cats in leaf_stock_sets if cats]
    all_in_stock_building_blocks = (
        tuple(sorted(set.intersection(*in_stock_sets))) if in_stock_sets else ()
    )
    return {
        "contributing": contributing,
        "all_building_blocks": all_building_blocks,
        "all_in_stock_building_blocks": all_in_stock_building_blocks,
    }


def extract_reactions_table(tree_dict: dict[str, Any]) -> pd.DataFrame:
    """Extract reaction steps and their metadata from a reaction tree dictionary."""
    rxn_rows: list[dict[str, Any]] = []

    def _walk(node: dict[str, Any], depth: int, parent_mol_smiles: Optional[str]) -> None:
        ntype = node.get("type")
        children = node.get("children") or []
        if ntype == "reaction":
            meta = node.get("metadata", {}) or {}
            reactants = [
                ch.get("smiles", "") for ch in children if ch.get("type") == "mol"
            ]
            rxn_rows.append(
                {
                    "step": len(rxn_rows) + 1,
                    "depth": depth,
                    "product_smiles": parent_mol_smiles or "",
                    "reactants_smiles": " . ".join(reactants),
                    "classification": meta.get("classification", ""),
                    "policy_name": meta.get("policy_name", ""),
                    "policy_probability": meta.get("policy_probability"),
                    "policy_probability_rank": meta.get("policy_probability_rank"),
                    "library_occurence": meta.get("library_occurence"),
                    "template_code": meta.get("template_code"),
                    "template": meta.get("template", ""),
                    "reaction_smiles": node.get("smiles", ""),
                    "mapped_reaction_smiles": meta.get("mapped_reaction_smiles", ""),
                }
            )
            for ch in children:
                _walk(ch, depth + 1, parent_mol_smiles=None)
        elif ntype == "mol":
            mol_smi = node.get("smiles", "")
            for ch in children:
                _walk(ch, depth, parent_mol_smiles=mol_smi)

    _walk(tree_dict, depth=1, parent_mol_smiles=None)
    return pd.DataFrame(rxn_rows)


@functools.lru_cache(maxsize=4)
def _load_route_annotation_font(size: int = 20) -> ImageFont.ImageFont:
    """Load a crisp TrueType font for route diagram annotations, with fallback."""
    try:
        import matplotlib

        font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    except Exception:
        pass
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def _format_reaction_annotation_lines(
    metadata: Optional[dict[str, Any]],
) -> tuple[Optional[str], Optional[str]]:
    """Format ``policy_probability`` (2 decimals) and ``library_occurence`` for diagram labels."""
    if not isinstance(metadata, dict):
        return None, None

    prob_label: Optional[str] = None
    prob_raw = metadata.get("policy_probability")
    if prob_raw is not None and not isinstance(prob_raw, bool):
        try:
            prob_val = float(prob_raw)
        except (TypeError, ValueError):
            prob_val = math.nan
        if math.isfinite(prob_val):
            prob_label = f"p={prob_val:.2f}"

    occ_label: Optional[str] = None
    occ_raw = metadata.get("library_occurence")
    if occ_raw is not None and not isinstance(occ_raw, bool):
        try:
            occ_val = float(occ_raw)
            if math.isfinite(occ_val):
                occ_label = f"n={int(round(occ_val))}"
        except (TypeError, ValueError):
            text = str(occ_raw).strip()
            if text:
                occ_label = f"n={text}"

    return prob_label, occ_label


def render_route_image(
    tree_dict: dict[str, Any],
    in_stock_colors: Optional[dict[bool, str]] = None,
    show_all: bool = True,
    annotate_reactions: bool = True,
) -> Image.Image:
    """Render an AiZynthFinder route dictionary to a PIL Image via ``ReactionTree``."""
    # Lazy import avoids upfront load cost until rendering is requested, and
    # importing aizynthfinder.reactiontree directly avoids pytorch_lightning.
    from aizynthfinder.reactiontree import ReactionTree

    colors = (
        dict(DEFAULT_IN_STOCK_COLORS)
        if in_stock_colors is None
        else dict(in_stock_colors)
    )
    rtree = ReactionTree.from_dict(tree_dict)
    if not annotate_reactions:
        return rtree.to_image(in_stock_colors=colors, show_all=show_all)

    from rxnutils.routes.image import RouteImageFactory

    route_dict = rtree.to_dict()
    annotation_font = _load_route_annotation_font(20)
    measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    max_label_width = 0

    def _scan_labels(node: dict[str, Any]) -> None:
        nonlocal max_label_width
        if node.get("type") == "reaction":
            prob_label, occ_label = _format_reaction_annotation_lines(
                node.get("metadata")
            )
            for label in (prob_label, occ_label):
                if label:
                    bb = measure_draw.textbbox((0, 0), label, font=annotation_font)
                    max_label_width = max(max_label_width, int(bb[2] - bb[0]))
        for ch in node.get("children") or []:
            _scan_labels(ch)

    _scan_labels(route_dict)

    class _AnnotatedRouteImageFactory(RouteImageFactory):
        """RouteImageFactory subclass that draws reaction metadata next to disconnection nodes."""

        def __init__(self) -> None:
            margin = 100
            self._annotation_font = annotation_font
            self._left_gap = margin // 2
            self._circle_text_gap = 12
            right_gap = (
                max(margin - self._left_gap, self._circle_text_gap + max_label_width + 12)
                if max_label_width > 0
                else (margin - self._left_gap)
            )
            self._x_margin = self._left_gap + right_gap
            super().__init__(
                route_dict,
                in_stock_colors=colors,
                show_all=show_all,
                margin=margin,
            )

        def _extract_mol_tree(self, node: dict[str, Any]) -> dict[str, Any]:
            mol_node: dict[str, Any] = {
                "smiles": node["smiles"],
                "image": self._image_lookup[node["smiles"]],
            }
            rxn_children = node.get("children") or []
            if rxn_children:
                rxn_node = rxn_children[0]
                mol_node["reaction_metadata"] = rxn_node.get("metadata") or {}
                mol_node["children"] = [
                    self._extract_mol_tree(grandchild)
                    for grandchild in (rxn_node.get("children") or [])
                    if not (grandchild.get("hide", False) and not self.show_all)
                ]
            return mol_node

        def _add_effective_size(self, mol_node: dict[str, Any]) -> None:
            children = mol_node.get("children", [])
            for child in children:
                self._add_effective_size(child)
            if children:
                mol_node["eff_height"] = sum(
                    child["eff_height"] for child in children
                ) + self.margin * (len(children) - 1)
                mol_node["eff_width"] = (
                    max(child["eff_width"] for child in children)
                    + mol_node["image"].size[0]
                    + self._x_margin
                )
            else:
                mol_node["eff_height"] = mol_node["image"].size[1]
                mol_node["eff_width"] = mol_node["image"].size[0] + self._x_margin

        def _add_pos(self, mol_node: dict[str, Any], pos: tuple[int, int]) -> None:
            mol_node["left"] = pos[0]
            mol_node["top"] = pos[1]
            children = mol_node.get("children")
            if not children:
                return

            mid_y = pos[1] + int(mol_node["image"].height * 0.5)
            children_height = sum(
                child["eff_height"] for child in children
            ) + self.margin * (len(children) - 1)
            children_leftmost = min(
                pos[0] - self._x_margin - child["image"].width for child in children
            )
            child_y = mid_y - int(children_height * 0.5)
            child_ys = []
            for child in children:
                y_adjust = int((child["eff_height"] - child["image"].height) * 0.5)
                child_ys.append(child_y + y_adjust)
                child_y += self.margin + child["eff_height"]

            for idx, (child, child_y0) in enumerate(zip(children, child_ys)):
                child_x = children_leftmost
                resolved_child_y = child_y0
                if not child.get("children") and idx == 0 and len(children) > 1:
                    resolved_child_y = (
                        child_ys[idx + 1] - self.margin - child["image"].height
                    )
                elif not child.get("children") and idx > 0:
                    resolved_child_y = (
                        child_ys[idx - 1]
                        + self.margin
                        + children[idx - 1]["image"].height
                    )
                self._add_pos(child, (child_x, resolved_child_y))

        def _make_image(self, mol_node: dict[str, Any]) -> None:
            self.image.paste(
                mol_node["image"], (mol_node["left"], mol_node["top"])
            )
            children = mol_node.get("children")
            if not children:
                return

            children_right = max(
                child["left"] + child["image"].width for child in children
            )
            mid_x = children_right + self._left_gap
            mid_y = mol_node["top"] + int(mol_node["image"].height * 0.5)

            self._draw.line((mol_node["left"], mid_y, mid_x, mid_y), fill="black")
            for child in children:
                self._make_image(child)
                child_mid_y = child["top"] + int(0.5 * child["image"].height)
                self._draw.line(
                    (
                        mid_x,
                        mid_y,
                        mid_x,
                        child_mid_y,
                        child["left"] + child["image"].width,
                        child_mid_y,
                    ),
                    fill="black",
                )
            self._draw.ellipse(
                (mid_x - 8, mid_y - 8, mid_x + 8, mid_y + 8),
                fill="black",
                outline="black",
            )

            prob_label, occ_label = _format_reaction_annotation_lines(
                mol_node.get("reaction_metadata")
            )
            text_x = mid_x + self._circle_text_gap
            if prob_label:
                bb = self._draw.textbbox(
                    (0, 0), prob_label, font=self._annotation_font
                )
                self._draw.text(
                    (text_x - bb[0], mid_y - 5 - bb[3]),
                    prob_label,
                    fill="#0f172a",
                    font=self._annotation_font,
                )
            if occ_label:
                bb = self._draw.textbbox(
                    (0, 0), occ_label, font=self._annotation_font
                )
                self._draw.text(
                    (text_x - bb[0], mid_y + 5 - bb[1]),
                    occ_label,
                    fill="#334155",
                    font=self._annotation_font,
                )

    factory = _AnnotatedRouteImageFactory()
    return factory.image


def _format_svg_color(color: Any) -> str:
    """Convert an RGB tuple or CSS color name into an escaped SVG color string."""
    if (
        isinstance(color, (tuple, list))
        and len(color) == 3
        and all(isinstance(c, (int, float)) for c in color)
    ):
        r, g, b = (max(0, min(255, int(round(c)))) for c in color)
        return f"rgb({r},{g},{b})"
    return html.escape(str(color), quote=True)


def render_route_svg(
    tree_dict: dict[str, Any],
    in_stock_colors: Optional[dict[bool, Any]] = None,
    show_all: bool = True,
    annotate_reactions: bool = True,
) -> str:
    """Render an AiZynthFinder route dictionary as a standalone vector SVG string."""
    from aizynthfinder.reactiontree import ReactionTree
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    colors = (
        dict(DEFAULT_IN_STOCK_COLORS)
        if in_stock_colors is None
        else dict(in_stock_colors)
    )
    rtree = ReactionTree.from_dict(tree_dict)
    route_dict = rtree.to_dict()

    mol_entries: list[tuple[str, bool]] = []
    seen_smiles: set[str] = set()

    def _collect_mols(node: dict[str, Any]) -> None:
        if node.get("type") == "mol":
            if not (node.get("hide", False) and not show_all):
                smi = node.get("smiles", "")
                if smi not in seen_smiles:
                    seen_smiles.add(smi)
                    mol_entries.append((smi, bool(node.get("in_stock", False))))
        for ch in node.get("children") or []:
            _collect_mols(ch)

    _collect_mols(route_dict)

    rendered_mols: dict[str, dict[str, Any]] = {}
    for idx_m, (smi, in_stock) in enumerate(mol_entries):
        mol = Chem.MolFromSmiles(smi) if smi else None
        raw_vb_x = 0.0
        raw_vb_y = 0.0
        raw_w = 140.0
        raw_h = 50.0
        inner_svg = ""
        is_fallback = False

        if mol is not None:
            rdDepictor.Compute2DCoords(mol)
            drawer = rdMolDraw2D.MolDraw2DSVG(-1, -1)
            drawer.drawOptions().clearBackground = False
            drawer.drawOptions().padding = 0.08
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            raw_svg = drawer.GetDrawingText()

            vb_match = re.search(
                r"""viewBox=['"]([^'"]+)['"]""", raw_svg, flags=re.IGNORECASE
            )
            if vb_match:
                parts = [float(p) for p in vb_match.group(1).strip().split()]
                if len(parts) == 4:
                    raw_vb_x, raw_vb_y, raw_w, raw_h = parts
            raw_w = max(1.0, raw_w)
            raw_h = max(1.0, raw_h)

            body_match = re.search(
                r"<svg\b[^>]*>(.*)</svg>", raw_svg, flags=re.DOTALL | re.IGNORECASE
            )
            inner_svg = body_match.group(1).strip() if body_match else ""
            # Defensively namespace any element IDs to prevent cross-molecule collisions
            prefix = f"m{idx_m}_"
            found_ids = set(re.findall(r"""\bid=['"]([^'"]+)['"]""", inner_svg))
            for old_id in found_ids:
                new_id = f"{prefix}{old_id}"
                inner_svg = inner_svg.replace(f'id="{old_id}"', f'id="{new_id}"')
                inner_svg = inner_svg.replace(f"id='{old_id}'", f"id='{new_id}'")
                inner_svg = inner_svg.replace(f"url(#{old_id})", f"url(#{new_id})")
                inner_svg = inner_svg.replace(f'href="#{old_id}"', f'href="#{new_id}"')
                inner_svg = inner_svg.replace(f"href='#{old_id}'", f"href='#{new_id}'")
        else:
            is_fallback = True
            escaped_smi = html.escape(smi or "?")
            raw_w = max(120.0, len(escaped_smi) * 8.0 + 20.0)
            raw_h = 44.0
            inner_svg = (
                f'<text x="{raw_w / 2:.1f}" y="{raw_h / 2 + 5:.1f}" '
                f'text-anchor="middle" font-family="monospace" font-size="13" '
                f'fill="#0f172a">{escaped_smi}</text>'
            )

        frame_raw = colors.get(in_stock, DEFAULT_IN_STOCK_COLORS[in_stock])
        rendered_mols[smi] = {
            "raw_vb_x": raw_vb_x,
            "raw_vb_y": raw_vb_y,
            "raw_w": raw_w,
            "raw_h": raw_h,
            "inner_svg": inner_svg,
            "frame_color": _format_svg_color(frame_raw),
            "is_fallback": is_fallback,
        }

    max_dim = max(
        (max(m["raw_w"], m["raw_h"]) for m in rendered_mols.values()),
        default=1.0,
    )
    scale = min(1.0, 260.0 / max_dim) if max_dim > 0 else 1.0
    mol_pad = 16.0
    min_box_w = 56.0
    min_box_h = 44.0

    for m in rendered_mols.values():
        draw_w = m["raw_w"] * scale
        draw_h = m["raw_h"] * scale
        m["draw_w"] = draw_w
        m["draw_h"] = draw_h
        m["box_w"] = max(min_box_w, draw_w + 2.0 * mol_pad)
        m["box_h"] = max(min_box_h, draw_h + 2.0 * mol_pad)

    annotation_font = _load_route_annotation_font(17)
    measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_label_width = 0.0

    def _measure_label_width(text: str) -> float:
        try:
            bb = measure_draw.textbbox((0, 0), text, font=annotation_font)
            return float(bb[2] - bb[0])
        except Exception:
            return len(text) * 10.5

    if annotate_reactions:
        def _scan_labels(node: dict[str, Any]) -> None:
            nonlocal max_label_width
            if node.get("type") == "reaction":
                prob_label, occ_label = _format_reaction_annotation_lines(
                    node.get("metadata")
                )
                for lbl in (prob_label, occ_label):
                    if lbl:
                        max_label_width = max(max_label_width, _measure_label_width(lbl))
            for ch in node.get("children") or []:
                _scan_labels(ch)

        _scan_labels(route_dict)

    margin = 100.0
    left_gap = margin / 2.0
    circle_text_gap = 12.0
    right_gap = (
        max(margin - left_gap, circle_text_gap + max_label_width + 14.0)
        if (annotate_reactions and max_label_width > 0)
        else (margin - left_gap)
    )
    x_margin = left_gap + right_gap

    def _extract_mol_tree(node: dict[str, Any]) -> dict[str, Any]:
        smi = node["smiles"]
        spec = rendered_mols[smi]
        mol_node: dict[str, Any] = {
            "smiles": smi,
            "spec": spec,
            "width": spec["box_w"],
            "height": spec["box_h"],
        }
        rxn_children = node.get("children") or []
        if rxn_children:
            rxn_node = rxn_children[0]
            mol_node["reaction_metadata"] = rxn_node.get("metadata") or {}
            mol_node["children"] = [
                _extract_mol_tree(grandchild)
                for grandchild in (rxn_node.get("children") or [])
                if not (grandchild.get("hide", False) and not show_all)
            ]
        return mol_node

    def _add_effective_size(mol_node: dict[str, Any]) -> None:
        children = mol_node.get("children", [])
        for child in children:
            _add_effective_size(child)
        if children:
            mol_node["eff_height"] = sum(
                child["eff_height"] for child in children
            ) + margin * (len(children) - 1)
            mol_node["eff_width"] = (
                max(child["eff_width"] for child in children)
                + mol_node["width"]
                + x_margin
            )
        else:
            mol_node["eff_height"] = mol_node["height"]
            mol_node["eff_width"] = mol_node["width"] + x_margin

    def _add_pos(mol_node: dict[str, Any], pos: tuple[float, float]) -> None:
        mol_node["left"] = pos[0]
        mol_node["top"] = pos[1]
        children = mol_node.get("children")
        if not children:
            return

        mid_y = pos[1] + mol_node["height"] * 0.5
        children_height = sum(
            child["eff_height"] for child in children
        ) + margin * (len(children) - 1)
        children_leftmost = min(
            pos[0] - x_margin - child["width"] for child in children
        )
        child_y = mid_y - children_height * 0.5
        child_ys: list[float] = []
        for child in children:
            y_adjust = (child["eff_height"] - child["height"]) * 0.5
            child_ys.append(child_y + y_adjust)
            child_y += margin + child["eff_height"]

        for idx, (child, child_y0) in enumerate(zip(children, child_ys)):
            child_x = children_leftmost
            resolved_child_y = child_y0
            if not child.get("children") and idx == 0 and len(children) > 1:
                resolved_child_y = child_ys[idx + 1] - margin - child["height"]
            elif not child.get("children") and idx > 0:
                resolved_child_y = (
                    child_ys[idx - 1] + margin + children[idx - 1]["height"]
                )
            _add_pos(child, (child_x, resolved_child_y))

    mol_tree = _extract_mol_tree(route_dict)
    _add_effective_size(mol_tree)
    pos0 = (
        mol_tree["eff_width"] - mol_tree["width"] + margin,
        mol_tree["eff_height"] * 0.5 - mol_tree["height"] * 0.5,
    )
    _add_pos(mol_tree, pos0)

    placed_mols: list[dict[str, Any]] = []
    edges: list[tuple[float, float, float, float]] = []
    polylines: list[list[tuple[float, float]]] = []
    circles: list[tuple[float, float, float]] = []
    annotations: list[tuple[float, float, str, str, str]] = []

    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")

    def _expand_bounds(x0: float, y0: float, x1: float, y1: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        min_x = min(min_x, x0)
        min_y = min(min_y, y0)
        max_x = max(max_x, x1)
        max_y = max(max_y, y1)

    def _collect_drawables(mol_node: dict[str, Any]) -> None:
        left = mol_node["left"]
        top = mol_node["top"]
        w = mol_node["width"]
        h = mol_node["height"]
        placed_mols.append(mol_node)
        _expand_bounds(left, top, left + w, top + h)

        children = mol_node.get("children")
        if not children:
            return

        children_right = max(child["left"] + child["width"] for child in children)
        mid_x = children_right + left_gap
        mid_y = top + h * 0.5
        edges.append((left, mid_y, mid_x, mid_y))
        for child in children:
            _collect_drawables(child)
            child_mid_y = child["top"] + child["height"] * 0.5
            polylines.append(
                [
                    (mid_x, mid_y),
                    (mid_x, child_mid_y),
                    (child["left"] + child["width"], child_mid_y),
                ]
            )

        r = 7.5
        circles.append((mid_x, mid_y, r))
        _expand_bounds(mid_x - r, mid_y - r, mid_x + r, mid_y + r)

        if annotate_reactions:
            prob_label, occ_label = _format_reaction_annotation_lines(
                mol_node.get("reaction_metadata")
            )
            text_x = mid_x + circle_text_gap
            if prob_label:
                annotations.append((text_x, mid_y - 6.0, prob_label, "#0f172a", "alphabetic"))
                _expand_bounds(
                    text_x,
                    mid_y - 24.0,
                    text_x + _measure_label_width(prob_label),
                    mid_y - 4.0,
                )
            if occ_label:
                annotations.append((text_x, mid_y + 18.0, occ_label, "#334155", "alphabetic"))
                _expand_bounds(
                    text_x,
                    mid_y + 2.0,
                    text_x + _measure_label_width(occ_label),
                    mid_y + 22.0,
                )

    _collect_drawables(mol_tree)

    outer_pad = 24.0
    if not math.isfinite(min_x):
        min_x, min_y, max_x, max_y = 0.0, 0.0, 120.0, 80.0
    dx = outer_pad - min_x
    dy = outer_pad - min_y
    total_w = (max_x - min_x) + 2.0 * outer_pad
    total_h = (max_y - min_y) + 2.0 * outer_pad

    svg_parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{total_w:.1f}" height="{total_h:.1f}" '
            f'viewBox="0 0 {total_w:.1f} {total_h:.1f}">'
        ),
        f'  <rect x="0" y="0" width="{total_w:.1f}" height="{total_h:.1f}" fill="#ffffff" />',
        '  <g class="route-edges" stroke="#000000" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round">',
    ]

    for x0, y0, x1, y1 in edges:
        svg_parts.append(
            f'    <line x1="{x0 + dx:.2f}" y1="{y0 + dy:.2f}" x2="{x1 + dx:.2f}" y2="{y1 + dy:.2f}" />'
        )
    for pts in polylines:
        pts_str = " ".join(f"{px + dx:.2f},{py + dy:.2f}" for px, py in pts)
        svg_parts.append(f'    <polyline points="{pts_str}" />')
    for cx, cy, r in circles:
        svg_parts.append(
            f'    <circle cx="{cx + dx:.2f}" cy="{cy + dy:.2f}" r="{r:.1f}" fill="#000000" stroke="none" />'
        )
    svg_parts.append("  </g>")

    if annotations:
        svg_parts.append(
            '  <g class="route-annotations" font-family="DejaVu Sans, Arial, Helvetica, sans-serif" font-size="16" font-weight="500">'
        )
        for tx, ty, label_text, fill_color, _baseline in annotations:
            svg_parts.append(
                f'    <text x="{tx + dx:.2f}" y="{ty + dy:.2f}" fill="{fill_color}">{html.escape(label_text)}</text>'
            )
        svg_parts.append("  </g>")

    svg_parts.append('  <g class="route-molecules">')
    for mnode in placed_mols:
        spec = mnode["spec"]
        bx = mnode["left"] + dx
        by = mnode["top"] + dy
        bw = mnode["width"]
        bh = mnode["height"]
        draw_w = spec["draw_w"]
        draw_h = spec["draw_h"]
        inner_x = bx + (bw - draw_w) * 0.5
        inner_y = by + (bh - draw_h) * 0.5
        svg_parts.append(
            f'    <rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
            f'rx="10" ry="10" fill="#ffffff" stroke="{spec["frame_color"]}" stroke-width="2" />'
        )
        svg_parts.append(
            f'    <svg x="{inner_x:.2f}" y="{inner_y:.2f}" width="{draw_w:.2f}" height="{draw_h:.2f}" '
            f'viewBox="{spec["raw_vb_x"]:.2f} {spec["raw_vb_y"]:.2f} {spec["raw_w"]:.2f} {spec["raw_h"]:.2f}">'
        )
        if spec["inner_svg"]:
            svg_parts.append(f'      {spec["inner_svg"]}')
        svg_parts.append("    </svg>")
    svg_parts.append("  </g>")
    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


# ---------------------------------------------------------------------------
# Global statistics across all AiZynthFinder batch JSON outputs
# ---------------------------------------------------------------------------


def collect_global_statistics(
    source: str | Path | AiZynthOutputIndex,
) -> pd.DataFrame:
    """Scan all AiZynthFinder JSON files and collect per-target global statistics.

    Each target record is classified as:
    - ``'solved'``: ``record['is_solved']`` is True
    - ``'partially solved'``: not solved, with >=1 stored tree having >=1 reaction step
    - ``'unsolved'``: not solved and no reaction steps in any stored tree

    The representative route for ``n_steps`` and ``stock_availability`` is chosen via
    :func:`select_default_route_idx` so partial routes are counted accurately even when
    ``StateScorer`` places a 0-step root node at ``trees[0]``.
    """
    index = (
        source
        if isinstance(source, AiZynthOutputIndex)
        else AiZynthOutputIndex(source)
    )

    rows: list[dict[str, Any]] = []
    for path in index.files:
        payload = _open_json_file(path)
        for rec in payload.get("data", []):
            trees = rec.get("trees") or []
            is_solved = bool(rec.get("is_solved", False))

            n_stored_solved = 0
            n_stored_partial = 0
            n_stored_unsolved = 0
            for tr in trees:
                tr_status = classify_route_status(tr)
                if tr_status == "solved":
                    n_stored_solved += 1
                elif tr_status == "partially solved":
                    n_stored_partial += 1
                else:
                    n_stored_unsolved += 1

            rep_steps = 0
            rep_stock_avail: Optional[float] = None
            rep_created_iter = 0
            rep_prec_in_stock = int(rec.get("number_of_precursors_in_stock", 0) or 0)
            rep_prec_total = int(rec.get("number_of_precursors", 0) or 0)
            rep_stocks_contributing: tuple[str, ...] = ()
            rep_stocks_all_bb: tuple[str, ...] = ()
            rep_stocks_all_in_stock_bb: tuple[str, ...] = ()

            if trees:
                rep_tree = trees[select_default_route_idx(trees)]
                rep_scores = rep_tree.get("scores") or {}
                rep_meta = rep_tree.get("metadata") or {}
                rep_steps = _count_tree_reactions(rep_tree)
                if isinstance(rep_scores.get("stock availability"), (int, float)):
                    rep_stock_avail = float(rep_scores["stock availability"])
                if isinstance(rep_meta.get("created_at_iteration"), (int, float)):
                    rep_created_iter = int(rep_meta["created_at_iteration"])
                if isinstance(rep_scores.get("number of pre-cursors in stock"), (int, float)):
                    rep_prec_in_stock = int(rep_scores["number of pre-cursors in stock"])
                if isinstance(rep_scores.get("number of pre-cursors"), (int, float)):
                    rep_prec_total = int(rep_scores["number of pre-cursors"])
                stock_usage = extract_route_stock_usage(
                    rep_tree, stock_info=rec.get("stock_info")
                )
                rep_stocks_contributing = stock_usage["contributing"]
                rep_stocks_all_bb = stock_usage["all_building_blocks"]
                rep_stocks_all_in_stock_bb = stock_usage["all_in_stock_building_blocks"]

            if is_solved or n_stored_solved > 0:
                status = "solved"
            elif n_stored_partial > 0:
                status = "partially solved"
            else:
                status = "unsolved"

            prof = rec.get("profiling") or {}
            rows.append(
                {
                    "source_file": path.name,
                    "target": rec.get("target", ""),
                    "status": status,
                    "is_solved": is_solved,
                    "n_steps": rep_steps,
                    "record_steps": int(rec.get("number_of_steps", 0) or 0),
                    "state_score": float(rec.get("top_score", 0.0) or 0.0),
                    "stock_availability": rep_stock_avail,
                    "precursors_in_stock": rep_prec_in_stock,
                    "precursors_total": rep_prec_total,
                    "stocks_contributing": rep_stocks_contributing,
                    "stocks_all_building_blocks": rep_stocks_all_bb,
                    "stocks_all_in_stock_building_blocks": rep_stocks_all_in_stock_bb,
                    "is_single_vendor": bool(rep_stocks_all_bb),
                    "n_routes_total": int(rec.get("number_of_routes", 0) or 0),
                    "n_routes_solved": int(rec.get("number_of_solved_routes", 0) or 0),
                    "n_stored_trees": len(trees),
                    "n_stored_solved": n_stored_solved,
                    "n_stored_partial": n_stored_partial,
                    "n_stored_unsolved": n_stored_unsolved,
                    "first_solution_iteration": int(
                        rec.get("first_solution_iteration", 0) or 0
                    ),
                    "best_route_iteration": rep_created_iter,
                    "total_iterations": int(prof.get("iterations", 0) or 0),
                    "search_time": float(rec.get("search_time", 0.0) or 0.0),
                    "first_solution_time": float(
                        rec.get("first_solution_time", 0.0) or 0.0
                    ),
                }
            )

    return pd.DataFrame(rows)


def summarize_global_statistics(
    stats_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build status breakdown and numeric distribution summary tables from ``stats_df``.

    Returns ``(status_summary_df, numeric_summary_df)``.
    """
    if stats_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    total_targets = len(stats_df)
    total_stored_routes = int(stats_df["n_stored_trees"].sum())
    route_col_map = {
        "solved": "n_stored_solved",
        "partially solved": "n_stored_partial",
        "unsolved": "n_stored_unsolved",
    }

    status_rows: list[dict[str, Any]] = []
    for status in STATUS_ORDER:
        sub = stats_df[stats_df["status"] == status]
        n_tgt = len(sub)
        n_routes = int(stats_df[route_col_map[status]].sum())
        solved_iters = (
            sub.loc[sub["first_solution_iteration"] > 0, "first_solution_iteration"]
            if status == "solved"
            else pd.Series(dtype=float)
        )
        status_rows.append(
            {
                "Status": STATUS_LABELS[status],
                "Targets": n_tgt,
                "Targets (%)": round(100.0 * n_tgt / total_targets, 2) if total_targets else 0.0,
                "Stored Routes": n_routes,
                "Stored Routes (%)": (
                    round(100.0 * n_routes / total_stored_routes, 2)
                    if total_stored_routes
                    else 0.0
                ),
                "Mean Steps": round(float(sub["n_steps"].mean()), 2) if n_tgt else None,
                "Median Steps": round(float(sub["n_steps"].median()), 2) if n_tgt else None,
                "Mean State Score": round(float(sub["state_score"].mean()), 4) if n_tgt else None,
                "Median State Score": round(float(sub["state_score"].median()), 4) if n_tgt else None,
                "Median 1st Sol. Iter": (
                    round(float(solved_iters.median()), 1) if not solved_iters.empty else None
                ),
            }
        )

    all_solved_iters = stats_df.loc[
        stats_df["first_solution_iteration"] > 0, "first_solution_iteration"
    ]
    status_rows.append(
        {
            "Status": "Total / All",
            "Targets": total_targets,
            "Targets (%)": 100.0,
            "Stored Routes": total_stored_routes,
            "Stored Routes (%)": 100.0 if total_stored_routes else 0.0,
            "Mean Steps": round(float(stats_df["n_steps"].mean()), 2),
            "Median Steps": round(float(stats_df["n_steps"].median()), 2),
            "Mean State Score": round(float(stats_df["state_score"].mean()), 4),
            "Median State Score": round(float(stats_df["state_score"].median()), 4),
            "Median 1st Sol. Iter": (
                round(float(all_solved_iters.median()), 1)
                if not all_solved_iters.empty
                else None
            ),
        }
    )
    status_summary_df = pd.DataFrame(status_rows)

    def _quantiles_row(label: str, series: pd.Series, decimals: int = 2) -> dict[str, Any]:
        clean = pd.to_numeric(series, errors="coerce").dropna()
        if clean.empty:
            return {
                "Metric": label,
                "Count": 0,
                "Mean": None,
                "Std": None,
                "Min": None,
                "25%": None,
                "Median": None,
                "75%": None,
                "90%": None,
                "Max": None,
            }
        return {
            "Metric": label,
            "Count": int(len(clean)),
            "Mean": round(float(clean.mean()), decimals),
            "Std": round(float(clean.std(ddof=1)), decimals) if len(clean) > 1 else 0.0,
            "Min": round(float(clean.min()), decimals),
            "25%": round(float(clean.quantile(0.25)), decimals),
            "Median": round(float(clean.median()), decimals),
            "75%": round(float(clean.quantile(0.75)), decimals),
            "90%": round(float(clean.quantile(0.90)), decimals),
            "Max": round(float(clean.max()), decimals),
        }

    solved_df = stats_df[stats_df["status"] == "solved"]
    numeric_rows = [
        _quantiles_row("Steps (all targets)", stats_df["n_steps"], decimals=2),
        _quantiles_row("Steps (solved targets)", solved_df["n_steps"], decimals=2),
        _quantiles_row("State score (all targets)", stats_df["state_score"], decimals=4),
        _quantiles_row(
            "Needed iterations to 1st solution (solved)",
            solved_df.loc[
                solved_df["first_solution_iteration"] > 0, "first_solution_iteration"
            ],
            decimals=1,
        ),
        _quantiles_row(
            "Best-route creation iteration (solved)",
            solved_df["best_route_iteration"],
            decimals=1,
        ),
        _quantiles_row(
            "Total MCTS iterations run (all targets)",
            stats_df["total_iterations"],
            decimals=1,
        ),
    ]
    numeric_summary_df = pd.DataFrame(numeric_rows)
    return status_summary_df, numeric_summary_df


def summarize_batch_statistics(stats_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-batch (per JSON file) molecule resolution counts and shares."""
    if stats_df.empty or not {"source_file", "status"}.issubset(stats_df.columns):
        return pd.DataFrame()

    batch_names = sorted(
        stats_df["source_file"].dropna().astype(str).unique(),
        key=_natural_sort_key,
    )
    rows: list[dict[str, Any]] = []
    for batch_name in batch_names:
        sub = stats_df[stats_df["source_file"].astype(str) == batch_name]
        n_tot = int(len(sub))
        n_full = int((sub["status"] == "solved").sum())
        n_partial = int((sub["status"] == "partially solved").sum())
        n_none = int((sub["status"] == "unsolved").sum())
        rows.append(
            {
                "Batch File": batch_name,
                "Total Molecules": n_tot,
                "Full Route": n_full,
                "Full Route (%)": round(100.0 * n_full / n_tot, 2) if n_tot else 0.0,
                "Partial Route": n_partial,
                "Partial Route (%)": round(100.0 * n_partial / n_tot, 2) if n_tot else 0.0,
                "No Route": n_none,
                "No Route (%)": round(100.0 * n_none / n_tot, 2) if n_tot else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_global_statistics(
    stats_df: pd.DataFrame,
    figsize: tuple[float, float] = (14, 10),
) -> Any:
    """Create a 2x2 matplotlib Figure of global AiZynthFinder route statistics.

    Uses ``Figure`` + ``FigureCanvasAgg`` directly for thread-safe headless rendering.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    if stats_df.empty:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No records available", ha="center", va="center")
            ax.set_axis_off()
        fig.tight_layout()
        return fig

    total_n = len(stats_df)
    n_files = stats_df["source_file"].nunique() if "source_file" in stats_df.columns else 0
    fig.suptitle(
        f"Global AiZynthFinder Route Statistics ({total_n:,} targets across {n_files:,} batch files)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Unsolved vs Partially Solved vs Fully Solved
    ax_status = axes[0, 0]
    counts = [int((stats_df["status"] == s).sum()) for s in STATUS_ORDER]
    labels = [STATUS_LABELS[s] for s in STATUS_ORDER]
    colors = [STATUS_COLORS[s] for s in STATUS_ORDER]
    bars = ax_status.bar(labels, counts, color=colors, edgecolor="white", width=0.58)
    ax_status.set_title("Route Resolution Status")
    ax_status.set_ylabel("Number of targets")
    ax_status.grid(axis="y", linestyle="--", alpha=0.35)
    ax_status.set_ylim(0, max(counts) * 1.18 if max(counts) > 0 else 1)
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / total_n if total_n else 0.0
        ax_status.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Panel 2: Histogram of Number of Steps (discrete integer bins, stacked by status)
    ax_steps = axes[0, 1]
    max_step = int(stats_df["n_steps"].max()) if not stats_df["n_steps"].empty else 0
    step_values = np.arange(0, max_step + 1)
    bottom = np.zeros(len(step_values), dtype=float)
    for status in STATUS_ORDER:
        sub = stats_df[stats_df["status"] == status]
        vc = sub["n_steps"].value_counts()
        heights = np.array([vc.get(k, 0) for k in step_values], dtype=float)
        if heights.sum() > 0:
            ax_steps.bar(
                step_values,
                heights,
                bottom=bottom,
                color=STATUS_COLORS[status],
                label=STATUS_LABELS[status],
                edgecolor="white",
                width=0.8,
            )
            bottom += heights
    ax_steps.set_title("Histogram of Number of Steps")
    ax_steps.set_xlabel("Number of reaction steps (representative route)")
    ax_steps.set_ylabel("Number of targets")
    ax_steps.set_xticks(step_values)
    ax_steps.grid(axis="y", linestyle="--", alpha=0.35)
    ax_steps.legend(frameon=False, fontsize=9)

    # Panel 3: Distribution of State Scores (stacked by status)
    ax_score = axes[1, 0]
    score_series = []
    score_colors = []
    score_labels = []
    for status in STATUS_ORDER:
        vals = stats_df.loc[stats_df["status"] == status, "state_score"].dropna().to_numpy()
        if len(vals) > 0:
            score_series.append(vals)
            score_colors.append(STATUS_COLORS[status])
            score_labels.append(STATUS_LABELS[status])
    if score_series:
        bins = np.linspace(0.0, 1.0, 41)
        ax_score.hist(
            score_series,
            bins=bins,
            stacked=True,
            color=score_colors,
            label=score_labels,
            edgecolor="white",
            linewidth=0.4,
        )
        ax_score.legend(frameon=False, fontsize=9)
    ax_score.set_title("Distribution of State Scores")
    ax_score.set_xlabel("Top state score")
    ax_score.set_ylabel("Number of targets")
    ax_score.set_xlim(0.0, 1.02)
    ax_score.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 4: Distribution of Needed Iteration Steps (first_solution_iteration, solved targets)
    ax_iter = axes[1, 1]
    solved_iters = (
        stats_df.loc[
            (stats_df["status"] == "solved") & (stats_df["first_solution_iteration"] > 0),
            "first_solution_iteration",
        ]
        .dropna()
        .to_numpy(dtype=float)
    )
    ax_iter.set_title("Needed Iterations to First Solution (Solved Targets)")
    ax_iter.set_xlabel("First solution iteration")
    ax_iter.set_ylabel("Number of solved targets")
    if len(solved_iters) == 0:
        ax_iter.text(
            0.5,
            0.5,
            "No solved targets available",
            ha="center",
            va="center",
            transform=ax_iter.transAxes,
            color="#555",
        )
    else:
        min_it = max(1.0, float(solved_iters.min()))
        max_it = float(solved_iters.max())
        use_log = max_it / min_it >= 20.0
        if use_log:
            bins_it = np.geomspace(min_it, max_it * 1.05, 30)
            ax_iter.hist(
                solved_iters,
                bins=bins_it,
                color="#2563eb",
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )
            ax_iter.set_xscale("log")
            ax_iter.xaxis.set_major_formatter(
                FuncFormatter(lambda x, _pos: f"{int(x):,}" if x >= 1 else f"{x:g}")
            )
        else:
            bins_it = np.arange(int(min_it), int(max_it) + 2) - 0.5
            ax_iter.hist(
                solved_iters,
                bins=bins_it,
                color="#2563eb",
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )

        med_it = float(np.median(solved_iters))
        mean_it = float(np.mean(solved_iters))
        ax_iter.axvline(
            med_it,
            color="#15803d",
            linestyle="--",
            linewidth=1.6,
            label=f"Median = {med_it:.1f}",
        )
        ax_iter.axvline(
            mean_it,
            color="#d97706",
            linestyle=":",
            linewidth=1.8,
            label=f"Mean = {mean_it:.1f}",
        )
        ax_iter.legend(frameon=False, fontsize=9)
        ax_iter.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def plot_resolution_statistics(
    stats_df: pd.DataFrame,
    figsize: tuple[float, float] = (14, 10.5),
) -> Any:
    """Create a 3-panel Figure showing overall and per-batch molecule route resolution.

    Panel 1 shows the overall proportion of molecules with a full route, partial
    route, or no route relative to all molecules. Panels 2a and 2b show the same
    breakdown per batch (per JSON file) as percentages and molecule counts.
    Uses ``Figure`` + ``FigureCanvasAgg`` directly for thread-safe headless rendering.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, gridspec_kw={"height_ratios": [0.95, 1.85, 1.85]})

    batch_df = summarize_batch_statistics(stats_df)
    if stats_df.empty or batch_df.empty:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No records available", ha="center", va="center")
            ax.set_axis_off()
        fig.tight_layout()
        return fig

    total_n = int(len(stats_df))
    n_batches = int(len(batch_df))
    fig.suptitle(
        f"Molecule Route Resolution: Overall & Per Batch ({total_n:,} molecules across "
        f"{n_batches:,} JSON file{'s' if n_batches != 1 else ''})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel 1: Overall Route Resolution Relative to All Molecules
    ax_overall = axes[0]
    left = 0.0
    for status in STATUS_ORDER:
        cnt = int((stats_df["status"] == status).sum())
        pct = 100.0 * cnt / total_n if total_n else 0.0
        legend_lbl = f"{RESOLUTION_LABELS[status]}: {cnt:,} / {total_n:,} ({pct:.1f}%)"
        ax_overall.barh(
            [0.14],
            [pct],
            left=[left],
            height=0.46,
            color=STATUS_COLORS[status],
            edgecolor="white",
            linewidth=1.2,
            label=legend_lbl,
        )
        if pct >= 12.0:
            ax_overall.text(
                left + pct / 2.0,
                0.14,
                f"{pct:.1f}%\n({cnt:,})",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
        elif pct >= 7.0:
            ax_overall.text(
                left + pct / 2.0,
                0.14,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9.0,
                fontweight="bold",
            )
        left += pct

    ax_overall.set_xlim(0.0, 100.0)
    ax_overall.set_ylim(-0.68, 0.50)
    ax_overall.set_yticks([])
    ax_overall.set_xticks([0, 20, 40, 60, 80, 100])
    ax_overall.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{int(v)}%"))
    ax_overall.set_xlabel("Share of all molecules (%)")
    ax_overall.set_title("1. Overall Route Resolution Relative to All Molecules")
    ax_overall.grid(axis="x", linestyle="--", alpha=0.3)
    ax_overall.legend(
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    # Shared setup for Panel 2a & Panel 2b
    x = np.arange(n_batches)
    batch_labels = [_batch_display_label(b) for b in batch_df["Batch File"]]
    if n_batches <= 3:
        bar_width = 0.45
        edge_color = "white"
        line_width = 0.6
    elif n_batches <= 30:
        bar_width = 0.76
        edge_color = "white"
        line_width = 0.6
    else:
        bar_width = 1.0
        edge_color = "none"
        line_width = 0.0

    def _configure_batch_xaxis(ax: Any, show_xlabel: bool) -> None:
        if n_batches > 30:
            ax.set_xlim(-0.5, n_batches - 0.5)
            tick_indices = sorted(
                {int(round(v)) for v in np.linspace(0, n_batches - 1, min(16, n_batches))}
            )
            ax.set_xticks(tick_indices)
            ax.set_xticklabels(
                [batch_labels[i] for i in tick_indices],
                rotation=30,
                ha="right",
                fontsize=8.5,
            )
        else:
            rotate = n_batches > 8 or any(len(lbl) > 10 for lbl in batch_labels)
            ax.set_xticks(x)
            ax.set_xticklabels(
                batch_labels,
                rotation=35 if rotate else 0,
                ha="right" if rotate else "center",
                fontsize=8.5 if n_batches > 12 else 9,
            )
        if show_xlabel:
            ax.set_xlabel("Batch (JSON file)")

    pct_col_map = {
        "solved": "Full Route (%)",
        "partially solved": "Partial Route (%)",
        "unsolved": "No Route (%)",
    }
    cnt_col_map = {
        "solved": "Full Route",
        "partially solved": "Partial Route",
        "unsolved": "No Route",
    }
    totals = batch_df["Total Molecules"].to_numpy(dtype=int)

    # Panel 2a: Per-Batch Share of Molecules (%)
    ax_pct = axes[1]
    bottom_pct = np.zeros(n_batches, dtype=float)
    for status in STATUS_ORDER:
        vals = batch_df[pct_col_map[status]].to_numpy(dtype=float)
        ax_pct.bar(
            x,
            vals,
            bottom=bottom_pct,
            width=bar_width,
            color=STATUS_COLORS[status],
            edgecolor=edge_color,
            linewidth=line_width,
            label=RESOLUTION_LABELS[status],
        )
        if n_batches <= 20:
            for xi, btm, val in zip(x, bottom_pct, vals):
                if val >= 12.0:
                    ax_pct.text(
                        xi,
                        btm + val / 2.0,
                        f"{val:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                        fontweight="bold",
                    )
        bottom_pct += vals

    if n_batches <= 20:
        ax_pct.set_ylim(0.0, 113.0)
        for xi, tot in zip(x, totals):
            ax_pct.text(
                xi,
                101.5,
                f"n={tot:,}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#334155",
            )
    elif n_batches > 30:
        ax_pct.set_ylim(0.0, 100.0)
    else:
        ax_pct.set_ylim(0.0, 102.0)

    ax_pct.set_yticks([0, 20, 40, 60, 80, 100])
    ax_pct.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{int(v)}%"))
    ax_pct.set_ylabel("Share of batch molecules (%)")
    ax_pct.set_title("2a. Per-Batch Route Resolution — Share of Molecules per JSON File (%)")
    ax_pct.grid(axis="y", linestyle="--", alpha=0.3)
    ax_pct.legend(
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.16),
        frameon=False,
        fontsize=9,
    )
    _configure_batch_xaxis(ax_pct, show_xlabel=False)

    # Panel 2b: Per-Batch Molecule Counts
    ax_cnt = axes[2]
    bottom_cnt = np.zeros(n_batches, dtype=float)
    for status in STATUS_ORDER:
        vals = batch_df[cnt_col_map[status]].to_numpy(dtype=float)
        ax_cnt.bar(
            x,
            vals,
            bottom=bottom_cnt,
            width=bar_width,
            color=STATUS_COLORS[status],
            edgecolor=edge_color,
            linewidth=line_width,
            label=RESOLUTION_LABELS[status],
        )
        bottom_cnt += vals

    max_tot = int(totals.max()) if len(totals) > 0 else 0
    if n_batches <= 20:
        ax_cnt.set_ylim(0.0, max_tot * 1.18 if max_tot > 0 else 1.0)
        for xi, tot in zip(x, totals):
            ax_cnt.text(
                xi,
                tot,
                f"{tot:,}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#334155",
            )
    else:
        ax_cnt.set_ylim(0.0, max_tot * 1.10 if max_tot > 0 else 1.0)

    ax_cnt.set_ylabel("Number of molecules")
    ax_cnt.set_title("2b. Per-Batch Route Resolution — Molecule Counts per JSON File")
    ax_cnt.grid(axis="y", linestyle="--", alpha=0.35)
    _configure_batch_xaxis(ax_cnt, show_xlabel=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=2.0)
    return fig


def _format_stock_combo_label(combo: tuple[str, ...]) -> str:
    if not combo:
        return "Multi-vendor required"
    if len(combo) == 1:
        return f"{combo[0]} only"
    return " + ".join(combo)


def _normalize_stock_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, tuple):
        return value
    if isinstance(value, (list, set)):
        return tuple(sorted(str(v) for v in value if v))
    return ()


def summarize_stock_statistics(
    stats_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize stock catalog usage and single-vendor coverage for solved & partial routes."""
    required_cols = {
        "status",
        "stocks_contributing",
        "stocks_all_building_blocks",
        "stocks_all_in_stock_building_blocks",
    }
    if stats_df.empty or not required_cols.issubset(stats_df.columns):
        return pd.DataFrame(), pd.DataFrame()

    solved_df = stats_df[stats_df["status"] == "solved"]
    partial_df = stats_df[stats_df["status"] == "partially solved"]
    n_solved = len(solved_df)
    n_partial = len(partial_df)
    n_combined = n_solved + n_partial
    if n_combined == 0:
        return pd.DataFrame(), pd.DataFrame()

    contrib_solved: Counter[str] = Counter()
    all_bb_solved: Counter[str] = Counter()
    exclusive_all_bb_solved: Counter[str] = Counter()
    solved_combos: Counter[tuple[str, ...]] = Counter()

    for contrib_raw, all_bb_raw in zip(
        solved_df["stocks_contributing"],
        solved_df["stocks_all_building_blocks"],
    ):
        contrib = _normalize_stock_tuple(contrib_raw)
        all_bb = _normalize_stock_tuple(all_bb_raw)
        for stock in contrib:
            contrib_solved[stock] += 1
        for stock in all_bb:
            all_bb_solved[stock] += 1
        if len(all_bb) == 1:
            exclusive_all_bb_solved[all_bb[0]] += 1
        solved_combos[all_bb] += 1

    contrib_partial: Counter[str] = Counter()
    all_in_stock_partial: Counter[str] = Counter()
    partial_in_stock_combos: Counter[tuple[str, ...]] = Counter()
    n_partial_no_stock = 0
    n_partial_single_in_stock = 0
    n_partial_multi_in_stock = 0

    for contrib_raw, all_in_raw in zip(
        partial_df["stocks_contributing"],
        partial_df["stocks_all_in_stock_building_blocks"],
    ):
        contrib = _normalize_stock_tuple(contrib_raw)
        all_in = _normalize_stock_tuple(all_in_raw)
        if not contrib:
            n_partial_no_stock += 1
            continue
        for stock in contrib:
            contrib_partial[stock] += 1
        if all_in:
            n_partial_single_in_stock += 1
            partial_in_stock_combos[all_in] += 1
            for stock in all_in:
                all_in_stock_partial[stock] += 1
        else:
            n_partial_multi_in_stock += 1

    all_stocks = sorted(
        set(contrib_solved)
        | set(all_bb_solved)
        | set(contrib_partial)
        | set(all_in_stock_partial)
    )

    usage_rows: list[dict[str, Any]] = []
    for stock in all_stocks:
        c_sol = contrib_solved.get(stock, 0)
        a_sol = all_bb_solved.get(stock, 0)
        ex_sol = exclusive_all_bb_solved.get(stock, 0)
        c_par = contrib_partial.get(stock, 0)
        a_par = all_in_stock_partial.get(stock, 0)
        c_tot = c_sol + c_par
        usage_rows.append(
            {
                "Stock": stock,
                "Contributed (Solved + Partial)": c_tot,
                "Contributed (Solved + Partial %)": round(100.0 * c_tot / n_combined, 2),
                "Contributed (Solved)": c_sol,
                "Contributed (Solved %)": round(100.0 * c_sol / n_solved, 2) if n_solved else 0.0,
                "All BBs (Solved)": a_sol,
                "All BBs (Solved %)": round(100.0 * a_sol / n_solved, 2) if n_solved else 0.0,
                "Exclusive All BBs (Solved)": ex_sol,
                "Contributed (Partial)": c_par,
                "Contributed (Partial %)": round(100.0 * c_par / n_partial, 2) if n_partial else 0.0,
                "All In-Stock BBs (Partial)": a_par,
                "All In-Stock BBs (Partial %)": round(100.0 * a_par / n_partial, 2) if n_partial else 0.0,
            }
        )

    stock_usage_df = pd.DataFrame(usage_rows)
    if not stock_usage_df.empty:
        stock_usage_df = stock_usage_df.sort_values(
            by=["All BBs (Solved)", "Contributed (Solved + Partial)", "Stock"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

    def _summarize_combos(combo_counter: Counter[tuple[str, ...]], max_items: int = 5) -> str:
        items = [
            (combo, cnt)
            for combo, cnt in combo_counter.most_common()
            if combo and cnt > 0
        ]
        if not items:
            return "-"
        shown = items[:max_items]
        parts = [f"{_format_stock_combo_label(c)}: {cnt:,}" for c, cnt in shown]
        if len(items) > max_items:
            rest = sum(cnt for _, cnt in items[max_items:])
            parts.append(f"Other: {rest:,}")
        return "; ".join(parts)

    coverage_rows: list[dict[str, Any]] = []
    if n_solved > 0:
        n_solved_single = sum(cnt for combo, cnt in solved_combos.items() if combo)
        n_solved_multi = n_solved - n_solved_single
        coverage_rows.append(
            {
                "Route Group": "Solved",
                "Vendor Coverage": "Single vendor (all BBs from 1 stock)",
                "Routes": n_solved_single,
                "% of Group": round(100.0 * n_solved_single / n_solved, 2),
                "Details": _summarize_combos(solved_combos),
            }
        )
        coverage_rows.append(
            {
                "Route Group": "Solved",
                "Vendor Coverage": "Multi-vendor required (no single stock covers all BBs)",
                "Routes": n_solved_multi,
                "% of Group": round(100.0 * n_solved_multi / n_solved, 2),
                "Details": "Building blocks require >=2 stocks (or missing stock info)",
            }
        )

    if n_partial > 0:
        coverage_rows.append(
            {
                "Route Group": "Partially solved",
                "Vendor Coverage": "Single vendor covers all in-stock BBs",
                "Routes": n_partial_single_in_stock,
                "% of Group": round(100.0 * n_partial_single_in_stock / n_partial, 2),
                "Details": _summarize_combos(partial_in_stock_combos),
            }
        )
        coverage_rows.append(
            {
                "Route Group": "Partially solved",
                "Vendor Coverage": "Multi-vendor needed for in-stock BBs",
                "Routes": n_partial_multi_in_stock,
                "% of Group": round(100.0 * n_partial_multi_in_stock / n_partial, 2),
                "Details": "In-stock precursors span >=2 stocks",
            }
        )
        coverage_rows.append(
            {
                "Route Group": "Partially solved",
                "Vendor Coverage": "No in-stock BBs",
                "Routes": n_partial_no_stock,
                "% of Group": round(100.0 * n_partial_no_stock / n_partial, 2),
                "Details": "0 precursors matched any stock catalog",
            }
        )

    vendor_coverage_df = pd.DataFrame(coverage_rows)
    return stock_usage_df, vendor_coverage_df


def plot_stock_statistics(
    stats_df: pd.DataFrame,
    figsize: tuple[float, float] = (14, 5.5),
) -> Any:
    """Create a 1x2 matplotlib Figure of stock contributions and single-vendor coverage.

    Uses ``Figure`` + ``FigureCanvasAgg`` directly for thread-safe headless rendering.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    stock_usage_df, _ = summarize_stock_statistics(stats_df)
    if stock_usage_df.empty:
        for ax in axes.flat:
            ax.text(
                0.5,
                0.5,
                "No stock data available for solved or partially solved routes",
                ha="center",
                va="center",
                color="#555",
            )
            ax.set_axis_off()
        fig.tight_layout()
        return fig

    solved_df = stats_df[stats_df["status"] == "solved"]
    partial_df = stats_df[stats_df["status"] == "partially solved"]
    n_solved = len(solved_df)
    n_partial = len(partial_df)

    # Panel 1: Per-stock contribution vs. all-building-block single-vendor coverage
    ax_bar = axes[0]
    stocks = list(stock_usage_df["Stock"])
    x = np.arange(len(stocks))
    width = 0.26

    c_solved = stock_usage_df["Contributed (Solved)"].to_numpy(dtype=float)
    a_solved = stock_usage_df["All BBs (Solved)"].to_numpy(dtype=float)
    c_partial = stock_usage_df["Contributed (Partial)"].to_numpy(dtype=float)

    bars_cs = ax_bar.bar(
        x - width,
        c_solved,
        width=width,
        color="#3b82f6",
        edgecolor="white",
        label="Contributed (Solved)",
    )
    bars_as = ax_bar.bar(
        x,
        a_solved,
        width=width,
        color="#15803d",
        edgecolor="#052e16",
        linewidth=0.8,
        label="All BBs — Single Vendor (Solved)",
    )
    bars_cp = ax_bar.bar(
        x + width,
        c_partial,
        width=width,
        color="#d97706",
        edgecolor="white",
        label="Contributed (Partially Solved)",
    )

    max_val = max(
        float(c_solved.max()) if len(c_solved) else 0.0,
        float(a_solved.max()) if len(a_solved) else 0.0,
        float(c_partial.max()) if len(c_partial) else 0.0,
    )
    ax_bar.set_ylim(0, max_val * 1.22 if max_val > 0 else 1)

    for bar, val in zip(bars_cs, c_solved):
        if val > 0:
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{int(val):,}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1d4ed8",
            )
    top_all_bb = float(a_solved.max()) if len(a_solved) else 0.0
    for bar, val in zip(bars_as, a_solved):
        if val > 0:
            pct = 100.0 * val / n_solved if n_solved else 0.0
            prefix = "★ " if (top_all_bb > 0 and val == top_all_bb) else ""
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{prefix}{int(val):,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#14532d",
            )
    for bar, val in zip(bars_cp, c_partial):
        if val > 0:
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{int(val):,}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#b45309",
            )

    ax_bar.set_title("Per-Stock Contributions vs. Full-Route Coverage (All BBs)")
    ax_bar.set_ylabel("Number of routes (representative per target)")
    ax_bar.set_xticks(x)
    rotate_labels = len(stocks) > 4 or any(len(s) > 14 for s in stocks)
    ax_bar.set_xticklabels(
        stocks,
        rotation=25 if rotate_labels else 0,
        ha="right" if rotate_labels else "center",
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(frameon=False, fontsize=8.5)

    # Panel 2: Single-vendor vs. multi-vendor coverage breakdown
    ax_cov = axes[1]
    if n_solved > 0:
        combo_counts: Counter[tuple[str, ...]] = Counter(
            _normalize_stock_tuple(v) for v in solved_df["stocks_all_building_blocks"]
        )
        n_single = sum(cnt for combo, cnt in combo_counts.items() if combo)
        n_multi = combo_counts.get((), 0)
        single_pct = 100.0 * n_single / n_solved

        single_items = [
            (combo, cnt)
            for combo, cnt in combo_counts.most_common()
            if combo and cnt > 0
        ]
        max_combos = 8
        bar_labels: list[str] = []
        bar_values: list[int] = []
        bar_colors: list[str] = []
        for idx_c, (combo, cnt) in enumerate(single_items[:max_combos]):
            bar_labels.append(_format_stock_combo_label(combo))
            bar_values.append(cnt)
            if len(combo) == 1:
                bar_colors.append("#15803d" if idx_c == 0 else "#16a34a")
            else:
                bar_colors.append("#4ade80")
        if len(single_items) > max_combos:
            bar_labels.append("Other single-vendor combos")
            bar_values.append(sum(cnt for _, cnt in single_items[max_combos:]))
            bar_colors.append("#86efac")
        if n_multi > 0:
            bar_labels.append("Multi-vendor required")
            bar_values.append(n_multi)
            bar_colors.append("#dc2626")

        y_pos = np.arange(len(bar_labels))
        bars_h = ax_cov.barh(
            y_pos,
            bar_values,
            color=bar_colors,
            edgecolor="white",
            height=0.62,
        )
        ax_cov.set_yticks(y_pos)
        ax_cov.set_yticklabels(bar_labels, fontsize=9)
        ax_cov.invert_yaxis()
        max_h = max(bar_values) if bar_values else 1
        ax_cov.set_xlim(0, max_h * 1.28)
        for bar, val, lbl in zip(bars_h, bar_values, bar_labels):
            pct = 100.0 * val / n_solved
            ax_cov.text(
                val + max_h * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:,} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold" if lbl != "Multi-vendor required" else "normal",
            )
        ax_cov.set_title(
            f"Solved Routes: Single-Vendor ({single_pct:.1f}%) vs. Multi-Vendor ({100.0 - single_pct:.1f}%)"
        )
        ax_cov.set_xlabel("Number of solved routes")
        ax_cov.grid(axis="x", linestyle="--", alpha=0.35)
    elif n_partial > 0:
        n_no = sum(
            1
            for v in partial_df["stocks_contributing"]
            if not _normalize_stock_tuple(v)
        )
        n_s = sum(
            1
            for v in partial_df["stocks_all_in_stock_building_blocks"]
            if _normalize_stock_tuple(v)
        )
        n_m = n_partial - n_no - n_s
        p_labels = [
            "Single vendor\n(all in-stock BBs)",
            "Multi-vendor\n(in-stock BBs)",
            "No in-stock BBs",
        ]
        p_vals = [n_s, n_m, n_no]
        p_cols = ["#16a34a", "#d97706", "#9ca3af"]
        y_pos = np.arange(len(p_labels))
        bars_h = ax_cov.barh(y_pos, p_vals, color=p_cols, edgecolor="white", height=0.58)
        ax_cov.set_yticks(y_pos)
        ax_cov.set_yticklabels(p_labels, fontsize=9)
        ax_cov.invert_yaxis()
        max_h = max(p_vals) if max(p_vals) > 0 else 1
        ax_cov.set_xlim(0, max_h * 1.28)
        for bar, val in zip(bars_h, p_vals):
            pct = 100.0 * val / n_partial
            ax_cov.text(
                val + max_h * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:,} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.5,
            )
        ax_cov.set_title("Partially Solved Routes: In-Stock Vendor Coverage (0 Solved)")
        ax_cov.set_xlabel("Number of partially solved routes")
        ax_cov.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        ax_cov.text(
            0.5,
            0.5,
            "No solved routes available",
            ha="center",
            va="center",
            color="#555",
        )
        ax_cov.set_axis_off()

    fig.suptitle(
        "Stock Catalog Usage & Single-Vendor Route Coverage",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def _build_stock_highlight_html(
    stats_df: pd.DataFrame,
    stock_usage_df: pd.DataFrame,
) -> str:
    """Build an HTML callout banner highlighting single-vendor full-route coverage."""
    solved_df = stats_df[stats_df["status"] == "solved"]
    n_solved = len(solved_df)
    n_partial = int((stats_df["status"] == "partially solved").sum())

    if n_solved > 0:
        n_single = int(
            solved_df["stocks_all_building_blocks"]
            .map(lambda v: len(_normalize_stock_tuple(v)) > 0)
            .sum()
        )
        single_pct = 100.0 * n_single / n_solved
        full_cov_rows = stock_usage_df[stock_usage_df["All BBs (Solved)"] > 0]
        if not full_cov_rows.empty:
            stock_chips: list[str] = []
            for rank_i, (_, row) in enumerate(full_cov_rows.iterrows()):
                s_name = html.escape(str(row["Stock"]))
                cnt = int(row["All BBs (Solved)"])
                pct = float(row["All BBs (Solved %)"])
                excl = int(row["Exclusive All BBs (Solved)"])
                excl_part = f"; {excl:,} exclusive" if excl > 0 else ""
                if rank_i == 0:
                    stock_chips.append(
                        f"<span style='background:#dcfce7;color:#14532d;padding:2px 7px;"
                        f"border-radius:4px;font-weight:700;border:1px solid #86efac;'>"
                        f"★ {s_name}: {cnt:,} ({pct:.1f}%{excl_part})</span>"
                    )
                else:
                    stock_chips.append(
                        f"<span style='background:#f0fdf4;color:#166534;padding:2px 7px;"
                        f"border-radius:4px;border:1px solid #bbf7d0;'>"
                        f"{s_name}: {cnt:,} ({pct:.1f}%{excl_part})</span>"
                    )
            chips_html = " &nbsp; ".join(stock_chips)
        else:
            chips_html = "<em>No single stock covered all building blocks of any solved route.</em>"

        return (
            "<div style='background:#f8fafc;border-left:4px solid #15803d;"
            "padding:10px 14px;margin:8px 0 12px 0;line-height:1.6;'>"
            f"<strong>Single-vendor solved routes:</strong> "
            f"<span style='color:#15803d;font-weight:700;'>{n_single:,} / {n_solved:,} ({single_pct:.1f}%)</span> "
            f"can be sourced completely from one vendor "
            f"({n_solved - n_single:,} require multiple vendors).<br>"
            f"<strong>Stocks covering ALL building blocks of a solved route:</strong> "
            f"{chips_html}"
            "</div>"
        )

    top_partial = stock_usage_df.sort_values(
        by=["All In-Stock BBs (Partial)", "Contributed (Partial)"],
        ascending=[False, False],
    )
    top_row = top_partial.iloc[0]
    s_name = html.escape(str(top_row["Stock"]))
    return (
        "<div style='background:#fffbeb;border-left:4px solid #d97706;"
        "padding:10px 14px;margin:8px 0 12px 0;line-height:1.6;'>"
        f"<strong>No fully solved routes ({n_partial:,} partially solved):</strong> "
        f"Top stock covering all in-stock building blocks of partial routes is "
        f"<strong>{s_name}</strong> ({int(top_row['All In-Stock BBs (Partial)']):,} / {n_partial:,}, "
        f"{float(top_row['All In-Stock BBs (Partial %)']):.1f}%)."
        "</div>"
    )


# ---------------------------------------------------------------------------
# CSV annotation from AiZynthFinder batch JSON outputs
# ---------------------------------------------------------------------------


def _parse_step_hint(value: Any) -> Optional[int]:
    """Convert a CSV ``step`` cell into an integer step hint, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isfinite(fval) and fval.is_integer():
            return int(fval)
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            fval = float(text)
        except ValueError:
            return None
        if math.isfinite(fval) and fval.is_integer():
            return int(fval)
        return None


def _safe_top_score(record: dict[str, Any]) -> float:
    raw = record.get("top_score", 0.0)
    if raw is None or isinstance(raw, bool):
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) else 0.0


def extract_target_annotations(record: dict[str, Any]) -> dict[str, Any]:
    """Extract CAZP-prefixed CSV annotation fields from an AiZynthFinder target record.

    Reuses :func:`classify_target_status`, :func:`select_default_route_idx`,
    :func:`classify_route_status`, :func:`_count_tree_reactions`,
    :func:`extract_reactions_table`, and :func:`extract_route_stock_usage`.
    """
    trees = record.get("trees") or []
    status = classify_target_status(record)

    all_steps: list[int] = []
    n_fully_resolved = 0
    n_partially_resolved = 0
    for tr in trees:
        all_steps.append(_count_tree_reactions(tr))
        tr_status = classify_route_status(tr)
        if tr_status == "solved":
            n_fully_resolved += 1
        elif tr_status == "partially solved":
            n_partially_resolved += 1

    if trees:
        best_tree = trees[select_default_route_idx(trees)]
        best_steps = _count_tree_reactions(best_tree)
        rxn_df = extract_reactions_table(best_tree)
        if not rxn_df.empty and "template" in rxn_df.columns:
            smarts_list = [
                str(tmpl).strip()
                for tmpl in rxn_df["template"].tolist()
                if tmpl is not None and not pd.isna(tmpl) and str(tmpl).strip()
            ]
        else:
            smarts_list = []
        reaction_smarts = " | ".join(smarts_list)

        if classify_route_status(best_tree) == "solved":
            stock_usage = extract_route_stock_usage(
                best_tree, stock_info=record.get("stock_info")
            )
            stocks_str = "; ".join(stock_usage["contributing"])
        else:
            stocks_str = ""
    else:
        best_steps = int(record.get("number_of_steps", 0) or 0)
        reaction_smarts = ""
        stocks_str = ""

    return {
        "CAZP best route steps": best_steps,
        "CAZP route resolution": status,
        "CAZP reaction SMARTS": reaction_smarts,
        "CAZP stocks": stocks_str,
        "CAZP all routes steps": ",".join(str(s) for s in all_steps),
        "CAZP routes returned": len(trees),
        "CAZP routes fully resolved": n_fully_resolved,
        "CAZP routes partially resolved": n_partially_resolved,
    }


def annotate_smiles_dataframe(
    df: pd.DataFrame,
    source: str | Path | AiZynthOutputIndex,
    smiles_col: str = "SMILES",
    step_col: str = "step",
    use_step_hint: bool = True,
    allow_canonical_fallback: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Annotate every row of ``df`` with CAZP route columns from AiZynthFinder JSONs.

    Preserves all rows, row order, and original columns 1:1. When ``step_col`` is
    present and ``use_step_hint`` is ``True``, probes ``output-{step}.json(.gz)``
    first; otherwise (or on miss) selects the highest-``top_score`` record across
    all batch JSON files (tie-broken by natural filename order), with optional
    RDKit canonical SMILES fallback. Each JSON file is opened at most once.

    Returns ``(annotated_df, summary_stats)``.
    """
    if smiles_col not in df.columns:
        raise KeyError(f"SMILES column {smiles_col!r} not found in DataFrame.")

    index = (
        source
        if isinstance(source, AiZynthOutputIndex)
        else AiZynthOutputIndex(source)
    )

    int_cols = {
        "CAZP best route steps",
        "CAZP routes returned",
        "CAZP routes fully resolved",
        "CAZP routes partially resolved",
    }

    summary: dict[str, int] = {
        "total_rows": len(df),
        "matched_rows": 0,
        "unmatched_rows": 0,
        "matched_step_hint": 0,
        "matched_global_exact": 0,
        "matched_canonical": 0,
        "solved": 0,
        "partially_solved": 0,
        "unsolved": 0,
    }

    out = df.copy()
    if df.empty:
        for col in CAZP_ANNOTATION_COLUMNS:
            if col in int_cols:
                out[col] = pd.array([], dtype="Int64")
            else:
                out[col] = pd.array([], dtype="string")
        return out, summary

    files_by_name: dict[str, Path] = {p.name: p for p in index.files}
    loaded_files: set[Path] = set()
    by_file_exact: dict[str, dict[str, tuple[float, dict[str, Any]]]] = {}
    by_file_canon: dict[str, dict[str, tuple[float, dict[str, Any]]]] = {}
    best_exact: dict[str, tuple[float, dict[str, Any]]] = {}
    best_canon: Optional[dict[str, tuple[float, dict[str, Any]]]] = None
    query_canon_cache: dict[str, Optional[str]] = {}

    def _get_query_canon(smi: str) -> Optional[str]:
        if smi not in query_canon_cache:
            query_canon_cache[smi] = canonicalize_smiles(smi)
        return query_canon_cache[smi]

    def _ingest_file(path: Path) -> None:
        nonlocal best_canon
        if path in loaded_files:
            return
        loaded_files.add(path)
        payload = _open_json_file(path)
        file_map: dict[str, tuple[float, dict[str, Any]]] = {}
        for rec in payload.get("data", []):
            raw_tgt = rec.get("target")
            if not isinstance(raw_tgt, str):
                continue
            tgt = raw_tgt.strip()
            if not tgt:
                continue
            score = _safe_top_score(rec)
            ann = extract_target_annotations(rec)

            prev_file = file_map.get(tgt)
            if prev_file is None or score > prev_file[0]:
                file_map[tgt] = (score, ann)

            prev_best = best_exact.get(tgt)
            if prev_best is None or score > prev_best[0]:
                best_exact[tgt] = (score, ann)

        by_file_exact[path.name] = file_map
        best_canon = None

    def _ensure_file_canon(fname: str) -> dict[str, tuple[float, dict[str, Any]]]:
        if fname not in by_file_canon:
            cmap: dict[str, tuple[float, dict[str, Any]]] = {}
            for tgt, (score, ann) in by_file_exact.get(fname, {}).items():
                cs = canonicalize_smiles(tgt)
                if not cs:
                    continue
                prev = cmap.get(cs)
                if prev is None or score > prev[0]:
                    cmap[cs] = (score, ann)
            by_file_canon[fname] = cmap
        return by_file_canon[fname]

    def _ensure_best_canon() -> dict[str, tuple[float, dict[str, Any]]]:
        nonlocal best_canon
        if best_canon is None:
            cmap: dict[str, tuple[float, dict[str, Any]]] = {}
            for tgt, (score, ann) in best_exact.items():
                cs = canonicalize_smiles(tgt)
                if not cs:
                    continue
                prev = cmap.get(cs)
                if prev is None or score > prev[0]:
                    cmap[cs] = (score, ann)
            best_canon = cmap
        return best_canon

    # Normalize query SMILES per row
    queries: list[str] = []
    for raw_val in df[smiles_col].tolist():
        if raw_val is None or (not isinstance(raw_val, str) and pd.isna(raw_val)):
            queries.append("")
        else:
            queries.append(str(raw_val).strip())

    row_anns: list[Optional[dict[str, Any]]] = [None] * len(queries)
    unresolved_indices: list[int] = []

    # Pass 1: Step-hint fast path (ingest only referenced output-{step}.json(.gz) files)
    has_step_col = bool(use_step_hint and step_col in df.columns)
    if has_step_col:
        step_values = [_parse_step_hint(v) for v in df[step_col].tolist()]
        step_to_filename: dict[int, str] = {}
        for step_int in {s for s in step_values if s is not None}:
            for cname in (f"output-{step_int}.json.gz", f"output-{step_int}.json"):
                if cname in files_by_name:
                    step_to_filename[step_int] = cname
                    _ingest_file(files_by_name[cname])
                    break

        for row_i, (query, step_int) in enumerate(zip(queries, step_values)):
            if not query:
                continue
            fname = step_to_filename.get(step_int) if step_int is not None else None
            if fname is None:
                unresolved_indices.append(row_i)
                continue

            exact_hit = by_file_exact.get(fname, {}).get(query)
            if exact_hit is not None:
                row_anns[row_i] = exact_hit[1]
                summary["matched_step_hint"] += 1
                continue

            if allow_canonical_fallback:
                cq = _get_query_canon(query)
                if cq is not None:
                    canon_hit = _ensure_file_canon(fname).get(cq)
                    if canon_hit is not None:
                        row_anns[row_i] = canon_hit[1]
                        summary["matched_step_hint"] += 1
                        summary["matched_canonical"] += 1
                        continue

            unresolved_indices.append(row_i)
    else:
        unresolved_indices = [i for i, q in enumerate(queries) if q]

    # Pass 2: Global single-pass fallback (highest top_score across all batch JSONs)
    if unresolved_indices:
        for path in index.files:
            _ingest_file(path)

        still_unresolved: list[int] = []
        for row_i in unresolved_indices:
            query = queries[row_i]
            hit = best_exact.get(query)
            if hit is not None:
                row_anns[row_i] = hit[1]
                summary["matched_global_exact"] += 1
            else:
                still_unresolved.append(row_i)

        if still_unresolved and allow_canonical_fallback:
            global_canon = _ensure_best_canon()
            for row_i in still_unresolved:
                cq = _get_query_canon(queries[row_i])
                if cq is not None:
                    canon_hit = global_canon.get(cq)
                    if canon_hit is not None:
                        row_anns[row_i] = canon_hit[1]
                        summary["matched_canonical"] += 1

    # Summarize counts
    for ann in row_anns:
        if ann is None:
            summary["unmatched_rows"] += 1
        else:
            summary["matched_rows"] += 1
            st = ann["CAZP route resolution"]
            if st == "solved":
                summary["solved"] += 1
            elif st == "partially solved":
                summary["partially_solved"] += 1
            else:
                summary["unsolved"] += 1

    # Attach CAZP columns (idempotent overwrite if already present)
    for col in CAZP_ANNOTATION_COLUMNS:
        if col in int_cols:
            out[col] = pd.array(
                [ann[col] if ann is not None else pd.NA for ann in row_anns],
                dtype="Int64",
            )
        else:
            out[col] = pd.array(
                [ann[col] if ann is not None else pd.NA for ann in row_anns],
                dtype="string",
            )

    return out, summary


def annotate_csv_file(
    csv_path: str | Path,
    azf_dir: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
    smiles_col: str = "SMILES",
    step_col: str = "step",
    use_step_hint: bool = True,
    allow_canonical_fallback: bool = True,
) -> tuple[Path, dict[str, int]]:
    """Read ``csv_path``, annotate rows with AiZynthFinder route columns, and save CSV.

    If ``azf_dir`` is omitted, attempts to auto-detect a sibling
    ``reinvent-aizynthfinder-outputs`` directory via :func:`detect_sibling_azf_dir`.
    If ``output_path`` is omitted, writes ``<stem>_annotated.csv`` next to ``csv_path``.
    """
    in_path = Path(csv_path).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {in_path}")

    if azf_dir is None:
        detected = detect_sibling_azf_dir(in_path)
        if detected is None:
            raise FileNotFoundError(
                "AiZynthFinder JSON directory not provided and no sibling "
                f"'reinvent-aizynthfinder-outputs' directory found next to {in_path}."
            )
        resolved_azf_dir = detected
    else:
        resolved_azf_dir = Path(azf_dir).expanduser()

    if output_path is None:
        resolved_out_path = in_path.with_name(f"{in_path.stem}_annotated.csv")
    else:
        resolved_out_path = Path(output_path).expanduser()

    df = pd.read_csv(in_path)
    annotated_df, summary = annotate_smiles_dataframe(
        df,
        source=resolved_azf_dir,
        smiles_col=smiles_col,
        step_col=step_col,
        use_step_hint=use_step_hint,
        allow_canonical_fallback=allow_canonical_fallback,
    )
    resolved_out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated_df.to_csv(resolved_out_path, index=False)
    return resolved_out_path, summary

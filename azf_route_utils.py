"""Helper utilities for visualizing AiZynthFinder synthesis routes from REINVENT runs.

This module keeps all data loading, batch JSON indexing/lookup, metadata extraction,
and notebook display logic cleanly separated from the Jupytext light-script notebook.
"""

from __future__ import annotations

import ast
import gzip
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
from PIL import Image
from rdkit import Chem

DEFAULT_IN_STOCK_COLORS: dict[bool, str] = {True: "green", False: "orange"}
DEFAULT_GRID_NAME: str = "azf_top_molecules"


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
    """Choose sensible ``subset`` and ``tooltip`` columns for ``mols2grid``."""
    subset: list[str] = ["img"]
    for col in ("Rank", score_col, "CAZP (raw)", "CAZP", "step"):
        if col in df.columns and col not in subset:
            if col == "CAZP" and "CAZP (raw)" in subset:
                continue
            subset.append(col)

    tooltip: list[str] = [smiles_col]
    preferred_extras = [
        c
        for c in df.columns
        if c.endswith("(raw)")
        or c in ("route_signature (CAZP)", "starting_materials (CAZP)", "Input_Scaffold", "R-groups")
    ]
    for col in preferred_extras:
        if col not in tooltip and len(tooltip) < max_tooltip_cols:
            tooltip.append(col)

    return subset, tooltip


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


def _natural_sort_key(path: Path) -> list[Any]:
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", path.name)
    ]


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
        if self._target_to_file is None:
            self.build_index()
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
        allow_canonical_fallback: bool = True,
    ) -> Optional[RouteLookupResult]:
        """Look up ``smiles`` across batch JSON outputs."""
        query = smiles.strip()
        if not query:
            return None

        canonical_query = (
            canonicalize_smiles(query) if allow_canonical_fallback else None
        )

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
        if self._target_to_file is None:
            self.build_index()
        assert self._target_to_file is not None

        if query in self._target_to_file:
            return self._search_single_file(self._target_to_file[query], query)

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

    if csv_row is not None:
        if "Rank" in csv_row.index:
            rows.append(("REINVENT Rank", int(csv_row["Rank"])))
        if "Score" in csv_row.index:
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
        # Preserve any additional custom score keys dynamically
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


# ---------------------------------------------------------------------------
# Route rendering & Jupyter notebook display helpers
# ---------------------------------------------------------------------------


def render_route_image(
    tree_dict: dict[str, Any],
    in_stock_colors: Optional[dict[bool, str]] = None,
    show_all: bool = True,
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
    return rtree.to_image(in_stock_colors=colors, show_all=show_all)


def display_mols2grid(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    score_col: str = "Score",
    subset: Optional[list[str]] = None,
    tooltip: Optional[list[str]] = None,
    name: str = DEFAULT_GRID_NAME,
    n_items_per_page: int = 12,
    **kwargs: Any,
):
    """Display top-scoring molecules in an interactive ``mols2grid`` widget."""
    import mols2grid

    auto_subset, auto_tooltip = select_mols2grid_columns(
        df, smiles_col=smiles_col, score_col=score_col
    )
    use_subset = subset if subset is not None else auto_subset
    use_tooltip = tooltip if tooltip is not None else auto_tooltip

    transform: dict[str, Any] = dict(kwargs.pop("transform", {}) or {})
    for col in (score_col, "CAZP (raw)", "CAZP"):
        if col in df.columns and col not in transform:
            transform[col] = lambda v: f"{v:.4f}" if pd.notna(v) else "-"

    return mols2grid.display(
        df,
        smiles_col=smiles_col,
        subset=use_subset,
        tooltip=use_tooltip,
        transform=transform,
        name=name,
        n_items_per_page=n_items_per_page,
        **kwargs,
    )


def resolve_selected_smiles(
    df: pd.DataFrame,
    manual_smiles: Optional[str] = None,
    grid_name: str = DEFAULT_GRID_NAME,
    smiles_col: str = "SMILES",
) -> tuple[str, Optional[pd.Series], str]:
    """Resolve the active SMILES from manual input, ``mols2grid`` selection, or rank #1.

    When multiple checkboxes are ticked in ``mols2grid``, the most recently ticked
    entry is returned. Returns ``(smiles, matching_csv_row_or_None, source_label)``.
    """
    selected: Optional[str] = None
    source: str = ""

    if manual_smiles is not None and str(manual_smiles).strip():
        selected = str(manual_smiles).strip()
        source = "manual_smiles"
    else:
        try:
            import mols2grid

            grid_sel = mols2grid.get_selection(grid_name)
        except Exception:
            grid_sel = {}

        if grid_sel:
            last_idx, last_smi = list(grid_sel.items())[-1]
            selected = str(last_smi).strip()
            source = f"mols2grid ({len(grid_sel)} selected; showing index {last_idx})"
        elif not df.empty:
            selected = str(df.iloc[0][smiles_col]).strip()
            source = "default (top-1 scorer)"
        else:
            raise ValueError(
                "No SMILES provided, no mols2grid selection active, and DataFrame is empty."
            )

    matching = df[df[smiles_col] == selected] if smiles_col in df.columns else pd.DataFrame()
    csv_row: Optional[pd.Series] = matching.iloc[0] if not matching.empty else None
    return selected, csv_row, source


def display_route_viewer(
    result: Optional[RouteLookupResult],
    csv_row: Optional[pd.Series] = None,
    route_idx: Optional[int] = None,
    interactive: bool = True,
    in_stock_colors: Optional[dict[bool, str]] = None,
    show_all: bool = True,
    on_route_change: Optional[Callable[[int], None]] = None,
) -> None:
    """Display synthesis route visualization first, followed by target and routes tables.

    When ``route_idx`` is ``None``, automatically selects the first solved or
    partially solved route (preferring partial routes over 0-step root nodes).
    """
    from IPython.display import HTML, clear_output, display

    if result is None:
        display(
            HTML(
                "<p style='color:#b91c1c;font-weight:600;'>"
                "Selected SMILES was not found in the AiZynthFinder output directory."
                "</p>"
            )
        )
        return

    colors = (
        dict(DEFAULT_IN_STOCK_COLORS)
        if in_stock_colors is None
        else dict(in_stock_colors)
    )

    trees = result.trees
    if not trees:
        display(HTML("<p><em>No reaction trees stored for this target.</em></p>"))
        display(HTML("<h3>Target &amp; Search Summary</h3>"))
        display(summarize_target_record(result, csv_row=csv_row))
        return

    routes_df = summarize_routes(result.record)
    stock_info = result.record.get("stock_info", {}) or {}

    def _render_single_route(idx: int) -> None:
        tree_dict = trees[idx]
        scores = tree_dict.get("scores", {}) or {}
        status = classify_route_status(tree_dict)
        n_in_stock = scores.get("number of pre-cursors in stock")
        n_total = scores.get("number of pre-cursors")
        stock_frac_str = (
            f" &middot; {int(n_in_stock)}/{int(n_total)} precursors in stock"
            if isinstance(n_in_stock, (int, float)) and isinstance(n_total, (int, float))
            else ""
        )
        if status == "solved":
            status_badge = "<span style='color:#15803d;font-weight:700;'>SOLVED</span>"
        elif status == "partially solved":
            status_badge = (
                "<span style='color:#d97706;font-weight:700;'>PARTIALLY SOLVED</span>"
            )
        else:
            status_badge = (
                "<span style='color:#c2410c;font-weight:700;'>UNSOLVED (0 steps)</span>"
            )

        state_score = scores.get("state score")
        stock_avail = scores.get("stock availability")
        score_str = f"{state_score:.4f}" if isinstance(state_score, (int, float)) else "-"
        avail_str = f"{stock_avail:.4f}" if isinstance(stock_avail, (int, float)) else "-"

        display(
            HTML(
                f"<h4>Route #{idx} &mdash; {status_badge} "
                f"(state score: {score_str}, stock availability: {avail_str}"
                f"{stock_frac_str})</h4>"
                f"<p style='font-size:0.9em;color:#444;'>"
                f"Border legend: "
                f"<span style='color:{colors.get(True, 'green')};font-weight:600;'>"
                f"In stock ({colors.get(True, 'green')})</span> | "
                f"<span style='color:{colors.get(False, 'orange')};font-weight:600;'>"
                f"Not in stock / unresolved leaf ({colors.get(False, 'orange')})</span></p>"
            )
        )

        img = render_route_image(
            tree_dict, in_stock_colors=colors, show_all=show_all
        )
        display(img)

        display(HTML("<h4>Precursors &amp; Stock Availability</h4>"))
        display(extract_precursors_table(tree_dict, stock_info=stock_info))

        rxn_df = extract_reactions_table(tree_dict)
        display(HTML("<h4>Reaction Steps Metadata</h4>"))
        if rxn_df.empty:
            display(HTML("<p><em>No reaction steps in this tree (0-step route).</em></p>"))
        else:
            display_cols = [
                c
                for c in (
                    "step",
                    "depth",
                    "classification",
                    "policy_name",
                    "policy_probability",
                    "policy_probability_rank",
                    "library_occurence",
                    "template_code",
                    "template",
                    "product_smiles",
                    "reactants_smiles",
                )
                if c in rxn_df.columns
            ]
            display(rxn_df[display_cols])

    default_idx = select_default_route_idx(trees) if route_idx is None else route_idx
    clamped_idx = max(0, min(default_idx, len(trees) - 1))
    if on_route_change is not None:
        on_route_change(clamped_idx)

    rendered_interactive = False
    if interactive and len(trees) > 1:
        try:
            import ipywidgets as widgets

            options = []
            for i, row in routes_df.iterrows():
                status_label = str(row.get("status", "unsolved")).upper()
                sc = row.get("state_score")
                sa = row.get("stock_availability")
                nr = row.get("n_reactions")
                n_in = row.get("precursors_in_stock")
                n_tot = row.get("precursors_total")
                stock_part = (
                    f", in_stock={int(n_in)}/{int(n_tot)}"
                    if pd.notna(n_in) and pd.notna(n_tot)
                    else ""
                )
                label = (
                    f"Route {int(row['route_idx'])} [{status_label}] | "
                    f"steps={nr}{stock_part}, state={sc:.4f}, stock_avail={sa:.4f}"
                    if isinstance(sc, (int, float)) and isinstance(sa, (int, float))
                    else f"Route {int(row['route_idx'])} [{status_label}]"
                )
                options.append((label, int(row["route_idx"])))

            dropdown = widgets.Dropdown(
                options=options,
                value=clamped_idx,
                description="Route:",
                layout=widgets.Layout(width="720px"),
            )
            out = widgets.Output()

            def _on_change(change: dict[str, Any]) -> None:
                if change.get("name") == "value":
                    new_idx = int(change["new"])
                    if on_route_change is not None:
                        on_route_change(new_idx)
                    with out:
                        clear_output(wait=True)
                        _render_single_route(new_idx)

            dropdown.observe(_on_change, names="value")
            display(dropdown, out)
            with out:
                _render_single_route(clamped_idx)
            rendered_interactive = True
        except Exception:
            pass

    if not rendered_interactive:
        _render_single_route(clamped_idx)

    display(HTML("<h3>Target &amp; Search Summary</h3>"))
    display(summarize_target_record(result, csv_row=csv_row))

    display(HTML(f"<h3>Stored Routes ({len(trees)})</h3>"))
    display(routes_df)


def _parse_selection_payload(raw: Any) -> dict[int, str]:
    """Parse ``MolGridWidget.selection`` into ``{row_idx: smiles}``."""
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    if not isinstance(raw, str) or not raw.strip():
        return {}
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, dict):
        return {}
    return {int(k): str(v) for k, v in parsed.items()}


class LiveRouteExplorer:
    """Connects a ``mols2grid.MolGrid`` tick-box selection to a live route viewer.

    Ticking a checkbox in the grid immediately updates the ``ipywidgets.Output``
    pane below and keeps ``selected_smiles``, ``csv_row``, ``lookup_result``,
    ``route_idx``, and ``selection`` synced in Python for downstream cells.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        azf_index: AiZynthOutputIndex,
        smiles_col: str = "SMILES",
        score_col: str = "Score",
        grid_name: str = DEFAULT_GRID_NAME,
        in_stock_colors: Optional[dict[bool, str]] = None,
        show_all: bool = True,
        subset: Optional[list[str]] = None,
        tooltip: Optional[list[str]] = None,
        n_items_per_page: int = 12,
        **grid_kwargs: Any,
    ) -> None:
        import ipywidgets as widgets
        import mols2grid

        self.df = df
        self.azf_index = azf_index
        self.smiles_col = smiles_col
        self.score_col = score_col
        self.grid_name = grid_name
        self.in_stock_colors = (
            dict(DEFAULT_IN_STOCK_COLORS)
            if in_stock_colors is None
            else dict(in_stock_colors)
        )
        self.show_all = show_all

        auto_subset, auto_tooltip = select_mols2grid_columns(
            df, smiles_col=smiles_col, score_col=score_col
        )
        self._subset = subset if subset is not None else auto_subset
        self._tooltip = tooltip if tooltip is not None else auto_tooltip
        self._n_items_per_page = n_items_per_page
        self._transform: dict[str, Any] = dict(grid_kwargs.pop("transform", {}) or {})
        for col in (score_col, "CAZP (raw)", "CAZP"):
            if col in df.columns and col not in self._transform:
                self._transform[col] = lambda v: f"{v:.4f}" if pd.notna(v) else "-"
        self._grid_kwargs = grid_kwargs

        # Live state accessible from downstream notebook cells
        self.selection: dict[int, str] = {}
        self.selected_smiles: Optional[str] = None
        self.selection_source: str = ""
        self.csv_row: Optional[pd.Series] = None
        self.lookup_result: Optional[RouteLookupResult] = None
        self.route_idx: int = 0

        # Instantiate MolGrid directly so we can observe its synced AnyWidget
        self.grid = mols2grid.MolGrid(df, smiles_col=smiles_col, name=grid_name)
        self.output = widgets.Output()
        self.grid.widget.observe(self._on_selection_change, names=["selection"])

    @property
    def current_tree(self) -> Optional[dict[str, Any]]:
        """Return the currently displayed reaction tree dict, if available."""
        if self.lookup_result is None or not self.lookup_result.trees:
            return None
        idx = max(0, min(self.route_idx, len(self.lookup_result.trees) - 1))
        return self.lookup_result.trees[idx]

    def _set_route_idx(self, idx: int) -> None:
        self.route_idx = int(idx)

    def _match_csv_row(
        self, smiles: str, row_idx: Optional[int] = None
    ) -> Optional[pd.Series]:
        if (
            row_idx is not None
            and 0 <= row_idx < len(self.df)
            and str(self.df.iloc[row_idx][self.smiles_col]) == smiles
        ):
            return self.df.iloc[row_idx]
        if self.smiles_col in self.df.columns:
            matches = self.df[self.df[self.smiles_col] == smiles]
            if not matches.empty:
                return matches.iloc[0]
        return None

    def select_smiles(
        self,
        smiles: str,
        source: str = "manual",
        row_idx: Optional[int] = None,
    ) -> Optional[RouteLookupResult]:
        """Look up ``smiles`` and update the live output pane and Python state."""
        from IPython.display import HTML, clear_output, display

        query = smiles.strip()
        self.selected_smiles = query
        self.selection_source = source
        self.csv_row = self._match_csv_row(query, row_idx=row_idx)
        self.route_idx = 0

        step_hint = (
            int(self.csv_row["step"])
            if (self.csv_row is not None and "step" in self.csv_row.index and pd.notna(self.csv_row["step"]))
            else None
        )
        self.lookup_result = self.azf_index.find(query, step_hint=step_hint)

        with self.output:
            clear_output(wait=True)
            display(
                HTML(
                    f"<p style='margin:6px 0;'><strong>Selected ({source}):</strong> "
                    f"<code>{query}</code></p>"
                )
            )
            display_route_viewer(
                self.lookup_result,
                csv_row=self.csv_row,
                route_idx=None,
                interactive=True,
                in_stock_colors=self.in_stock_colors,
                show_all=self.show_all,
                on_route_change=self._set_route_idx,
            )

        return self.lookup_result

    def _on_selection_change(self, change: dict[str, Any]) -> None:
        from IPython.display import HTML, clear_output, display

        new_sel = _parse_selection_payload(change.get("new"))
        prev_sel = self.selection
        self.selection = dict(new_sel)

        if not new_sel:
            self.selected_smiles = None
            self.selection_source = "none"
            self.csv_row = None
            self.lookup_result = None
            self.route_idx = 0
            with self.output:
                clear_output(wait=True)
                display(
                    HTML(
                        "<p style='color:#555;'><em>Tick a molecule checkbox in the grid "
                        "above to visualize its AiZynthFinder synthesis route.</em></p>"
                    )
                )
            return

        added = [k for k in new_sel if k not in prev_sel]
        chosen_idx = added[-1] if added else list(new_sel.keys())[-1]
        chosen_smi = new_sel[chosen_idx]
        source = (
            f"mols2grid tick-box (index {chosen_idx}; {len(new_sel)} ticked)"
        )
        self.select_smiles(chosen_smi, source=source, row_idx=chosen_idx)

    def display(self, show_initial: bool = True) -> "LiveRouteExplorer":
        """Display the interactive ``mols2grid`` grid and live route viewer pane."""
        from IPython.display import HTML, clear_output, display

        grid_view = self.grid.display(
            subset=self._subset,
            tooltip=self._tooltip,
            transform=self._transform,
            n_items_per_page=self._n_items_per_page,
            selection=True,
            **self._grid_kwargs,
        )
        display(grid_view)
        display(self.output)

        if show_initial and not self.df.empty:
            first_smi = str(self.df.iloc[0][self.smiles_col]).strip()
            self.select_smiles(first_smi, source="default (Rank 1)", row_idx=0)
        elif not self.df.empty:
            with self.output:
                clear_output(wait=True)
                display(
                    HTML(
                        "<p style='color:#555;'><em>Tick a molecule checkbox in the grid "
                        "above to visualize its AiZynthFinder synthesis route.</em></p>"
                    )
                )
        return self

    def save_current_route_image(self, output_path: str | Path) -> Path:
        """Render and save the currently active synthesis route to ``output_path``."""
        tree = self.current_tree
        if tree is None:
            raise ValueError("No synthesis route is currently selected.")
        out = Path(output_path)
        img = render_route_image(
            tree, in_stock_colors=self.in_stock_colors, show_all=self.show_all
        )
        img.save(out)
        return out


def display_live_route_explorer(
    df: pd.DataFrame,
    azf_index: AiZynthOutputIndex,
    show_initial: bool = True,
    **kwargs: Any,
) -> LiveRouteExplorer:
    """Create and display a ``LiveRouteExplorer`` with live tick-box route updates."""
    explorer = LiveRouteExplorer(df, azf_index, **kwargs)
    return explorer.display(show_initial=show_initial)


class InputPathSelector:
    """Interactive ``ipyfilechooser`` widgets for REINVENT CSV and AiZynthFinder outputs.

    Provides:
    - ``csv_chooser``: file picker filtered to ``*.csv``
    - ``azf_dir_chooser``: directory picker (``show_only_dirs=True``) for batch JSON outputs
    - Live status indicator summarizing selected paths and detected batch JSON file count
    - Automatic sibling lookup: when a CSV is chosen and no output directory is selected yet,
      auto-selects a sibling ``reinvent-aizynthfinder-outputs`` directory if present.
    """

    def __init__(
        self,
        initial_csv: Optional[str | Path] = None,
        initial_azf_dir: Optional[str | Path] = None,
        start_dir: Optional[str | Path] = None,
        width: str = "650px",
    ) -> None:
        import ipywidgets as widgets
        from ipyfilechooser import FileChooser

        # Optional environment-variable defaults (useful for automated/headless runs)
        if initial_csv is None and os.environ.get("AZF_CSV_PATH"):
            initial_csv = os.environ["AZF_CSV_PATH"]
        if initial_azf_dir is None and os.environ.get("AZF_OUTPUT_DIR"):
            initial_azf_dir = os.environ["AZF_OUTPUT_DIR"]

        fallback_dir = Path(start_dir).expanduser() if start_dir else Path.cwd()
        if not fallback_dir.is_dir():
            fallback_dir = Path.cwd()

        csv_start_dir = fallback_dir
        csv_filename = ""
        csv_select_default = False
        if initial_csv is not None:
            p = Path(initial_csv).expanduser()
            if p.is_file():
                csv_start_dir = p.parent
                csv_filename = p.name
                csv_select_default = True
            elif p.parent.is_dir():
                csv_start_dir = p.parent

        azf_start_dir = csv_start_dir
        azf_select_default = False
        if initial_azf_dir is not None:
            d = Path(initial_azf_dir).expanduser()
            if d.is_dir():
                azf_start_dir = d
                azf_select_default = True
        elif csv_select_default:
            sibling = csv_start_dir / "reinvent-aizynthfinder-outputs"
            if sibling.is_dir():
                azf_start_dir = sibling
                azf_select_default = True

        self.csv_chooser = FileChooser(
            path=str(csv_start_dir),
            filename=csv_filename,
            title="<b>REINVENT Stage CSV file:</b>",
            filter_pattern="*.csv",
            select_default=csv_select_default,
            layout=widgets.Layout(width=width),
        )
        self.azf_dir_chooser = FileChooser(
            path=str(azf_start_dir),
            title="<b>AiZynthFinder JSON output directory:</b>",
            show_only_dirs=True,
            select_default=azf_select_default,
            layout=widgets.Layout(width=width),
        )
        self._auto_filled_azf_dir: Optional[Path] = (
            azf_start_dir if (azf_select_default and initial_azf_dir is None) else None
        )
        self.status = widgets.HTML()
        self.widget = widgets.VBox(
            [self.csv_chooser, self.azf_dir_chooser, self.status]
        )

        self.csv_chooser.register_callback(self._on_csv_selected)
        self.azf_dir_chooser.register_callback(self._on_azf_dir_selected)
        self._refresh_status()

    @property
    def csv_path(self) -> Optional[Path]:
        """Return the selected REINVENT CSV path, or ``None`` if not yet chosen."""
        sel = self.csv_chooser.selected
        return Path(sel) if sel else None

    @property
    def azf_output_dir(self) -> Optional[Path]:
        """Return the selected AiZynthFinder output directory, or ``None``."""
        sel = self.azf_dir_chooser.selected
        return Path(sel) if sel else None

    @property
    def is_ready(self) -> bool:
        """Return True when both a valid CSV file and output directory are selected."""
        csv_p = self.csv_path
        azf_d = self.azf_output_dir
        return bool(csv_p and csv_p.is_file() and azf_d and azf_d.is_dir())

    def require_paths(self) -> tuple[Path, Path]:
        """Validate and return ``(csv_path, azf_output_dir)``."""
        csv_p = self.csv_path
        azf_d = self.azf_output_dir
        if csv_p is None or not csv_p.is_file():
            raise ValueError(
                "Please select a valid REINVENT CSV file in the file chooser widget above."
            )
        if azf_d is None or not azf_d.is_dir():
            raise ValueError(
                "Please select a valid AiZynthFinder JSON output directory in the directory chooser widget above."
            )
        return csv_p, azf_d

    def _count_json_files(self, directory: Path) -> int:
        return sum(
            1
            for p in directory.iterdir()
            if p.is_file()
            and (p.name.endswith(".json.gz") or p.name.endswith(".json"))
        )

    def _on_csv_selected(self, chooser: Any) -> None:
        csv_p = self.csv_path
        if csv_p is not None and csv_p.is_file():
            current_azf = self.azf_output_dir
            should_auto = (
                current_azf is None
                or (
                    self._auto_filled_azf_dir is not None
                    and current_azf.resolve() == self._auto_filled_azf_dir.resolve()
                )
            )
            if should_auto:
                sibling = csv_p.parent / "reinvent-aizynthfinder-outputs"
                if sibling.is_dir():
                    self.azf_dir_chooser.reset(path=str(sibling))
                    # Apply selection state on the chooser
                    self.azf_dir_chooser._apply_selection()
                    self._auto_filled_azf_dir = sibling
        self._refresh_status()

    def _on_azf_dir_selected(self, chooser: Any) -> None:
        self._auto_filled_azf_dir = None
        self._refresh_status()

    def _refresh_status(self) -> None:
        csv_p = self.csv_path
        azf_d = self.azf_output_dir
        parts: list[str] = []

        if csv_p is None:
            parts.append("CSV: <em>not selected</em>")
        elif csv_p.is_file():
            parts.append(f"CSV: <code style='color:#15803d;'>{csv_p}</code>")
        else:
            parts.append(f"CSV: <code style='color:#b91c1c;'>{csv_p} (not found)</code>")

        if azf_d is None:
            parts.append("AiZynthFinder outputs: <em>not selected</em>")
        elif azf_d.is_dir():
            n_json = self._count_json_files(azf_d)
            color = "#15803d" if n_json > 0 else "#c2410c"
            parts.append(
                f"AiZynthFinder outputs: <code style='color:{color};'>{azf_d}</code> "
                f"({n_json} JSON file(s) found)"
            )
        else:
            parts.append(
                f"AiZynthFinder outputs: <code style='color:#b91c1c;'>{azf_d} (not found)</code>"
            )

        self.status.value = (
            "<div style='font-size:0.9em;margin-top:4px;line-height:1.5;'>"
            + "<br>".join(parts)
            + "</div>"
        )

    def display(self) -> "InputPathSelector":
        """Render the file and directory selector widgets in Jupyter."""
        from IPython.display import display

        display(self.widget)
        return self


def display_input_selectors(
    initial_csv: Optional[str | Path] = None,
    initial_azf_dir: Optional[str | Path] = None,
    start_dir: Optional[str | Path] = None,
    width: str = "650px",
) -> InputPathSelector:
    """Create and display interactive ``ipyfilechooser`` widgets for notebook inputs."""
    selector = InputPathSelector(
        initial_csv=initial_csv,
        initial_azf_dir=initial_azf_dir,
        start_dir=start_dir,
        width=width,
    )
    return selector.display()


# ---------------------------------------------------------------------------
# Global statistics across all AiZynthFinder batch JSON outputs
# ---------------------------------------------------------------------------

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

            if is_solved:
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


def plot_global_statistics(
    stats_df: pd.DataFrame,
    figsize: tuple[float, float] = (14, 10),
) -> Any:
    """Create a 2x2 matplotlib dashboard of global AiZynthFinder route statistics.

    Panels:
    1. Unsolved vs Partially Solved vs Fully Solved target counts and percentages
    2. Histogram of number of steps (stacked by resolution status)
    3. Distribution of state scores (stacked by resolution status)
    4. Distribution of needed iteration steps (``first_solution_iteration`` for solved targets)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(2, 2, figsize=figsize)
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


def display_global_statistics(
    source: str | Path | AiZynthOutputIndex | pd.DataFrame,
    figsize: tuple[float, float] = (14, 10),
) -> pd.DataFrame:
    """Collect and display global AiZynthFinder summary tables and distribution plots."""
    import matplotlib.pyplot as plt
    from IPython.display import HTML, display

    stats_df = (
        source
        if isinstance(source, pd.DataFrame)
        else collect_global_statistics(source)
    )
    if stats_df.empty:
        display(HTML("<p><em>No AiZynthFinder JSON records found to summarize.</em></p>"))
        return stats_df

    status_df, numeric_df = summarize_global_statistics(stats_df)

    display(HTML("<h3>Global Route Resolution Statistics (Unsolved vs Partially Solved vs Fully Solved)</h3>"))
    display(status_df)

    display(HTML("<h3>Distribution Summary (Steps, State Scores &amp; Needed Iterations)</h3>"))
    display(numeric_df)

    fig = plot_global_statistics(stats_df, figsize=figsize)
    display(fig)
    plt.close(fig)
    return stats_df

"""Service state, validation, filesystem browsing, and session management for FastAPI."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from azf_route_viz.core import (
    DEFAULT_IN_STOCK_COLORS,
    STATUS_ORDER,
    AiZynthOutputIndex,
    RouteLookupResult,
    _batch_display_label,
    _build_stock_highlight_html,
    _natural_sort_key,
    classify_route_status,
    classify_target_status,
    collect_global_statistics,
    count_json_files,
    dataframe_to_table_payload,
    detect_sibling_azf_dir,
    extract_precursors_table,
    extract_reactions_table,
    extract_route_scores,
    extract_route_scores_table,
    extract_route_stock_usage,
    figure_to_png_bytes,
    inspect_json_schema,
    load_molecules_from_json,
    load_top_molecules,
    pil_image_to_png_bytes,
    plot_global_statistics,
    plot_resolution_statistics,
    plot_stock_statistics,
    render_molecule_svg,
    render_route_image,
    render_route_svg,
    select_default_route_idx,
    select_mols2grid_columns,
    summarize_batch_statistics,
    summarize_global_statistics,
    summarize_routes,
    summarize_stock_statistics,
    summarize_target_record,
)

MAX_TOP_N = 1000
REACTION_DISPLAY_COLS: tuple[str, ...] = (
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


class ServiceError(Exception):
    """Structured domain/validation error translated to HTTP JSON responses."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


def validate_path(
    raw_path: str | Path,
    allowed_root: Optional[Path] = None,
    *,
    must_exist: bool = True,
    expect_file: bool = False,
    expect_dir: bool = False,
) -> Path:
    """Validate and resolve a local filesystem path with optional root confinement."""
    raw_str = str(raw_path).strip() if raw_path is not None else ""
    if not raw_str or "\x00" in raw_str:
        raise ServiceError(422, "invalid_path", "Path must be a non-empty string.")

    try:
        resolved = Path(raw_str).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ServiceError(422, "invalid_path", f"Invalid path {raw_str!r}: {exc}") from exc

    if allowed_root is not None:
        root_resolved = allowed_root.expanduser().resolve(strict=False)
        if not resolved.is_relative_to(root_resolved):
            raise ServiceError(
                403,
                "path_outside_root",
                f"Access denied: {resolved} is outside the configured root directory {root_resolved}.",
            )

    if must_exist and not resolved.exists():
        raise ServiceError(404, "path_not_found", f"Path not found: {resolved}")

    if expect_file and resolved.exists() and not resolved.is_file():
        raise ServiceError(
            400,
            "invalid_path_type",
            f"Expected a file, but got a directory or special path: {resolved}",
        )

    if expect_dir and resolved.exists() and not resolved.is_dir():
        raise ServiceError(
            400,
            "invalid_path_type",
            f"Expected a directory, but got a file: {resolved}",
        )

    return resolved


def list_filesystem(
    path: Optional[str] = None,
    mode: str = "csv",
    allowed_root: Optional[Path] = None,
) -> dict[str, Any]:
    """List directories and (when ``mode=='csv'``) ``*.csv`` files for the picker modal."""
    if mode not in ("csv", "dir"):
        raise ServiceError(422, "invalid_mode", "Mode must be 'csv' or 'dir'.")

    if path is None or not str(path).strip():
        target = allowed_root.resolve() if allowed_root is not None else Path.cwd().resolve()
    else:
        target = validate_path(
            path, allowed_root=allowed_root, must_exist=True, expect_dir=True
        )

    root_resolved = allowed_root.resolve() if allowed_root is not None else None
    parent_path: Optional[str] = None
    if target != target.parent:
        candidate_parent = target.parent
        if root_resolved is None or candidate_parent.is_relative_to(root_resolved):
            parent_path = str(candidate_parent)

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
    except PermissionError as exc:
        raise ServiceError(
            403, "permission_denied", f"Permission denied listing {target}: {exc}"
        ) from exc
    except OSError as exc:
        raise ServiceError(
            400, "filesystem_error", f"Could not list directory {target}: {exc}"
        ) from exc

    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_dir():
                try:
                    n_json = count_json_files(entry)
                except OSError:
                    n_json = 0
                dirs.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "type": "dir",
                        "json_count": n_json,
                    }
                )
            elif mode == "csv" and entry.is_file() and entry.name.lower().endswith(".csv"):
                files.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "type": "file",
                        "size_bytes": entry.stat().st_size,
                    }
                )
        except OSError:
            continue

    return {
        "current_path": str(target),
        "parent_path": parent_path,
        "mode": mode,
        "json_count": count_json_files(target),
        "entries": dirs + files,
    }


def suggest_output_directory(
    csv_path: str,
    allowed_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Detect a sibling ``reinvent-aizynthfinder-outputs`` directory for ``csv_path``."""
    csv_resolved = validate_path(
        csv_path, allowed_root=allowed_root, must_exist=True, expect_file=True
    )
    sibling = detect_sibling_azf_dir(csv_resolved)
    if sibling is None:
        return {"suggested_dir": None, "json_count": 0}
    resolved_sib = sibling.resolve()
    if allowed_root is not None and not resolved_sib.is_relative_to(allowed_root.resolve()):
        return {"suggested_dir": None, "json_count": 0}
    return {
        "suggested_dir": str(resolved_sib),
        "json_count": count_json_files(resolved_sib),
    }


@dataclass
class StatsBundle:
    """Computed global & stock statistics tables and rendered plot PNGs."""

    stats_df: pd.DataFrame
    status_summary: dict[str, Any]
    numeric_summary: dict[str, Any]
    batch_summary: dict[str, Any]
    stock_usage: dict[str, Any]
    vendor_coverage: dict[str, Any]
    stock_highlight_html: str
    top_all_bbs_solved: int
    stock_highlight_columns: list[str]
    global_plot_png: bytes
    resolution_plot_png: bytes
    stock_plot_png: Optional[bytes]
    total_targets: int
    solved_targets: int
    partially_solved_targets: int
    unsolved_targets: int
    batch_file_count: int


@dataclass
class DatasetSession:
    """In-memory session holding loaded molecules (CSV or JSON-only), JSON index, and caches."""

    session_id: str
    csv_path: Optional[Path]
    azf_output_dir: Path
    top_n: Optional[int]
    top_df: pd.DataFrame
    azf_index: AiZynthOutputIndex
    card_columns: list[str]
    tooltip_columns: list[str]
    stats_future: Future[StatsBundle]
    source_files: list[str] = field(default_factory=list)
    svg_cache: dict[str, str] = field(default_factory=dict)
    route_status_cache: dict[tuple[str, Optional[int]], str] = field(default_factory=dict)
    route_png_cache: dict[tuple[str, int, str, str], bytes] = field(default_factory=dict)
    route_svg_cache: dict[tuple[str, int, str, str], str] = field(default_factory=dict)
    cache_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def has_csv(self) -> bool:
        return self.csv_path is not None


def _compute_stats_bundle(
    azf_index: AiZynthOutputIndex,
    stats_df: Optional[pd.DataFrame] = None,
) -> StatsBundle:
    """Compute global & stock statistics tables and PNG dashboards."""
    if stats_df is None:
        try:
            stats_df = collect_global_statistics(azf_index)
        except (json.JSONDecodeError, OSError, EOFError, ValueError) as exc:
            raise ServiceError(
                422,
                "corrupt_json",
                f"Failed to read AiZynthFinder JSON files in {azf_index.output_dir}: {exc}",
            ) from exc

    status_df, numeric_df = summarize_global_statistics(stats_df)
    batch_df = summarize_batch_statistics(stats_df)
    stock_usage_df, vendor_coverage_df = summarize_stock_statistics(stats_df)

    global_plot_png = figure_to_png_bytes(plot_global_statistics(stats_df))
    resolution_plot_png = figure_to_png_bytes(plot_resolution_statistics(stats_df))
    stock_plot_png: Optional[bytes] = None
    highlight_html = ""
    top_all_bbs = 0
    highlight_cols = [
        "All BBs (Solved)",
        "All BBs (Solved %)",
        "Exclusive All BBs (Solved)",
    ]

    if not stock_usage_df.empty:
        highlight_html = _build_stock_highlight_html(stats_df, stock_usage_df)
        top_all_bbs = int(stock_usage_df["All BBs (Solved)"].max())
        stock_plot_png = figure_to_png_bytes(plot_stock_statistics(stats_df))

    n_total = int(len(stats_df))
    n_solved = int((stats_df["status"] == "solved").sum()) if not stats_df.empty else 0
    n_partial = int((stats_df["status"] == "partially solved").sum()) if not stats_df.empty else 0
    n_unsolved = int((stats_df["status"] == "unsolved").sum()) if not stats_df.empty else 0

    return StatsBundle(
        stats_df=stats_df,
        status_summary=dataframe_to_table_payload(status_df),
        numeric_summary=dataframe_to_table_payload(numeric_df),
        batch_summary=dataframe_to_table_payload(batch_df),
        stock_usage=dataframe_to_table_payload(stock_usage_df),
        vendor_coverage=dataframe_to_table_payload(vendor_coverage_df),
        stock_highlight_html=highlight_html,
        top_all_bbs_solved=top_all_bbs,
        stock_highlight_columns=highlight_cols,
        global_plot_png=global_plot_png,
        resolution_plot_png=resolution_plot_png,
        stock_plot_png=stock_plot_png,
        total_targets=n_total,
        solved_targets=n_solved,
        partially_solved_targets=n_partial,
        unsolved_targets=n_unsolved,
        batch_file_count=len(azf_index.files),
    )


class SessionStore:
    """Thread-safe bounded LRU store of dataset visualization sessions."""

    def __init__(
        self,
        max_sessions: int = 8,
        allowed_root: Optional[Path] = None,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.allowed_root = allowed_root.resolve() if allowed_root else None
        self._sessions: OrderedDict[str, DatasetSession] = OrderedDict()
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="azf-stats")

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def create_session(
        self,
        csv_path: Optional[str] = None,
        azf_output_dir: str = "",
        top_n: Optional[int] = 50,
    ) -> dict[str, Any]:
        csv_raw = csv_path.strip() if isinstance(csv_path, str) else ""
        azf_d = validate_path(
            azf_output_dir, allowed_root=self.allowed_root, must_exist=True, expect_dir=True
        )

        n_json = count_json_files(azf_d)
        if n_json == 0:
            raise ServiceError(
                400,
                "no_json_files",
                f"No *.json or *.json.gz files found in {azf_d}.",
            )

        azf_index = AiZynthOutputIndex(azf_d)
        source_files = [p.name for p in azf_index.files]

        if csv_raw:
            eff_top_n = 50 if top_n is None else int(top_n)
            if not (1 <= eff_top_n <= MAX_TOP_N):
                raise ServiceError(
                    422,
                    "invalid_top_n",
                    f"top_n must be between 1 and {MAX_TOP_N}, got {top_n}.",
                )

            csv_p: Optional[Path] = validate_path(
                csv_raw, allowed_root=self.allowed_root, must_exist=True, expect_file=True
            )

            try:
                top_df = load_top_molecules(csv_p, top_n=eff_top_n)
            except KeyError as exc:
                raise ServiceError(422, "missing_csv_columns", str(exc)) from exc
            except (
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                UnicodeDecodeError,
                OSError,
                ValueError,
            ) as exc:
                raise ServiceError(
                    400, "invalid_csv", f"Failed to read CSV {csv_p}: {exc}"
                ) from exc

            if top_df.empty:
                raise ServiceError(
                    422,
                    "no_valid_molecules",
                    f"No valid molecules remained in {csv_p.name} after filtering SMILES_state != 0.",
                )

            session_top_n: Optional[int] = eff_top_n
            stats_future = self._executor.submit(_compute_stats_bundle, azf_index)
        else:
            csv_p = None
            session_top_n = None
            try:
                stats_df = collect_global_statistics(azf_index)
            except (json.JSONDecodeError, OSError, EOFError, ValueError) as exc:
                raise ServiceError(
                    422,
                    "corrupt_json",
                    f"Failed to read AiZynthFinder JSON files in {azf_d}: {exc}",
                ) from exc

            top_df = load_molecules_from_json(stats_df, top_n=None)
            if top_df.empty:
                raise ServiceError(
                    422,
                    "no_valid_molecules",
                    f"No target molecules found in AiZynthFinder JSON files in {azf_d.name}.",
                )
            stats_future = self._executor.submit(
                _compute_stats_bundle, azf_index, stats_df
            )

        subset_cols, tooltip_cols = select_mols2grid_columns(top_df)
        card_cols = [c for c in subset_cols if c != "img"]

        session_id = uuid.uuid4().hex[:12]

        session = DatasetSession(
            session_id=session_id,
            csv_path=csv_p,
            azf_output_dir=azf_d,
            top_n=session_top_n,
            top_df=top_df,
            azf_index=azf_index,
            card_columns=card_cols,
            tooltip_columns=tooltip_cols,
            stats_future=stats_future,
            source_files=source_files,
        )

        with self._lock:
            self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                _, evicted = self._sessions.popitem(last=False)
                evicted.stats_future.cancel()

        return {
            "session_id": session_id,
            "mode": "csv" if csv_p is not None else "json_only",
            "has_csv": csv_p is not None,
            "csv_path": str(csv_p) if csv_p is not None else None,
            "csv_name": csv_p.name if csv_p is not None else None,
            "azf_output_dir": str(azf_d),
            "azf_dir_name": azf_d.name,
            "top_n": session_top_n,
            "molecule_count": len(top_df),
            "batch_file_count": len(azf_index.files),
            "source_files": source_files,
            "card_columns": card_cols,
            "tooltip_columns": tooltip_cols,
            "stats_status": "ready" if stats_future.done() else "computing",
        }

    def get_session(self, session_id: str) -> DatasetSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise ServiceError(
                    404,
                    "session_not_found",
                    f"Session {session_id!r} was not found or expired. Please reload the dataset.",
                )
            self._sessions.move_to_end(session_id)
            return session

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise ServiceError(
                404,
                "session_not_found",
                f"Session {session_id!r} was not found.",
            )
        session.stats_future.cancel()

    def _get_or_render_svg(self, session: DatasetSession, smiles: str) -> Optional[str]:
        with session.cache_lock:
            cached = session.svg_cache.get(smiles)
        if cached is not None:
            return cached
        try:
            svg = render_molecule_svg(smiles)
        except ValueError:
            return None
        with session.cache_lock:
            session.svg_cache[smiles] = svg
        return svg

    def _get_or_resolve_route_status(
        self,
        session: DatasetSession,
        smiles: str,
        step_hint: Optional[int],
    ) -> str:
        cache_key = (smiles, step_hint)
        with session.cache_lock:
            cached = session.route_status_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            result = session.azf_index.find(smiles, step_hint=step_hint)
        except (json.JSONDecodeError, OSError, EOFError, ValueError) as exc:
            raise ServiceError(
                422,
                "corrupt_json",
                f"Failed to read AiZynthFinder JSON during lookup: {exc}",
            ) from exc

        status = "unsolved" if result is None else classify_target_status(result.record)
        with session.cache_lock:
            session.route_status_cache[cache_key] = status
        return status

    def get_molecules(
        self,
        session_id: str,
        page: int = 1,
        page_size: int = 12,
        search: Optional[str] = None,
        sort_by: Optional[str] = None,
        sort_dir: str = "asc",
        status: Optional[str] = None,
        source_file: Optional[str] = None,
    ) -> dict[str, Any]:
        if page < 1:
            raise ServiceError(422, "invalid_page", "page must be >= 1.")
        if not (1 <= page_size <= 200):
            raise ServiceError(422, "invalid_page_size", "page_size must be between 1 and 200.")
        if sort_dir not in ("asc", "desc"):
            raise ServiceError(422, "invalid_sort_dir", "sort_dir must be 'asc' or 'desc'.")

        status_filter: Optional[str] = None
        if status and status.strip():
            status_filter = status.strip().lower()
            if status_filter not in STATUS_ORDER:
                raise ServiceError(
                    422,
                    "invalid_status_filter",
                    f"Unknown status filter {status!r}; expected one of {', '.join(STATUS_ORDER)}.",
                )

        session = self.get_session(session_id)
        df = session.top_df.copy()
        df["_row_idx"] = df.index

        if source_file and source_file.strip():
            file_filter = source_file.strip()
            if "source_file" in df.columns:
                df = df[df["source_file"].astype(str) == file_filter]

        if status_filter is not None:
            if "status" in df.columns:
                df = df[df["status"].astype(str).str.lower() == status_filter]
            else:
                keep_mask: list[bool] = []
                for _, row in df.iterrows():
                    smi = str(row["SMILES"]).strip()
                    step_hint = (
                        int(row["step"])
                        if ("step" in row.index and pd.notna(row["step"]))
                        else None
                    )
                    keep_mask.append(
                        self._get_or_resolve_route_status(session, smi, step_hint)
                        == status_filter
                    )
                df = df[keep_mask]

        if search and search.strip():
            term = search.strip().lower()
            search_cols = [
                c
                for c in ("SMILES", "Rank", "step", "source_file", "status")
                if c in df.columns
            ]
            if search_cols:
                mask = pd.Series(False, index=df.index)
                for col in search_cols:
                    mask = mask | df[col].astype(str).str.lower().str.contains(
                        term, regex=False, na=False
                    )
                df = df[mask]

        if sort_by and sort_by.strip():
            sort_col = sort_by.strip()
            if sort_col not in session.top_df.columns:
                raise ServiceError(
                    422,
                    "invalid_sort_column",
                    f"Unknown sort column {sort_col!r}.",
                )
            if sort_col == "source_file":
                df = df.sort_values(
                    by=sort_col,
                    ascending=(sort_dir == "asc"),
                    kind="mergesort",
                    key=lambda s: s.map(_natural_sort_key),
                )
            else:
                df = df.sort_values(
                    by=sort_col, ascending=(sort_dir == "asc"), kind="mergesort"
                )

        total_items = int(len(df))
        total_pages = max(1, (total_items + page_size - 1) // page_size)
        clamped_page = min(page, total_pages)
        start = (clamped_page - 1) * page_size
        page_df = df.iloc[start : start + page_size]

        items: list[dict[str, Any]] = []
        for _, row in page_df.iterrows():
            smi = str(row["SMILES"]).strip()
            if "status" in row.index and pd.notna(row["status"]):
                route_status = str(row["status"])
            else:
                step_hint = (
                    int(row["step"])
                    if ("step" in row.index and pd.notna(row["step"]))
                    else None
                )
                route_status = self._get_or_resolve_route_status(session, smi, step_hint)
            svg = self._get_or_render_svg(session, smi)
            fields_map = {
                col: _format_card_value(col, row[col])
                for col in session.card_columns
                if col in row.index
            }
            tooltip_map = {
                col: _format_tooltip_value(row[col])
                for col in session.tooltip_columns
                if col in row.index
            }
            items.append(
                {
                    "row_idx": int(row["_row_idx"]),
                    "rank": int(row["Rank"]) if "Rank" in row.index else int(row["_row_idx"]) + 1,
                    "smiles": smi,
                    "route_status": route_status,
                    "svg": svg,
                    "fields": fields_map,
                    "tooltip": tooltip_map,
                }
            )

        return {
            "session_id": session.session_id,
            "page": clamped_page,
            "page_size": page_size,
            "total_items": total_items,
            "total_pages": total_pages,
            "card_columns": session.card_columns,
            "tooltip_columns": session.tooltip_columns,
            "items": items,
        }

    def _resolve_target_lookup(
        self,
        session: DatasetSession,
        row_idx: Optional[int],
        smiles: Optional[str],
    ) -> tuple[str, Optional[int], Optional[pd.Series], Optional[RouteLookupResult]]:
        if row_idx is None and (smiles is None or not smiles.strip()):
            raise ServiceError(
                422,
                "missing_target",
                "Either row_idx or smiles must be provided.",
            )

        matched_row: Optional[pd.Series] = None
        resolved_row_idx: Optional[int] = None
        if row_idx is not None:
            if not (0 <= row_idx < len(session.top_df)):
                raise ServiceError(
                    400,
                    "invalid_row_idx",
                    f"row_idx={row_idx} is out of range (0..{len(session.top_df) - 1}).",
                )
            matched_row = session.top_df.iloc[row_idx]
            resolved_row_idx = int(row_idx)
            query_smiles = str(matched_row["SMILES"]).strip()
        else:
            assert smiles is not None
            query_smiles = smiles.strip()
            matches = session.top_df[session.top_df["SMILES"] == query_smiles]
            if not matches.empty:
                resolved_row_idx = int(matches.index[0])
                matched_row = matches.iloc[0]

        step_hint = (
            int(matched_row["step"])
            if (matched_row is not None and "step" in matched_row.index and pd.notna(matched_row["step"]))
            else None
        )
        source_file_hint = (
            str(matched_row["source_file"]).strip()
            if (
                matched_row is not None
                and "source_file" in matched_row.index
                and pd.notna(matched_row["source_file"])
            )
            else None
        )

        try:
            result = session.azf_index.find(
                query_smiles,
                step_hint=step_hint,
                source_file_hint=source_file_hint,
            )
        except (json.JSONDecodeError, OSError, EOFError, ValueError) as exc:
            raise ServiceError(
                422,
                "corrupt_json",
                f"Failed to read AiZynthFinder JSON during lookup: {exc}",
            ) from exc

        csv_row = matched_row if session.has_csv else None
        return query_smiles, resolved_row_idx, csv_row, result

    def get_route(
        self,
        session_id: str,
        row_idx: Optional[int] = None,
        smiles: Optional[str] = None,
        route_idx: Optional[int] = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        query_smiles, resolved_row_idx, csv_row, result = self._resolve_target_lookup(
            session, row_idx=row_idx, smiles=smiles
        )

        if result is None:
            return {
                "found": False,
                "smiles": query_smiles,
                "row_idx": resolved_row_idx,
                "source_file": None,
                "match_type": None,
                "has_trees": False,
                "route_idx": 0,
                "route_options": [],
                "active_route": None,
                "tables": {},
            }

        trees = result.trees
        routes_df = summarize_routes(result.record)
        target_summary_df = summarize_target_record(result, csv_row=csv_row)
        schema_df = inspect_json_schema(result.source_file)

        if not trees:
            return {
                "found": True,
                "smiles": query_smiles,
                "matched_target": result.matched_target,
                "match_type": result.match_type,
                "row_idx": resolved_row_idx,
                "source_file": result.source_file.name,
                "has_trees": False,
                "route_idx": 0,
                "route_options": [],
                "active_route": None,
                "tables": {
                    "route_scores": {"columns": [], "rows": []},
                    "precursors": {"columns": [], "rows": []},
                    "reactions": {"columns": [], "rows": []},
                    "target_summary": dataframe_to_table_payload(target_summary_df),
                    "stored_routes": dataframe_to_table_payload(routes_df),
                    "json_schema": dataframe_to_table_payload(schema_df),
                },
            }

        if route_idx is None:
            active_idx = select_default_route_idx(trees)
        else:
            if not (0 <= route_idx < len(trees)):
                raise ServiceError(
                    400,
                    "invalid_route_idx",
                    f"route_idx={route_idx} is out of range (0..{len(trees) - 1}).",
                )
            active_idx = int(route_idx)

        route_options: list[dict[str, Any]] = []
        for _, row in routes_df.iterrows():
            r_idx = int(row["route_idx"])
            status_raw = str(row.get("status", "unsolved (0 steps)"))
            status_label = status_raw.upper()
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
                f"Route {r_idx} [{status_label}] | steps={nr}{stock_part}, "
                f"state={sc:.4f}, stock_avail={sa:.4f}"
                if isinstance(sc, (int, float)) and isinstance(sa, (int, float))
                else f"Route {r_idx} [{status_label}]"
            )
            if status_raw == "solved":
                human_status = "Solved"
            elif status_raw == "partially solved":
                human_status = "Partial"
            else:
                human_status = "Unsolved"
            if pd.notna(nr):
                nr_int = int(nr)
                steps_text = f"{nr_int} step" if nr_int == 1 else f"{nr_int} steps"
            else:
                steps_text = ""
            score_text = f" ({sc:.2f})" if isinstance(sc, (int, float)) else ""
            if steps_text:
                short_label = f"Route #{r_idx} · {human_status} · {steps_text}{score_text}"
            else:
                short_label = f"Route #{r_idx} · {human_status}{score_text}"
            route_options.append(
                {
                    "route_idx": r_idx,
                    "status": status_raw,
                    "label": label,
                    "short_label": short_label,
                }
            )

        tree_dict = trees[active_idx]
        scores = tree_dict.get("scores") or {}
        route_scores = extract_route_scores(tree_dict)
        route_scores_df = extract_route_scores_table(tree_dict)
        stock_info = result.record.get("stock_info") or {}
        stock_usage = extract_route_stock_usage(tree_dict, stock_info=stock_info)
        precursors_df = extract_precursors_table(tree_dict, stock_info=stock_info)
        rxn_df = extract_reactions_table(tree_dict)
        if not rxn_df.empty:
            rxn_cols = [c for c in REACTION_DISPLAY_COLS if c in rxn_df.columns]
            rxn_df = rxn_df[rxn_cols]

        n_in_stock = scores.get("number of pre-cursors in stock")
        n_total = scores.get("number of pre-cursors")
        state_score = scores.get("state score")
        stock_avail = scores.get("stock availability")

        from urllib.parse import quote

        if resolved_row_idx is not None:
            img_query = f"row_idx={resolved_row_idx}&route_idx={active_idx}"
        else:
            img_query = f"smiles={quote(query_smiles, safe='')}&route_idx={active_idx}"

        return {
            "found": True,
            "smiles": query_smiles,
            "matched_target": result.matched_target,
            "match_type": result.match_type,
            "row_idx": resolved_row_idx,
            "source_file": result.source_file.name,
            "has_trees": True,
            "route_idx": active_idx,
            "route_count": len(trees),
            "route_options": route_options,
            "active_route": {
                "route_idx": active_idx,
                "status": classify_route_status(tree_dict),
                "state_score": float(state_score) if isinstance(state_score, (int, float)) else None,
                "stock_availability": (
                    float(stock_avail) if isinstance(stock_avail, (int, float)) else None
                ),
                "precursors_in_stock": (
                    int(n_in_stock) if isinstance(n_in_stock, (int, float)) else None
                ),
                "precursors_total": (
                    int(n_total) if isinstance(n_total, (int, float)) else None
                ),
                "stocks_contributing": list(stock_usage["contributing"]),
                "stocks_all_building_blocks": list(stock_usage["all_building_blocks"]),
                "is_single_vendor": bool(stock_usage["all_building_blocks"]),
                "scores": route_scores,
                "in_stock_color": DEFAULT_IN_STOCK_COLORS[True],
                "not_in_stock_color": DEFAULT_IN_STOCK_COLORS[False],
                "image_url": f"/api/sessions/{session.session_id}/route/image?{img_query}",
                "svg_url": f"/api/sessions/{session.session_id}/route/svg?{img_query}",
            },
            "tables": {
                "route_scores": dataframe_to_table_payload(route_scores_df),
                "precursors": dataframe_to_table_payload(precursors_df),
                "reactions": dataframe_to_table_payload(rxn_df),
                "target_summary": dataframe_to_table_payload(target_summary_df),
                "stored_routes": dataframe_to_table_payload(routes_df),
                "json_schema": dataframe_to_table_payload(schema_df),
            },
        }

    def _resolve_route_tree(
        self,
        session: DatasetSession,
        row_idx: Optional[int],
        smiles: Optional[str],
        route_idx: Optional[int],
    ) -> tuple[RouteLookupResult, int, dict[str, Any]]:
        """Resolve the target lookup and validated ``(active_idx, tree_dict)``."""
        _, _, _, result = self._resolve_target_lookup(
            session, row_idx=row_idx, smiles=smiles
        )
        if result is None or not result.trees:
            raise ServiceError(
                404,
                "route_not_found",
                "No reaction tree was found for the requested molecule.",
            )

        trees = result.trees
        if route_idx is None:
            active_idx = select_default_route_idx(trees)
        else:
            if not (0 <= route_idx < len(trees)):
                raise ServiceError(
                    400,
                    "invalid_route_idx",
                    f"route_idx={route_idx} is out of range (0..{len(trees) - 1}).",
                )
            active_idx = int(route_idx)

        return result, active_idx, trees[active_idx]

    def get_route_image(
        self,
        session_id: str,
        row_idx: Optional[int] = None,
        smiles: Optional[str] = None,
        route_idx: Optional[int] = None,
        in_stock_color: str = "green",
        not_in_stock_color: str = "orange",
    ) -> tuple[bytes, str]:
        session = self.get_session(session_id)
        result, active_idx, tree_dict = self._resolve_route_tree(
            session, row_idx=row_idx, smiles=smiles, route_idx=route_idx
        )

        cache_key = (
            result.matched_target,
            active_idx,
            in_stock_color,
            not_in_stock_color,
        )
        with session.cache_lock:
            cached = session.route_png_cache.get(cache_key)
        if cached is not None:
            return cached, f"route_{active_idx}.png"

        with self._render_lock:
            img = render_route_image(
                tree_dict,
                in_stock_colors={True: in_stock_color, False: not_in_stock_color},
                show_all=True,
            )
            png_bytes = pil_image_to_png_bytes(img)

        with session.cache_lock:
            session.route_png_cache[cache_key] = png_bytes
        return png_bytes, f"route_{active_idx}.png"

    def get_route_svg(
        self,
        session_id: str,
        row_idx: Optional[int] = None,
        smiles: Optional[str] = None,
        route_idx: Optional[int] = None,
        in_stock_color: str = "green",
        not_in_stock_color: str = "orange",
    ) -> tuple[str, str]:
        session = self.get_session(session_id)
        result, active_idx, tree_dict = self._resolve_route_tree(
            session, row_idx=row_idx, smiles=smiles, route_idx=route_idx
        )

        cache_key = (
            result.matched_target,
            active_idx,
            in_stock_color,
            not_in_stock_color,
        )
        with session.cache_lock:
            cached = session.route_svg_cache.get(cache_key)
        if cached is not None:
            return cached, f"route_{active_idx}.svg"

        with self._render_lock:
            svg_text = render_route_svg(
                tree_dict,
                in_stock_colors={True: in_stock_color, False: not_in_stock_color},
                show_all=True,
            )

        with session.cache_lock:
            session.route_svg_cache[cache_key] = svg_text
        return svg_text, f"route_{active_idx}.svg"

    def _await_stats(self, session: DatasetSession) -> StatsBundle:
        try:
            return session.stats_future.result()
        except ServiceError:
            raise
        except Exception as exc:
            raise ServiceError(
                500,
                "stats_computation_failed",
                f"Failed to compute global statistics: {exc}",
            ) from exc

    def get_stats(self, session_id: str) -> dict[str, Any]:
        session = self.get_session(session_id)
        bundle = self._await_stats(session)
        return {
            "session_id": session.session_id,
            "total_targets": bundle.total_targets,
            "solved_targets": bundle.solved_targets,
            "partially_solved_targets": bundle.partially_solved_targets,
            "unsolved_targets": bundle.unsolved_targets,
            "batch_file_count": bundle.batch_file_count,
            "stock_highlight_html": bundle.stock_highlight_html,
            "top_all_bbs_solved": bundle.top_all_bbs_solved,
            "stock_highlight_columns": bundle.stock_highlight_columns,
            "plots": {
                "global_url": f"/api/sessions/{session.session_id}/stats/plot/global",
                "resolution_url": f"/api/sessions/{session.session_id}/stats/plot/resolution",
                "stock_url": (
                    f"/api/sessions/{session.session_id}/stats/plot/stock"
                    if bundle.stock_plot_png is not None
                    else None
                ),
            },
            "tables": {
                "status_summary": bundle.status_summary,
                "numeric_summary": bundle.numeric_summary,
                "batch_summary": bundle.batch_summary,
                "stock_usage": bundle.stock_usage,
                "vendor_coverage": bundle.vendor_coverage,
            },
        }

    def get_stats_plot(self, session_id: str, kind: str) -> bytes:
        session = self.get_session(session_id)
        bundle = self._await_stats(session)
        if kind == "global":
            return bundle.global_plot_png
        if kind == "resolution":
            return bundle.resolution_plot_png
        if kind == "stock":
            if bundle.stock_plot_png is None:
                raise ServiceError(
                    404,
                    "no_stock_plot",
                    "No stock data available for solved or partially solved routes.",
                )
            return bundle.stock_plot_png
        raise ServiceError(
            404,
            "invalid_plot_kind",
            f"Unknown plot kind {kind!r}; expected 'global', 'resolution', or 'stock'.",
        )


def _format_card_value(col: str, val: Any) -> str:
    if pd.isna(val):
        return "-"
    if col in ("Score", "CAZP (raw)", "CAZP", "top_score", "stock_availability") and isinstance(
        val, (int, float)
    ):
        return f"{float(val):.4f}"
    if col in ("Rank", "step", "n_steps") and isinstance(val, (int, float)):
        return str(int(val))
    if col == "source_file":
        return _batch_display_label(str(val))
    return str(val)


def _format_tooltip_value(val: Any) -> str:
    if pd.isna(val):
        return "-"
    if isinstance(val, float):
        return f"{val:.4f}" if abs(val) < 1000 else str(val)
    return str(val)


def resolve_allowed_root_from_env() -> Optional[Path]:
    """Read optional ``AZF_ALLOWED_ROOT`` environment variable."""
    raw = os.environ.get("AZF_ALLOWED_ROOT", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()

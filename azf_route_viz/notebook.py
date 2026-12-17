"""Jupyter notebook widget and display helpers for AiZynthFinder route visualization."""

from __future__ import annotations

import ast
import html
import os
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from azf_route_viz.core import (
    DEFAULT_IN_STOCK_COLORS,
    AiZynthOutputIndex,
    RouteLookupResult,
    _build_stock_highlight_html,
    _format_score_value,
    classify_route_status,
    collect_global_statistics,
    count_json_files,
    detect_sibling_azf_dir,
    extract_precursors_table,
    extract_reactions_table,
    extract_route_scores,
    extract_route_scores_table,
    figure_to_png_bytes,
    plot_global_statistics,
    plot_resolution_statistics,
    plot_stock_statistics,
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

DEFAULT_GRID_NAME: str = "azf_top_molecules"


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
    for col in (score_col, "CAZP (raw)", "CAZP", "top_score", "stock_availability"):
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

        all_scores = extract_route_scores(tree_dict)
        scores_chips_html = ""
        if all_scores:
            chips = "".join(
                f"<span style='display:inline-block;background:#f8fafc;border:1px solid #cbd5e1;"
                f"border-radius:4px;padding:2px 7px;margin:2px 4px 2px 0;font-size:0.85em;'>"
                f"<span style='color:#475569;'>{html.escape(k)}:</span> "
                f"<strong>{html.escape(_format_score_value(v))}</strong></span>"
                for k, v in all_scores.items()
            )
            scores_chips_html = f"<div style='margin:4px 0 8px 0;'>{chips}</div>"

        display(
            HTML(
                f"<h4>Route #{idx} &mdash; {status_badge} "
                f"(state score: {score_str}, stock availability: {avail_str}"
                f"{stock_frac_str})</h4>"
                f"{scores_chips_html}"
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

        route_scores_df = extract_route_scores_table(tree_dict)
        display(HTML("<h4>Route Scores</h4>"))
        if route_scores_df.empty:
            display(HTML("<p><em>No scores recorded for this route.</em></p>"))
        else:
            display(route_scores_df)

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
            for _, row in routes_df.iterrows():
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
        for col in (score_col, "CAZP (raw)", "CAZP", "top_score", "stock_availability"):
            if col in df.columns and col not in self._transform:
                self._transform[col] = lambda v: f"{v:.4f}" if pd.notna(v) else "-"
        self._grid_kwargs = grid_kwargs

        self.selection: dict[int, str] = {}
        self.selected_smiles: Optional[str] = None
        self.selection_source: str = ""
        self.csv_row: Optional[pd.Series] = None
        self.lookup_result: Optional[RouteLookupResult] = None
        self.route_idx: int = 0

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
        source_file_hint = (
            str(self.csv_row["source_file"]).strip()
            if (
                self.csv_row is not None
                and "source_file" in self.csv_row.index
                and pd.notna(self.csv_row["source_file"])
            )
            else None
        )
        self.lookup_result = self.azf_index.find(
            query,
            step_hint=step_hint,
            source_file_hint=source_file_hint,
        )
        has_csv_fields = self.csv_row is not None and any(
            c in self.csv_row.index for c in ("Score", "CAZP (raw)", "CAZP", "step")
        )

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
                csv_row=self.csv_row if has_csv_fields else None,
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

    def save_current_route_svg(self, output_path: str | Path) -> Path:
        """Render and save the currently active synthesis route as SVG to ``output_path``."""
        tree = self.current_tree
        if tree is None:
            raise ValueError("No synthesis route is currently selected.")
        out = Path(output_path)
        svg_text = render_route_svg(
            tree, in_stock_colors=self.in_stock_colors, show_all=self.show_all
        )
        out.write_text(svg_text, encoding="utf-8")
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
    """Interactive ``ipyfilechooser`` widgets for optional REINVENT CSV and AiZynthFinder outputs.

    Provides:
    - ``csv_chooser``: optional file picker filtered to ``*.csv`` (with ``clear_csv_btn``)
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
                if not csv_select_default and start_dir is None and d.parent.is_dir():
                    csv_start_dir = d.parent
        elif csv_select_default:
            sibling = detect_sibling_azf_dir(csv_start_dir / csv_filename)
            if sibling is not None:
                azf_start_dir = sibling
                azf_select_default = True

        self.csv_chooser = FileChooser(
            path=str(csv_start_dir),
            filename=csv_filename,
            title="<b>REINVENT Stage CSV file (optional):</b>",
            filter_pattern="*.csv",
            select_default=csv_select_default,
            layout=widgets.Layout(width=width),
        )
        self.clear_csv_btn = widgets.Button(
            description="Clear CSV",
            tooltip="Clear selected CSV to load all targets directly from AiZynthFinder JSON",
            layout=widgets.Layout(width="100px", margin="24px 0 0 8px"),
        )
        self.clear_csv_btn.on_click(self._on_clear_csv_click)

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
            [
                widgets.HBox([self.csv_chooser, self.clear_csv_btn]),
                self.azf_dir_chooser,
                self.status,
            ]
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
        """Return True when a valid output directory is selected (and CSV is valid or omitted)."""
        csv_p = self.csv_path
        azf_d = self.azf_output_dir
        return bool(azf_d and azf_d.is_dir() and (csv_p is None or csv_p.is_file()))

    def require_paths(self) -> tuple[Optional[Path], Path]:
        """Validate and return ``(csv_path_or_None, azf_output_dir)``."""
        csv_p = self.csv_path
        azf_d = self.azf_output_dir
        if csv_p is not None and not csv_p.is_file():
            raise ValueError(
                f"Selected REINVENT CSV file does not exist: {csv_p}. "
                "Choose a valid CSV or click Clear CSV."
            )
        if azf_d is None or not azf_d.is_dir():
            raise ValueError(
                "Please select a valid AiZynthFinder JSON output directory in the directory chooser widget above."
            )
        return csv_p, azf_d

    def _on_clear_csv_click(self, _btn: Any = None) -> None:
        self.csv_chooser._select_default = False
        self.csv_chooser._default_filename = ""
        reset_path = (
            self.csv_chooser.selected_path
            or self.csv_chooser.default_path
            or str(Path.cwd())
        )
        self.csv_chooser.reset(path=reset_path, filename="")
        self._refresh_status()

    def _count_json_files(self, directory: Path) -> int:
        return count_json_files(directory)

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
                sibling = detect_sibling_azf_dir(csv_p)
                if sibling is not None:
                    self.azf_dir_chooser.reset(path=str(sibling))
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
            parts.append(
                "CSV: <em>not selected (optional &mdash; will load all targets from AiZynthFinder JSON)</em>"
            )
        elif csv_p.is_file():
            parts.append(f"CSV: <code style='color:#15803d;'>{csv_p}</code>")
        else:
            parts.append(f"CSV: <code style='color:#b91c1c;'>{csv_p} (not found)</code>")

        self.clear_csv_btn.disabled = csv_p is None

        if azf_d is None:
            parts.append("AiZynthFinder outputs: <em>not selected</em>")
        elif azf_d.is_dir():
            n_json = count_json_files(azf_d)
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


def _style_stock_usage_table(stock_usage_df: pd.DataFrame) -> Any:
    """Apply subtle green highlighting to columns showing full-route stock coverage."""
    highlight_cols = [
        c
        for c in ("All BBs (Solved)", "All BBs (Solved %)", "Exclusive All BBs (Solved)")
        if c in stock_usage_df.columns
    ]
    if not highlight_cols:
        return stock_usage_df

    all_bb_vals = stock_usage_df["All BBs (Solved)"]
    top_val = int(all_bb_vals.max()) if not all_bb_vals.empty else 0

    def _highlight_full_coverage(col: pd.Series) -> list[str]:
        styles: list[str] = []
        for idx_r in col.index:
            val = int(all_bb_vals.loc[idx_r])
            if val > 0 and val == top_val:
                styles.append("background-color: #bbf7d0; color: #14532d; font-weight: 700;")
            elif val > 0:
                styles.append("background-color: #dcfce7; color: #166534; font-weight: 600;")
            else:
                styles.append("")
        return styles

    def _highlight_top_stock(col: pd.Series) -> list[str]:
        styles: list[str] = []
        for idx_r in col.index:
            val = int(all_bb_vals.loc[idx_r])
            if val > 0 and val == top_val:
                styles.append("font-weight: 700; color: #14532d;")
            else:
                styles.append("")
        return styles

    pct_cols = [c for c in stock_usage_df.columns if c.endswith("%)")]
    fmt = {c: "{:.2f}%" for c in pct_cols}
    styler = (
        stock_usage_df.style
        .apply(_highlight_full_coverage, subset=highlight_cols)
        .apply(_highlight_top_stock, subset=["Stock"])
        .format(fmt)
    )
    return styler


def display_global_statistics(
    source: str | Path | AiZynthOutputIndex | pd.DataFrame,
    figsize: tuple[float, float] = (14, 10),
    resolution_figsize: tuple[float, float] = (14, 10.5),
    stock_figsize: tuple[float, float] = (14, 5.5),
) -> pd.DataFrame:
    """Collect and display global AiZynthFinder summary tables, stock usage, and plots."""
    from IPython.display import HTML, Image as IPyImage, display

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
    display(IPyImage(data=figure_to_png_bytes(fig)))
    del fig

    display(HTML("<h3>Route Resolution Ratios (Overall &amp; Per Batch / JSON File)</h3>"))
    res_fig = plot_resolution_statistics(stats_df, figsize=resolution_figsize)
    display(IPyImage(data=figure_to_png_bytes(res_fig)))
    del res_fig

    batch_df = summarize_batch_statistics(stats_df)
    if not batch_df.empty:
        display(HTML("<h4>Per-Batch Route Resolution Summary (Per JSON File)</h4>"))
        display(batch_df)

    stock_usage_df, vendor_coverage_df = summarize_stock_statistics(stats_df)
    display(HTML("<h3>Stock Usage &amp; Single-Vendor Coverage (Solved &amp; Partially Solved Routes)</h3>"))
    if stock_usage_df.empty:
        display(
            HTML(
                "<p><em>No stock catalog entries recorded for solved or partially solved routes.</em></p>"
            )
        )
    else:
        display(HTML(_build_stock_highlight_html(stats_df, stock_usage_df)))
        try:
            display(_style_stock_usage_table(stock_usage_df))
        except Exception:
            display(stock_usage_df)

        if not vendor_coverage_df.empty:
            display(HTML("<h4>Single-Vendor vs. Multi-Vendor Route Coverage</h4>"))
            display(vendor_coverage_df)

        stock_fig = plot_stock_statistics(stats_df, figsize=stock_figsize)
        display(IPyImage(data=figure_to_png_bytes(stock_fig)))
        del stock_fig

    return stats_df

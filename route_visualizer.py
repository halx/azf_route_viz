# ---
# jupyter:
#   jupytext:
#     formats: py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (cazp)
#     language: python
#     name: python3
# ---

# # AiZynthFinder Synthesis Route Visualizer
#
# Interactive notebook for inspecting AiZynthFinder retrosynthesis routes and metadata
# across per-batch JSON outputs, with optional REINVENT stage CSV scoring and filtering.
#
# **Workflow**
# 1. Choose the AiZynthFinder JSON output directory (and optionally a REINVENT stage CSV file) using the picker widgets.
# 2. If a CSV is provided, load top `N` unique valid molecules (`SMILES_state != 0`), sorted by `Score` descending; otherwise, load all unique targets from the AiZynthFinder JSON files sorted by `top_score` descending.
# 3. Browse molecules in `mols2grid` and **tick a checkbox** — the synthesis route visualization refreshes **live** right below the grid, followed by precursor stock catalogs, reaction metadata, target summary, and stored routes.
# 4. Optionally override with any manual SMILES, inspect the JSON schema, or export the active route diagram as PNG.
# 5. Analyze global statistics across all AiZynthFinder batch JSON files (overall and per-batch no/partial/full route resolution, step histogram, state score distribution, needed iteration distribution, and stock catalog usage / single-vendor full-route coverage).

# +
from azf_route_utils import (
    DEFAULT_GRID_NAME,
    DEFAULT_IN_STOCK_COLORS,
    AiZynthOutputIndex,
    classify_route_status,
    display_global_statistics,
    display_input_selectors,
    display_live_route_explorer,
    inspect_json_schema,
    load_molecules_from_json,
    load_top_molecules,
)
# -

# ## 1. Select Input Files & Display Options
#
# Use the widgets below to select the directory containing AiZynthFinder batch output files
# (`output-*.json.gz` or `*.json`) and, optionally, your REINVENT stage CSV (`*.csv`).
# Leave the CSV unselected (or click **Clear CSV**) to load all targets directly from JSON.
# After selecting inputs, run Section 2 onward.

# +
TOP_N = 50  # Applied when a REINVENT CSV is selected; JSON-only mode loads all unique targets.
IN_STOCK_COLORS = dict(DEFAULT_IN_STOCK_COLORS)  # {True: "green", False: "orange"}

paths = display_input_selectors()
# -

# ## 2. Load Molecules & Prepare AiZynthFinder Index
#
# - **With REINVENT CSV**: excludes invalid molecules (`SMILES_state == 0`), sorts by `Score` descending, deduplicates by `SMILES`, and truncates to `TOP_N`.
# - **Without REINVENT CSV (JSON-only)**: loads all unique targets directly from the AiZynthFinder JSON directory, sorted by `top_score` descending and deduplicated by `SMILES`.

# +
preview_df = None
if not paths.is_ready:
    top_df, azf_index = None, None
    print(
        "Select an AiZynthFinder JSON output directory (and optionally a REINVENT CSV file) in "
        "Section 1 above, then re-run this cell."
    )
else:
    csv_path, azf_output_dir = paths.require_paths()
    azf_index = AiZynthOutputIndex(azf_output_dir)
    if csv_path is not None:
        top_df = load_top_molecules(csv_path, top_n=TOP_N)
        print(
            f"Loaded top {len(top_df)} unique valid molecules from {csv_path.name} "
            f"({len(azf_index.files)} AiZynthFinder batch files found)"
        )
        preview_cols = [c for c in ("Rank", "SMILES", "Score", "step") if c in top_df.columns]
    else:
        top_df = load_molecules_from_json(azf_index)
        print(
            f"Loaded {len(top_df)} unique target molecules directly from "
            f"{len(azf_index.files)} AiZynthFinder JSON file(s) in {azf_output_dir.name}"
        )
        preview_cols = [
            c
            for c in ("Rank", "SMILES", "top_score", "status", "n_steps", "stock", "source_file")
            if c in top_df.columns
        ]
    preview_df = top_df[preview_cols].head(10)
preview_df
# -

# ## 3. Live `mols2grid` Selection & Synthesis Route Viewer
#
# Tick any molecule's checkbox in the grid below — the interactive route selector and
# retrosynthesis tree diagram refresh **automatically** right below the grid, followed by
# precursor stock catalogs, reaction metadata, target summary, and stored routes.
#
# Partial (unresolved) routes are automatically surfaced ahead of 0-step root nodes,
# annotated as **PARTIALLY SOLVED**, with non-stock leaf nodes framed in orange.
#
# The active selection is also kept in Python on `explorer`:
# `explorer.selected_smiles`, `explorer.selection`, `explorer.lookup_result`, `explorer.route_idx`.

# +
if top_df is None or azf_index is None:
    explorer = None
    print("Waiting for valid AiZynthFinder output directory from Section 1.")
else:
    explorer = display_live_route_explorer(
        top_df,
        azf_index,
        grid_name=DEFAULT_GRID_NAME,
        in_stock_colors=IN_STOCK_COLORS,
        show_initial=True,
    )
# -

# ## 4. Optional: Inspect Active Selection or Override with a Manual SMILES
#
# Leave `MANUAL_SMILES = None` to inspect whatever molecule is currently active in `explorer`,
# or paste any SMILES string to look it up (including molecules outside the top `N`).

# +
MANUAL_SMILES = None  # e.g. "COc1cc(NCC(=O)N2CCN(c3cc(C)nc(C)c3)CC2)c(Cl)cc1C(=O)NCC(C)C"

if explorer is None:
    print("Run Sections 1-3 with valid input files first.")
else:
    if MANUAL_SMILES:
        explorer.select_smiles(MANUAL_SMILES, source="manual override")

    print(f"Active SMILES ({explorer.selection_source}): {explorer.selected_smiles}")
    print(f"All ticked checkboxes: {explorer.selection}")
    if explorer.lookup_result is not None:
        route_status = (
            classify_route_status(explorer.current_tree)
            if explorer.current_tree is not None
            else "none"
        )
        print(
            f"Source: {explorer.lookup_result.source_file.name} | "
            f"Status: {route_status} | "
            f"Solved: {explorer.lookup_result.is_solved} | "
            f"Route #{explorer.route_idx} of {len(explorer.lookup_result.trees)}"
        )
# -

# ## 5. Global Statistics Across All AiZynthFinder JSON Files
#
# Scans all batch JSON files in the selected AiZynthFinder output directory and summarizes:
# - **Unsolved vs Partially Solved vs Fully Solved** counts and percentages (overall relative to all molecules, per batch / per JSON file, and stored routes)
# - **Overall & Per-Batch Route Resolution graphs** (no route vs partial route vs full route relative to all molecules and per JSON file)
# - **Histogram of number of reaction steps** (stacked by resolution status)
# - **Distribution of state scores** (stacked by resolution status)
# - **Distribution of needed iteration steps** (`first_solution_iteration` for solved targets)
# - **Stock catalog usage & single-vendor coverage** for solved and partially solved routes:
#   how many times each stock contributed to a route, and highlighting which stock(s) cover
#   **all building blocks** of a route from a single vendor.

# +
if azf_index is None:
    global_stats_df = None
    print("Select an AiZynthFinder JSON output directory in Section 1 and run Section 2 first.")
else:
    global_stats_df = display_global_statistics(azf_index)
# -

# ## 6. Optional: Inspect JSON Schema & Export Active Route Image

# +
# Inspect the embedded pandas-table schema of the matched AiZynthFinder JSON file:
schema_df = (
    inspect_json_schema(explorer.lookup_result.source_file)
    if (explorer is not None and explorer.lookup_result is not None)
    else None
)
schema_df

# Uncomment to save the currently viewed route diagram as a PNG file:
# if explorer is not None:
#     explorer.save_current_route_image("selected_route.png")
# -

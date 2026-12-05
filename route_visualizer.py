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
# Interactive notebook for inspecting top-scoring REINVENT molecules and visualizing
# their AiZynthFinder retrosynthesis routes and metadata across per-batch JSON outputs.
#
# **Workflow**
# 1. Load a REINVENT stage CSV, ignore invalid molecules (`SMILES_state == 0`), deduplicate, and take the top `N` by `Score`.
# 2. Index the AiZynthFinder batch output directory (`.json.gz` / `.json`).
# 3. Browse molecules in `mols2grid` and **tick a checkbox** — the synthesis route, scores, precursor stock catalogs, and reaction metadata update **live** below the grid.
# 4. Optionally override with any manual SMILES, inspect the JSON schema, or export the active route diagram as PNG.

# +
from pathlib import Path

from azf_route_utils import (
    DEFAULT_GRID_NAME,
    DEFAULT_IN_STOCK_COLORS,
    AiZynthOutputIndex,
    display_live_route_explorer,
    inspect_json_schema,
    load_top_molecules,
)
# -

# ## 1. Configuration
#
# Point `CSV_PATH` to a REINVENT stage CSV and `AZF_OUTPUT_DIR` to the directory containing
# AiZynthFinder batch output files (`output-*.json.gz` or `*.json`).

# +
CSV_PATH = Path("/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/stage1_1.csv")
AZF_OUTPUT_DIR = Path(
    "/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/reinvent-aizynthfinder-outputs"
)
TOP_N = 50
IN_STOCK_COLORS = dict(DEFAULT_IN_STOCK_COLORS)  # {True: "green", False: "orange"}
# -

# ## 2. Load Top-N REINVENT Molecules & Prepare AiZynthFinder Index
#
# Invalid molecules (`SMILES_state == 0`) are excluded, rows are sorted by `Score` descending,
# deduplicated by `SMILES` (keeping the highest-scoring row), and truncated to `TOP_N`.

# +
top_df = load_top_molecules(CSV_PATH, top_n=TOP_N)
azf_index = AiZynthOutputIndex(AZF_OUTPUT_DIR)
print(
    f"Loaded top {len(top_df)} unique valid molecules from {CSV_PATH.name} "
    f"({len(azf_index.files)} AiZynthFinder batch files found)"
)
top_df[["Rank", "SMILES", "Score", "step"]].head(10)
# -

# ## 3. Live `mols2grid` Selection & Synthesis Route Viewer
#
# Tick any molecule's checkbox in the grid below — the interactive route selector and
# retrosynthesis tree diagram refresh **automatically** right below the grid, followed by
# precursor stock catalogs, reaction metadata, target summary, and stored routes.
#
# The active selection is also kept in Python on `explorer`:
# `explorer.selected_smiles`, `explorer.selection`, `explorer.lookup_result`, `explorer.route_idx`.

explorer = display_live_route_explorer(
    top_df,
    azf_index,
    grid_name=DEFAULT_GRID_NAME,
    in_stock_colors=IN_STOCK_COLORS,
    show_initial=True,
)

# ## 4. Optional: Inspect Active Selection or Override with a Manual SMILES
#
# Leave `MANUAL_SMILES = None` to inspect whatever molecule is currently active in `explorer`,
# or paste any SMILES string to look it up (including molecules outside the top `N`).

# +
MANUAL_SMILES = None  # e.g. "COc1cc(NCC(=O)N2CCN(c3cc(C)nc(C)c3)CC2)c(Cl)cc1C(=O)NCC(C)C"

if MANUAL_SMILES:
    explorer.select_smiles(MANUAL_SMILES, source="manual override")

print(f"Active SMILES ({explorer.selection_source}): {explorer.selected_smiles}")
print(f"All ticked checkboxes: {explorer.selection}")
if explorer.lookup_result is not None:
    print(
        f"Source: {explorer.lookup_result.source_file.name} | "
        f"Solved: {explorer.lookup_result.is_solved} | "
        f"Route #{explorer.route_idx} of {len(explorer.lookup_result.trees)}"
    )
# -

# ## 5. Optional: Inspect JSON Schema & Export Active Route Image

# +
# Inspect the embedded pandas-table schema of the matched AiZynthFinder JSON file:
schema_df = (
    inspect_json_schema(explorer.lookup_result.source_file)
    if explorer.lookup_result is not None
    else None
)
schema_df

# Uncomment to save the currently viewed route diagram as a PNG file:
# explorer.save_current_route_image("selected_route.png")
# -

# AGENTS.md — AiZynthFinder Route Visualizer (`azf_route_viz`)

## Project Goals

Build and maintain a clean, interactive Jupyter notebook route visualizer for [AiZynthFinder](https://molecularai.github.io/aizynthfinder/) synthesis routes generated during REINVENT optimization runs.

### Core Requirements
1. **Light-script Jupyter notebook (`route_visualizer.py`)**: Written in Jupytext `py:light` format (standalone `.py` file; no paired `.ipynb` kept in repo).
2. **Helper separation (`azf_route_utils.py`)**: All reusable data loading, JSON indexing/lookup, metadata extraction, and visualization helpers live in a separate Python module imported by the notebook.
3. **Interactive input selection (`ipyfilechooser`)**: Choose the REINVENT stage CSV (`*.csv`) and AiZynthFinder JSON output directory (`show_only_dirs=True`) via widgets instead of hardcoded path variables (with automatic detection of sibling `reinvent-aizynthfinder-outputs/` directories and optional `AZF_CSV_PATH` / `AZF_OUTPUT_DIR` env vars for headless runs).
4. **REINVENT CSV filtering**: Read a REINVENT stage CSV (e.g., `stage1_1.csv`), ignore invalid molecules (`SMILES_state == 0`), sort by `Score` descending, deduplicate via standard Pandas `drop_duplicates(subset=["SMILES"], keep="first")`, and take the top `N`.
5. **Interactive molecule selection (live-update)**: Visualize top `N` scorers with `mols2grid`; ticking any checkbox updates the synthesis route viewer live via `MolGrid.widget.observe(..., names=["selection"])` and keeps Python state (`explorer.selected_smiles`, `explorer.lookup_result`, `explorer.route_idx`, `explorer.selection`) synced, with optional manual SMILES override.
6. **Multi-file AiZynthFinder JSON lookup**: Look up the chosen SMILES across per-batch AiZynthFinder output files (`output-*.json.gz` or `.json`, e.g., `reinvent-aizynthfinder-outputs/`).
7. **Route & metadata visualization**: Render the route selector and `aizynthfinder.reactiontree.ReactionTree` diagram **immediately below `mols2grid`**, followed by precursor stock catalogs, per-step reaction metadata, target-level search stats, and stored routes comparison. Partial (unresolved) routes are automatically surfaced ahead of 0-step root nodes, annotated as **`PARTIALLY SOLVED`**, with non-stock leaf nodes framed in orange (and in-stock precursors in green).
8. **Global statistics across all batch JSON files**: Summarize and plot run-wide statistics across all AiZynthFinder output files (unsolved vs partially solved vs fully solved breakdown, histogram of reaction steps, state score distribution, and needed iteration steps to first solution).

## Environment & Tooling

- **Conda environment**: `cazp` (`/data/miniforge3/envs/cazp`)
- **Key libraries**: `aizynthfinder`, `rxnutils` (`reaction-utils`), `rdkit`, `pandas`, `numpy`, `matplotlib`, `mols2grid`, `ipywidgets`, `ipyfilechooser`, `jupytext`, `jupyter`, `PIL` (`pillow`), `pytest`
- **Repository**: `https://github.com/halx/azf_route_viz` (`origin -> git@github.com:halx/azf_route_viz.git`, Apache-2.0 license)
- **Git workflow**: Defer any `git push` until explicitly asked by the user.

## Architecture & Conventions

- `azf_route_utils.py`: Reusable library module containing:
  - CSV loading & top-N filtering (`canonicalize_smiles`, `load_top_molecules`, `select_mols2grid_columns`)
  - Multi-file JSON indexing & lookup (`AiZynthOutputIndex`, `RouteLookupResult`, `inspect_json_schema`)
  - Metadata extractors (`classify_route_status`, `select_default_route_idx`, `summarize_target_record`, `summarize_routes`, `extract_precursors_table`, `extract_reactions_table`)
  - Rendering & Jupyter display helpers (`InputPathSelector`, `display_input_selectors`, `render_route_image`, `display_mols2grid`, `resolve_selected_smiles`, `display_route_viewer`, `LiveRouteExplorer`, `display_live_route_explorer`)
  - Global batch statistics & plotting (`collect_global_statistics`, `summarize_global_statistics`, `plot_global_statistics`, `display_global_statistics`)
- `route_visualizer.py`: Jupytext `py:light` notebook containing only configuration, markdown documentation, and concise calls into `azf_route_utils`.
- `tests/test_azf_route_utils.py`: Unit and integration tests run via `pytest`.
- `pyproject.toml`: PEP 621 package metadata (`azf-route-viz`, Apache-2.0 license, runtime + `dev` dependencies, `setuptools` `py-modules = ["azf_route_utils"]`, and pytest configuration).
- `README.md`: Project overview, installation, usage, and testing documentation.
- `LICENSE`: Apache License, Version 2.0.

### Important Technical Notes
- **Fast imports**: Always import `ReactionTree` from `aizynthfinder.reactiontree` (imports in ~1.4s). Avoid importing `aizynthfinder.analysis` at startup, as it pulls in `pytorch_lightning` (>60s load time).
- **AiZynthFinder JSON schema**: Batch files use pandas `orient="table"` JSON (`{"schema": ..., "data": [...]}`), typically gzipped (`.json.gz`). Schema contains 22 fields (`index`, `target`, `search_time`, `first_solution_time`, `first_solution_iteration`, `number_of_nodes`, `max_transforms`, `max_children`, `number_of_routes`, `number_of_solved_routes`, `top_score`, `is_solved`, `number_of_steps`, `number_of_precursors`, `number_of_precursors_in_stock`, `precursors_in_stock`, `precursors_not_in_stock`, `precursors_availability`, `policy_used_counts`, `profiling`, `stock_info`, `trees`). Note that `first_solution_time` may be typed as `integer` or `number` depending on whether any route solved in that batch.
- **Fast-path + fallback lookup**: When the CSV `step` is known, `AiZynthOutputIndex.find()` checks `output-{step}.json.gz` (and `.json`) first (<10ms), falling back to a cached full-directory scan and RDKit canonical-SMILES match if needed.

## Verification Commands

```bash
# Run unit and integration tests
/data/miniforge3/envs/cazp/bin/pytest -v tests/test_azf_route_utils.py

# Verify Jupytext light-script conversion and headless execution (no pre-selected inputs)
PYTHONPATH=/usr/local/src/azf_route_viz /data/miniforge3/envs/cazp/bin/jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py

# Verify full end-to-end headless execution with sample inputs via env vars
PYTHONPATH=/usr/local/src/azf_route_viz \
  AZF_CSV_PATH=/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/stage1_1.csv \
  AZF_OUTPUT_DIR=/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/reinvent-aizynthfinder-outputs \
  /data/miniforge3/envs/cazp/bin/jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py
```

## Current Status

- [x] Research REINVENT CSV & AiZynthFinder JSON schema across 324 batch files
- [x] Create `AGENTS.md`, `.gitignore`, `pyproject.toml` (with PEP 621 dependencies), `README.md`, and Apache 2.0 `LICENSE`
- [x] Implement `azf_route_utils.py`
- [x] Create `route_visualizer.py` (`py:light`)
- [x] Implement live tick-box selection updates (`LiveRouteExplorer` / `display_live_route_explorer`) with route diagram directly below `mols2grid`
- [x] Replace notebook path variables with `ipyfilechooser` widgets (`InputPathSelector` / `display_input_selectors`)
- [x] Auto-surface partial routes annotated as `PARTIALLY SOLVED` with orange non-stock leaf nodes
- [x] Add global statistics tables & 2x2 matplotlib dashboard across all batch JSON files
- [x] Write and run `tests/test_azf_route_utils.py` (12/12 passing)
- [x] Verify end-to-end Jupytext notebook execution
- [x] Publish repository to `https://github.com/halx/azf_route_viz`

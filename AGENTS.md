# AGENTS.md — AiZynthFinder Route Visualizer (`azf_route_viz`)

## Project Goals

Build and maintain a clean, interactive Jupyter notebook route visualizer for [AiZynthFinder](https://molecularai.github.io/aizynthfinder/) synthesis routes generated during REINVENT optimization runs.

### Core Requirements
1. **Light-script Jupyter notebook (`route_visualizer.py`)**: Written in Jupytext `py:light` format (standalone `.py` file; no paired `.ipynb` kept in repo).
2. **Helper separation (`azf_route_utils.py`)**: All reusable data loading, JSON indexing/lookup, metadata extraction, and visualization helpers live in a separate Python module imported by the notebook.
3. **REINVENT CSV filtering**: Read a REINVENT stage CSV (e.g., `stage1_1.csv`), ignore invalid molecules (`SMILES_state == 0`), sort by `Score` descending, deduplicate via standard Pandas `drop_duplicates(subset=["SMILES"], keep="first")`, and take the top `N`.
4. **Interactive molecule selection (live-update)**: Visualize top `N` scorers with `mols2grid`; ticking any checkbox updates the synthesis route viewer live via `MolGrid.widget.observe(..., names=["selection"])` and keeps Python state (`explorer.selected_smiles`, `explorer.lookup_result`, `explorer.route_idx`, `explorer.selection`) synced, with optional manual SMILES override.
5. **Multi-file AiZynthFinder JSON lookup**: Look up the chosen SMILES across per-batch AiZynthFinder output files (`output-*.json.gz` or `.json`, e.g., `reinvent-aizynthfinder-outputs/`).
6. **Route & metadata visualization**: Render synthesis routes via `aizynthfinder.reactiontree.ReactionTree` together with target-level search stats, per-route score comparisons, precursor stock catalogs, and per-step reaction metadata.

## Environment & Tooling

- **Conda environment**: `cazp` (`/data/miniforge3/envs/cazp`)
- **Key libraries**: `aizynthfinder`, `rxnutils`, `rdkit`, `pandas`, `mols2grid`, `ipywidgets`, `ipyfilechooser`, `jupytext`, `jupyter`, `PIL`, `pytest`
- **Git workflow**: Defer any `git push` until explicitly asked by the user.

## Architecture & Conventions

- `azf_route_utils.py`: Reusable library module containing:
  - CSV loading & top-N filtering (`load_top_molecules`, `select_mols2grid_columns`)
  - Multi-file JSON indexing & lookup (`AiZynthOutputIndex`, `RouteLookupResult`, `inspect_json_schema`)
  - Metadata extractors (`classify_route_status`, `select_default_route_idx`, `summarize_target_record`, `summarize_routes`, `extract_precursors_table`, `extract_reactions_table`)
  - Rendering & Jupyter display helpers (`InputPathSelector`, `display_input_selectors`, `render_route_image`, `display_mols2grid`, `resolve_selected_smiles`, `display_route_viewer`, `LiveRouteExplorer`, `display_live_route_explorer`)
- `route_visualizer.py`: Jupytext `py:light` notebook containing only configuration, markdown documentation, and concise calls into `azf_route_utils`.
- `tests/test_azf_route_utils.py`: Unit and integration tests run via `pytest`.
- `pyproject.toml`: Minimal pytest configuration (`pythonpath = ["."]`, `testpaths = ["tests"]`).

### Important Technical Notes
- **Fast imports**: Always import `ReactionTree` from `aizynthfinder.reactiontree` (imports in ~1.4s). Avoid importing `aizynthfinder.analysis` at startup, as it pulls in `pytorch_lightning` (>60s load time).
- **AiZynthFinder JSON schema**: Batch files use pandas `orient="table"` JSON (`{"schema": ..., "data": [...]}`), typically gzipped (`.json.gz`). Schema contains 22 fields (`index`, `target`, `search_time`, `first_solution_time`, `first_solution_iteration`, `number_of_nodes`, `max_transforms`, `max_children`, `number_of_routes`, `number_of_solved_routes`, `top_score`, `is_solved`, `number_of_steps`, `number_of_precursors`, `number_of_precursors_in_stock`, `precursors_in_stock`, `precursors_not_in_stock`, `precursors_availability`, `policy_used_counts`, `profiling`, `stock_info`, `trees`). Note that `first_solution_time` may be typed as `integer` or `number` depending on whether any route solved in that batch.
- **Fast-path + fallback lookup**: When the CSV `step` is known, `AiZynthOutputIndex.find()` checks `output-{step}.json.gz` (and `.json`) first (<10ms), falling back to a cached full-directory scan and RDKit canonical-SMILES match if needed.

## Verification Commands

```bash
# Run unit and integration tests
/data/miniforge3/envs/cazp/bin/pytest -v tests/test_azf_route_utils.py

# Verify Jupytext light-script conversion and end-to-end execution
PYTHONPATH=/usr/local/src/azf_route_viz /data/miniforge3/envs/cazp/bin/jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py
```

## Current Status

- [x] Research REINVENT CSV & AiZynthFinder JSON schema across 324 batch files
- [x] Create `AGENTS.md`, `.gitignore`, and `pyproject.toml`
- [x] Implement `azf_route_utils.py`
- [x] Create `route_visualizer.py` (`py:light`)
- [x] Implement live tick-box selection updates (`LiveRouteExplorer` / `display_live_route_explorer`)
- [x] Replace notebook path variables with `ipyfilechooser` widgets (`InputPathSelector` / `display_input_selectors`)
- [x] Auto-surface partial routes annotated as `PARTIALLY SOLVED` with orange non-stock leaf nodes
- [x] Write and run `tests/test_azf_route_utils.py` (11/11 passing)
- [x] Verify end-to-end Jupytext notebook execution

# AGENTS.md — AiZynthFinder Route Visualizer (`azf_route_viz`)

## Project Goals

Build and maintain a clean, interactive route visualizer (Jupyter notebook + FastAPI web service sharing the `azf_route_viz` package) for [AiZynthFinder](https://molecularai.github.io/aizynthfinder/) synthesis routes generated during REINVENT optimization runs.

### Core Requirements
1. **Light-script Jupyter notebook (`route_visualizer.py`)**: Written in Jupytext `py:light` format (standalone `.py` file; no paired `.ipynb` kept in repo).
2. **Shared package + helper facade (`azf_route_viz/` & `azf_route_utils.py`)**: All reusable data loading, JSON indexing/lookup, metadata extraction, statistics, and rendering helpers live in `azf_route_viz/core.py` (with Jupyter-only widgets in `azf_route_viz/notebook.py`), re-exported by `azf_route_utils.py` for the notebook and tests.
3. **Interactive input selection (`ipyfilechooser`)**: Choose the AiZynthFinder JSON output directory (`show_only_dirs=True`) and, optionally, a REINVENT stage CSV (`*.csv`) via widgets instead of hardcoded path variables (with automatic detection of sibling `reinvent-aizynthfinder-outputs/` directories, a **Clear CSV** button, and optional `AZF_CSV_PATH` / `AZF_OUTPUT_DIR` env vars for headless runs).
4. **REINVENT CSV filtering & JSON-only loading**: When a REINVENT stage CSV is provided, ignore invalid molecules (`SMILES_state == 0`), sort by `Score` descending, deduplicate via standard Pandas `drop_duplicates(subset=["SMILES"], keep="first")`, and take the top `N`. When no CSV is supplied (`load_molecules_from_json`), load all unique targets directly from the AiZynthFinder JSON directory sorted by `top_score` descending and deduplicated by exact `SMILES`.
5. **Interactive molecule selection (live-update)**: Visualize top `N` scorers with `mols2grid`; ticking any checkbox updates the synthesis route viewer live via `MolGrid.widget.observe(..., names=["selection"])` and keeps Python state (`explorer.selected_smiles`, `explorer.lookup_result`, `explorer.route_idx`, `explorer.selection`) synced, with optional manual SMILES override.
6. **Multi-file AiZynthFinder JSON lookup**: Look up the chosen SMILES across per-batch AiZynthFinder output files (`output-*.json.gz` or `.json`, e.g., `reinvent-aizynthfinder-outputs/`).
7. **Route & metadata visualization**: Render the route selector and `aizynthfinder.reactiontree.ReactionTree` diagram **immediately below `mols2grid`**, followed by precursor stock catalogs, per-step reaction metadata, target-level search stats, and stored routes comparison. Partial (unresolved) routes are automatically surfaced ahead of 0-step root nodes, annotated as **`PARTIALLY SOLVED`**, with non-stock leaf nodes framed in orange (and in-stock precursors in green).
8. **Global statistics across all batch JSON files**: Summarize and plot run-wide statistics across all AiZynthFinder output files (unsolved vs partially solved vs fully solved breakdown overall and per batch/JSON file, histogram of reaction steps, state score distribution, needed iteration steps to first solution, and stock catalog contribution & single-vendor full-route coverage for solved and partially solved routes).
9. **FastAPI web service (`azf_route_viz.api`)**: Reuses the shared `azf_route_viz.core` layer to serve a local web UI (`127.0.0.1:8000` by default, optional `--root-dir` / `AZF_ALLOWED_ROOT`) organized with browser-style workspace tabs (`Dataset`, `Route Explorer`, `Batch Statistics`), clip-free path inputs and filesystem picker modal, a split-pane `Route Explorer` (`Top Molecules` grid + sticky `Synthesis Route` viewer with `Wide View` toggle and standalone **Pop Out ↗** window with zoom controls), a diagram-first `Synthesis Route` viewer with PNG & vector SVG downloads (`render_route_svg`) hiding scores/precursors/reactions/stored routes/JSON schema behind browser-style detail tabs, and 3 eagerly computed statistics dashboards (global 2×2, overall & per-batch/JSON-file route resolution, and stock 1×2) with 5 summary sub-tabs, content-hashed static asset cache busting (`?v=<hash>` + `Cache-Control: no-store` on `/`), and guarded plot-card visibility.

## Environment & Tooling

- **Python environment**: Python >= 3.10 with AiZynthFinder and package dependencies installed (see `pyproject.toml`).
- **Key libraries**: `aizynthfinder`, `rxnutils` (`reaction-utils`), `rdkit`, `pandas`, `numpy`, `matplotlib`, `mols2grid`, `ipywidgets`, `ipyfilechooser`, `jupytext`, `jupyter`, `PIL` (`pillow`), `fastapi`, `uvicorn`, `jinja2`, `httpx`, `pytest`
- **Repository**: `https://github.com/halx/azf_route_viz` (`origin -> git@github.com:halx/azf_route_viz.git`, Apache-2.0 license)
- **Git workflow**: Defer any `git push` until explicitly asked by the user.

## Architecture & Conventions

- `azf_route_viz/`: Shared Python package:
  - `azf_route_viz/core.py`: Shared domain logic (CSV loading & top-N filtering, sibling dir detection, thread-safe `AiZynthOutputIndex`, metadata extractors, RDKit SVG / `ReactionTree` PNG rendering, JSON table serialization, global & stock statistics, thread-safe `Figure`+`FigureCanvasAgg` plotting).
  - `azf_route_viz/notebook.py`: Jupyter-only widget and display helpers (`InputPathSelector`, `LiveRouteExplorer`, `display_*`).
  - `azf_route_viz/service.py`: FastAPI `SessionStore`, eager background stats worker, path validation (`AZF_ALLOWED_ROOT`), and filesystem browser.
  - `azf_route_viz/api.py` + `templates/` + `static/`: FastAPI endpoints, Jinja2 HTML UI with content-hashed static asset cache busting (`_static_asset_version()`) and `Cache-Control: no-store` on `GET /`, and CLI (`azf-route-viz`).
- `azf_route_utils.py`: Backward-compatible facade re-exporting `azf_route_viz.core` + `azf_route_viz.notebook` for `route_visualizer.py` and tests.
- `route_visualizer.py`: Jupytext `py:light` notebook containing only configuration, markdown documentation, and concise calls into `azf_route_utils`.
- `tests/test_azf_route_utils.py` & `tests/test_fastapi_service.py`: Unit, service, and integration tests run via `pytest`.
- `pyproject.toml`: PEP 621 package metadata (`azf-route-viz`, Apache-2.0 license, core runtime dependencies including `fastapi>=0.115` and `uvicorn[standard]>=0.30`, backward-compatible `web` optional group, `dev` dependencies, `azf-route-viz` script entrypoint, and pytest configuration).
- `README.md`: Project overview, installation, usage, and testing documentation.
- `LICENSE`: Apache License, Version 2.0.

### Important Technical Notes
- **Fast imports**: Always import `ReactionTree` from `aizynthfinder.reactiontree` (imports in ~1.4s). Avoid importing `aizynthfinder.analysis` at startup, as it pulls in `pytorch_lightning` (>60s load time).
- **AiZynthFinder JSON schema**: Batch files use pandas `orient="table"` JSON (`{"schema": ..., "data": [...]}`), typically gzipped (`.json.gz`). Schema contains 22 fields (`index`, `target`, `search_time`, `first_solution_time`, `first_solution_iteration`, `number_of_nodes`, `max_transforms`, `max_children`, `number_of_routes`, `number_of_solved_routes`, `top_score`, `is_solved`, `number_of_steps`, `number_of_precursors`, `number_of_precursors_in_stock`, `precursors_in_stock`, `precursors_not_in_stock`, `precursors_availability`, `policy_used_counts`, `profiling`, `stock_info`, `trees`). Note that `first_solution_time` may be typed as `integer` or `number` depending on whether any route solved in that batch.
- **Fast-path + fallback lookup**: When the CSV `step` is known, `AiZynthOutputIndex.find()` checks `output-{step}.json.gz` (and `.json`) first (<10ms), falling back to a cached full-directory scan and RDKit canonical-SMILES match if needed.
- **Thread-safe plotting & session state**: `plot_global_statistics()`, `plot_resolution_statistics()`, and `plot_stock_statistics()` use `matplotlib.figure.Figure` + `FigureCanvasAgg` directly (avoiding GUI `tkagg` thread crashes under `uvicorn`), `summarize_batch_statistics()` computes per-JSON-file resolution counts/shares, and `SessionStore` computes global, resolution, and stock statistics eagerly in a background `ThreadPoolExecutor` with optional `AZF_ALLOWED_ROOT` path confinement.
- **Static asset cache busting**: `_static_asset_version()` computes a 12-character SHA-256 hash over `styles.css`, `app.js`, and `popout.js` (`?v=<hash>`), paired with `Cache-Control: no-store` on `GET /` and `GET /sessions/{session_id}/route/popout`, ensuring browsers reload updated frontend JS/CSS immediately.

## Verification Commands

```bash
# Run unit, FastAPI, and integration tests
pytest -v

# Verify Jupytext light-script conversion and headless execution (no pre-selected inputs)
PYTHONPATH=. jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py

# Verify full end-to-end headless execution with sample inputs via env vars
PYTHONPATH=. \
  AZF_CSV_PATH=/path/to/stage1_1.csv \
  AZF_OUTPUT_DIR=/path/to/reinvent-aizynthfinder-outputs \
  jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py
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
- [x] Add overall & per-batch (per JSON file) molecule route resolution graphs and summary table in notebook and FastAPI service
- [x] Add stock catalog usage & single-vendor full-route coverage statistics and 1x2 dashboard
- [x] Refactor shared core into `azf_route_viz` package (`core.py`, `notebook.py`) with backward-compatible `azf_route_utils.py` facade
- [x] Implement FastAPI web service (`azf_route_viz/api.py`, `service.py`, HTML/CSS/JS UI, and `azf-route-viz` CLI)
- [x] Write and run `tests/test_azf_route_utils.py` and `tests/test_fastapi_service.py` (20/20 passing)
- [x] Include `fastapi` and `uvicorn` in core `pyproject.toml` dependencies
- [x] Add content-hashed static asset cache busting (`?v=<hash>`), `Cache-Control: no-store` on `GET /`, and guarded plot-card rendering in the FastAPI UI
- [x] Verify end-to-end Jupytext notebook execution
- [x] Publish repository to `https://github.com/halx/azf_route_viz`
- [x] Support optional REINVENT Stage CSV (JSON-only mode) across `azf_route_viz.core`, FastAPI web UI/API (with status & batch-file filters), and `route_visualizer.py` / `InputPathSelector`
- [x] Add vector SVG route rendering/download (`render_route_svg`, `/route/svg`, `save_current_route_svg`) and standalone pop-out route window (`/sessions/{session_id}/route/popout`)

# AiZynthFinder Route Visualizer (`azf_route_viz`)

Interactive Jupyter notebook (in [Jupytext](https://jupytext.readthedocs.io/) `py:light` format), **FastAPI web service**, and shared Python library (`azf_route_viz`) for inspecting top-scoring [REINVENT](https://github.com/MolecularAI/REINVENT4) molecules and visualizing their [AiZynthFinder](https://molecularai.github.io/aizynthfinder/) retrosynthesis routes and metadata across per-batch JSON outputs.

## Features

- **Interactive Input Selection**: Pick the AiZynthFinder JSON output directory and, optionally, a REINVENT stage CSV (`*.csv`) with `ipyfilechooser` widgets (automatically detecting a sibling `reinvent-aizynthfinder-outputs/` folder when a CSV is chosen, or clicking **Clear CSV** to load all targets directly from JSON).
- **REINVENT CSV Filtering (Optional)**: When a REINVENT CSV is supplied, excludes invalid molecules (`SMILES_state == 0`), sorts by `Score` descending, deduplicates by `SMILES` keeping the highest-scoring row, and selects the top `N`. When omitted (JSON-only mode), loads all unique targets directly from the AiZynthFinder JSON directory sorted by `top_score` descending and deduplicated by `SMILES`.
- **Live `mols2grid` Selection**: Displays top-scoring molecules in an interactive `mols2grid` grid. Ticking or unticking checkboxes updates the synthesis route viewer **live** right below the grid via `mols2grid`'s `MolGridWidget` (`anywidget`) and keeps Python state synced on `explorer` (`explorer.selected_smiles`, `explorer.selection`, `explorer.lookup_result`, `explorer.route_idx`).
- **Multi-File Batch JSON Lookup**: Searches per-batch AiZynthFinder outputs (`output-*.json.gz` or `.json`, pandas `orient="table"` format) using a fast path (`output-{step}.json.gz` when CSV `step` is known) with a lazily cached full-directory index and RDKit canonical-SMILES fallback.
- **Route & Metadata Visualization**: Renders synthesis trees via `aizynthfinder.reactiontree.ReactionTree.to_image()` directly beneath `mols2grid`, including:
  - Interactive route selector dropdown across all stored routes
  - Automatic display of partial (unresolved) routes ahead of 0-step root nodes, annotated as **`PARTIALLY SOLVED`**, with in-stock precursors framed in green and non-stock / unresolved leaf nodes framed in orange
  - Precursor starting materials joined with `stock_info` catalogs (e.g. `Enamine_BB`, `Wuxi`, `zinc`)
  - Per-step reaction template metadata (`classification`, `policy_name`, `policy_probability`, rank, `library_occurence`, template SMARTS)
  - Target-level search metrics (`Route Status`, `is_solved`, `top_score`, search/solution timing, MCTS node/route counts, policy counts, profiling) and a comparison table of all stored routes (`status`, `state_score`, `stock_availability`, step/precursor counts)
- **Global Batch Statistics**: Scans all AiZynthFinder batch JSON files to report summary tables and visualization dashboards covering:
  - Unsolved vs Partially Solved vs Fully Solved counts and percentages (overall relative to all molecules, per batch / per JSON file, and stored routes)
  - Overall & per-batch (per JSON file) molecule route resolution charts (`No route`, `Partial route`, `Full route` shares and counts)
  - Histogram of number of reaction steps (stacked by resolution status)
  - Distribution of state scores (stacked by resolution status)
  - Distribution of needed iteration steps to first solution (`first_solution_iteration`, solved targets)
  - Stock catalog usage & single-vendor coverage across solved and partially solved routes (counting how many times each stock contributed to a route and highlighting which stock covers **all building blocks** of a route from a single vendor)
- **FastAPI Web Service (`azf_route_viz.api`)**: Reuses the shared `azf_route_viz.core` module to serve a self-contained web UI and JSON/PNG REST API:
  - Browser-style workspace tabs (`Dataset`, `Route Explorer`, `Batch Statistics`) with a clip-free local path selector & filesystem picker modal (auto-detects sibling `reinvent-aizynthfinder-outputs/`) and configurable `Top N` (`1..1000`, default `50`)
  - Split-pane `Route Explorer` with a `mols2grid`-style molecule card grid (RDKit 2D SVGs, resolution-status card frames in green/orange/red for solved/partial/no-route molecules, search, route-status filter, batch-file filter in JSON-only mode, dynamic sorting, pagination, collapsible manual SMILES lookup, and `Wide View` toggle) alongside a sticky diagram-first `Synthesis Route` viewer
  - Clean `Diagram` view by default with route selector, PNG & vector SVG downloads, a **Pop Out ↗** window with zoom controls, and detailed metadata tucked into browser-style tabs (`Scores & Summary`, `Precursors`, `Reaction Steps`, `Stored Routes`, `Schema`)
  - **Eager Global, Resolution & Stock Statistics**: Automatically computed in the background as soon as a dataset loads, organized into browser-style tabs (`Global Distributions`, `Per-Batch Resolution`, `Stock & Vendors`, and `Summary Tables` sub-tabs for `Route Resolution`, `Numeric Distributions`, `Per-Batch (JSON)`, `Stock Usage`, and `Vendor Coverage`) with content-hashed static asset cache busting (`?v=<hash>` + `Cache-Control: no-store` on `/`)
- **Clean Shared Architecture**: Shared domain logic lives in `azf_route_viz/core.py`, Jupyter widgets in `azf_route_viz/notebook.py` (re-exported by `azf_route_utils.py`), FastAPI endpoints in `azf_route_viz/api.py` + `service.py`, keeping `route_visualizer.py` concise in Jupytext `py:light` format.

## Repository Layout

```text
azf_route_viz/
├── azf_route_viz/               # Shared Python package
│   ├── __init__.py
│   ├── core.py                  # Shared CSV, JSON index, metadata, rendering & stats logic
│   ├── notebook.py              # Jupyter-only widgets & display helpers
│   ├── service.py               # FastAPI session store, validation & filesystem browser
│   ├── api.py                   # FastAPI app, REST/PNG endpoints & CLI (`azf-route-viz`)
│   ├── templates/index.html     # Self-contained Jinja2 web UI
│   └── static/                  # CSS + vanilla JS frontend
├── route_visualizer.py          # Jupytext py:light Jupyter notebook
├── azf_route_utils.py           # Backward-compatible facade over core + notebook
├── tests/
│   ├── test_azf_route_utils.py  # Core, notebook, and real-dataset tests
│   └── test_fastapi_service.py  # FastAPI endpoints, validation & UI tests
├── pyproject.toml               # Package metadata, dependencies, and pytest config
├── AGENTS.md                    # Project goals, JSON schema notes, and conventions
├── LICENSE                      # Apache License 2.0
└── README.md
```

## Installation

Clone the repository and install the package and its dependencies from `pyproject.toml` into your active Python/conda environment (Python >= 3.10):

```bash
git clone git@github.com:halx/azf_route_viz.git
cd azf_route_viz
pip install -e .
```

This installs both the Jupyter notebook and FastAPI web service dependencies (`fastapi`, `uvicorn`). To also install test dependencies (`pytest`, `httpx`):

```bash
pip install -e ".[dev]"
```

If you already have an existing AiZynthFinder conda/mamba environment, install in editable mode without upgrading existing packages if desired:

```bash
pip install --no-deps -e .
```

## Usage

### Option A: FastAPI Web Service

Launch the local web application (binds `127.0.0.1:8000` by default):

```bash
azf-route-viz
# or directly via uvicorn:
uvicorn azf_route_viz.api:app --host 127.0.0.1 --port 8000
```

Optional CLI flags & environment variables:
- `--host` (default `127.0.0.1`) / `--port` (default `8000`)
- `--root-dir /path/to/projects` (or `AZF_ALLOWED_ROOT=/path/to/projects`): confine filesystem browsing and path inputs to a specific root directory.
- `--max-sessions` (default `8`): maximum cached in-memory dataset sessions.
- `--reload`: enable Uvicorn auto-reload for development.
- `AZF_CSV_PATH` / `AZF_OUTPUT_DIR`: pre-fill the input fields on page load.

Main REST endpoints:
- `GET /api/health` — service health and configured root boundary
- `GET /api/fs/list` & `GET /api/fs/suggest-output-dir` — server-side CSV/directory picker and sibling output directory detection
- `POST /api/sessions` — load optional CSV (`top_n` in `1..1000`) or JSON-only (all unique targets), build `AiZynthOutputIndex`, and start background statistics computation
- `GET /api/sessions/{id}/molecules` — paginated molecule cards with inline RDKit SVGs, search, route-status/file filtering, and sorting
- `GET /api/sessions/{id}/route`, `/route/image`, `/route/svg`, & `GET /sessions/{id}/route/popout` — route metadata, folded table payloads, PNG & vector SVG diagram downloads, and standalone pop-out viewer window
- `GET /api/sessions/{id}/stats` & `/stats/plot/{global|resolution|stock}` — global, per-batch resolution, and stock summary tables and PNG charts

### Option B: Jupyter Notebook (`route_visualizer.py`)

1. Activate your Python/conda/mamba environment in the repository root.
2. Open `route_visualizer.py` directly in JupyterLab / Jupyter Notebook (Jupytext opens `py:light` scripts natively as notebooks), or convert it on demand:
   ```bash
   jupytext --to ipynb route_visualizer.py
   ```
3. In **Section 1 (Select Input Files & Display Options)**, use the interactive `ipyfilechooser` widgets to select:
   - The directory containing AiZynthFinder batch JSON outputs (`output-*.json.gz` or `*.json`; auto-detected if a sibling `reinvent-aizynthfinder-outputs/` folder exists next to the CSV)
   - Optionally, your REINVENT stage CSV file (`*.csv`), or leave blank / click **Clear CSV** to load all unique targets directly from the AiZynthFinder JSON files
   - Optionally adjust `TOP_N` (default `50`, used when a REINVENT CSV is selected)
4. Run Sections 2–3 and tick any molecule checkbox in the `mols2grid` widget — the interactive route selector and retrosynthesis tree diagram refresh automatically right below the grid, followed by precursor availability, reaction metadata, target summary, and stored routes.
   - When a molecule is not fully solved but has partial retrosynthesis routes, the first partial route is surfaced automatically and annotated as **`PARTIALLY SOLVED`** with orange non-stock leaf nodes.
5. In **Section 5 (Global Statistics)**, inspect run-wide resolution statistics, the 2×2 distribution dashboard (steps, status breakdown, state scores, needed iterations), the 3-panel **Overall & Per-Batch (Per JSON File) Route Resolution** chart and per-batch summary DataFrame (`summarize_batch_statistics`), and the stock usage & single-vendor coverage summary tables and charts across all JSON files in the selected output directory, with the raw per-target DataFrame returned in `global_stats_df` (including `stocks_contributing`, `stocks_all_building_blocks`, `stocks_all_in_stock_building_blocks`, and `is_single_vendor`).
6. In downstream cells, you can inspect or export the active selection programmatically:
   ```python
   explorer.selected_smiles
   explorer.lookup_result
   explorer.save_current_route_image("selected_route.png")
   ```
   Or override the grid selection with any arbitrary SMILES using `MANUAL_SMILES`.

## Running Tests

```bash
pytest -v
```

To verify end-to-end Jupytext conversion and headless notebook execution (optionally pre-selecting inputs via `AZF_CSV_PATH` and `AZF_OUTPUT_DIR`):

```bash
PYTHONPATH=. jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py

PYTHONPATH=. AZF_OUTPUT_DIR=/path/to/reinvent-aizynthfinder-outputs \
  jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py

PYTHONPATH=. AZF_CSV_PATH=/path/to/stage1_1.csv AZF_OUTPUT_DIR=/path/to/reinvent-aizynthfinder-outputs \
  jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py
```

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).

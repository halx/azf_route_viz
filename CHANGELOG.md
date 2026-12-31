# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security

## [0.4.0] - 2026-12-31

### Added
- Reusable CSV annotation helpers (`CAZP_ANNOTATION_COLUMNS`, `extract_target_annotations()`, `annotate_smiles_dataframe()`, and `annotate_csv_file()`) in `azf_route_viz.core` (re-exported by `azf_route_viz` and `azf_route_utils`) to annotate every row of a SMILES CSV 1:1 from AiZynthFinder batch JSON outputs with 8 `CAZP`-prefixed columns (`CAZP best route steps`, `CAZP route resolution`, `CAZP reaction SMARTS`, `CAZP stocks`, `CAZP all routes steps`, `CAZP routes returned`, `CAZP routes fully resolved`, `CAZP routes partially resolved`).
- Single-pass cached JSON ingestion in `annotate_smiles_dataframe()` supporting `step`-hint fast-path matching (`output-{step}.json(.gz)`), global highest-`top_score` tie-breaking across multiple batch files, RDKit canonical SMILES fallback, sibling `reinvent-aizynthfinder-outputs` auto-detection, clean nullable integer (`Int64`) / empty-cell CSV serialization, and unit tests in `tests/test_azf_route_utils.py`.

### Changed
- `select_default_route_idx()` now checks for a `"solved"` tree before falling back to `"partially solved"` when `trees[0]` is a 0-step root node.

## [0.3.0] - 2026-12-17

### Added
- Optional REINVENT Stage CSV / JSON-only mode (`load_molecules_from_json()`, optional `csv_path` in `POST /api/sessions` and the Web GUI with a **Clear** button, and optional CSV + **Clear CSV** button in `InputPathSelector` / `route_visualizer.py`), loading all unique target molecules directly from AiZynthFinder batch JSON files sorted by `top_score` descending and deduplicated by exact SMILES.
- Route-status filtering (`All statuses`, `Solved`, `Partial only`, `No route`) in the Web GUI and `GET /api/sessions/{session_id}/molecules` for both CSV and JSON-only modes, plus per-batch JSON file filtering (`source_file`), natural filename sorting, and `source_file_hint` lookup in `AiZynthOutputIndex.find()`.
- Vector SVG synthesis route rendering (`render_route_svg()`), notebook export (`LiveRouteExplorer.save_current_route_svg()`), FastAPI endpoint (`GET /api/sessions/{session_id}/route/svg` with `?download=true`), and a **Download SVG** button in the Web GUI.
- Standalone **Pop Out ↗** synthesis route window (`GET /sessions/{session_id}/route/popout`, `route_popout.html`, `popout.js`) displaying the vector SVG diagram with zoom controls (`−`, `+`, `Fit`, `Ctrl`/`Cmd`+wheel), route switching, PNG/SVG downloads, and a collapsible route-details drawer.

### Changed
- Web GUI molecule cards, sort dropdown, search bar, and `select_mols2grid_columns()` adapt dynamically between REINVENT CSV mode and JSON-only mode (`State Score`, `Steps`, `Stock`, `File`), and `Top N` is automatically disabled and ignored when no CSV is provided.
- JSON-only sessions reuse the initial `collect_global_statistics()` scan for background statistics computation, and static asset cache busting (`_static_asset_version()`) now includes `popout.js`.

## [0.2.0] - 2026-12-14

### Added
- Hoverable `?` column help popovers for all headers in the Web GUI **Reaction Steps** tab (`step`, `depth`, `classification`, `policy_name`, `policy_probability`, `policy_probability_rank`, `library_occurence`, `template_code`, `template`, `product_smiles`, and `reactants_smiles`) using a viewport-clamped floating tooltip that avoids clipping inside scrollable tables.
- Route diagram reaction-node annotations in `render_route_image()` displaying 2-decimal `policy_probability` (`p=..`) and `library_occurence` (`n=..`) directly next to each black filled disconnection circle, with dynamic horizontal spacing and an updated Web GUI diagram legend.

## [0.1.0] - 2026-12-13

### Added
- Shared `azf_route_viz` Python package (`core.py`, `notebook.py`, `service.py`, `api.py`, `version.py`) with backward-compatible `azf_route_utils.py` facade and dynamic PEP 621 versioning (`pyproject.toml`).
- Jupytext `py:light` notebook (`route_visualizer.py`) with `ipyfilechooser` path selectors, REINVENT stage CSV filtering/deduplication, and live `mols2grid` tick-box synthesis route visualization.
- Multi-file AiZynthFinder batch JSON index (`output-*.json.gz` / `.json`) with `step`-based fast-path lookup, RDKit canonical-SMILES fallback, automatic surfacing of `PARTIALLY SOLVED` routes with orange non-stock leaves, and full per-route scores, precursor stock catalog, reaction step, target summary, stored routes, and JSON schema tables.
- Run-wide batch statistics tables and thread-safe Matplotlib dashboards covering global route resolution, step/score/iteration distributions, overall and per-batch (per JSON file) molecule route resolution, and stock catalog contributions with single-vendor full-route coverage highlighting.
- FastAPI web service and `azf-route-viz` CLI featuring browser-style workspace and detail tabs, a clip-free server-side file/directory picker modal, split-pane `Route Explorer` with `Wide View` toggle, color-coded Top Molecules card frames (green/orange/red for solved/partial/no-route), diagram-first Synthesis Route viewer, eagerly computed statistics dashboards, static asset cache busting (`?v=<hash>` + `Cache-Control: no-store`), and version display in the GUI header and `/api/health`.
- Unit, service, and integration test suite (`tests/test_azf_route_utils.py`, `tests/test_fastapi_service.py`), Apache-2.0 `LICENSE`, `README.md`, and workspace `release` skill.

[unreleased]: https://github.com/halx/azf_route_viz/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/halx/azf_route_viz/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/halx/azf_route_viz/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/halx/azf_route_viz/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/halx/azf_route_viz/releases/tag/v0.1.0

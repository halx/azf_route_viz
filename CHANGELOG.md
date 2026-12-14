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

[unreleased]: https://github.com/halx/azf_route_viz/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/halx/azf_route_viz/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/halx/azf_route_viz/releases/tag/v0.1.0

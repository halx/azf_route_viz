# AiZynthFinder Route Visualizer (`azf_route_viz`)

Interactive Jupyter notebook (in [Jupytext](https://jupytext.readthedocs.io/) `py:light` format) and Python helper library for inspecting top-scoring [REINVENT](https://github.com/MolecularAI/REINVENT4) molecules and visualizing their [AiZynthFinder](https://molecularai.github.io/aizynthfinder/) retrosynthesis routes and metadata across per-batch JSON outputs.

## Features

- **REINVENT CSV Filtering**: Loads a REINVENT stage CSV (e.g. `stage1_1.csv`), excludes invalid molecules (`SMILES_state == 0`), sorts by `Score` descending, deduplicates by `SMILES` keeping the highest-scoring row, and selects the top `N`.
- **Live `mols2grid` Selection**: Displays top-scoring molecules in an interactive `mols2grid` grid. Ticking or unticking checkboxes updates the synthesis route viewer **live** via `mols2grid`'s `MolGridWidget` (`anywidget`) and keeps Python state synced on `explorer` (`explorer.selected_smiles`, `explorer.selection`, `explorer.lookup_result`, `explorer.route_idx`).
- **Multi-File Batch JSON Lookup**: Searches per-batch AiZynthFinder outputs (`output-*.json.gz` or `.json`, pandas `orient="table"` format) using a fast path (`output-{step}.json.gz` when CSV `step` is known) with a lazily cached full-directory index and RDKit canonical-SMILES fallback.
- **Route & Metadata Visualization**: Renders synthesis trees via `aizynthfinder.reactiontree.ReactionTree.to_image()` alongside:
  - Target-level search metrics (`is_solved`, `top_score`, search/solution timing, MCTS node/route counts, policy counts, profiling)
  - Comparison table of all stored routes (`state score`, `stock availability`, step/precursor counts, solved status) with an interactive route dropdown
  - Precursor starting materials joined with `stock_info` catalogs (e.g. `Enamine_BB`, `Wuxi`, `zinc`)
  - Per-step reaction template metadata (`classification`, `policy_name`, `policy_probability`, rank, `library_occurence`, template SMARTS)
- **Clean Separation**: All reusable code lives in `azf_route_utils.py`, keeping `route_visualizer.py` concise and readable in Jupytext `py:light` format.

## Repository Layout

```text
azf_route_viz/
├── route_visualizer.py          # Jupytext py:light Jupyter notebook
├── azf_route_utils.py           # Helper module (CSV loading, JSON lookup, metadata, rendering)
├── tests/
│   └── test_azf_route_utils.py  # Unit and integration tests
├── pyproject.toml               # Package metadata, dependencies, and pytest config
├── AGENTS.md                    # Project goals, JSON schema notes, and conventions
└── README.md
```

## Installation

Clone the repository and install the package and its dependencies from `pyproject.toml` into your active Python/conda environment (Python >= 3.10):

```bash
git clone git@github.com:halx/azf_route_viz.git
cd azf_route_viz
pip install -e .
```

To include test dependencies (`pytest`):

```bash
pip install -e ".[dev]"
```

If you already have an existing AiZynthFinder conda environment (such as `cazp`), install in editable mode without upgrading existing packages if desired:

```bash
pip install --no-deps -e .
```

## Usage

1. Activate your environment (e.g. `conda activate cazp`) in the repository root.
2. Open `route_visualizer.py` directly in JupyterLab / Jupyter Notebook (Jupytext opens `py:light` scripts natively as notebooks), or convert it on demand:
   ```bash
   jupytext --to ipynb route_visualizer.py
   ```
3. In **Section 1 (Select Input Files & Display Options)**, use the interactive `ipyfilechooser` widgets to select:
   - Your REINVENT stage CSV file (`*.csv`)
   - The directory containing AiZynthFinder batch JSON outputs (`output-*.json.gz` or `*.json`; auto-detected if a sibling `reinvent-aizynthfinder-outputs/` folder exists next to the CSV)
   - Optionally adjust `TOP_N` (default `50`)
4. Run Sections 2–3 and tick any molecule checkbox in the `mols2grid` widget — the interactive route selector and retrosynthesis tree diagram refresh automatically right below the grid, followed by precursor availability, reaction metadata, target summary, and stored routes.
5. In downstream cells, you can inspect or export the active selection programmatically:
   ```python
   explorer.selected_smiles
   explorer.lookup_result
   explorer.save_current_route_image("selected_route.png")
   ```
   Or override the grid selection with any arbitrary SMILES using `MANUAL_SMILES`.

## Running Tests

```bash
pytest -v tests/test_azf_route_utils.py
```

To verify end-to-end Jupytext conversion and headless notebook execution:

```bash
PYTHONPATH=. jupytext --to ipynb --execute --output /tmp/route_visualizer_test.ipynb route_visualizer.py
```

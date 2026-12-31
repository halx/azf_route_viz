"""Unit and integration tests for azf_route_utils and route_visualizer.py."""

from __future__ import annotations

import ast
import gzip
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import jupytext
import pandas as pd
import pytest
from PIL import Image, ImageChops

from azf_route_viz.core import _format_reaction_annotation_lines
from azf_route_utils import (
    AiZynthOutputIndex,
    CAZP_ANNOTATION_COLUMNS,
    InputPathSelector,
    LiveRouteExplorer,
    annotate_csv_file,
    annotate_smiles_dataframe,
    canonicalize_smiles,
    classify_route_status,
    classify_target_status,
    collect_global_statistics,
    extract_precursors_table,
    extract_reactions_table,
    extract_route_scores,
    extract_route_scores_table,
    extract_route_stock_usage,
    extract_target_annotations,
    inspect_json_schema,
    load_molecules_from_json,
    load_top_molecules,
    plot_global_statistics,
    plot_resolution_statistics,
    plot_stock_statistics,
    render_route_image,
    render_route_svg,
    resolve_selected_smiles,
    select_default_route_idx,
    select_mols2grid_columns,
    summarize_batch_statistics,
    summarize_global_statistics,
    summarize_routes,
    summarize_stock_statistics,
    summarize_target_record,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "route_visualizer.py"

SAMPLE_CSV = Path(
    "/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/stage1_1.csv"
)
SAMPLE_AZF_DIR = Path(
    "/home/halx/projects/AstraTX/covalent/Z32386228/R1/run13/reinvent-aizynthfinder-outputs"
)


def _sample_schema() -> dict:
    return {
        "fields": [
            {"name": "index", "type": "integer"},
            {"name": "target", "type": "string"},
            {"name": "is_solved", "type": "boolean"},
            {"name": "top_score", "type": "number"},
            {"name": "trees", "type": "string"},
        ],
        "primaryKey": ["index"],
        "pandas_version": "1.4.0",
    }


def _sample_solved_tree() -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": "CC(=O)Nc1ccccc1",
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.994,
            "number of reactions": 1,
            "number of pre-cursors": 2,
            "number of pre-cursors in stock": 2,
            "reaction class membership": 1.0,
            "stock availability": 0.85,
        },
        "metadata": {"created_at_iteration": 5, "is_solved": True},
        "children": [
            {
                "type": "reaction",
                "hide": False,
                "smiles": "CC(=O)Nc1ccccc1>>CC(=O)Cl.Nc1ccccc1",
                "is_reaction": True,
                "metadata": {
                    "classification": "2.1.1 Acylation",
                    "policy_name": "uspto",
                    "policy_probability": 0.42,
                    "policy_probability_rank": 1,
                    "library_occurence": 1200,
                    "template_code": 123,
                    "template": "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3]",
                    "mapped_reaction_smiles": "[CH3:1][C:2](=[O:3])[NH:4][c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1>>[CH3:1][C:2](=[O:3])Cl.[NH2:4][c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1",
                },
                "children": [
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "CC(=O)Cl",
                        "is_chemical": True,
                        "in_stock": True,
                    },
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "Nc1ccccc1",
                        "is_chemical": True,
                        "in_stock": True,
                    },
                ],
            }
        ],
    }


def _sample_partial_tree() -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": "CC(=O)Nc1ccc(Br)cc1",
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.5226,
            "number of reactions": 1,
            "number of pre-cursors": 2,
            "number of pre-cursors in stock": 1,
            "reaction class membership": 1.0,
            "stock availability": 0.14,
        },
        "metadata": {"created_at_iteration": 12, "is_solved": False},
        "children": [
            {
                "type": "reaction",
                "hide": False,
                "smiles": "CC(=O)Nc1ccc(Br)cc1>>CC(=O)Cl.Nc1ccc(Br)cc1",
                "is_reaction": True,
                "metadata": {
                    "classification": "2.1.1 Acylation",
                    "policy_name": "uspto",
                    "policy_probability": 0.35,
                    "policy_probability_rank": 1,
                    "library_occurence": 800,
                    "template_code": 123,
                    "template": "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3]",
                },
                "children": [
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "CC(=O)Cl",
                        "is_chemical": True,
                        "in_stock": True,
                    },
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "Nc1ccc(Br)cc1",
                        "is_chemical": True,
                        "in_stock": False,
                    },
                ],
            }
        ],
    }


def _sample_unsolved_tree() -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": "CCO",
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.0491,
            "number of reactions": 0,
            "number of pre-cursors": 1,
            "number of pre-cursors in stock": 0,
            "reaction class membership": 1.0,
            "stock availability": 0.2,
        },
        "metadata": {"created_at_iteration": 0, "is_solved": False},
    }


def _write_azf_json(path: Path, records: list[dict], gzipped: bool = True) -> None:
    payload = {"schema": _sample_schema(), "data": records}
    if gzipped:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
    else:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_load_top_molecules_filters_invalid_and_deduplicates(tmp_path: Path) -> None:
    csv_file = tmp_path / "stage1.csv"
    df = pd.DataFrame(
        [
            {"SMILES": "INVALID_HIGH", "Score": 0.99, "SMILES_state": 0, "step": 1},
            {"SMILES": "CCO", "Score": 0.50, "SMILES_state": 1, "step": 1},
            {"SMILES": "CCO", "Score": 0.85, "SMILES_state": 1, "step": 5},
            {"SMILES": "CCO", "Score": 0.00, "SMILES_state": 2, "step": 5},
            {"SMILES": "CCC", "Score": 0.70, "SMILES_state": 1, "step": 2},
            {"SMILES": "   ", "Score": 0.95, "SMILES_state": 1, "step": 3},
            {"SMILES": "CCCC", "Score": 0.60, "SMILES_state": 1, "step": 4},
        ]
    )
    df.to_csv(csv_file, index=False)

    top2 = load_top_molecules(csv_file, top_n=2)
    assert list(top2["Rank"]) == [1, 2]
    assert list(top2["SMILES"]) == ["CCO", "CCC"]
    assert list(top2["Score"]) == [0.85, 0.70]
    assert list(top2["step"]) == [5, 2]


def test_load_top_molecules_validation_errors(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad.csv"
    pd.DataFrame([{"foo": 1}]).to_csv(csv_file, index=False)

    with pytest.raises(ValueError):
        load_top_molecules(csv_file, top_n=0)

    with pytest.raises(KeyError):
        load_top_molecules(csv_file, top_n=5)


def test_select_mols2grid_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "Rank": 1,
                "SMILES": "CCO",
                "Score": 0.8,
                "CAZP": 0.5,
                "CAZP (raw)": 0.5,
                "step": 10,
                "logP (<=5) (raw)": 2.1,
            }
        ]
    )
    subset, tooltip = select_mols2grid_columns(df)
    assert subset == ["img", "Rank", "Score", "CAZP (raw)", "step"]
    assert "SMILES" in tooltip
    assert "logP (<=5) (raw)" in tooltip


def test_index_lookup_fast_path_scan_and_canonical_fallback(tmp_path: Path) -> None:
    rec_solved = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "number_of_routes": 3,
        "number_of_solved_routes": 2,
        "search_time": 1.23,
        "first_solution_time": 0.45,
        "first_solution_iteration": 5,
        "number_of_nodes": 40,
        "max_transforms": 2,
        "max_children": 5,
        "precursors_availability": "Enamine_BB;zinc",
        "policy_used_counts": {"uspto": 39},
        "profiling": {"iterations": 100},
        "stock_info": {
            "CC(=O)Cl": ["Enamine_BB", "zinc"],
            "Nc1ccccc1": ["zinc"],
        },
        "trees": [_sample_solved_tree()],
    }
    rec_unsolved = {
        "index": 0,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CCO": []},
        "trees": [_sample_unsolved_tree()],
    }

    _write_azf_json(tmp_path / "output-1.json.gz", [rec_solved], gzipped=True)
    _write_azf_json(tmp_path / "output-2.json", [rec_unsolved], gzipped=False)

    idx = AiZynthOutputIndex(tmp_path)
    assert len(idx.files) == 2

    # Fast-path lookup with step hint (does not need to scan other files)
    res_fast = idx.find("CC(=O)Nc1ccccc1", step_hint=1)
    assert res_fast is not None
    assert res_fast.match_type == "exact"
    assert res_fast.source_file.name == "output-1.json.gz"
    assert res_fast.is_solved is True

    # Full scan lookup without step hint on plain .json
    res_scan = idx.find("CCO")
    assert res_scan is not None
    assert res_scan.source_file.name == "output-2.json"
    assert res_scan.is_solved is False

    # Canonical SMILES fallback: non-canonical ethanol "OCC" -> matches "CCO"
    assert canonicalize_smiles("OCC") == "CCO"
    res_canon = idx.find("OCC")
    assert res_canon is not None
    assert res_canon.match_type == "canonical"
    assert res_canon.matched_target == "CCO"

    # Missing target
    assert idx.find("c1ccccc1O") is None

    # Schema inspection
    schema_df = inspect_json_schema(tmp_path / "output-1.json.gz")
    assert "target" in set(schema_df["name"])


def test_metadata_extractors_and_rendering(tmp_path: Path) -> None:
    rec = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "number_of_routes": 3,
        "number_of_solved_routes": 2,
        "search_time": 1.23,
        "first_solution_time": 0.45,
        "first_solution_iteration": 5,
        "number_of_nodes": 40,
        "max_transforms": 2,
        "max_children": 5,
        "precursors_availability": "Enamine_BB;zinc",
        "policy_used_counts": {"uspto": 39},
        "profiling": {"iterations": 100},
        "stock_info": {
            "CC(=O)Cl": ["Enamine_BB", "zinc"],
            "Nc1ccccc1": ["zinc"],
        },
        "trees": [_sample_solved_tree(), _sample_unsolved_tree()],
    }
    _write_azf_json(tmp_path / "output-1.json.gz", [rec], gzipped=True)
    idx = AiZynthOutputIndex(tmp_path)
    res = idx.find("CC(=O)Nc1ccccc1", step_hint=1)
    assert res is not None

    csv_row = pd.Series({"Rank": 1, "Score": 0.88, "CAZP (raw)": 0.51, "step": 1})
    summary_df = summarize_target_record(res, csv_row=csv_row)
    summary_dict = dict(zip(summary_df["Field"], summary_df["Value"]))
    assert summary_dict["Solved"] is True
    assert summary_dict["REINVENT Rank"] == 1
    assert summary_dict["Routes (Solved / Total / Stored)"] == "2 / 3 / 2"

    routes_df = summarize_routes(res.record)
    assert len(routes_df) == 2
    assert list(routes_df["is_solved"]) == [True, False]
    assert routes_df.loc[0, "stock_availability"] == pytest.approx(0.85)

    prec_df = extract_precursors_table(res.trees[0], stock_info=res.record["stock_info"])
    assert set(prec_df["smiles"]) == {"CC(=O)Cl", "Nc1ccccc1"}
    assert prec_df["in_stock"].all()
    assert "Enamine_BB, zinc" in set(prec_df["stock_catalogs"])

    rxn_df = extract_reactions_table(res.trees[0])
    assert len(rxn_df) == 1
    assert rxn_df.loc[0, "classification"] == "2.1.1 Acylation"
    assert rxn_df.loc[0, "policy_name"] == "uspto"
    assert rxn_df.loc[0, "library_occurence"] == 1200

    # Unsolved 0-step tree
    assert extract_reactions_table(res.trees[1]).empty

    # Image rendering
    img = render_route_image(res.trees[0])
    assert isinstance(img, Image.Image)
    assert img.width > 0 and img.height > 0


def test_reaction_diagram_annotation_formatting_and_rendering() -> None:
    assert _format_reaction_annotation_lines(
        {"policy_probability": 0.700600028, "library_occurence": 15277}
    ) == ("p=0.70", "n=15277")
    assert _format_reaction_annotation_lines(
        {"policy_probability": 0.0647, "library_occurence": 43.0}
    ) == ("p=0.06", "n=43")
    assert _format_reaction_annotation_lines(
        {"policy_probability": None, "library_occurence": None}
    ) == (None, None)
    assert _format_reaction_annotation_lines(
        {"policy_probability": float("nan"), "library_occurence": True}
    ) == (None, None)
    assert _format_reaction_annotation_lines(
        {"policy_probability": False, "library_occurence": "  "}
    ) == (None, None)
    assert _format_reaction_annotation_lines(None) == (None, None)

    solved = _sample_solved_tree()
    solved["children"][0]["metadata"]["policy_probability"] = 0.700600028
    solved["children"][0]["metadata"]["library_occurence"] = 15277

    img_plain = render_route_image(solved, annotate_reactions=False)
    img_annot = render_route_image(solved, annotate_reactions=True)
    assert isinstance(img_plain, Image.Image)
    assert isinstance(img_annot, Image.Image)
    assert img_annot.width > img_plain.width

    solved_no_meta = _sample_solved_tree()
    solved_no_meta["children"][0]["metadata"] = {}
    img_no_meta_plain = render_route_image(solved_no_meta, annotate_reactions=False)
    img_no_meta_annot = render_route_image(solved_no_meta, annotate_reactions=True)
    assert img_no_meta_annot.size == img_no_meta_plain.size
    assert ImageChops.difference(img_no_meta_plain, img_no_meta_annot).getbbox() is None


def test_extract_route_scores_all_fields() -> None:
    solved = _sample_solved_tree()
    solved["scores"]["average template occurrence"] = 42.5
    solved["scores"]["custom nested"] = {"a": 1, "b": 2}
    unsolved = _sample_unsolved_tree()

    s0 = extract_route_scores(solved)
    assert s0["state score"] == pytest.approx(0.994)
    assert s0["stock availability"] == pytest.approx(0.85)
    assert s0["reaction class membership"] == pytest.approx(1.0)
    assert s0["average template occurrence"] == pytest.approx(42.5)
    assert s0["custom nested"] == {"a": 1, "b": 2}

    df0 = extract_route_scores_table(solved)
    assert list(df0.columns) == ["Score", "Value"]
    by_name = dict(zip(df0["Score"], df0["Value"]))
    assert by_name["average template occurrence"] == pytest.approx(42.5)
    assert by_name["custom nested"] == "a: 1, b: 2"

    # Distinct per-route scores across trees
    s1 = extract_route_scores(unsolved)
    assert s1["state score"] == pytest.approx(0.0491)
    assert "average template occurrence" not in s1

    # Missing / empty scores
    assert extract_route_scores({}) == {}
    empty_df = extract_route_scores_table({})
    assert list(empty_df.columns) == ["Score", "Value"]
    assert empty_df.empty


def test_resolve_selected_smiles() -> None:
    df = pd.DataFrame(
        [
            {"Rank": 1, "SMILES": "CCO", "Score": 0.9, "step": 1},
            {"Rank": 2, "SMILES": "CCC", "Score": 0.8, "step": 2},
        ]
    )
    smi, row, src = resolve_selected_smiles(df, manual_smiles="CCC")
    assert smi == "CCC"
    assert row is not None and row["Rank"] == 2
    assert src == "manual_smiles"

    smi_def, row_def, src_def = resolve_selected_smiles(
        df, manual_smiles=None, grid_name="nonexistent_grid_for_test"
    )
    assert smi_def == "CCO"
    assert row_def is not None and row_def["Rank"] == 1
    assert "default" in src_def


def test_live_route_explorer_selection_updates(tmp_path: Path) -> None:
    rec_solved = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccccc1": ["zinc"]},
        "trees": [_sample_solved_tree()],
    }
    rec_unsolved = {
        "index": 0,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CCO": []},
        "trees": [_sample_unsolved_tree()],
    }
    _write_azf_json(tmp_path / "output-1.json.gz", [rec_solved], gzipped=True)
    _write_azf_json(tmp_path / "output-2.json.gz", [rec_unsolved], gzipped=True)

    df = pd.DataFrame(
        [
            {"Rank": 1, "SMILES": "CC(=O)Nc1ccccc1", "Score": 0.9, "step": 1},
            {"Rank": 2, "SMILES": "CCO", "Score": 0.5, "step": 2},
        ]
    )
    idx = AiZynthOutputIndex(tmp_path)
    explorer = LiveRouteExplorer(df, idx, grid_name="test_live_explorer")
    explorer.display(show_initial=True)

    # Default initial selection is Rank 1
    assert explorer.selected_smiles == "CC(=O)Nc1ccccc1"
    assert explorer.lookup_result is not None
    assert explorer.lookup_result.is_solved is True

    # Simulate ticking checkbox for row 1 ("CCO") -> live updates immediately
    explorer.grid.widget.selection = '{1: "CCO"}'
    assert explorer.selected_smiles == "CCO"
    assert explorer.selection == {1: "CCO"}
    assert explorer.lookup_result is not None
    assert explorer.lookup_result.source_file.name == "output-2.json.gz"
    assert explorer.lookup_result.is_solved is False

    # Simulate ticking row 0 while row 1 stays ticked -> switches to newly ticked row 0
    explorer.grid.widget.selection = '{1: "CCO", 0: "CC(=O)Nc1ccccc1"}'
    assert explorer.selected_smiles == "CC(=O)Nc1ccccc1"
    assert explorer.lookup_result is not None
    assert explorer.lookup_result.is_solved is True
    assert explorer.current_tree is not None

    # Save current route image and SVG work on the active selection
    out_png = tmp_path / "live_route.png"
    explorer.save_current_route_image(out_png)
    assert out_png.is_file() and out_png.stat().st_size > 0
    out_svg = tmp_path / "live_route.svg"
    explorer.save_current_route_svg(out_svg)
    assert out_svg.is_file() and "<svg" in out_svg.read_text(encoding="utf-8")

    # Simulate unticking row 0 while row 1 remains -> falls back to remaining ticked row 1
    explorer.grid.widget.selection = '{1: "CCO"}'
    assert explorer.selected_smiles == "CCO"

    # Simulate unticking all checkboxes -> clears active state cleanly
    explorer.grid.widget.selection = "{}"
    assert explorer.selected_smiles is None
    assert explorer.lookup_result is None
    assert explorer.current_tree is None


def test_input_path_selector_widgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZF_CSV_PATH", raising=False)
    monkeypatch.delenv("AZF_OUTPUT_DIR", raising=False)

    # Empty initial selector
    empty_sel = InputPathSelector(start_dir=tmp_path)
    assert empty_sel.csv_path is None
    assert empty_sel.azf_output_dir is None
    assert empty_sel.is_ready is False
    with pytest.raises(ValueError):
        empty_sel.require_paths()

    # Run directory with CSV and sibling reinvent-aizynthfinder-outputs
    run_dir = tmp_path / "run1"
    azf_dir = run_dir / "reinvent-aizynthfinder-outputs"
    azf_dir.mkdir(parents=True)
    csv_file = run_dir / "stage1_1.csv"
    pd.DataFrame([{"SMILES": "CCO", "Score": 0.9, "SMILES_state": 1, "step": 1}]).to_csv(
        csv_file, index=False
    )
    _write_azf_json(azf_dir / "output-1.json.gz", [], gzipped=True)

    sel = InputPathSelector(initial_csv=csv_file)
    assert sel.is_ready is True
    assert sel.csv_path == csv_file
    assert sel.azf_output_dir == azf_dir
    assert sel.require_paths() == (csv_file, azf_dir)
    assert "1 JSON file(s) found" in sel.status.value

    # Callback auto-detects sibling output dir when choosing a CSV from scratch
    sel2 = InputPathSelector(start_dir=run_dir)
    sel2.csv_chooser.reset(path=str(run_dir), filename="stage1_1.csv")
    sel2.csv_chooser._show_dialog()
    sel2.csv_chooser._on_select_click(None)
    assert sel2.csv_path == csv_file
    assert sel2.azf_output_dir == azf_dir
    assert sel2.is_ready is True

    # Clearing CSV transitions cleanly to JSON-only mode
    sel2._on_clear_csv_click()
    assert sel2.csv_path is None
    assert sel2.is_ready is True
    assert sel2.require_paths() == (None, azf_dir)
    assert "optional" in sel2.status.value.lower()

    # JSON-only initialization via AZF_OUTPUT_DIR env var without AZF_CSV_PATH
    monkeypatch.setenv("AZF_OUTPUT_DIR", str(azf_dir))
    sel_env = InputPathSelector()
    assert sel_env.csv_path is None
    assert sel_env.azf_output_dir == azf_dir
    assert sel_env.is_ready is True
    assert sel_env.require_paths() == (None, azf_dir)


def test_partial_route_classification_and_default_selection(tmp_path: Path) -> None:
    solved = _sample_solved_tree()
    partial = _sample_partial_tree()
    unsolved_root = _sample_unsolved_tree()

    assert classify_route_status(solved) == "solved"
    assert classify_route_status(partial) == "partially solved"
    assert classify_route_status(unsolved_root) == "unsolved (0 steps)"

    assert classify_target_status({"is_solved": True, "trees": [unsolved_root]}) == "solved"
    assert classify_target_status({"is_solved": False, "trees": [unsolved_root, solved]}) == "solved"
    assert (
        classify_target_status({"is_solved": False, "trees": [unsolved_root, partial]})
        == "partially solved"
    )
    assert classify_target_status({"is_solved": False, "trees": [unsolved_root]}) == "unsolved"
    assert classify_target_status({"is_solved": False, "trees": []}) == "unsolved"

    # When tree 0 is 0-step root and tree 1 is a partial route, default selects tree 1
    assert select_default_route_idx([unsolved_root, partial]) == 1
    assert select_default_route_idx([solved, partial]) == 0
    assert select_default_route_idx([unsolved_root]) == 0

    # Verify LiveRouteExplorer auto-selects the partial route and renders it with orange non-stock leaf
    rec_partial = {
        "index": 0,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccc(Br)cc1": []},
        "trees": [unsolved_root, partial],
    }
    _write_azf_json(tmp_path / "output-1.json.gz", [rec_partial], gzipped=True)

    df = pd.DataFrame(
        [{"Rank": 1, "SMILES": "CC(=O)Nc1ccc(Br)cc1", "Score": 0.75, "step": 1}]
    )
    idx = AiZynthOutputIndex(tmp_path)
    explorer = LiveRouteExplorer(df, idx, grid_name="test_partial_explorer")
    explorer.display(show_initial=True)

    assert explorer.route_idx == 1
    assert explorer.current_tree is not None
    assert classify_route_status(explorer.current_tree) == "partially solved"

    summary_df = summarize_target_record(explorer.lookup_result)
    summary_dict = dict(zip(summary_df["Field"], summary_df["Value"]))
    assert "partially solved" in str(summary_dict["Route Status"])

    routes_df = summarize_routes(rec_partial)
    assert list(routes_df["status"]) == ["unsolved (0 steps)", "partially solved"]

    prec_df = extract_precursors_table(partial, stock_info=rec_partial["stock_info"])
    assert set(prec_df["in_stock"]) == {True, False}

    img = render_route_image(partial, in_stock_colors={True: "green", False: "orange"})
    assert isinstance(img, Image.Image)
    assert img.width > 0 and img.height > 0


def test_global_statistics_collection_summary_and_plotting(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    rec_solved = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "number_of_routes": 2,
        "number_of_solved_routes": 1,
        "first_solution_iteration": 7,
        "search_time": 1.5,
        "first_solution_time": 0.4,
        "profiling": {"iterations": 100},
        "trees": [_sample_solved_tree()],
    }
    rec_partial = {
        "index": 1,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "number_of_routes": 2,
        "number_of_solved_routes": 0,
        "first_solution_iteration": 0,
        "search_time": 1.1,
        "first_solution_time": 0.0,
        "profiling": {"iterations": 100},
        "trees": [_sample_unsolved_tree(), _sample_partial_tree()],
    }
    rec_unsolved = {
        "index": 0,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "number_of_routes": 1,
        "number_of_solved_routes": 0,
        "first_solution_iteration": 0,
        "search_time": 0.8,
        "first_solution_time": 0.0,
        "profiling": {"iterations": 100},
        "trees": [_sample_unsolved_tree()],
    }
    _write_azf_json(tmp_path / "output-1.json.gz", [rec_solved, rec_partial], gzipped=True)
    _write_azf_json(tmp_path / "output-2.json", [rec_unsolved], gzipped=False)

    stats_df = collect_global_statistics(tmp_path)
    assert len(stats_df) == 3
    assert set(stats_df["status"]) == {"solved", "partially solved", "unsolved"}
    # Partial record with 0-step tree[0] and 1-step tree[1] reports n_steps == 1
    partial_row = stats_df[stats_df["status"] == "partially solved"].iloc[0]
    assert partial_row["n_steps"] == 1

    status_df, numeric_df = summarize_global_statistics(stats_df)
    assert len(status_df) == 4  # 3 statuses + Total / All
    assert int(status_df.loc[status_df["Status"] == "Total / All", "Targets"].iloc[0]) == 3
    assert int(status_df.loc[status_df["Status"] == "Fully solved", "Targets"].iloc[0]) == 1
    assert int(status_df.loc[status_df["Status"] == "Partially solved", "Targets"].iloc[0]) == 1
    assert int(status_df.loc[status_df["Status"] == "Unsolved (0 steps)", "Targets"].iloc[0]) == 1
    assert "Needed iterations to 1st solution (solved)" in set(numeric_df["Metric"])

    fig = plot_global_statistics(stats_df)
    assert len(fig.axes) == 4
    out_png = tmp_path / "global_stats.png"
    fig.savefig(out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 0

    # Edge case: 0 solved targets still plots cleanly
    fig_unsolved = plot_global_statistics(stats_df[stats_df["status"] != "solved"])
    assert len(fig_unsolved.axes) == 4
    plt.close(fig_unsolved)


def test_stock_statistics_collection_summary_and_plotting(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    solved_tree = _sample_solved_tree()
    partial_tree = _sample_partial_tree()
    unsolved_tree = _sample_unsolved_tree()

    # Direct extraction checks
    usage_single = extract_route_stock_usage(
        solved_tree,
        stock_info={"CC(=O)Cl": ["Enamine_BB", "zinc"], "Nc1ccccc1": ["zinc"]},
    )
    assert usage_single["contributing"] == ("Enamine_BB", "zinc")
    assert usage_single["all_building_blocks"] == ("zinc",)
    assert usage_single["all_in_stock_building_blocks"] == ("zinc",)

    usage_multi = extract_route_stock_usage(
        solved_tree,
        stock_info={"CC(=O)Cl": ["Enamine_BB"], "Nc1ccccc1": ["Wuxi"]},
    )
    assert usage_multi["contributing"] == ("Enamine_BB", "Wuxi")
    assert usage_multi["all_building_blocks"] == ()

    usage_partial = extract_route_stock_usage(
        partial_tree,
        stock_info={"CC(=O)Cl": ["Enamine_BB", "zinc"], "Nc1ccc(Br)cc1": []},
    )
    assert usage_partial["contributing"] == ("Enamine_BB", "zinc")
    assert usage_partial["all_building_blocks"] == ()
    assert usage_partial["all_in_stock_building_blocks"] == ("Enamine_BB", "zinc")

    # Build multi-file dataset covering single-vendor, dual-full, multi-vendor, partial, and unsolved
    rec_solved_zinc_only = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "first_solution_iteration": 5,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB", "zinc"], "Nc1ccccc1": ["zinc"]},
        "trees": [solved_tree],
    }
    rec_solved_both = {
        "index": 1,
        "target": "CC(=O)Nc1ccccc1_both",
        "is_solved": True,
        "top_score": 0.990,
        "number_of_steps": 1,
        "first_solution_iteration": 4,
        "stock_info": {
            "CC(=O)Cl": ["Enamine_BB", "zinc"],
            "Nc1ccccc1": ["Enamine_BB", "zinc"],
        },
        "trees": [solved_tree],
    }
    rec_solved_multi = {
        "index": 2,
        "target": "CC(=O)Nc1ccccc1_multi",
        "is_solved": True,
        "top_score": 0.985,
        "number_of_steps": 1,
        "first_solution_iteration": 9,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccccc1": ["Wuxi"]},
        "trees": [solved_tree],
    }
    rec_partial_with_stock = {
        "index": 0,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.5226,
        "number_of_steps": 0,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB", "zinc"], "Nc1ccc(Br)cc1": []},
        "trees": [unsolved_tree, partial_tree],
    }
    rec_partial_no_stock = {
        "index": 1,
        "target": "CC(=O)Nc1ccc(Br)cc1_nostock",
        "is_solved": False,
        "top_score": 0.0476,
        "number_of_steps": 0,
        "stock_info": {},
        "trees": [partial_tree],
    }
    rec_unsolved = {
        "index": 2,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "stock_info": {"CCO": []},
        "trees": [unsolved_tree],
    }

    _write_azf_json(
        tmp_path / "output-1.json.gz",
        [rec_solved_zinc_only, rec_solved_both, rec_solved_multi],
        gzipped=True,
    )
    _write_azf_json(
        tmp_path / "output-2.json",
        [rec_partial_with_stock, rec_partial_no_stock, rec_unsolved],
        gzipped=False,
    )

    stats_df = collect_global_statistics(tmp_path)
    assert len(stats_df) == 6
    assert int(stats_df["is_single_vendor"].sum()) == 2

    stock_usage_df, vendor_coverage_df = summarize_stock_statistics(stats_df)
    assert list(stock_usage_df["Stock"]) == ["zinc", "Enamine_BB", "Wuxi"]

    by_stock = stock_usage_df.set_index("Stock")
    # zinc: contributed to 2 solved + 1 partial = 3; All BBs in 2 solved (1 exclusive)
    assert int(by_stock.loc["zinc", "Contributed (Solved)"]) == 2
    assert int(by_stock.loc["zinc", "All BBs (Solved)"]) == 2
    assert int(by_stock.loc["zinc", "Exclusive All BBs (Solved)"]) == 1
    assert int(by_stock.loc["zinc", "Contributed (Partial)"]) == 1
    assert int(by_stock.loc["zinc", "All In-Stock BBs (Partial)"]) == 1
    assert int(by_stock.loc["zinc", "Contributed (Solved + Partial)"]) == 3

    # Enamine_BB: contributed to 3 solved + 1 partial = 4; All BBs in 1 solved (0 exclusive)
    assert int(by_stock.loc["Enamine_BB", "Contributed (Solved)"]) == 3
    assert int(by_stock.loc["Enamine_BB", "All BBs (Solved)"]) == 1
    assert int(by_stock.loc["Enamine_BB", "Exclusive All BBs (Solved)"]) == 0
    assert int(by_stock.loc["Enamine_BB", "Contributed (Partial)"]) == 1
    assert int(by_stock.loc["Enamine_BB", "Contributed (Solved + Partial)"]) == 4

    # Wuxi: contributed to 1 solved + 0 partial; All BBs in 0 solved
    assert int(by_stock.loc["Wuxi", "Contributed (Solved)"]) == 1
    assert int(by_stock.loc["Wuxi", "All BBs (Solved)"]) == 0
    assert int(by_stock.loc["Wuxi", "Contributed (Partial)"]) == 0

    # Vendor coverage breakdown
    solved_cov = vendor_coverage_df[vendor_coverage_df["Route Group"] == "Solved"]
    assert int(solved_cov.iloc[0]["Routes"]) == 2  # single vendor
    assert int(solved_cov.iloc[1]["Routes"]) == 1  # multi-vendor

    partial_cov = vendor_coverage_df[vendor_coverage_df["Route Group"] == "Partially solved"]
    assert int(partial_cov.iloc[0]["Routes"]) == 1  # single vendor covers all in-stock BBs
    assert int(partial_cov.iloc[1]["Routes"]) == 0  # multi-vendor in-stock
    assert int(partial_cov.iloc[2]["Routes"]) == 1  # no in-stock BBs

    # Plotting (full dataset, partial-only edge case, unsolved-only edge case)
    fig = plot_stock_statistics(stats_df)
    assert len(fig.axes) == 2
    out_png = tmp_path / "stock_stats.png"
    fig.savefig(out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 0

    fig_partial_only = plot_stock_statistics(stats_df[stats_df["status"] != "solved"])
    assert len(fig_partial_only.axes) == 2
    plt.close(fig_partial_only)

    unsolved_only = stats_df[stats_df["status"] == "unsolved"]
    empty_usage, empty_cov = summarize_stock_statistics(unsolved_only)
    assert empty_usage.empty and empty_cov.empty
    fig_empty = plot_stock_statistics(unsolved_only)
    assert len(fig_empty.axes) == 2
    plt.close(fig_empty)


def test_batch_resolution_statistics_summary_and_plotting(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    rec_solved = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "trees": [_sample_solved_tree()],
    }
    rec_partial = {
        "index": 0,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "trees": [_sample_unsolved_tree(), _sample_partial_tree()],
    }
    rec_unsolved = {
        "index": 1,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "trees": [_sample_unsolved_tree()],
    }

    # Include output-10.json.gz to verify natural sort ordering (1, 2, 10)
    _write_azf_json(tmp_path / "output-10.json.gz", [rec_unsolved], gzipped=True)
    _write_azf_json(tmp_path / "output-2.json", [rec_partial, rec_unsolved], gzipped=False)
    _write_azf_json(tmp_path / "output-1.json.gz", [rec_solved, rec_partial], gzipped=True)

    stats_df = collect_global_statistics(tmp_path)
    batch_df = summarize_batch_statistics(stats_df)
    assert list(batch_df["Batch File"]) == [
        "output-1.json.gz",
        "output-2.json",
        "output-10.json.gz",
    ]
    assert int(batch_df["Total Molecules"].sum()) == len(stats_df) == 5
    assert int(batch_df["Full Route"].sum()) == 1
    assert int(batch_df["Partial Route"].sum()) == 2
    assert int(batch_df["No Route"].sum()) == 2

    row1 = batch_df.iloc[0]
    assert row1["Total Molecules"] == 2
    assert row1["Full Route"] == 1
    assert row1["Full Route (%)"] == 50.0
    assert row1["Partial Route"] == 1
    assert row1["Partial Route (%)"] == 50.0
    assert row1["No Route"] == 0
    assert row1["No Route (%)"] == 0.0

    row2 = batch_df.iloc[1]
    assert row2["Total Molecules"] == 2
    assert row2["Full Route"] == 0
    assert row2["Partial Route"] == 1
    assert row2["Partial Route (%)"] == 50.0
    assert row2["No Route"] == 1
    assert row2["No Route (%)"] == 50.0

    row10 = batch_df.iloc[2]
    assert row10["Total Molecules"] == 1
    assert row10["No Route"] == 1
    assert row10["No Route (%)"] == 100.0

    fig = plot_resolution_statistics(stats_df)
    assert len(fig.axes) == 3
    out_png = tmp_path / "resolution_stats.png"
    fig.savefig(out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 0

    # Edge cases: empty DataFrame and single unsolved-only batch
    assert summarize_batch_statistics(pd.DataFrame()).empty
    fig_empty = plot_resolution_statistics(pd.DataFrame())
    assert len(fig_empty.axes) == 3
    plt.close(fig_empty)

    single_unsolved = stats_df[stats_df["source_file"] == "output-10.json.gz"]
    fig_single = plot_resolution_statistics(single_unsolved)
    assert len(fig_single.axes) == 3
    plt.close(fig_single)

    # Large batch count (> 30) exercises contiguous bar + downsampled ticks path
    many_rows = [
        {"source_file": f"output-{i}.json.gz", "status": ("solved", "partially solved", "unsolved")[i % 3]}
        for i in range(1, 61)
    ]
    many_df = pd.DataFrame(many_rows)
    many_batch_df = summarize_batch_statistics(many_df)
    assert len(many_batch_df) == 60
    fig_many = plot_resolution_statistics(many_df)
    assert len(fig_many.axes) == 3
    many_png = tmp_path / "resolution_stats_many.png"
    fig_many.savefig(many_png)
    plt.close(fig_many)
    assert many_png.is_file() and many_png.stat().st_size > 0


def test_light_script_format_and_no_helper_defs() -> None:
    nb = jupytext.read(NOTEBOOK_PATH, fmt="py:light")
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 6
    assert len(md_cells) >= 6

    tree = ast.parse(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    defined_funcs = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    assert defined_funcs == [], f"Notebook should not define helpers: {defined_funcs}"


def test_load_molecules_from_json_and_source_file_hint(tmp_path: Path) -> None:
    rec_unsolved_dup = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": False,
        "top_score": 0.05,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CC(=O)Nc1ccccc1": []},
        "trees": [_sample_unsolved_tree()],
    }
    rec_solved_dup = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccccc1": ["zinc"]},
        "trees": [_sample_solved_tree()],
    }
    rec_partial = {
        "index": 0,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.5226,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccc(Br)cc1": []},
        "trees": [_sample_unsolved_tree(), _sample_partial_tree()],
    }
    rec_tie_a = {
        "index": 1,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.5226,
        "number_of_steps": 0,
        "stock_info": {"CCO": []},
        "trees": [_sample_unsolved_tree()],
    }
    rec_blank = {
        "index": 2,
        "target": "   ",
        "is_solved": False,
        "top_score": 0.99,
        "trees": [],
    }

    _write_azf_json(tmp_path / "output-1.json.gz", [rec_unsolved_dup], gzipped=True)
    _write_azf_json(tmp_path / "output-2.json", [rec_partial, rec_tie_a, rec_blank], gzipped=False)
    _write_azf_json(tmp_path / "output-10.json.gz", [rec_solved_dup], gzipped=True)

    idx = AiZynthOutputIndex(tmp_path)
    df_all = load_molecules_from_json(idx)
    # 3 unique non-blank targets; sorted by top_score desc, tie-broken by natural file/record order
    assert list(df_all["Rank"]) == [1, 2, 3]
    assert list(df_all["SMILES"]) == [
        "CC(=O)Nc1ccccc1",
        "CC(=O)Nc1ccc(Br)cc1",
        "CCO",
    ]
    assert list(df_all["source_file"]) == [
        "output-10.json.gz",
        "output-2.json",
        "output-2.json",
    ]
    assert list(df_all["status"]) == ["solved", "partially solved", "unsolved"]
    assert list(df_all["n_steps"]) == [1, 1, 0]
    assert list(df_all["stock"]) == ["2/2", "1/2", "0/1"]

    # Pre-collected stats_df produces identical output; top_n truncation & validation work
    stats_df = collect_global_statistics(idx)
    df_from_stats = load_molecules_from_json(stats_df)
    pd.testing.assert_frame_equal(df_all, df_from_stats)
    assert len(load_molecules_from_json(stats_df, top_n=2)) == 2

    with pytest.raises(ValueError):
        load_molecules_from_json(stats_df, top_n=0)

    empty_df = load_molecules_from_json(pd.DataFrame())
    assert empty_df.empty and "SMILES" in empty_df.columns and "top_score" in empty_df.columns

    # source_file_hint resolves the highest-scoring duplicate occurrence in output-10.json.gz
    hit_hinted = idx.find("CC(=O)Nc1ccccc1", source_file_hint="output-10.json.gz")
    assert hit_hinted is not None
    assert hit_hinted.source_file.name == "output-10.json.gz"
    assert hit_hinted.is_solved is True

    # select_mols2grid_columns picks JSON-only subset & tooltips
    subset, tooltip = select_mols2grid_columns(df_all)
    assert subset == ["img", "Rank", "top_score", "n_steps", "stock", "source_file"]
    assert "SMILES" in tooltip
    assert "status" in tooltip
    assert "top_score" in tooltip

    # LiveRouteExplorer works directly on JSON-only DataFrame without REINVENT columns
    explorer = LiveRouteExplorer(df_all, idx, grid_name="test_json_only_explorer")
    explorer.display(show_initial=True)
    assert explorer.selected_smiles == "CC(=O)Nc1ccccc1"
    assert explorer.lookup_result is not None
    assert explorer.lookup_result.source_file.name == "output-10.json.gz"
    assert explorer.lookup_result.is_solved is True
    # summarize_target_record should not emit REINVENT Rank/Score when no CSV row is passed
    summary_df = summarize_target_record(explorer.lookup_result, csv_row=None)
    assert "REINVENT Rank" not in set(summary_df["Field"])
    assert "REINVENT Score" not in set(summary_df["Field"])


def test_render_route_svg_solved_partial_unsolved_and_options() -> None:
    solved = _sample_solved_tree()
    partial = _sample_partial_tree()
    unsolved = _sample_unsolved_tree()

    svg_solved = render_route_svg(solved)
    root_solved = ET.fromstring(svg_solved)
    assert root_solved.tag.endswith("svg")
    assert 'stroke="green"' in svg_solved
    assert "<circle " in svg_solved
    assert "p=0.42" in svg_solved
    assert "n=1200" in svg_solved

    svg_no_annot = render_route_svg(solved, annotate_reactions=False)
    ET.fromstring(svg_no_annot)
    assert "p=0.42" not in svg_no_annot
    assert "n=1200" not in svg_no_annot

    svg_partial = render_route_svg(partial)
    ET.fromstring(svg_partial)
    assert 'stroke="green"' in svg_partial
    assert 'stroke="orange"' in svg_partial
    assert "p=0.35" in svg_partial

    svg_unsolved = render_route_svg(unsolved)
    ET.fromstring(svg_unsolved)
    assert "<circle " not in svg_unsolved
    assert 'stroke="orange"' in svg_unsolved

    svg_rgb = render_route_svg(
        partial, in_stock_colors={True: (0, 128, 0), False: (255, 165, 0)}
    )
    ET.fromstring(svg_rgb)
    assert 'stroke="rgb(0,128,0)"' in svg_rgb
    assert 'stroke="rgb(255,165,0)"' in svg_rgb


# ---------------------------------------------------------------------------
# CSV annotation helpers (CAZP-prefixed columns)
# ---------------------------------------------------------------------------


def _sample_two_step_solved_tree() -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.985,
            "number of reactions": 2,
            "number of pre-cursors": 3,
            "number of pre-cursors in stock": 3,
            "stock availability": 1.0,
        },
        "metadata": {"created_at_iteration": 4, "is_solved": True},
        "children": [
            {
                "type": "reaction",
                "hide": False,
                "smiles": "CC(=O)Nc1ccc(O)cc1>>CC(=O)Cl.Nc1ccc(O)cc1",
                "is_reaction": True,
                "metadata": {
                    "template": "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3]",
                },
                "children": [
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "CC(=O)Cl",
                        "is_chemical": True,
                        "in_stock": True,
                    },
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "Nc1ccc(O)cc1",
                        "is_chemical": True,
                        "in_stock": False,
                        "children": [
                            {
                                "type": "reaction",
                                "hide": False,
                                "smiles": "Nc1ccc(O)cc1>>O=[N+]([O-])c1ccc(O)cc1",
                                "is_reaction": True,
                                "metadata": {
                                    "template": "[N;H2:1]-[c:2]>>[O]=[N+]([O-])-[c:2]",
                                },
                                "children": [
                                    {
                                        "type": "mol",
                                        "hide": False,
                                        "smiles": "O=[N+]([O-])c1ccc(O)cc1",
                                        "is_chemical": True,
                                        "in_stock": True,
                                    }
                                ],
                            }
                        ],
                    },
                ],
            }
        ],
    }


def _sample_cazp_partial_tree() -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": "CC(=O)Nc1ccccc1",
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.45,
            "number of reactions": 1,
            "number of pre-cursors": 2,
            "number of pre-cursors in stock": 1,
            "stock availability": 0.5,
        },
        "metadata": {"created_at_iteration": 7, "is_solved": False},
        "children": [
            {
                "type": "reaction",
                "hide": False,
                "smiles": "CC(=O)Nc1ccccc1>>CC(=O)Cl.Nc1ccccc1",
                "is_reaction": True,
                "metadata": {
                    "template": "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3]",
                },
                "children": [
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "CC(=O)Cl",
                        "is_chemical": True,
                        "in_stock": True,
                    },
                    {
                        "type": "mol",
                        "hide": False,
                        "smiles": "Nc1ccccc1",
                        "is_chemical": True,
                        "in_stock": False,
                    },
                ],
            }
        ],
    }


def _sample_unsolved_zero_step_tree(smiles: str = "CC(=O)Nc1ccccc1") -> dict:
    return {
        "type": "mol",
        "hide": False,
        "smiles": smiles,
        "is_chemical": True,
        "in_stock": False,
        "scores": {
            "state score": 0.0491,
            "number of reactions": 0,
            "number of pre-cursors": 1,
            "number of pre-cursors in stock": 0,
            "stock availability": 0.0,
        },
        "metadata": {"created_at_iteration": 1, "is_solved": False},
        "children": [],
    }


def test_extract_target_annotations_solved_multistep() -> None:
    record = {
        "target": "CC(=O)Nc1ccc(O)cc1",
        "is_solved": True,
        "top_score": 0.985,
        "number_of_steps": 2,
        "stock_info": {
            "CC(=O)Cl": ["zinc", "enamine"],
            "O=[N+]([O-])c1ccc(O)cc1": ["molport", "enamine"],
        },
        "trees": [
            _sample_two_step_solved_tree(),
            _sample_cazp_partial_tree(),
            _sample_unsolved_zero_step_tree("CC(=O)Nc1ccc(O)cc1"),
        ],
    }
    ann = extract_target_annotations(record)
    assert tuple(ann.keys()) == CAZP_ANNOTATION_COLUMNS
    assert ann["CAZP best route steps"] == 2
    assert ann["CAZP route resolution"] == "solved"
    assert ann["CAZP reaction SMARTS"] == (
        "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3] | "
        "[N;H2:1]-[c:2]>>[O]=[N+]([O-])-[c:2]"
    )
    assert ann["CAZP stocks"] == "enamine; molport; zinc"
    assert ann["CAZP all routes steps"] == "2,1,0"
    assert ann["CAZP routes returned"] == 3
    assert ann["CAZP routes fully resolved"] == 1
    assert ann["CAZP routes partially resolved"] == 1


def test_extract_target_annotations_partial_auto_surfaced() -> None:
    record = {
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "stock_info": {"CC(=O)Cl": ["enamine"]},
        "trees": [
            _sample_unsolved_zero_step_tree("CC(=O)Nc1ccccc1"),
            _sample_cazp_partial_tree(),
        ],
    }
    ann = extract_target_annotations(record)
    assert ann["CAZP best route steps"] == 1
    assert ann["CAZP route resolution"] == "partially solved"
    assert ann["CAZP reaction SMARTS"] == "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])-Cl.[N:3]"
    # Stocks column is populated only for fully solved routes
    assert ann["CAZP stocks"] == ""
    assert ann["CAZP all routes steps"] == "0,1"
    assert ann["CAZP routes returned"] == 2
    assert ann["CAZP routes fully resolved"] == 0
    assert ann["CAZP routes partially resolved"] == 1


def test_extract_target_annotations_unsolved_and_empty_trees() -> None:
    rec_zero = {
        "target": "Oc1ccccc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "stock_info": {},
        "trees": [_sample_unsolved_zero_step_tree("Oc1ccccc1")],
    }
    ann_zero = extract_target_annotations(rec_zero)
    assert ann_zero["CAZP best route steps"] == 0
    assert ann_zero["CAZP route resolution"] == "unsolved"
    assert ann_zero["CAZP reaction SMARTS"] == ""
    assert ann_zero["CAZP stocks"] == ""
    assert ann_zero["CAZP all routes steps"] == "0"
    assert ann_zero["CAZP routes returned"] == 1
    assert ann_zero["CAZP routes fully resolved"] == 0
    assert ann_zero["CAZP routes partially resolved"] == 0

    rec_empty = {
        "target": "Oc1ccccc1",
        "is_solved": False,
        "top_score": 0.0,
        "number_of_steps": 0,
        "trees": [],
    }
    ann_empty = extract_target_annotations(rec_empty)
    assert ann_empty["CAZP best route steps"] == 0
    assert ann_empty["CAZP route resolution"] == "unsolved"
    assert ann_empty["CAZP all routes steps"] == ""
    assert ann_empty["CAZP routes returned"] == 0


def test_annotate_smiles_dataframe_step_hint_best_score_canonical_and_unmatched(
    tmp_path: Path,
) -> None:
    azf_dir = tmp_path / "azf_out"
    azf_dir.mkdir()

    # Batch 1: acetanilide partially solved (lower top_score)
    batch1 = {
        "schema": _sample_schema(),
        "data": [
            {
                "index": 0,
                "target": "CC(=O)Nc1ccccc1",
                "is_solved": False,
                "top_score": 0.45,
                "number_of_steps": 0,
                "stock_info": {"CC(=O)Cl": ["enamine"]},
                "trees": [
                    _sample_unsolved_zero_step_tree("CC(=O)Nc1ccccc1"),
                    _sample_cazp_partial_tree(),
                ],
            }
        ],
    }
    with gzip.open(azf_dir / "output-1.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(batch1, fh)

    # Batch 2: acetanilide fully solved (higher top_score) + phenol (canonical form Oc1ccccc1)
    batch2 = {
        "schema": _sample_schema(),
        "data": [
            {
                "index": 0,
                "target": "CC(=O)Nc1ccccc1",
                "is_solved": True,
                "top_score": 0.994,
                "number_of_steps": 1,
                "stock_info": {
                    "CC(=O)Cl": ["molport"],
                    "Nc1ccccc1": ["enamine"],
                },
                "trees": [_sample_solved_tree()],
            },
            {
                "index": 1,
                "target": "Oc1ccccc1",
                "is_solved": False,
                "top_score": 0.05,
                "number_of_steps": 0,
                "stock_info": {},
                "trees": [_sample_unsolved_zero_step_tree("Oc1ccccc1")],
            },
        ],
    }
    with gzip.open(azf_dir / "output-2.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(batch2, fh)

    df = pd.DataFrame(
        {
            "SMILES": [
                "CC(=O)Nc1ccccc1",  # row 0: step=1 -> matches batch 1 (partial)
                "CC(=O)Nc1ccccc1",  # row 1: step=99 (miss) -> global best batch 2 (solved)
                "c1ccc(O)cc1",      # row 2: non-canonical phenol -> canonical fallback
                "CCCCCCCCCC",       # row 3: not in any JSON -> unmatched
                "",                 # row 4: blank SMILES -> unmatched
                "CC(=O)Nc1ccccc1",  # row 5: duplicate row, step=2 -> matches batch 2 (solved)
            ],
            "Score": [0.91, 0.90, 0.85, 0.82, 0.81, 0.80],
            "step": [1, 99, None, 2, 1, 2],
        }
    )

    out, summary = annotate_smiles_dataframe(df, azf_dir)
    assert len(out) == len(df)
    assert list(out["Score"]) == [0.91, 0.90, 0.85, 0.82, 0.81, 0.80]
    for col in CAZP_ANNOTATION_COLUMNS:
        assert col in out.columns

    # Row 0: step-hint matched batch 1 (partially solved)
    assert out.loc[0, "CAZP route resolution"] == "partially solved"
    assert out.loc[0, "CAZP best route steps"] == 1
    assert out.loc[0, "CAZP stocks"] == ""
    assert out.loc[0, "CAZP all routes steps"] == "0,1"

    # Row 1: global highest top_score fallback -> batch 2 (solved)
    assert out.loc[1, "CAZP route resolution"] == "solved"
    assert out.loc[1, "CAZP best route steps"] == 1
    assert out.loc[1, "CAZP stocks"] == "enamine; molport"
    assert out.loc[1, "CAZP routes fully resolved"] == 1

    # Row 2: canonical fallback matched phenol in batch 2
    assert out.loc[2, "CAZP route resolution"] == "unsolved"
    assert out.loc[2, "CAZP best route steps"] == 0
    assert out.loc[2, "CAZP routes returned"] == 1

    # Rows 3 & 4: unmatched -> <NA>
    for idx in (3, 4):
        for col in CAZP_ANNOTATION_COLUMNS:
            assert pd.isna(out.loc[idx, col])

    # Row 5: duplicate row preserved & matched batch 2
    assert out.loc[5, "CAZP route resolution"] == "solved"
    assert out.loc[5, "CAZP stocks"] == "enamine; molport"

    assert summary["total_rows"] == 6
    assert summary["matched_rows"] == 4
    assert summary["unmatched_rows"] == 2
    assert summary["matched_step_hint"] == 2
    assert summary["matched_global_exact"] == 1
    assert summary["matched_canonical"] == 1
    assert summary["solved"] == 2
    assert summary["partially_solved"] == 1
    assert summary["unsolved"] == 1

    # With use_step_hint=False, Row 0 picks global highest top_score (batch 2, solved)
    out_global, _ = annotate_smiles_dataframe(df, azf_dir, use_step_hint=False)
    assert out_global.loc[0, "CAZP route resolution"] == "solved"
    assert out_global.loc[0, "CAZP stocks"] == "enamine; molport"

    # Idempotent overwrite when re-running on an already-annotated DataFrame
    out_again, _ = annotate_smiles_dataframe(out, azf_dir)
    assert list(out_again.columns) == list(out.columns)
    assert out_again.equals(out)


def test_annotate_csv_file_end_to_end_and_sibling_autodetect(tmp_path: Path) -> None:
    azf_dir = tmp_path / "reinvent-aizynthfinder-outputs"
    azf_dir.mkdir()
    batch = {
        "schema": _sample_schema(),
        "data": [
            {
                "index": 0,
                "target": "CC(=O)Nc1ccccc1",
                "is_solved": True,
                "top_score": 0.994,
                "number_of_steps": 1,
                "stock_info": {
                    "CC(=O)Cl": ["enamine"],
                    "Nc1ccccc1": ["zinc"],
                },
                "trees": [_sample_solved_tree()],
            }
        ],
    }
    with gzip.open(azf_dir / "output-1.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(batch, fh)

    csv_path = tmp_path / "score_0.8.csv"
    pd.DataFrame(
        {
            "SMILES": ["CC(=O)Nc1ccccc1", "CCCCCCCCCC"],
            "Score": [0.95, 0.81],
        }
    ).to_csv(csv_path, index=False)

    out_path, summary = annotate_csv_file(csv_path)
    assert out_path == tmp_path / "score_0.8_annotated.csv"
    assert out_path.is_file()
    assert summary["matched_rows"] == 1
    assert summary["unmatched_rows"] == 1

    raw_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3
    # Header contains original columns + all 8 CAZP columns
    assert raw_lines[0].endswith(",".join(CAZP_ANNOTATION_COLUMNS))
    # Matched row serializes clean integers (not "1.0")
    assert ",1,solved," in raw_lines[1]
    assert ",enamine; zinc,1,1,1,0" in raw_lines[1]
    # Unmatched row serializes clean empty cells (no "nan" or "<NA>")
    assert raw_lines[2] == "CCCCCCCCCC,0.81,,,,,,,,"


# ---------------------------------------------------------------------------
# Integration tests on real sample REINVENT + AiZynthFinder run (if available)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (SAMPLE_CSV.is_file() and SAMPLE_AZF_DIR.is_dir()),
    reason="Sample REINVENT dataset not available on this host",
)
def test_real_dataset_end_to_end() -> None:
    top20 = load_top_molecules(SAMPLE_CSV, top_n=20)
    assert len(top20) == 20
    assert (top20["SMILES_state"] != 0).all()
    assert top20["SMILES"].is_unique
    assert top20["Score"].is_monotonic_decreasing

    idx = AiZynthOutputIndex(SAMPLE_AZF_DIR)
    assert len(idx.files) >= 300

    # Top-1 solved target
    row0 = top20.iloc[0]
    res0 = idx.find(row0["SMILES"], step_hint=int(row0["step"]))
    assert res0 is not None
    assert res0.is_solved is True
    assert len(res0.trees) >= 1

    routes_df = summarize_routes(res0.record)
    assert len(routes_df) == len(res0.trees)

    prec_df = extract_precursors_table(res0.trees[0], stock_info=res0.record["stock_info"])
    assert not prec_df.empty
    assert prec_df["in_stock"].all()

    rxn_df = extract_reactions_table(res0.trees[0])
    assert len(rxn_df) >= 1

    img = render_route_image(res0.trees[0])
    assert isinstance(img, Image.Image)
    assert img.width > 100 and img.height > 100

    # Global statistics across all real batch JSON files
    stats_df = collect_global_statistics(idx)
    assert len(stats_df) > 20000
    assert set(stats_df["status"]) == {"solved", "partially solved", "unsolved"}
    status_df, numeric_df = summarize_global_statistics(stats_df)
    assert int(status_df.loc[status_df["Status"] == "Total / All", "Targets"].iloc[0]) == len(stats_df)
    assert not numeric_df.empty

    stock_usage_df, vendor_coverage_df = summarize_stock_statistics(stats_df)
    assert not stock_usage_df.empty
    assert not vendor_coverage_df.empty
    assert (stock_usage_df["All BBs (Solved)"] > 0).any()
    assert int(stats_df["is_single_vendor"].sum()) > 0

    # Full-index lookup without step_hint on an unsolved (0-step) molecule
    unsolved_smi = str(stats_df.loc[stats_df["status"] == "unsolved", "target"].iloc[0])
    res_unsolved = idx.find(unsolved_smi, step_hint=None)
    assert res_unsolved is not None
    assert res_unsolved.is_solved is False
    assert extract_reactions_table(res_unsolved.trees[0]).empty

    # Partially solved molecule lookup + partial route auto-selection and rendering
    partial_smi = str(
        stats_df.loc[stats_df["status"] == "partially solved", "target"].iloc[0]
    )
    res_partial = idx.find(partial_smi, step_hint=None)
    assert res_partial is not None
    assert res_partial.is_solved is False
    default_partial_idx = select_default_route_idx(res_partial.trees)
    assert classify_route_status(res_partial.trees[default_partial_idx]) == "partially solved"
    partial_img = render_route_image(res_partial.trees[default_partial_idx])
    assert isinstance(partial_img, Image.Image) and partial_img.width > 100

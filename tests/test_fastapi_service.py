"""Tests for the FastAPI web service, validation, shared core rendering, and UI."""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import azf_route_viz
from azf_route_viz.api import create_app
from azf_route_viz.service import REACTION_DISPLAY_COLS
from azf_route_viz.version import __version__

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


def _solved_tree() -> dict:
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
            "average template occurrence": 42.5,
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


def _partial_tree() -> dict:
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


def _unsolved_tree() -> dict:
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


def _create_sample_run(root: Path) -> tuple[Path, Path]:
    run_dir = root / "run1"
    azf_dir = run_dir / "reinvent-aizynthfinder-outputs"
    azf_dir.mkdir(parents=True)

    csv_path = run_dir / "stage1_1.csv"
    pd.DataFrame(
        [
            {"SMILES": "INVALID_MOL", "Score": 0.99, "SMILES_state": 0, "step": 1},
            {
                "SMILES": "CC(=O)Nc1ccccc1",
                "Score": 0.91,
                "CAZP (raw)": 0.88,
                "SMILES_state": 1,
                "step": 1,
            },
            {
                "SMILES": "CC(=O)Nc1ccc(Br)cc1",
                "Score": 0.72,
                "CAZP (raw)": 0.55,
                "SMILES_state": 1,
                "step": 2,
            },
            {
                "SMILES": "CCO",
                "Score": 0.45,
                "CAZP (raw)": 0.12,
                "SMILES_state": 1,
                "step": 2,
            },
            {
                "SMILES": "c1ccccc1O",
                "Score": 0.30,
                "CAZP (raw)": 0.05,
                "SMILES_state": 1,
                "step": 2,
            },
        ]
    ).to_csv(csv_path, index=False)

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
        "first_solution_iteration": 5,
        "search_time": 1.2,
        "first_solution_time": 0.4,
        "precursors_availability": "Enamine_BB,zinc;zinc",
        "stock_info": {"CC(=O)Cl": ["Enamine_BB", "zinc"], "Nc1ccccc1": ["zinc"]},
        "profiling": {"iterations": 100},
        "trees": [_solved_tree(), _unsolved_tree()],
    }
    rec_partial = {
        "index": 0,
        "target": "CC(=O)Nc1ccc(Br)cc1",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "number_of_routes": 2,
        "number_of_solved_routes": 0,
        "first_solution_iteration": 0,
        "search_time": 0.9,
        "first_solution_time": 0.0,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccc(Br)cc1": []},
        "profiling": {"iterations": 100},
        "trees": [_unsolved_tree(), _partial_tree()],
    }
    rec_unsolved = {
        "index": 1,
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
        "stock_info": {"CCO": []},
        "profiling": {"iterations": 100},
        "trees": [_unsolved_tree()],
    }

    _write_azf_json(azf_dir / "output-1.json.gz", [rec_solved], gzipped=True)
    _write_azf_json(
        azf_dir / "output-2.json", [rec_partial, rec_unsolved], gzipped=False
    )
    return csv_path, azf_dir


def test_ui_html_and_folded_tables(tmp_path: Path) -> None:
    assert __version__ == "0.3.0"
    assert azf_route_viz.__version__ == __version__

    app = create_app(allowed_root=tmp_path)
    assert app.version == __version__
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["version"] == __version__

        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        html = resp.text

        assert f"<title>AiZynthFinder Route Visualizer v{__version__}</title>" in html
        assert f'id="app-version">v{__version__}</span>' in html

        # Browser-style workspace tablist: Dataset active initially; Explorer & Stats hidden
        assert 'id="workspace-tabs"' in html
        assert 'role="tablist"' in html
        assert re.search(
            r'id="tab-btn-dataset"[^>]*aria-selected="true"', html
        ) is not None
        assert re.search(
            r'id="workspace-panel-dataset"[^>]*class="tab-panel"', html
        ) is not None
        assert re.search(
            r'id="workspace-panel-explorer"[^>]*class="tab-panel hidden"', html
        ) is not None
        assert re.search(
            r'id="workspace-panel-stats"[^>]*class="tab-panel hidden"', html
        ) is not None

        # Synthesis Route Viewer: diagram-first tab visible, all 5 detail/table panels hidden by default
        assert 'id="route-tabs"' in html
        assert re.search(
            r'id="route-tab-diagram"[^>]*aria-selected="true"', html
        ) is not None
        assert re.search(
            r'id="route-panel-diagram"[^>]*class="tab-panel"', html
        ) is not None
        for hidden_panel in (
            "route-panel-scores",
            "route-panel-precursors",
            "route-panel-reactions",
            "route-panel-stored_routes",
            "route-panel-json_schema",
        ):
            assert (
                re.search(rf'id="{hidden_panel}"[^>]*class="tab-panel hidden"', html)
                is not None
            ), f"{hidden_panel} should be hidden by default"

        # Batch Statistics: Global Distributions active initially; other panels & sub-tables hidden
        assert 'id="stats-tabs"' in html
        assert 'id="stats-table-tabs"' in html
        assert re.search(
            r'id="stats-panel-global"[^>]*class="tab-panel"', html
        ) is not None
        for hidden_stats_panel in (
            "stats-panel-resolution",
            "stats-panel-stock",
            "stats-panel-tables",
        ):
            assert (
                re.search(
                    rf'id="{hidden_stats_panel}"[^>]*class="tab-panel hidden"', html
                )
                is not None
            )

        # File picker modal non-clipping structure
        assert 'id="fs-current-path"' in html
        assert 'class="fs-selection-box"' in html
        assert 'id="fs-selection-preview"' in html
        assert 'id="clear-csv-btn"' in html
        assert 'id="mol-status-filter"' in html
        assert 'id="mol-file-filter"' in html
        assert 'id="topn-hint"' in html
        assert 'id="download-route-svg-btn"' in html
        assert 'id="popout-route-btn"' in html
        assert re.search(r'<input[^>]*id="csv-path"[^>]*\brequired\b', html) is None

        assert 'class="mol-status-legend"' in html
        assert 'id="route-scores-bar"' in html
        assert 'id="table-route_scores"' in html
        assert 'id="resolution-stats-plot"' in html
        assert 'id="table-batch_summary"' in html
        assert 'id="col-help-popover"' in html
        assert "legend-dot-rxn" in html

        css_match = re.search(r"/static/styles\.css\?v=([0-9a-f]{12})", html)
        js_match = re.search(r"/static/app\.js\?v=([0-9a-f]{12})", html)
        assert css_match is not None
        assert js_match is not None

        css_resp = client.get(css_match.group(0))
        assert css_resp.status_code == 200
        assert "overflow-wrap: anywhere" in css_resp.text
        assert "flex-shrink: 0" in css_resp.text
        assert ".browser-tab.active" in css_resp.text
        assert ".mol-status-solved" in css_resp.text
        assert ".mol-status-partial" in css_resp.text
        assert ".mol-status-unsolved" in css_resp.text
        assert ".col-help-trigger" in css_resp.text
        assert ".col-help-popover" in css_resp.text
        assert ".legend-dot-rxn" in css_resp.text

        js_resp = client.get(js_match.group(0))
        assert js_resp.status_code == 200
        assert "route-scores-bar" in js_resp.text
        assert "route_scores" in js_resp.text
        assert "resolution-stats-plot" in js_resp.text
        assert "resolution_url" in js_resp.text
        assert "table-batch_summary" in js_resp.text
        assert "switchTabGroup" in js_resp.text
        assert "syncPathInputDisplay" in js_resp.text
        assert "mol-status-solved" in js_resp.text
        assert "route_status" in js_resp.text
        assert "REACTION_HEADER_HELP" in js_resp.text
        assert "col-help-trigger" in js_resp.text
        assert "showColHelpPopover" in js_resp.text
        assert "configureExplorerControls" in js_resp.text
        assert "syncCsvOptionalState" in js_resp.text
        assert "mol-status-filter" in js_resp.text
        assert "mol-file-filter" in js_resp.text
        assert "download-route-svg-btn" in js_resp.text
        assert "popout-route-btn" in js_resp.text
        assert "/route/popout" in js_resp.text
        for col in REACTION_DISPLAY_COLS:
            assert col in js_resp.text


def test_filesystem_browser_sibling_detection_and_root_confinement(tmp_path: Path) -> None:
    csv_path, azf_dir = _create_sample_run(tmp_path)
    outside = tmp_path.parent

    app = create_app(allowed_root=tmp_path)
    with TestClient(app) as client:
        ls_root = client.get("/api/fs/list", params={"mode": "csv"})
        assert ls_root.status_code == 200
        assert ls_root.json()["parent_path"] is None

        ls_run = client.get(
            "/api/fs/list", params={"path": str(csv_path.parent), "mode": "csv"}
        )
        assert ls_run.status_code == 200
        names = {e["name"] for e in ls_run.json()["entries"]}
        assert "stage1_1.csv" in names
        assert "reinvent-aizynthfinder-outputs" in names

        sugg = client.get(
            "/api/fs/suggest-output-dir", params={"csv_path": str(csv_path)}
        )
        assert sugg.status_code == 200
        assert Path(sugg.json()["suggested_dir"]) == azf_dir.resolve()
        assert sugg.json()["json_count"] == 2

        # Path traversal outside allowed_root must be rejected with 403
        blocked = client.get("/api/fs/list", params={"path": str(outside), "mode": "dir"})
        assert blocked.status_code == 403
        assert blocked.json()["error_code"] == "path_outside_root"


def test_session_molecules_route_and_eager_stats_workflow(tmp_path: Path) -> None:
    csv_path, azf_dir = _create_sample_run(tmp_path)
    app = create_app(allowed_root=tmp_path)

    with TestClient(app) as client:
        # 1. Create session
        create_resp = client.post(
            "/api/sessions",
            json={
                "csv_path": str(csv_path),
                "azf_output_dir": str(azf_dir),
                "top_n": 10,
            },
        )
        assert create_resp.status_code == 200
        sess = create_resp.json()
        sid = sess["session_id"]
        assert sess["molecule_count"] == 4  # INVALID_MOL filtered out
        assert sess["batch_file_count"] == 2

        # 2. Molecules grid pagination & inline RDKit SVGs
        mol_resp = client.get(
            f"/api/sessions/{sid}/molecules", params={"page": 1, "page_size": 2}
        )
        assert mol_resp.status_code == 200
        mol_data = mol_resp.json()
        assert mol_data["total_items"] == 4
        assert mol_data["total_pages"] == 2
        assert len(mol_data["items"]) == 2
        assert mol_data["items"][0]["smiles"] == "CC(=O)Nc1ccccc1"
        assert mol_data["items"][0]["route_status"] == "solved"
        assert mol_data["items"][1]["route_status"] == "partially solved"
        assert "<svg" in mol_data["items"][0]["svg"]

        mol_page2 = client.get(
            f"/api/sessions/{sid}/molecules", params={"page": 2, "page_size": 2}
        )
        assert mol_page2.status_code == 200
        assert [it["route_status"] for it in mol_page2.json()["items"]] == [
            "unsolved",
            "unsolved",
        ]

        # Search filter preserves original row_idx
        search_resp = client.get(
            f"/api/sessions/{sid}/molecules", params={"search": "Br"}
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["total_items"] == 1
        assert search_resp.json()["items"][0]["row_idx"] == 1

        # 3. Solved route (row_idx=0)
        route0 = client.get(f"/api/sessions/{sid}/route", params={"row_idx": 0})
        assert route0.status_code == 200
        r0 = route0.json()
        assert r0["found"] is True
        assert r0["route_idx"] == 0
        assert r0["route_options"][0]["short_label"] == "Route #0 · Solved · 1 step (0.99)"
        assert "state=" in r0["route_options"][0]["label"]
        assert r0["active_route"]["status"] == "solved"
        assert r0["active_route"]["is_single_vendor"] is True
        assert r0["active_route"]["stocks_all_building_blocks"] == ["zinc"]
        assert r0["active_route"]["scores"]["state score"] == pytest.approx(0.994)
        assert r0["active_route"]["scores"]["stock availability"] == pytest.approx(0.85)
        assert r0["active_route"]["scores"]["reaction class membership"] == pytest.approx(1.0)
        assert r0["active_route"]["scores"]["average template occurrence"] == pytest.approx(42.5)
        assert set(r0["tables"].keys()) == {
            "route_scores",
            "precursors",
            "reactions",
            "target_summary",
            "stored_routes",
            "json_schema",
        }
        assert len(r0["tables"]["route_scores"]["rows"]) == 7
        assert len(r0["tables"]["precursors"]["rows"]) == 2
        assert len(r0["tables"]["reactions"]["rows"]) == 1

        # Route 1 on same target has its own distinct per-route scores
        route0_alt = client.get(
            f"/api/sessions/{sid}/route", params={"row_idx": 0, "route_idx": 1}
        )
        assert route0_alt.status_code == 200
        r0_alt = route0_alt.json()
        assert r0_alt["active_route"]["scores"]["state score"] == pytest.approx(0.0491)
        assert "average template occurrence" not in r0_alt["active_route"]["scores"]
        assert len(r0_alt["tables"]["route_scores"]["rows"]) == 6

        # Route PNG image endpoint (including download header)
        img_resp = client.get(
            f"/api/sessions/{sid}/route/image",
            params={"row_idx": 0, "route_idx": 0, "download": "true"},
        )
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert "attachment" in img_resp.headers["content-disposition"]

        # Route SVG endpoint (inline and download attachment)
        assert r0["active_route"]["svg_url"].startswith(f"/api/sessions/{sid}/route/svg?")
        svg_resp = client.get(r0["active_route"]["svg_url"])
        assert svg_resp.status_code == 200
        assert svg_resp.headers["content-type"].startswith("image/svg+xml")
        assert ET.fromstring(svg_resp.text).tag.endswith("svg")
        assert "p=0.42" in svg_resp.text

        svg_dl = client.get(
            f"/api/sessions/{sid}/route/svg",
            params={"row_idx": 0, "route_idx": 0, "download": "true"},
        )
        assert svg_dl.status_code == 200
        assert svg_dl.headers["content-type"].startswith("image/svg+xml")
        assert 'filename="route_0.svg"' in svg_dl.headers["content-disposition"]

        # Route pop-out HTML view and cache-busted popout.js asset
        popout_resp = client.get(
            f"/sessions/{sid}/route/popout",
            params={"row_idx": 0, "route_idx": 0, "rank": 1},
        )
        assert popout_resp.status_code == 200
        assert popout_resp.headers.get("cache-control") == "no-store"
        pop_html = popout_resp.text
        assert 'id="popout-route-select"' in pop_html
        assert 'id="popout-zoom-in"' in pop_html
        assert 'id="popout-download-png"' in pop_html
        assert 'id="popout-download-svg"' in pop_html
        assert 'id="popout-route-image"' in pop_html
        pop_js_match = re.search(r"/static/popout\.js\?v=([0-9a-f]{12})", pop_html)
        assert pop_js_match is not None
        assert client.get(pop_js_match.group(0)).status_code == 200

        # 4. Partial route auto-selection (row_idx=1 has 0-step tree[0] and partial tree[1])
        route1 = client.get(f"/api/sessions/{sid}/route", params={"row_idx": 1})
        assert route1.status_code == 200
        r1 = route1.json()
        assert r1["route_idx"] == 1
        assert r1["active_route"]["status"] == "partially solved"

        # 5. Missing target in AiZynthFinder outputs (row_idx=3: phenol)
        missing_route = client.get(f"/api/sessions/{sid}/route", params={"row_idx": 3})
        assert missing_route.status_code == 200
        assert missing_route.json()["found"] is False

        # Manual SMILES override lookup
        manual_route = client.get(
            f"/api/sessions/{sid}/route", params={"smiles": "CCO"}
        )
        assert manual_route.status_code == 200
        assert manual_route.json()["found"] is True
        assert manual_route.json()["active_route"]["status"] == "unsolved (0 steps)"

        # 6. Global & stock statistics (computed eagerly in background)
        stats_resp = client.get(f"/api/sessions/{sid}/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_targets"] == 3
        assert stats["solved_targets"] == 1
        assert stats["partially_solved_targets"] == 1
        assert stats["unsolved_targets"] == 1
        assert "zinc" in stats["stock_highlight_html"]
        assert set(stats["tables"].keys()) == {
            "status_summary",
            "numeric_summary",
            "batch_summary",
            "stock_usage",
            "vendor_coverage",
        }
        assert len(stats["tables"]["stock_usage"]["rows"]) >= 1
        batch_rows = stats["tables"]["batch_summary"]["rows"]
        assert len(batch_rows) == 2
        assert batch_rows[0]["Batch File"] == "output-1.json.gz"
        assert batch_rows[0]["Full Route"] == 1
        assert batch_rows[0]["Full Route (%)"] == 100.0
        assert batch_rows[1]["Batch File"] == "output-2.json"
        assert batch_rows[1]["Partial Route"] == 1
        assert batch_rows[1]["No Route"] == 1
        assert batch_rows[1]["Partial Route (%)"] == 50.0
        assert batch_rows[1]["No Route (%)"] == 50.0

        # Statistics PNG plot endpoints
        g_plot = client.get(stats["plots"]["global_url"])
        assert g_plot.status_code == 200
        assert g_plot.headers["content-type"] == "image/png"
        assert g_plot.content[:8] == b"\x89PNG\r\n\x1a\n"

        r_plot = client.get(stats["plots"]["resolution_url"])
        assert r_plot.status_code == 200
        assert r_plot.headers["content-type"] == "image/png"
        assert r_plot.content[:8] == b"\x89PNG\r\n\x1a\n"

        s_plot = client.get(stats["plots"]["stock_url"])
        assert s_plot.status_code == 200
        assert s_plot.headers["content-type"] == "image/png"
        assert s_plot.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 7. Delete session
        del_resp = client.delete(f"/api/sessions/{sid}")
        assert del_resp.status_code == 200
        after_del = client.get(f"/api/sessions/{sid}/molecules")
        assert after_del.status_code == 404


def test_input_validation_and_error_handling(tmp_path: Path) -> None:
    csv_path, azf_dir = _create_sample_run(tmp_path)
    empty_azf_dir = tmp_path / "empty_azf"
    empty_azf_dir.mkdir()

    bad_cols_csv = tmp_path / "bad_cols.csv"
    pd.DataFrame([{"foo": 1}]).to_csv(bad_cols_csv, index=False)

    all_invalid_csv = tmp_path / "all_invalid.csv"
    pd.DataFrame([{"SMILES": "BAD", "Score": 0.9, "SMILES_state": 0}]).to_csv(
        all_invalid_csv, index=False
    )

    corrupt_dir = tmp_path / "corrupt_azf"
    corrupt_dir.mkdir()
    (corrupt_dir / "output-1.json").write_text("{not valid json", encoding="utf-8")

    app = create_app(allowed_root=tmp_path)
    with TestClient(app) as client:
        # top_n bounds
        assert (
            client.post(
                "/api/sessions",
                json={"csv_path": str(csv_path), "azf_output_dir": str(azf_dir), "top_n": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/sessions",
                json={"csv_path": str(csv_path), "azf_output_dir": str(azf_dir), "top_n": 1001},
            ).status_code
            == 422
        )

        # Non-existent CSV -> 404
        r_missing = client.post(
            "/api/sessions",
            json={
                "csv_path": str(tmp_path / "does_not_exist.csv"),
                "azf_output_dir": str(azf_dir),
                "top_n": 10,
            },
        )
        assert r_missing.status_code == 404
        assert r_missing.json()["error_code"] == "path_not_found"

        # Directory passed as csv_path -> 400
        r_type = client.post(
            "/api/sessions",
            json={"csv_path": str(azf_dir), "azf_output_dir": str(azf_dir), "top_n": 10},
        )
        assert r_type.status_code == 400
        assert r_type.json()["error_code"] == "invalid_path_type"

        # Empty JSON directory -> 400
        r_empty_dir = client.post(
            "/api/sessions",
            json={"csv_path": str(csv_path), "azf_output_dir": str(empty_azf_dir), "top_n": 10},
        )
        assert r_empty_dir.status_code == 400
        assert r_empty_dir.json()["error_code"] == "no_json_files"

        # Missing CSV columns -> 422
        r_cols = client.post(
            "/api/sessions",
            json={"csv_path": str(bad_cols_csv), "azf_output_dir": str(azf_dir), "top_n": 10},
        )
        assert r_cols.status_code == 422
        assert r_cols.json()["error_code"] == "missing_csv_columns"

        # All invalid molecules -> 422
        r_no_mols = client.post(
            "/api/sessions",
            json={"csv_path": str(all_invalid_csv), "azf_output_dir": str(azf_dir), "top_n": 10},
        )
        assert r_no_mols.status_code == 422
        assert r_no_mols.json()["error_code"] == "no_valid_molecules"

        # Valid session for route/SVG/stats error checks
        sid = client.post(
            "/api/sessions",
            json={"csv_path": str(csv_path), "azf_output_dir": str(azf_dir), "top_n": 10},
        ).json()["session_id"]

        assert client.get(f"/api/sessions/{sid}/route").status_code == 422
        assert (
            client.get(f"/api/sessions/{sid}/route", params={"row_idx": 99}).status_code
            == 400
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/route", params={"row_idx": 0, "route_idx": 99}
            ).status_code
            == 400
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/route/image", params={"row_idx": 3}
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/route/svg", params={"row_idx": 3}
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/route/svg", params={"row_idx": 0, "route_idx": 99}
            ).status_code
            == 400
        )
        assert client.get(f"/api/sessions/{sid}/stats/plot/unknown").status_code == 404
        assert (
            client.get("/api/molecules/svg", params={"smiles": "not_a_smiles"}).status_code
            == 422
        )

        # Corrupt JSON detected during lookup / stats -> 422
        corrupt_sid = client.post(
            "/api/sessions",
            json={"csv_path": str(csv_path), "azf_output_dir": str(corrupt_dir), "top_n": 10},
        ).json()["session_id"]
        assert (
            client.get(f"/api/sessions/{corrupt_sid}/stats").status_code == 422
        )


def test_stats_with_zero_solved_and_no_stock_data(tmp_path: Path) -> None:
    run_dir = tmp_path / "unsolved_only"
    azf_dir = run_dir / "reinvent-aizynthfinder-outputs"
    azf_dir.mkdir(parents=True)
    csv_path = run_dir / "stage1_1.csv"
    pd.DataFrame([{"SMILES": "CCO", "Score": 0.4, "SMILES_state": 1, "step": 1}]).to_csv(
        csv_path, index=False
    )
    rec = {
        "index": 0,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "stock_info": {"CCO": []},
        "trees": [_unsolved_tree()],
    }
    _write_azf_json(azf_dir / "output-1.json.gz", [rec], gzipped=True)

    app = create_app(allowed_root=tmp_path)
    with TestClient(app) as client:
        sid = client.post(
            "/api/sessions",
            json={"csv_path": str(csv_path), "azf_output_dir": str(azf_dir), "top_n": 10},
        ).json()["session_id"]
        stats = client.get(f"/api/sessions/{sid}/stats").json()
        assert stats["total_targets"] == 1
        assert stats["solved_targets"] == 0
        assert stats["plots"]["stock_url"] is None
        assert client.get(stats["plots"]["global_url"]).status_code == 200
        assert client.get(stats["plots"]["resolution_url"]).status_code == 200
        assert client.get(f"/api/sessions/{sid}/stats/plot/stock").status_code == 404


def test_json_only_session_filtering_sorting_and_dedup(tmp_path: Path) -> None:
    azf_dir = tmp_path / "azf_only"
    azf_dir.mkdir(parents=True)

    rec_dup_low = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": False,
        "top_score": 0.05,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CC(=O)Nc1ccccc1": []},
        "trees": [_unsolved_tree()],
    }
    rec_dup_high = {
        "index": 0,
        "target": "CC(=O)Nc1ccccc1",
        "is_solved": True,
        "top_score": 0.994,
        "number_of_steps": 1,
        "number_of_precursors": 2,
        "number_of_precursors_in_stock": 2,
        "number_of_routes": 1,
        "number_of_solved_routes": 1,
        "first_solution_iteration": 5,
        "search_time": 1.1,
        "first_solution_time": 0.3,
        "stock_info": {"CC(=O)Cl": ["Enamine_BB"], "Nc1ccccc1": ["zinc"]},
        "profiling": {"iterations": 100},
        "trees": [_solved_tree()],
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
        "profiling": {"iterations": 100},
        "trees": [_unsolved_tree(), _partial_tree()],
    }
    rec_unsolved = {
        "index": 1,
        "target": "CCO",
        "is_solved": False,
        "top_score": 0.0491,
        "number_of_steps": 0,
        "number_of_precursors": 1,
        "number_of_precursors_in_stock": 0,
        "stock_info": {"CCO": []},
        "profiling": {"iterations": 100},
        "trees": [_unsolved_tree()],
    }

    _write_azf_json(azf_dir / "output-1.json.gz", [rec_dup_low], gzipped=True)
    _write_azf_json(azf_dir / "output-2.json", [rec_partial, rec_unsolved], gzipped=False)
    _write_azf_json(azf_dir / "output-10.json.gz", [rec_dup_high], gzipped=True)

    app = create_app(allowed_root=tmp_path)
    with TestClient(app) as client:
        # 1. Create JSON-only session (csv_path omitted, top_n=1 is ignored so all 3 unique targets load)
        resp = client.post(
            "/api/sessions",
            json={"azf_output_dir": str(azf_dir), "top_n": 1},
        )
        assert resp.status_code == 200
        sess = resp.json()
        sid = sess["session_id"]
        assert sess["mode"] == "json_only"
        assert sess["has_csv"] is False
        assert sess["csv_path"] is None
        assert sess["csv_name"] is None
        assert sess["top_n"] is None
        assert sess["molecule_count"] == 3
        assert sess["batch_file_count"] == 3
        assert sess["source_files"] == ["output-1.json.gz", "output-2.json", "output-10.json.gz"]
        assert sess["card_columns"] == ["Rank", "top_score", "n_steps", "stock", "source_file"]

        # Blank string csv_path also creates a JSON-only session cleanly
        resp_blank = client.post(
            "/api/sessions",
            json={"csv_path": "   ", "azf_output_dir": str(azf_dir), "top_n": None},
        )
        assert resp_blank.status_code == 200
        assert resp_blank.json()["has_csv"] is False

        # 2. Molecules sorted by top_score desc and deduplicated
        mols = client.get(f"/api/sessions/{sid}/molecules").json()
        assert mols["total_items"] == 3
        assert [it["smiles"] for it in mols["items"]] == [
            "CC(=O)Nc1ccccc1",
            "CC(=O)Nc1ccc(Br)cc1",
            "CCO",
        ]
        assert [it["route_status"] for it in mols["items"]] == [
            "solved",
            "partially solved",
            "unsolved",
        ]
        assert mols["items"][0]["fields"]["top_score"] == "0.9940"
        assert mols["items"][0]["fields"]["n_steps"] == "1"
        assert mols["items"][0]["fields"]["stock"] == "2/2"
        assert mols["items"][0]["fields"]["source_file"] == "output-10"

        # 3. Route lookup uses source_file_hint -> hits solved record in output-10.json.gz
        route0 = client.get(f"/api/sessions/{sid}/route", params={"row_idx": 0})
        assert route0.status_code == 200
        r0 = route0.json()
        assert r0["source_file"] == "output-10.json.gz"
        assert r0["active_route"]["status"] == "solved"
        summary_fields = {
            row["Field"] for row in r0["tables"]["target_summary"]["rows"]
        }
        assert "REINVENT Rank" not in summary_fields
        assert "REINVENT Score" not in summary_fields

        # 4. Status filtering, batch file filtering, and natural source_file sorting
        solved_only = client.get(
            f"/api/sessions/{sid}/molecules", params={"status": "solved"}
        ).json()
        assert [it["smiles"] for it in solved_only["items"]] == ["CC(=O)Nc1ccccc1"]

        partial_only = client.get(
            f"/api/sessions/{sid}/molecules", params={"status": "partially solved"}
        ).json()
        assert [it["smiles"] for it in partial_only["items"]] == ["CC(=O)Nc1ccc(Br)cc1"]

        bad_status = client.get(
            f"/api/sessions/{sid}/molecules", params={"status": "bogus"}
        )
        assert bad_status.status_code == 422
        assert bad_status.json()["error_code"] == "invalid_status_filter"

        file_filtered = client.get(
            f"/api/sessions/{sid}/molecules", params={"source_file": "output-2.json"}
        ).json()
        assert [it["smiles"] for it in file_filtered["items"]] == [
            "CC(=O)Nc1ccc(Br)cc1",
            "CCO",
        ]

        # Natural sort puts output-2.json before output-10.json.gz
        sorted_files = client.get(
            f"/api/sessions/{sid}/molecules",
            params={"sort_by": "source_file", "sort_dir": "asc"},
        ).json()
        assert [it["fields"]["source_file"] for it in sorted_files["items"]] == [
            "output-2",
            "output-2",
            "output-10",
        ]

        sorted_steps = client.get(
            f"/api/sessions/{sid}/molecules",
            params={"sort_by": "n_steps", "sort_dir": "asc"},
        ).json()
        assert sorted_steps["items"][0]["smiles"] == "CCO"

        # 5. Stats work seamlessly
        stats = client.get(f"/api/sessions/{sid}/stats")
        assert stats.status_code == 200
        assert stats.json()["total_targets"] == 4

        # 6. Status filter also works in CSV mode
        csv_path, csv_azf_dir = _create_sample_run(tmp_path)
        csv_sid = client.post(
            "/api/sessions",
            json={"csv_path": str(csv_path), "azf_output_dir": str(csv_azf_dir), "top_n": 10},
        ).json()["session_id"]
        csv_partial = client.get(
            f"/api/sessions/{csv_sid}/molecules", params={"status": "partially solved"}
        ).json()
        assert [it["smiles"] for it in csv_partial["items"]] == ["CC(=O)Nc1ccc(Br)cc1"]

        # 7. Error handling in JSON-only mode (corrupt JSON & empty targets)
        corrupt_dir = tmp_path / "corrupt_json_only"
        corrupt_dir.mkdir()
        (corrupt_dir / "output-1.json").write_text("{broken", encoding="utf-8")
        r_corrupt = client.post(
            "/api/sessions", json={"azf_output_dir": str(corrupt_dir)}
        )
        assert r_corrupt.status_code == 422
        assert r_corrupt.json()["error_code"] == "corrupt_json"

        empty_recs_dir = tmp_path / "empty_recs_json_only"
        empty_recs_dir.mkdir()
        _write_azf_json(empty_recs_dir / "output-1.json", [], gzipped=False)
        r_empty = client.post(
            "/api/sessions", json={"azf_output_dir": str(empty_recs_dir)}
        )
        assert r_empty.status_code == 422
        assert r_empty.json()["error_code"] == "no_valid_molecules"


@pytest.mark.skipif(
    not (SAMPLE_CSV.is_file() and SAMPLE_AZF_DIR.is_dir()),
    reason="Sample REINVENT dataset not available on this host",
)
def test_fastapi_real_dataset_smoke() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/sessions",
            json={
                "csv_path": str(SAMPLE_CSV),
                "azf_output_dir": str(SAMPLE_AZF_DIR),
                "top_n": 20,
            },
        )
        assert resp.status_code == 200
        sid = resp.json()["session_id"]

        mols = client.get(f"/api/sessions/{sid}/molecules", params={"page": 1, "page_size": 12})
        assert mols.status_code == 200
        assert len(mols.json()["items"]) == 12

        route = client.get(f"/api/sessions/{sid}/route", params={"row_idx": 0})
        assert route.status_code == 200
        assert route.json()["found"] is True

        stats = client.get(f"/api/sessions/{sid}/stats")
        assert stats.status_code == 200
        assert stats.json()["total_targets"] > 20000
        assert stats.json()["plots"]["stock_url"] is not None
        assert stats.json()["plots"]["resolution_url"] is not None
        res_plot = client.get(stats.json()["plots"]["resolution_url"])
        assert res_plot.status_code == 200
        assert res_plot.content[:8] == b"\x89PNG\r\n\x1a\n"

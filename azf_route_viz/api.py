"""FastAPI web service and CLI entrypoint for AiZynthFinder route visualization."""

from __future__ import annotations

import argparse
import hashlib
import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from azf_route_viz.core import render_molecule_svg
from azf_route_viz.version import __version__
from azf_route_viz.service import (
    MAX_TOP_N,
    ServiceError,
    SessionStore,
    list_filesystem,
    resolve_allowed_root_from_env,
    suggest_output_directory,
)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"


def _static_asset_version() -> str:
    """Compute a short content hash of static assets for cache busting."""
    digest = hashlib.sha256()
    for filename in ("styles.css", "app.js", "popout.js"):
        asset = STATIC_DIR / filename
        if asset.is_file():
            digest.update(asset.read_bytes())
    return digest.hexdigest()[:12]


class SessionCreateRequest(BaseModel):
    """Request payload to load an AiZynthFinder JSON directory and optional REINVENT CSV."""

    csv_path: Optional[str] = Field(
        default=None,
        description="Optional path to REINVENT stage CSV file.",
    )
    azf_output_dir: str = Field(
        ...,
        min_length=1,
        description="Directory containing AiZynthFinder output-*.json(.gz) files.",
    )
    top_n: Optional[int] = Field(
        default=50,
        ge=1,
        le=MAX_TOP_N,
        description=(
            f"Number of top-scoring unique valid molecules to load from CSV (1..{MAX_TOP_N}). "
            "Ignored when csv_path is omitted."
        ),
    )

    @field_validator("csv_path")
    @classmethod
    def _strip_optional_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None

    @field_validator("azf_output_dir")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Path must not be empty or whitespace.")
        return stripped


def create_app(
    allowed_root: Optional[str | Path] = None,
    max_sessions: int = 8,
) -> FastAPI:
    """Construct and configure the FastAPI application."""
    root_path: Optional[Path]
    if allowed_root is not None:
        root_path = Path(allowed_root).expanduser().resolve()
    else:
        root_path = resolve_allowed_root_from_env()

    store = SessionStore(max_sessions=max_sessions, allowed_root=root_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            store.shutdown()

    application = FastAPI(
        title="AiZynthFinder Route Visualizer",
        version=__version__,
        description="Interactive FastAPI route visualizer and global statistics service for REINVENT + AiZynthFinder.",
        lifespan=lifespan,
    )
    application.state.store = store
    application.state.allowed_root = root_path

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.exception_handler(ServiceError)
    async def _handle_service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": exc.error_code},
        )

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        messages = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
            msg = err.get("msg", "Invalid input")
            messages.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(messages) if messages else "Invalid request parameters."
        return JSONResponse(
            status_code=422,
            content={"detail": detail, "error_code": "validation_error"},
        )

    @application.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        default_csv = os.environ.get("AZF_CSV_PATH", "").strip()
        default_azf_dir = os.environ.get("AZF_OUTPUT_DIR", "").strip()
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "default_csv": default_csv,
                "default_azf_dir": default_azf_dir,
                "max_top_n": MAX_TOP_N,
                "allowed_root": str(root_path) if root_path is not None else "",
                "asset_version": _static_asset_version(),
                "app_version": __version__,
            },
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "allowed_root": str(root_path) if root_path is not None else None,
            "max_top_n": MAX_TOP_N,
        }

    @application.get("/api/fs/list")
    def fs_list(
        path: Optional[str] = Query(default=None),
        mode: str = Query(default="csv"),
    ) -> dict[str, Any]:
        return list_filesystem(path=path, mode=mode, allowed_root=root_path)

    @application.get("/api/fs/suggest-output-dir")
    def fs_suggest_output_dir(csv_path: str = Query(..., min_length=1)) -> dict[str, Any]:
        return suggest_output_directory(csv_path=csv_path, allowed_root=root_path)

    @application.post("/api/sessions")
    def create_session(payload: SessionCreateRequest) -> dict[str, Any]:
        return store.create_session(
            csv_path=payload.csv_path,
            azf_output_dir=payload.azf_output_dir,
            top_n=payload.top_n,
        )

    @application.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, str]:
        store.delete_session(session_id)
        return {"status": "deleted", "session_id": session_id}

    @application.get("/api/sessions/{session_id}/molecules")
    def list_molecules(
        session_id: str,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=12, ge=1, le=200),
        search: Optional[str] = Query(default=None),
        sort_by: Optional[str] = Query(default=None),
        sort_dir: str = Query(default="asc"),
        status: Optional[str] = Query(default=None),
        source_file: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return store.get_molecules(
            session_id=session_id,
            page=page,
            page_size=page_size,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
            status=status,
            source_file=source_file,
        )

    @application.get("/api/molecules/svg")
    def molecule_svg(
        smiles: str = Query(..., min_length=1),
        width: int = Query(default=220, ge=60, le=800),
        height: int = Query(default=150, ge=60, le=800),
    ) -> Response:
        try:
            svg = render_molecule_svg(smiles, width=width, height=height)
        except ValueError as exc:
            raise ServiceError(422, "invalid_smiles", str(exc)) from exc
        return Response(content=svg, media_type="image/svg+xml")

    @application.get("/api/sessions/{session_id}/route")
    def get_route(
        session_id: str,
        row_idx: Optional[int] = Query(default=None, ge=0),
        smiles: Optional[str] = Query(default=None),
        route_idx: Optional[int] = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        return store.get_route(
            session_id=session_id,
            row_idx=row_idx,
            smiles=smiles,
            route_idx=route_idx,
        )

    @application.get("/sessions/{session_id}/route/popout", response_class=HTMLResponse)
    def route_popout(
        request: Request,
        session_id: str,
        row_idx: Optional[int] = Query(default=None, ge=0),
        smiles: Optional[str] = Query(default=None),
        route_idx: Optional[int] = Query(default=None, ge=0),
        rank: Optional[int] = Query(default=None, ge=1),
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "route_popout.html",
            {
                "session_id": session_id,
                "row_idx": "" if row_idx is None else str(row_idx),
                "smiles": smiles or "",
                "route_idx": "" if route_idx is None else str(route_idx),
                "rank": "" if rank is None else str(rank),
                "asset_version": _static_asset_version(),
                "app_version": __version__,
            },
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/api/sessions/{session_id}/route/image")
    def get_route_image(
        session_id: str,
        row_idx: Optional[int] = Query(default=None, ge=0),
        smiles: Optional[str] = Query(default=None),
        route_idx: Optional[int] = Query(default=None, ge=0),
        in_stock_color: str = Query(default="green"),
        not_in_stock_color: str = Query(default="orange"),
        download: bool = Query(default=False),
    ) -> Response:
        png_bytes, filename = store.get_route_image(
            session_id=session_id,
            row_idx=row_idx,
            smiles=smiles,
            route_idx=route_idx,
            in_stock_color=in_stock_color,
            not_in_stock_color=not_in_stock_color,
        )
        headers: dict[str, str] = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return Response(content=png_bytes, media_type="image/png", headers=headers)

    @application.get("/api/sessions/{session_id}/route/svg")
    def get_route_svg(
        session_id: str,
        row_idx: Optional[int] = Query(default=None, ge=0),
        smiles: Optional[str] = Query(default=None),
        route_idx: Optional[int] = Query(default=None, ge=0),
        in_stock_color: str = Query(default="green"),
        not_in_stock_color: str = Query(default="orange"),
        download: bool = Query(default=False),
    ) -> Response:
        svg_text, filename = store.get_route_svg(
            session_id=session_id,
            row_idx=row_idx,
            smiles=smiles,
            route_idx=route_idx,
            in_stock_color=in_stock_color,
            not_in_stock_color=not_in_stock_color,
        )
        headers: dict[str, str] = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return Response(content=svg_text, media_type="image/svg+xml", headers=headers)

    @application.get("/api/sessions/{session_id}/stats")
    def get_stats(session_id: str) -> dict[str, Any]:
        return store.get_stats(session_id)

    @application.get("/api/sessions/{session_id}/stats/plot/{kind}")
    def get_stats_plot(session_id: str, kind: str) -> Response:
        png_bytes = store.get_stats_plot(session_id=session_id, kind=kind)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    return application


app = create_app()


def main(argv: Optional[list[str]] = None) -> None:
    """Run the AiZynthFinder Route Visualizer FastAPI server with uvicorn."""
    import uvicorn

    parser = argparse.ArgumentParser(
        description="Run the AiZynthFinder Route Visualizer FastAPI web service."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Optional root directory restricting filesystem browsing and path inputs.",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=8,
        help="Maximum in-memory dataset sessions to cache (default: 8).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development.",
    )
    args = parser.parse_args(argv)

    if args.root_dir:
        os.environ["AZF_ALLOWED_ROOT"] = str(Path(args.root_dir).expanduser().resolve())

    effective_root = os.environ.get("AZF_ALLOWED_ROOT", "").strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not effective_root:
        warnings.warn(
            f"Binding {args.host} without --root-dir / AZF_ALLOWED_ROOT exposes local "
            "filesystem browsing on the network. Pass --root-dir to restrict access.",
            stacklevel=1,
        )

    if args.reload:
        uvicorn.run(
            "azf_route_viz.api:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        configured_app = create_app(
            allowed_root=effective_root or None,
            max_sessions=args.max_sessions,
        )
        uvicorn.run(configured_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

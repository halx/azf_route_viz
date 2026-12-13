---
name: release
description: >-
  Prepares and publishes a versioned release of azf_route_viz by updating
  azf_route_viz/version.py and CHANGELOG.md (Keep a Changelog 1.1.0), running
  tests, committing, tagging, and pushing to origin. Use when the user asks to
  release, cut a release, bump the version, or update the changelog and push.
---

# Release Workflow (`azf_route_viz`)

## Overview

Automates a SemVer release of `azf_route_viz`:
1. Resolves the target release version (asking the user if not specified).
2. Updates `azf_route_viz/version.py` (single source of truth for `pyproject.toml`, `azf_route_viz.__version__`, FastAPI, and the web GUI header).
3. Updates `CHANGELOG.md` following [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).
4. Runs verification checks (`git diff --check` and `pytest -v`).
5. Commits, creates an annotated `v<version>` git tag, and pushes to `origin`.

## Workflow

### 1. Inspect Current Version & History

Read [version.py](../../../azf_route_viz/version.py) and [CHANGELOG.md](../../../CHANGELOG.md), and inspect git state:
```bash
git status -sb
git tag -l --sort=-v:refname
```
- If there is an existing `v*` tag, inspect changes since the latest tag:
  ```bash
  git log <latest_tag>..HEAD --oneline
  ```
- If no `v*` tag exists yet, inspect recent commits:
  ```bash
  git log --oneline
  ```
- If there are unrelated uncommitted changes in the working tree, check with the user whether they should be included in the release or committed separately first.

### 2. Determine Target Version (Ask If Unspecified)

- If the user **explicitly specified** a version (e.g., `0.1.0`, `0.2.0`, `v0.2.0`), normalize it to bare `X.Y.Z` (without leading `v`).
- If the user **did not specify** a version in their prompt, **stop and ask** using `ask_question` before modifying any files. Offer the current version (when cutting the initial `0.1.0` tag) or SemVer bumps based on the current `__version__` (`X.Y.Z`):
  - Patch (`X.Y.(Z+1)`) — bug fixes / UI polish
  - Minor (`X.(Y+1).0`) — backwards-compatible features
  - Major (`(X+1).0.0`) — breaking changes
- Confirm that tag `v<version>` does not already exist in `git tag -l`.

### 3. Update Package Version & Version Assertions

1. Update `__version__` in [version.py](../../../azf_route_viz/version.py) to `"<version>"`.
   - `pyproject.toml` (`[tool.setuptools.dynamic]`), `azf_route_viz/__init__.py`, `azf_route_viz/api.py`, and the web GUI `<title>` / `#app-version` badge all read from `azf_route_viz.version.__version__` automatically.
2. Search `tests/` for any hardcoded previous version string (e.g., `assert __version__ == "..."` in [test_fastapi_service.py](../../../tests/test_fastapi_service.py)) and update it to match `"<version>"` (or assert SemVer format + equality with `azf_route_viz.version.__version__`).

### 4. Update `CHANGELOG.md` (Keep a Changelog 1.1.0)

1. Summarize all user-facing changes from `## [Unreleased]` and from git commits since the previous release tag (`<latest_tag>..HEAD`, or full history for the initial release) under the standard Keep a Changelog categories:
   - `Added`
   - `Changed`
   - `Deprecated`
   - `Removed`
   - `Fixed`
   - `Security`
   Include only categories that have entries for the release (keep all 6 empty headings under `## [Unreleased]` if using the empty template there).
2. Set the release heading to `## [<version>] - YYYY-MM-DD` using today's ISO 8601 date (`date +%Y-%m-%d`).
   - If a placeholder `## [<version>] - YYYY-MM-DD` section already exists in `CHANGELOG.md`, replace it in place.
   - Otherwise, insert the new `## [<version>] - YYYY-MM-DD` section immediately below `## [Unreleased]`.
3. Reset `## [Unreleased]` so it contains no stale entries from the released version.
4. Update the bottom reference links:
   - `[unreleased]: https://github.com/halx/azf_route_viz/compare/v<version>...HEAD`
   - If there was a previous release tag `v<prev>`:
     `[<version>]: https://github.com/halx/azf_route_viz/compare/v<prev>...v<version>`
   - If this is the first release tag:
     `[<version>]: https://github.com/halx/azf_route_viz/releases/tag/v<version>`

### 5. Verify Before Committing

Run formatting and test checks in the active Python environment:
```bash
git diff --check
pytest -v
```
All tests and checks must pass before committing.

### 6. Commit, Tag, and Push to `origin`

Stage the release files, commit, create an annotated tag, and push both the branch and tag to `origin`:
```bash
git add CHANGELOG.md azf_route_viz/version.py tests/test_fastapi_service.py
git commit -m "Release v<version>"
git tag -a "v<version>" -m "Release v<version>"
git push origin main
git push origin "v<version>"
```
(If other release-scoped files were modified per user confirmation, include them in `git add`.)

### 7. Confirm Release State

Verify clean status and published commit/tag:
```bash
git status -sb
git log -n 2 --oneline --decorate
```
Report the released version (`v<version>`), commit hash, pushed tag, and summary of `CHANGELOG.md` entries to the user.

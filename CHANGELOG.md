# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Unit tests for registry refresh, cache and lookup, backend switching,
  `sync` branches including `--check`, and HTTP handler validation.

### Changed

- Tests split by domain under `tests/` with a shared `tests/support.py`
  loader.
- CI uses `actions/checkout@v7` and `actions/setup-python@v7`, which run on
  Node.js 24 and remove the Node.js 20 deprecation warnings.

### Fixed

- Test workflow pinned to `ubuntu-24.04`; `ubuntu-latest` now resolves to
  Ubuntu 26.04, where Python 3.8 is not available.

## [0.2.0] - 2026-12-17

### Added

- `install.sh` makes `mullmux.py` executable and symlinks it to
  `~/.local/bin/mullmux` (an existing regular file at that path is left
  unchanged).
- README contributing policy: external pull requests are not merged; issues
  and forks are welcome.

### Changed

- README commands use `mullmux <command>`; `python3 mullmux.py <command>`
  remains supported.

## [0.1.0] - 2026-12-17

### Added

- Single OpenAI-compatible endpoint on `127.0.0.1:8080` in front of llama.cpp,
  Ollama and Strata.
- Managed llama.cpp router process on `127.0.0.1:8081` with `--models-max 1`.
- On-demand Ollama model unload (`keep_alive: 0`) and router stop before
  backend switches.
- Strata model lifecycle through `/load` and `/unload`, waiting for RAM and
  VRAM release before the next backend starts.
- Serialized backend switches; requests on the old backend are drained first.
- Commands `serve`, `list`, `sync` (`--check`), `status` and `--version`.
- `sync` writes the VS Code model list and checks the OpenCode model list; model
  names carry the backend as suffix.
- Strata and binary paths configurable through `MULLMUX_*` environment
  variables; the systemd unit reads `~/.config/mullmux/env`.
- `install.sh` and `mullmux.service` systemd user unit template.
- Unit tests and GitHub Actions workflow (Python 3.8 and 3.12).
- Apache License 2.0.

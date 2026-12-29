# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-29

### Added

- `mullmux bench [model ...]` loads models through the muxer and measures
  decode throughput with a fixed prompt (three runs, median), storing integers
  in `~/.config/mullmux/measurements.json`: llama.cpp and Ollama use server
  timings, Strata uses wall clock and `usage.completion_tokens`.
- `mullmux list` shows `t/s`, `Size` (GB) and `Arch` (MoE/Dense) per model.
- `mullmux unload` releases GPU memory without stopping the service: it
  unloads a loaded Strata model and all Ollama models and stops the router,
  which the next request starts again.
- `mullmux sync` writes the OpenCode model list as well: per model
  `capabilities` (`tools`, `input`, `reasoning`) and `limit`, with a backup;
  unmanaged fields stay intact.
- Preset comment metadata `# mullmux: reasoning-efforts = ...` is read into the
  registry and becomes VS Code `supportsReasoningEffort`/
  `defaultReasoningEffort` and OpenCode `capabilities.reasoning.effort`.
- Unit tests for registry refresh, cache and lookup, backend switching,
  `sync` branches including `--check`, and HTTP handler validation.

### Changed

- Display names follow `<Base>:<Params> <Quant> <t/s> <Size> <Arch>
  (<backend>); the backend suffix is `(llama)`, `(ollama)` or `(strata)`.
  Context and the `(text only)` marker were removed from names because
  OpenCode shows context and capabilities in its model popup; Ollama's
  effective `serving_context_length` remains the source for `limit` and
  `maxInputTokens`.
- Model metadata is derived from GGUF/preset paths (including shards,
  projectors and draft models), Ollama `/api/tags` and `/api/show`, and Strata
  launch profiles.
- `mullmux list` and `mullmux status` label the llama.cpp backend `llama`
  instead of the internal id `router`; internal backend ids and
  `--router-port` are unchanged.
- `mullmux list` column headers are English (`Context`, `Size`, `Arch`)
  instead of the mixed German/English labels.
- `mullmux sync --check` compares both clients and prints counts instead of a
  suggested OpenCode block.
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

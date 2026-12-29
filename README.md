# mullmux

**Local multi-LLM muxer: single OpenAI-compatible entry point in front of
`llama.cpp`, Ollama and Strata.**

`mullmux` (Multi-LLM Multiplexer) is a Python tool with no third-party
packages (standard library only) that unifies multiple local inference backends
behind one local API (`127.0.0.1:8080`). It ensures that exactly one backend
holds your GPU VRAM and system RAM at a time by loading and unloading models on
demand.

## Why mullmux?

Running multiple local LLM engines side by side usually leads to out-of-memory
crashes or manual service juggling:

- **`llama.cpp`** has no native unload endpoint — mullmux owns and manages the
  `llama.cpp` router process directly (`127.0.0.1:8081`).
- **Ollama** keeps models resident in memory — mullmux unloads active Ollama
  models on demand (`keep_alive: 0`) before switching.
- **Strata** (`127.0.0.1:8090`) stays running while mullmux handles the model
  lifecycle through Strata's own `/load` and `/unload` endpoints.
- Client requests wait while the backend switch runs; a lock serialises
  switches, so requests on the old backend are drained first.

Clients like **VS Code**, **OpenCode** or scripts only ever talk to
`127.0.0.1:8080` and can select models from any backend in one model list.

## Features

- **Unified OpenAI-compatible API:** one local endpoint on `127.0.0.1:8080`.
- **Serialized backend switch:** exactly one backend holds GPU VRAM and RAM at
  a time; models are loaded and unloaded on demand.
- **IDE and tool sync:** writes the VS Code and OpenCode model lists
  (`mullmux.py sync`) with generated names carrying parameters, quantization,
  context, measured throughput, size and architecture.
- **Built-in throughput benchmark:** `mullmux bench` measures decode speed
  through the muxer and stores it for names and lists.
- **Standard library only:** no `pip install` or virtual environment; the
  external backends (`llama`, Ollama, optionally `strata`) are still required.

## Architecture

```text
  Clients (VS Code, OpenCode, scripts)
                 |
                 v
      +---------------------+
      |   mullmux (:8080)   |
      +----------+----------+
                 |
     +-----------+-----------+
     v           v           v
 llama.cpp     Ollama      Strata
  (:8081)    (:11434)     (:8090)
  router     on-demand    server kept,
  (child)    unload      /load + /unload
```

## Requirements

- Python 3.8+ — standard library only, no packages.
- The llama.cpp `llama` binary at `~/.local/bin/llama` with
  `serve --models-preset` support. Tested with build b13083.
- A router preset file at `~/.config/llama.cpp/models.ini`. The section name is
  the model ID. See [`models.ini.example`](models.ini.example).
- Ollama is optional. Without it only the llama.cpp presets are listed.
- Strata is optional. The `strata` binary at `~/.local/bin/strata` with a model
  pack below the data directory; mullmux starts it with `launch --no-tui` and
  uses `/load` and `/unload`. The launch arguments are configurable through
  environment variables, see [Configuration](#configuration).

## Install

```bash
./install.sh
```

`install.sh` makes `mullmux.py` executable, symlinks it to
`~/.local/bin/mullmux` (when that path is not already a regular file), renders
`mullmux.service` with the absolute path of this checkout, writes it to
`~/.config/systemd/user/`, runs `daemon-reload`, and enables and starts the
service. Re-run it after moving the checkout. Make sure `~/.local/bin` is in
your `PATH` to use the `mullmux` command.

The unit starts with the user session (`Linger=no` means it does not start at
boot). Check it with:

```bash
systemctl --user status mullmux
```

## Quick start

With a llama.cpp preset in `~/.config/llama.cpp/models.ini` (see
[`models.ini.example`](models.ini.example)):

```bash
./install.sh            # install the service and start mullmux
mullmux list            # see every model from every backend in one table
mullmux sync            # write the VS Code and OpenCode model lists
```

Then pick any model in VS Code or OpenCode, or call the OpenAI-compatible
endpoint directly — the model ID selects the backend, and mullmux loads and
unloads models as needed:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "<model-id>", "messages": [{"role": "user", "content": "Hello"}]}'
```

Example `mullmux list` output (example values):

```text
ID              Backend  Context  t/s  Size    Arch   Vision  Tools  Thinking
--------------  -------  -------  ---  ------  -----  ------  -----  --------
demo-12b-q4     llama    98304    80   8.0GB   Dense  ja      ja     ja
demo-27b        ollama   98304    39   18.0GB  MoE    ja      ja     ja
demo-35b-xl     strata   98304    90   38.3GB  MoE    ja      ja     ja
```

`t/s` appears after `mullmux bench`; run `mullmux sync` afterwards so the
model lists carry the measured value.

## Configuration

Optional environment variables. The systemd unit reads
`~/.config/mullmux/env` when the file exists (`KEY=value` per line).

| Variable | Default | Purpose |
|---|---|---|
| `MULLMUX_LLAMA_BIN` | `~/.local/bin/llama` | llama.cpp binary |
| `MULLMUX_STRATA_BIN` | `~/.local/bin/strata` | Strata binary |
| `MULLMUX_STRATA_DATA_DIR` | `~/models-strata` | Strata data directory |
| `MULLMUX_STRATA_FAMILY` | `qwen4-35b-a3b` | Strata model family |
| `MULLMUX_STRATA_MODEL` | `UD-Q4_K_XL` | Strata model variant |
| `MULLMUX_STRATA_CONTEXT` | `96k` | Strata context size |
| `MULLMUX_STRATA_VISION` | `on` | Strata vision (`on`/`off`) |
| `MULLMUX_STRATA_MTP` | `on` | Strata MTP (`on`/`off`) |

## Commands

```bash
mullmux serve              # run mullmux (default), ports 8080/8081
mullmux list               # model registry: context, t/s, size, architecture
mullmux sync               # write VS Code and OpenCode model lists
mullmux sync --check       # check without writing
mullmux bench [model ...]  # measure decode throughput (default: all models)
mullmux status             # what each backend currently holds
mullmux unload             # release GPU memory; the next request reloads
mullmux --version          # print the version
```

`python3 mullmux.py <command>` works the same way. `serve` also accepts
`--port` and `--router-port`. `list` and `status` label the llama.cpp backend
`llama`; internally the backend id and the `--router-port` option keep the name
`router` for the llama.cpp router process.

## Model sources

The registry is derived at runtime from three sources, never from a separate
list:

- `~/.config/llama.cpp/models.ini` — presets, loaded when the router starts.
- The Ollama daemon's model list at `127.0.0.1:11434`.
- The newest Strata launch profile in `~/.local/state/strata/launch/` for port
  8090 (id, context, vision), or the running server's `/health` when no profile
  matches. The model stays listed while the server is stopped.

`sync` writes `~/.config/Code/User/chatLanguageModels.json` and
`~/.config/opencode/opencode.jsonc`, each with a backup when the list changes;
`sync --check` only compares. Both clients show the models under provider
`mullmux`. Each model name is generated from the registry metadata:

```text
<Base>:<Params> <Quant> <t/s> <Size> <Arch> (<backend>)
Gemma-4:12B Q4_K_M 81t/s 8.0GB Dense (ollama)
```

The `t/s` token appears once `mullmux bench` has measured the model; the
backend suffix is `(llama)`, `(ollama)` or `(strata)`, replacing the earlier
`(llama.cpp)`, `(Ollama)` and `(Strata)`. Context and capabilities are not
part of the name: OpenCode shows them in its model popup, and VS Code gets
`maxInputTokens`/`maxOutputTokens` and the capability fields from `sync`.
For Ollama, `limit`/`maxInputTokens` still use the effective
`serving_context_length` reported by the daemon, not the model maximum.

Size in GB (decimal) sums the files the backend actually loads: for llama.cpp
the preset paths (`model` including shards, `mmproj`, `model-draft`), for Ollama
the `/api/tags` size, and for Strata the launch profile files (pack, model
shards, projector and MTP directory). Architecture is `MoE` when the GGUF or
Ollama metadata lists experts, otherwise `Dense`; Strata uses its expert flags.
For VS Code `sync` sets `toolCalling`, `vision`, `thinking`, `maxInputTokens`,
`maxOutputTokens` and, when the preset declares them, `supportsReasoningEffort`
and `defaultReasoningEffort`. For OpenCode it writes `capabilities` (`tools`,
`input`, `reasoning`) and `limit` per model and keeps fields it does not manage,
such as `compatibility.reasoningField`. OpenCode is written as JSON, so comments
in `opencode.jsonc` are not preserved. Run `sync` after every preset change,
every `ollama pull` and every `bench` run.

## Benchmark

`mullmux bench [model ...]` loads each model through the muxer (default: all
models) and measures decode throughput with the same prompt, three runs and the
median:

- llama.cpp: `timings.predicted_per_second` from the router response.
- Ollama: `eval_count / eval_duration` from its native `/api/generate`.
- Strata: wall clock around the response divided by `usage.completion_tokens`;
  Strata reports no engine timing, so prefill and HTTP overhead remain in the
  value and it reads slightly lower than the pure decode rate.

The result is stored as an integer per model ID in
`~/.config/mullmux/measurements.json`; `mullmux list` and `mullmux sync` read
that file. Measuring loads the models one after another, so a full run takes
several minutes.

llama.cpp rejects unknown keys in a preset, so mullmux metadata lives in a
comment inside the preset:

```ini
# mullmux: reasoning-efforts = low,medium,high
```

The list holds the effort levels the model's chat template accepts; it becomes
VS Code `supportsReasoningEffort` and OpenCode `capabilities.reasoning.effort`.
`reasoning-effort` stays the llama.cpp default and becomes
`defaultReasoningEffort` when it is in the list. See
[`models.ini.example`](models.ini.example).

## Switching

- A request for a llama.cpp preset unloads Strata and all Ollama models
  (`keep_alive: 0`) and starts the router if it is not running.
- A request for an Ollama model unloads Strata and stops the router and its
  model process.
- A request for a Strata model stops the router, unloads all Ollama models,
  starts the Strata server with `launch --no-tui` if needed, and calls
  `POST /load`. The request waits until the model is loaded.
- Before any other backend starts, `POST /unload?wait=1` is called. Strata
  holds the whole model in RAM, so mullmux waits until `/health` reports
  `loaded: false` and VRAM is back under 2 GiB.
- A lock serialises switches; requests on the old backend are drained first.
- The router runs with `--models-max 1`: one preset in memory, switching
  presets reloads the model.

## Strata

mullmux controls Strata through HTTP, not by killing the server:

```bash
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
  'http://127.0.0.1:8090/unload?wait=1'   # give RAM and VRAM back
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
  'http://127.0.0.1:8090/load'            # blocks until the model is loaded
```

Both endpoints require a JSON body and accept local clients only
(`--access local`). `?wait=<seconds>` bounds the wait for a running turn
(default 300 s). `/unload` returns after the engine exited; the kernel then
releases the RAM, which can take a few more seconds.

The instance mullmux starts:

```bash
strata launch --family qwen4-35b-a3b --model UD-Q4_K_XL \
  --data-dir /path/to/models-strata \
  --context 96k --vision on --mtp on --tune skip --access local \
  --port 8090 --no-tui
```

It reports 98 304 tokens of context. mullmux advertises
`maxInputTokens = 98304 - 8192 = 90112` and `maxOutputTokens = 8192`.
Override the arguments with the `MULLMUX_STRATA_*` variables when your
installation differs.

Monitoring without the `launch` TUI:

```bash
strata status                                       # instance and GPU state
strata monitor --url http://127.0.0.1:8090          # live view, read-only
strata monitor --url http://127.0.0.1:8090 --once --json   # one snapshot
strata launch --status --output json                # ports, profiles, state
```

`strata tune auto <model>` measures single-knob changes and saves the result as
a preset that is applied at every start. Run `strata tune auto --plan <model>`
first: it starts nothing and prints the knobs and the expected duration
(`quick` about 20 minutes). For this model the quick plan tries only a larger KV
residency in VRAM; the loaded model left 33 MiB of VRAM free, so that knob has
no room next to the expert cache.

## Logs and troubleshooting

```bash
journalctl --user -u mullmux -f
```

- **Service exits immediately after a move or rename:** the installed unit
  still points at the old path. Re-run `./install.sh`.
- **Preset changes have no effect:** the router reads `models.ini` only at
  start. Restart mullmux: `systemctl --user restart mullmux`.
- **`llama update --help`** triggers an update immediately. Never use it to
  read help.
- **Port already in use:** check `ss -ltnp | grep -E '8080|8081|8090'`. Do not
  run a second router on 8081 while mullmux owns it.
- **Strata reports no GPU (`hipGetDeviceCount() = 0`):** the user must be in the
  `render` group and `/dev/kfd` must be readable. llama.cpp does not show this
  because it uses Vulkan.
- **Strata does not unload:** check `curl -s http://127.0.0.1:8090/health` and
  the engine log at `~/.local/state/strata/launch/<profile>.engine.log`.
- **Do not kill processes with `pkill -f`:** the pattern matches the calling
  command line. Use a PID file and `kill $(cat <file>)`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Files

| File | Purpose |
|---|---|
| `mullmux.py` | the muxer |
| `mullmux.service` | systemd unit template, `__PROJECT_DIR__` is replaced by `install.sh` |
| `install.sh` | render the unit and (re)start the service |
| `models.ini.example` | preset template, not the live file |
| `tests/` | unit tests for registry parsing and client sync |
| `CHANGELOG.md` | release history ([Keep a Changelog](https://keepachangelog.com/)) |

## Contributing

I do not accept or merge external pull requests; opened pull requests will be
closed without merging, though they are welcome as an illustration of a change
you would like to see. Bug reports and feedback are welcome as GitHub issues.
Forks are welcome under the Apache License 2.0: you can use, modify and
maintain your own copy.

## License

Copyright 2026 tlindig

Apache License 2.0, see [LICENSE](LICENSE).

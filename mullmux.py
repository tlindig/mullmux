#!/usr/bin/env python3
# Copyright 2026 tlindig
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""mullmux - local multi-LLM muxer: one OpenAI-compatible endpoint for llama.cpp, Ollama and Strata.

Clients (OpenCode, VS Code) talk to 127.0.0.1:8080. mullmux owns the
llama.cpp router (127.0.0.1:8081) and unloads Ollama models on demand,
because llama.cpp has no unload endpoint. Strata (127.0.0.1:8090) keeps its
server running and is loaded and unloaded through its own /load and /unload
endpoints. Exactly one backend holds the GPU and the RAM at a time.

Subcommands:
  serve   run the HTTP server (default)
  list    print the model registry (llama.cpp presets + Ollama + Strata)
  sync    write the VS Code and OpenCode model lists
  bench   measure decode throughput and store it for names and lists
  status  print what each backend currently holds

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

__version__ = "0.2.0"

HOME = Path.home()
PRESET_FILE = HOME / ".config" / "llama.cpp" / "models.ini"
MEASUREMENTS_FILE = HOME / ".config" / "mullmux" / "measurements.json"
VSCODE_JSON = HOME / ".config" / "Code" / "User" / "chatLanguageModels.json"
OPENCODE_JSONC = HOME / ".config" / "opencode" / "opencode.jsonc"
LLAMA_BIN = Path(
    os.environ.get("MULLMUX_LLAMA_BIN", str(HOME / ".local" / "bin" / "llama"))
)
STRATA_BIN = Path(
    os.environ.get("MULLMUX_STRATA_BIN", str(HOME / ".local" / "bin" / "strata"))
)
STRATA_DATA_DIR = os.environ.get(
    "MULLMUX_STRATA_DATA_DIR", str(HOME / "models-strata")
)
# Strata model id (model_name in `strata models list --json`) -> catalog family and
# size for `strata launch`. One Strata server on STRATA_PORT serves one model at a time.
STRATA_TARGETS = {
    "qwen4-35b-a3b-ud-q4_k_xl": ("qwen4-35b-a3b", "UD-Q4_K_XL"),
    "nemochonk-ultra": ("nemochonk", "Ultra"),
}
STRATA_CONTEXT = os.environ.get("MULLMUX_STRATA_CONTEXT", "96k")
STRATA_VISION = os.environ.get("MULLMUX_STRATA_VISION", "on")
STRATA_MTP = os.environ.get("MULLMUX_STRATA_MTP", "on")

OLLAMA = "http://127.0.0.1:11434"
OLLAMA_PORT = 11434
STRATA_PORT = 8090
STRATA_URL = "http://127.0.0.1:%d" % STRATA_PORT
MULLMUX_HOST = "127.0.0.1"
MULLMUX_PORT = 8080
ROUTER_PORT = 8081
CHAT_URL = "http://127.0.0.1:%d/v1/chat/completions" % MULLMUX_PORT

MAX_OUTPUT_TOKENS = 8192
REGISTRY_TTL = 120.0
ROUTER_START_TIMEOUT = 240.0
STOP_TIMEOUT = 45.0
REQUEST_TIMEOUT = 1800.0
SWITCH_WAIT_TIMEOUT = 900.0
STRATA_LOAD_TIMEOUT = 600.0
STRATA_UNLOAD_TIMEOUT = 300.0
STRATA_SETTLE_TIMEOUT = 60.0
STRATA_VRAM_FREE_MIB = 2048

THROUGHPUT_PROMPT = (
    "Schreibe die Zahlen von 1 bis 200 als eine Zeile, durch Kommas getrennt."
)
BENCH_RUNS = 3
BENCH_MAX_TOKENS = 256
BENCH_PAUSE = 1.0

LOG_LOCK = threading.Lock()


def log(message):
    with LOG_LOCK:
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), message))
        sys.stderr.flush()


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@dataclass
class Model:
    id: str
    backend: str  # "router" | "ollama" | "strata"
    context: int
    vision: bool
    tools: bool
    thinking: bool
    efforts: tuple = ()
    default_effort: str = ""
    label: str = ""
    quant: str = ""
    size_gb: float = 0.0
    arch: str = ""
    tok_s: int = 0

    def openai(self):
        caps = ["completion"]
        if self.tools:
            caps.append("tools")
        if self.vision:
            caps.append("vision")
        if self.thinking:
            caps.append("thinking")
        entry = {
            "id": self.id,
            "object": "model",
            "created": 0,
            "owned_by": {
                "router": "llamacpp",
                "ollama": "ollama",
                "strata": "strata",
            }.get(self.backend, self.backend),
            "capabilities": caps,
            "context_length": self.context,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }
        return entry


def http_json(url, payload=None, timeout=10.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


# llama.cpp rejects unknown keys in a preset, so mullmux metadata lives in
# comments: `# mullmux: reasoning-efforts = low,medium,high`.
PRESET_META_RE = re.compile(r"^[#;]\s*mullmux\s*:\s*([A-Za-z0-9_-]+)\s*=\s*(.+)$")


def parse_efforts(value):
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


# --------------------------------------------------------------------------- #
# Model metadata (size, quant, architecture) and throughput measurements
# --------------------------------------------------------------------------- #

# Brand names whose spelling cannot be derived from a lowercase Ollama tag.
BRAND_CASE = {"mimo": "MiMo"}
PARAMS_SUFFIX_RE = re.compile(
    r"-(\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?)$", re.IGNORECASE
)
QUANT_RE = re.compile(r"(?:^|-)((?:IQ|Q)\d+(?:_[A-Za-z0-9]+)+)(?:-|\.|$)")
SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
STRATA_PATH_FLAGS = (
    "--pack",
    "--native",
    "--native-dense-gguf",
    "--ple-gguf",
    "--expert-profile",
)


def normalize_model_base(raw):
    """Display form of a model base name: gemma4 -> Gemma-4, mimo-v2.6 -> MiMo-v2.6."""
    parts = []
    for token in (raw or "").split("-"):
        if not token:
            continue
        match = re.match(r"^([A-Za-z]+)(\d.*)$", token)
        if match and not (len(match.group(1)) == 1 and match.group(1).lower() == "v"):
            prefix, version = match.groups()
            parts.append(
                BRAND_CASE.get(prefix.lower(), prefix[:1].upper() + prefix[1:])
            )
            parts.append(version)
        elif re.match(r"^v\d", token):
            parts.append(token)
        elif token.lower() in BRAND_CASE:
            parts.append(BRAND_CASE[token.lower()])
        elif token[:1].isalpha():
            parts.append(token[:1].upper() + token[1:])
        else:
            parts.append(token)
    return "-".join(parts)


def split_params(text):
    """Split a trailing parameter token: 'Qwen4-35B-A3B' -> ('Qwen4', '35B-A3B')."""
    match = PARAMS_SUFFIX_RE.search(text or "")
    if not match:
        return text or "", ""
    return text[: match.start()], match.group(1).upper()


def quant_from_name(name):
    match = QUANT_RE.search(Path(str(name)).name)
    return match.group(1).upper() if match else ""


def expand_shards(path):
    text = str(path)
    match = SHARD_RE.match(text)
    if not match:
        return [text]
    return [
        "%s-%05d-of-%s.gguf" % (match.group(1), index, match.group(3))
        for index in range(1, int(match.group(3)) + 1)
    ]


def preset_files(config):
    paths = []
    if config.get("model"):
        paths.extend(expand_shards(config["model"]))
    for key in ("mmproj", "model-draft"):
        if config.get(key):
            paths.append(config[key])
    return paths


def path_size_bytes(path):
    path = Path(str(path))
    try:
        if path.is_dir():
            total = 0
            for item in path.rglob("*"):
                if item.is_file():
                    with contextlib.suppress(OSError):
                        total += item.stat().st_size
            return total
        return path.stat().st_size
    except OSError:
        return 0


def total_size_gb(paths):
    seen = set()
    total = 0
    for path in paths:
        if not path:
            continue
        resolved = os.path.realpath(str(path))
        if resolved in seen:
            continue
        seen.add(resolved)
        total += path_size_bytes(resolved)
    return total / 1e9


def format_context(context):
    if not context:
        return "?"
    if context % 1024 == 0:
        return "%dK" % (context // 1024)
    return str(context)


def format_size(size_gb):
    return "%.1fGB" % size_gb if size_gb else "?"


# GGUF value types: 8 = string, 9 = array, 10/11/12 = 64-bit numbers.
GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def _gguf_string(handle):
    length = struct.unpack("<Q", handle.read(8))[0]
    return handle.read(length).decode("utf-8", "replace")


def _skip_gguf_array(handle):
    element_type = struct.unpack("<I", handle.read(4))[0]
    count = struct.unpack("<Q", handle.read(8))[0]
    if element_type == 8:
        for _ in range(count):
            length = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(length, os.SEEK_CUR)
    elif element_type in GGUF_SIZES:
        handle.seek(count * GGUF_SIZES[element_type], os.SEEK_CUR)
    else:
        raise ValueError("unknown GGUF array type %d" % element_type)


def read_gguf_info(path, count_params=False):
    """Read selected GGUF header fields; arrays are skipped, never loaded."""
    info = {}
    try:
        with Path(path).open("rb") as handle:
            if handle.read(4) != b"GGUF":
                return info
            handle.read(4)  # version
            tensor_count = struct.unpack("<Q", handle.read(8))[0]
            value_count = struct.unpack("<Q", handle.read(8))[0]
            for _ in range(value_count):
                key = _gguf_string(handle)
                value_type = struct.unpack("<I", handle.read(4))[0]
                if value_type == 9:
                    _skip_gguf_array(handle)
                    continue
                if value_type == 8:
                    value = _gguf_string(handle)
                elif value_type in GGUF_FORMATS:
                    value = struct.unpack(
                        GGUF_FORMATS[value_type], handle.read(GGUF_SIZES[value_type])
                    )[0]
                else:
                    return info
                if key in ("general.name", "general.basename", "general.size_label"):
                    info[key] = str(value)
                elif key.endswith(".expert_count"):
                    with contextlib.suppress(TypeError, ValueError):
                        info["expert_count"] = int(value)
            if count_params and "parameter_count" not in info:
                total = 0
                for _ in range(tensor_count):
                    _gguf_string(handle)  # tensor name
                    dimensions = struct.unpack("<I", handle.read(4))[0]
                    elements = 1
                    for _ in range(dimensions):
                        elements *= struct.unpack("<Q", handle.read(8))[0]
                    handle.read(12)  # type (uint32) and offset (uint64)
                    total += elements
                info["parameter_count"] = total
    except (OSError, ValueError, struct.error):
        return {}
    return info


def metadata_is_moe(metadata):
    for key, value in (metadata or {}).items():
        if key == "expert_count" or key.endswith(".expert_count"):
            with contextlib.suppress(TypeError, ValueError):
                if int(value) > 0:
                    return True
    return False


def llama_metadata(config):
    """Display label, quant, size in GB and architecture of a llama.cpp preset."""
    files = preset_files(config)
    model_path = config.get("model")
    shards = expand_shards(model_path) if model_path else []
    info = read_gguf_info(shards[0]) if shards else {}
    name = info.get("general.name") or info.get("general.basename") or ""
    for prefix in ("Ternary-",):
        if name.startswith(prefix):
            name = name[len(prefix):]
    base, params = split_params(name)
    if not params and shards:
        total = sum(
            read_gguf_info(shard, count_params=True).get("parameter_count", 0)
            for shard in shards
        )
        if total:
            params = "%dB" % round(total / 1e9)
    label = normalize_model_base(base) if base else ""
    if label and params:
        label = "%s:%s" % (label, params)
    quant = quant_from_name(model_path) if model_path else ""
    arch = "MoE" if metadata_is_moe(info) else ("Dense" if info else "")
    return label, quant, total_size_gb(files), arch


def parameter_size_label(value):
    match = re.match(r"^([0-9.]+)B$", str(value or "").strip())
    if not match:
        return str(value or "").strip().upper()
    return "%dB" % round(float(match.group(1)))


def load_measurements():
    """Read {model_id: tok/s} from the measurement file; ignore broken data."""
    try:
        data = json.loads(MEASUREMENTS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    measurements = {}
    for model_id, value in data.items():
        if isinstance(value, dict):
            value = value.get("tok_s")
        try:
            rate = int(round(float(value)))
        except (TypeError, ValueError):
            continue
        if rate > 0:
            measurements[str(model_id)] = rate
    return measurements


def save_measurements(measurements):
    MEASUREMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MEASUREMENTS_FILE.write_text(
        json.dumps(measurements, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_presets():
    """Parse models.ini. `[*]` provides defaults for every preset."""
    text = PRESET_FILE.read_text(encoding="utf-8")
    presets = {}
    defaults = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("#", ";")):
            match = PRESET_META_RE.match(line)
            if match and current is not None:
                target = defaults if current == "*" else presets[current]
                target[match.group(1)] = match.group(2).strip()
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if current != "*":
                presets.setdefault(current, {})
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if current == "*":
            defaults[key] = value
        elif current is not None:
            presets[current][key] = value
    for config in presets.values():
        for key, value in defaults.items():
            config.setdefault(key, value)
    return presets


def ollama_models():
    try:
        tags = http_json(OLLAMA + "/api/tags", timeout=5).get("models") or []
    except (OSError, ValueError):
        return []
    models = []
    for entry in sorted(tags, key=lambda item: item.get("name", "")):
        name = entry.get("name") or entry.get("model")
        if not name:
            continue
        try:
            info = http_json(
                OLLAMA + "/api/show", {"name": name}, timeout=15
            )
        except (OSError, ValueError) as error:
            log("registry: /api/show failed for %s: %s" % (name, error))
            continue
        caps = info.get("capabilities") or []
        if "completion" not in caps:
            continue
        model_info = info.get("model_info") or {}
        details = info.get("details") or {}
        serving_context = info.get("serving_context_length")
        if serving_context is None:
            serving_context = next(
                (
                    value
                    for key, value in model_info.items()
                    if key.endswith(".context_length")
                ),
                0,
            )
        label = normalize_model_base(name.split(":", 1)[0])
        params = parameter_size_label(details.get("parameter_size"))
        if params:
            label = "%s:%s" % (label, params)
        size = entry.get("size")
        models.append(
            Model(
                id=name,
                backend="ollama",
                context=int(serving_context or 0),
                vision="vision" in caps,
                tools="tools" in caps,
                thinking="thinking" in caps,
                label=label,
                quant=str(details.get("quantization_level") or ""),
                size_gb=float(size) / 1e9 if size else 0.0,
                arch="MoE" if metadata_is_moe(model_info) else "Dense",
            )
        )
    return models


def strata_cli_models():
    """Installed Strata models from `strata models list --json`."""
    try:
        result = subprocess.run(
            [str(STRATA_BIN), "models", "list", "--json"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        log("strata: `strata models list --json` failed: %s" % error)
        return []
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        log(
            "strata: `strata models list --json` exited %d: %s"
            % (result.returncode, detail[-1] if detail else "no output")
        )
        return []
    try:
        data = json.loads(result.stdout)
    except ValueError as error:
        log("strata: `strata models list --json` returned no JSON: %s" % error)
        return []
    return [
        entry
        for entry in (data.get("models") or [])
        if isinstance(entry, dict) and entry.get("id")
    ]


def strata_config(entry):
    """The run config a `strata models list` entry names (`source_config`)."""
    path = entry.get("source_config")
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        log("strata: cannot read run config %s: %s" % (path, error))
        return {}
    return data if isinstance(data, dict) else {}


def strata_metadata(profile):
    """Display label, quant, size in GB and architecture from a Strata profile."""
    model_name = profile.get("model_name") or ""
    args = profile.get("args") or []
    family, quant = model_name, ""
    match = re.match(r"^(.*?)-ud-(.+)$", model_name)
    if match:
        family, quant = match.group(1), match.group(2).upper()
    base, params = split_params(family)
    label = normalize_model_base(base) if base else ""
    if label and params:
        label = "%s:%s" % (label, params)
    paths = []
    for index, item in enumerate(args):
        if item in STRATA_PATH_FLAGS and index + 1 < len(args):
            paths.append(args[index + 1])
    for flag in ("--model", "--vision", "--dmtp5"):
        if flag in args:
            index = args.index(flag) + 1
            if index < len(args) and not str(args[index]).startswith("--"):
                paths.append(args[index])
    vision_info = profile.get("vision") if isinstance(profile.get("vision"), dict) else {}
    paths.extend(
        [
            profile.get("mmproj") or vision_info.get("mmproj"),
            profile.get("qwen4_mtp") or profile.get("mtp"),
        ]
    )
    arch = (
        "MoE"
        if any(
            flag in args for flag in ("--expert-profile", "--expert-cache", "--dmtp5")
        )
        else ("Dense" if args else "")
    )
    return label, quant, total_size_gb(paths), arch


def strata_models():
    """Installed Strata models from `strata models list --json`."""
    models = []
    for entry in strata_cli_models():
        if entry.get("component_status") not in (None, "present"):
            continue
        model_id = str(entry["id"])
        profile = strata_config(entry)
        label, quant, size_gb, arch = (
            strata_metadata(profile) if profile else ("", "", 0.0, "")
        )
        context = entry.get("context_tokens") or profile.get("context") or 0
        vision = bool(profile.get("vision")) or "--vision" in (
            profile.get("args") or []
        )
        models.append(
            Model(
                id=model_id,
                backend="strata",
                context=int(context),
                vision=vision,
                tools=True,
                thinking=True,
                label=label,
                quant=quant,
                size_gb=size_gb,
                arch=arch,
            )
        )
    return models


class Registry:
    def __init__(self):
        self._lock = threading.Lock()
        self._models = []
        self._by_id = {}
        self._loaded_at = 0.0

    def refresh(self, force=False):
        with self._lock:
            fresh = time.time() - self._loaded_at < REGISTRY_TTL
            if self._models and fresh and not force:
                return list(self._models)
            models = []
            for name, config in read_presets().items():
                efforts = parse_efforts(config.get("reasoning-efforts"))
                default_effort = config.get("reasoning-effort", "")
                label, quant, size_gb, arch = llama_metadata(config)
                models.append(
                    Model(
                        id=name,
                        backend="router",
                        context=int(config.get("c") or 0),
                        vision="mmproj" in config,
                        tools=True,
                        thinking="reasoning-effort" in config or bool(efforts),
                        efforts=efforts,
                        default_effort=default_effort if default_effort in efforts else "",
                        label=label,
                        quant=quant,
                        size_gb=size_gb,
                        arch=arch,
                    )
                )
            models.extend(ollama_models())
            models.extend(strata_models())
            measurements = load_measurements()
            for model in models:
                model.tok_s = measurements.get(model.id, 0)
            self._models = models
            self._by_id = {model.id: model for model in models}
            self._loaded_at = time.time()
            return list(models)

    def get(self, model_id):
        self.refresh()
        with self._lock:
            model = self._by_id.get(model_id)
            if model is None and "/" in model_id:
                model = self._by_id.get(model_id.rsplit("/", 1)[1])
            return model


REGISTRY = Registry()


# --------------------------------------------------------------------------- #
# Process and port helpers
# --------------------------------------------------------------------------- #


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def listening_pids(port):
    try:
        output = subprocess.run(
            ["ss", "-ltnpH", "sport = :%d" % port],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({int(pid) for pid in re.findall(r"pid=(\d+)", output)})


def cmdline(pid):
    try:
        raw = Path("/proc/%d/cmdline" % pid).read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def is_llama(pid):
    args = cmdline(pid)
    return bool(args) and Path(args[0]).name == "llama"


def llama_servers():
    """PIDs of `llama serve` processes, used to clear leftovers."""
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        args = cmdline(pid)
        if args and Path(args[0]).name == "llama" and "serve" in args:
            pids.append(pid)
    return sorted(pids)


def router_url(path):
    return "http://127.0.0.1:%d%s" % (ROUTER_PORT, path)


def router_up():
    try:
        return http_json(router_url("/health"), timeout=2).get("status") == "ok"
    except (OSError, ValueError, urllib.error.URLError):
        return False


def wait_for(predicate, timeout, interval=0.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class BackendError(RuntimeError):
    pass


class RouterProcess:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if router_up():
                return
            if port_in_use(ROUTER_PORT):
                # Somebody else (a benchmark) owns the port but is not ready
                # yet. Give it a moment, then refuse rather than fight over it.
                if wait_for(router_up, 15):
                    return
                raise BackendError(
                    "port %d is occupied by a process that does not answer /health"
                    % ROUTER_PORT
                )
            log("router: starting on port %d" % ROUTER_PORT)
            self.proc = subprocess.Popen(
                [
                    str(LLAMA_BIN),
                    "serve",
                    "--models-preset",
                    str(PRESET_FILE),
                    "--models-max",
                    "1",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(ROUTER_PORT),
                ],
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            if not wait_for(router_up, ROUTER_START_TIMEOUT, interval=1.0):
                raise BackendError("router did not become ready within %.0fs" % ROUTER_START_TIMEOUT)
            log("router: ready")

    def stop(self):
        with self.lock:
            pids = [pid for pid in listening_pids(ROUTER_PORT) if is_llama(pid)]
            if self.proc is not None and self.proc.poll() is None:
                if self.proc.pid not in pids:
                    pids.append(self.proc.pid)
            if not pids:
                self.proc = None
                if not port_in_use(ROUTER_PORT):
                    return
            log("router: stopping pids %s" % pids)
            for pid in pids:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except OSError:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            freed = wait_for(lambda: not port_in_use(ROUTER_PORT), STOP_TIMEOUT)
            if not freed:
                log("router: port %d still busy, killing" % ROUTER_PORT)
                for pid in listening_pids(ROUTER_PORT):
                    if is_llama(pid):
                        with contextlib.suppress(OSError):
                            os.kill(pid, signal.SIGKILL)
                wait_for(lambda: not port_in_use(ROUTER_PORT), 15)
            # A model child can outlive the router and keep VRAM resident.
            leftovers = llama_servers()
            if leftovers:
                log("router: terminating leftover llama processes %s" % leftovers)
                for pid in leftovers:
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGTERM)
                wait_for(lambda: not llama_servers(), 15)
                for pid in llama_servers():
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGKILL)
            self.proc = None
            log("router: stopped")


ROUTER = RouterProcess()


def ollama_loaded():
    try:
        return http_json(OLLAMA + "/api/ps", timeout=5).get("models") or []
    except (OSError, ValueError, urllib.error.URLError):
        return []


def unload_ollama():
    loaded = ollama_loaded()
    if not loaded:
        return
    names = [entry.get("name") or entry.get("model") for entry in loaded]
    log("ollama: unloading %s" % names)
    for name in names:
        try:
            http_json(
                OLLAMA + "/api/generate",
                {"model": name, "keep_alive": 0, "stream": False},
                timeout=60,
            )
        except (OSError, ValueError, urllib.error.URLError) as error:
            log("ollama: unload via API failed for %s: %s" % (name, error))
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["ollama", "stop", name],
                    capture_output=True,
                    timeout=120,
                )
    if not wait_for(lambda: not ollama_loaded(), 60, interval=1.0):
        log("ollama: models still listed in /api/ps")
    time.sleep(1.0)


# --------------------------------------------------------------------------- #
# Strata
# --------------------------------------------------------------------------- #


def strata_state():
    try:
        return http_json(STRATA_URL + "/health", timeout=3)
    except (OSError, ValueError, urllib.error.URLError):
        return None


def strata_up():
    return (strata_state() or {}).get("status") == "ok"


def strata_loaded():
    return bool((strata_state() or {}).get("loaded"))


def vram_used_mib():
    """Highest used VRAM across DRM cards, in MiB (0 when unreadable)."""
    used = 0
    for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
        with contextlib.suppress(OSError, ValueError):
            used = max(used, int(path.read_text().strip()) // (1024 * 1024))
    return used


def strata_target(model_id):
    """Catalog family and size for a Strata model id, plus its installed context."""
    target = STRATA_TARGETS.get(model_id)
    if target is None:
        raise BackendError(
            "strata: no launch target for model %r (known: %s)"
            % (model_id, ", ".join(sorted(STRATA_TARGETS)))
        )
    family, model = target
    context = STRATA_CONTEXT
    for entry in strata_cli_models():
        if str(entry.get("id")) == model_id and entry.get("context_tokens"):
            context = str(entry["context_tokens"])
            break
    return family, model, context


def strata_launch_command(port, model_id=None):
    if model_id is None:
        model_id = next(iter(STRATA_TARGETS))
    family, model, context = strata_target(model_id)
    return [
        str(STRATA_BIN),
        "launch",
        "--family",
        family,
        "--model",
        model,
        "--data-dir",
        STRATA_DATA_DIR,
        "--context",
        context,
        "--vision",
        STRATA_VISION,
        "--mtp",
        STRATA_MTP,
        "--tune",
        "skip",
        "--access",
        "local",
        "--port",
        str(port),
        "--no-tui",
    ]


def strata_stop():
    """Stop the launch-started Strata server on our port (model switch)."""
    if not port_in_use(STRATA_PORT):
        return
    log("strata: stopping the running launch")
    try:
        result = subprocess.run(
            [str(STRATA_BIN), "launch", "--stop"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=STRATA_LOAD_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise BackendError("strata launch --stop failed: %s" % error)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise BackendError(
            "strata launch --stop failed (%d): %s"
            % (result.returncode, detail[-1] if detail else "no output")
        )
    if not wait_for(lambda: not port_in_use(STRATA_PORT), 60, interval=1.0):
        raise BackendError("strata: port %d is still held after stop" % STRATA_PORT)
    log("strata: stopped")


def strata_start(model_id=None):
    """Serve `model_id` on our port; a running other model is stopped first."""
    if model_id is None:
        model_id = next(iter(STRATA_TARGETS))
    state = strata_state() or {}
    if state.get("status") == "ok" and state.get("model") == model_id:
        return
    if state.get("status") == "ok" or port_in_use(STRATA_PORT):
        if state.get("status") != "ok" and wait_for(strata_up, 15):
            state = strata_state() or {}
            if state.get("model") == model_id:
                return
        strata_stop()
    log("strata: starting %s on port %d" % (model_id, STRATA_PORT))
    try:
        result = subprocess.run(
            strata_launch_command(STRATA_PORT, model_id),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=STRATA_LOAD_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise BackendError("strata launch failed: %s" % error)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise BackendError(
            "strata launch failed (%d): %s"
            % (result.returncode, detail[-1] if detail else "no output")
        )
    if not wait_for(strata_up, 60, interval=1.0):
        raise BackendError("strata did not answer /health after launch")
    log("strata: ready")


def strata_load():
    """POST /load blocks until the engine loaded the model or fails."""
    if strata_loaded():
        return
    log("strata: loading the model")
    deadline = time.time() + STRATA_LOAD_TIMEOUT
    while True:
        try:
            http_json(STRATA_URL + "/load", {}, timeout=STRATA_LOAD_TIMEOUT)
            break
        except urllib.error.HTTPError as error:
            if error.code in (409, 503) and time.time() < deadline:
                time.sleep(5.0)
                continue
            raise BackendError("strata /load failed: HTTP %d" % error.code)
        except (OSError, ValueError, urllib.error.URLError) as error:
            raise BackendError("strata /load failed: %s" % error)
    if not wait_for(strata_loaded, 60, interval=1.0):
        raise BackendError("strata did not report the model loaded")
    log("strata: model loaded")


def strata_unload():
    """POST /unload releases RAM and VRAM; the server itself keeps running."""
    if not strata_up() or not strata_loaded():
        return
    log("strata: unloading the model")
    deadline = time.time() + STRATA_UNLOAD_TIMEOUT
    while True:
        try:
            http_json(
                STRATA_URL + "/unload?wait=1", {}, timeout=STRATA_UNLOAD_TIMEOUT
            )
            break
        except urllib.error.HTTPError as error:
            if error.code == 409 and time.time() < deadline:
                time.sleep(5.0)
                continue
            raise BackendError("strata /unload failed: HTTP %d" % error.code)
        except (OSError, ValueError, urllib.error.URLError) as error:
            raise BackendError("strata /unload failed: %s" % error)
    if not wait_for(lambda: not strata_loaded(), 60, interval=1.0):
        raise BackendError("strata still reports the model loaded")
    if not wait_for(
        lambda: vram_used_mib() < STRATA_VRAM_FREE_MIB,
        STRATA_SETTLE_TIMEOUT,
        interval=1.0,
    ):
        log("strata: %.0f MiB VRAM still used after unload" % vram_used_mib())
    log("strata: model unloaded")


def unload_all():
    """Release GPU memory without stopping the service.

    llama.cpp has no unload endpoint, so the router is stopped and the next
    request starts it again. Ollama and Strata models unload through their
    APIs. Only `llama serve` processes are stopped; a benchmark started from
    `llama-server` stays untouched.
    """
    before = vram_used_mib()
    if strata_loaded():
        strata_unload()
    unload_ollama()
    ROUTER.stop()
    if not wait_for(
        lambda: vram_used_mib() < STRATA_VRAM_FREE_MIB,
        STRATA_SETTLE_TIMEOUT,
        interval=1.0,
    ):
        log("unload: %.0f MiB VRAM still used" % vram_used_mib())
    log("unload: VRAM %d -> %d MiB" % (before, vram_used_mib()))
    return 0


# --------------------------------------------------------------------------- #
# Serialized backend switching
# --------------------------------------------------------------------------- #


class BackendSwitcher:
    def __init__(self):
        self.condition = threading.Condition()
        self.current = None
        self.switching = False
        self.active = {"router": 0, "ollama": 0, "strata": 0}

    def acquire(self, target, model_id=None):
        others = [name for name in self.active if name != target]
        started = time.time()
        while True:
            with self.condition:
                while self.switching:
                    self.condition.wait(timeout=1.0)
                if self.current not in (None, target) and sum(
                    self.active[name] for name in others
                ) > 0:
                    if time.time() - started > SWITCH_WAIT_TIMEOUT:
                        raise BackendError(
                            "timeout waiting for in-flight requests on %s"
                            % ", ".join(others)
                        )
                    self.condition.wait(timeout=1.0)
                    continue
                if target == "router":
                    needs_switch = self.current != target or not router_up()
                elif target == "strata":
                    state = strata_state() or {}
                    needs_switch = (
                        self.current != target
                        or state.get("status") != "ok"
                        or not state.get("loaded")
                        or (model_id is not None and state.get("model") != model_id)
                    )
                else:
                    needs_switch = self.current != target
                if not needs_switch:
                    self.active[target] += 1
                    return
                self.switching = True
            try:
                self._switch_to(target, model_id)
            except Exception:
                with self.condition:
                    self.switching = False
                    self.condition.notify_all()
                raise
            with self.condition:
                self.current = target
                self.switching = False
                self.active[target] += 1
                self.condition.notify_all()
            return

    def release(self, target):
        with self.condition:
            self.active[target] -= 1
            if self.active[target] == 0:
                self.condition.notify_all()

    def _switch_to(self, target, model_id=None):
        if target == "router":
            strata_unload()
            unload_ollama()
            ROUTER.start()
        elif target == "strata":
            unload_ollama()
            ROUTER.stop()
            if model_id is None:
                strata_start()
            else:
                strata_start(model_id)
            strata_load()
        else:
            strata_unload()
            ROUTER.stop()
            time.sleep(1.0)

    @contextlib.contextmanager
    def use(self, target, model_id=None):
        self.acquire(target, model_id)
        try:
            yield
        finally:
            self.release(target)


SWITCHER = BackendSwitcher()


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #


def error_body(code, message):
    return {
        "error": {
            "message": message,
            "type": "mullmux_error",
            "code": code,
        }
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mullmux/%s" % __version__

    def log_message(self, fmt, *args):
        log("http %s %s" % (self.address_string(), fmt % args))

    # -- responses -------------------------------------------------------- #

    def send_json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, code, message):
        self.send_json(code, error_body(code, message))

    # -- GET -------------------------------------------------------------- #

    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            if path == "/health":
                return self.send_json(200, {"status": "ok"})
            if path == "/":
                models = REGISTRY.refresh()
                return self.send_json(
                    200,
                    {
                        "service": "mullmux",
                        "version": __version__,
                        "models": len(models),
                        "router_port": ROUTER_PORT,
                    },
                )
            if path == "/v1/models":
                models = REGISTRY.refresh()
                return self.send_json(
                    200,
                    {"object": "list", "data": [model.openai() for model in models]},
                )
            if path.startswith("/v1/models/"):
                model_id = unquote(path[len("/v1/models/") :])
                model = REGISTRY.get(model_id)
                if model is None:
                    return self.send_error_json(404, "unknown model %r" % model_id)
                return self.send_json(200, model.openai())
            if path == "/admin/status":
                return self.send_json(200, status_payload())
            return self.send_error_json(404, "not found")
        except Exception as error:  # keep mullmux alive on unexpected input
            log("GET %s failed: %r" % (path, error))
            return self.send_error_json(500, str(error))

    # -- POST ------------------------------------------------------------- #

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if not path.startswith("/v1/"):
                return self.send_error_json(404, "not found")
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except ValueError:
                return self.send_error_json(400, "request body is not valid JSON")
            model_id = payload.get("model")
            if not model_id:
                return self.send_error_json(400, "missing model")
            model = REGISTRY.get(model_id)
            if model is None:
                known = ", ".join(sorted(item.id for item in REGISTRY.refresh()))
                return self.send_error_json(
                    404, "unknown model %r; known models: %s" % (model_id, known)
                )
            if model_id != model.id:
                payload["model"] = model.id
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            with SWITCHER.use(model.backend, model.id):
                self.proxy(path, body, model.backend)
        except BackendError as error:
            log("backend error: %s" % error)
            self.send_error_json(503, str(error))
        except Exception as error:
            log("POST %s failed: %r" % (path, error))
            with contextlib.suppress(Exception):
                self.send_error_json(502, str(error))

    # -- proxy ------------------------------------------------------------ #

    def proxy(self, path, body, backend):
        ports = {"router": ROUTER_PORT, "ollama": OLLAMA_PORT, "strata": STRATA_PORT}
        port = ports.get(backend, ROUTER_PORT)
        headers = {}
        for key, value in self.headers.items():
            if key.lower() in (
                "host",
                "content-length",
                "connection",
                "transfer-encoding",
                "accept-encoding",
            ):
                continue
            headers[key] = value
        headers["Content-Length"] = str(len(body))
        headers["Accept-Encoding"] = "identity"

        connection = http.client.HTTPConnection(
            "127.0.0.1", port, timeout=REQUEST_TIMEOUT
        )
        try:
            connection.request("POST", path, body=body, headers=headers)
            response = connection.getresponse()
            length = response.getheader("Content-Length")

            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() in (
                    "transfer-encoding",
                    "connection",
                    "keep-alive",
                    "content-length",
                ):
                    continue
                self.send_header(key, value)
            if length is not None:
                self.send_header("Content-Length", length)
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()

            if length is not None:
                remaining = int(length)
                while remaining > 0:
                    chunk = response.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            else:
                while True:
                    chunk = response.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client disconnected during %s" % path)
        finally:
            connection.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# --------------------------------------------------------------------------- #
# Status, list, sync
# --------------------------------------------------------------------------- #


def loaded_router_models():
    try:
        data = http_json(router_url("/models"), timeout=3)
    except (OSError, ValueError, urllib.error.URLError):
        return []
    loaded = []
    for entry in data.get("data") or []:
        status = entry.get("status") or {}
        if status.get("value") == "loaded":
            loaded.append(entry.get("id"))
    return loaded


def status_payload():
    state = strata_state() or {}
    return {
        "mullmux": {
            "version": __version__,
            "port": MULLMUX_PORT,
            "router_port": ROUTER_PORT,
        },
        "llama": {
            "running": router_up(),
            "loaded": loaded_router_models(),
        },
        "ollama": [
            {
                "name": entry.get("name") or entry.get("model"),
                "size": entry.get("size"),
            }
            for entry in ollama_loaded()
        ],
        "strata": {
            "running": state.get("status") == "ok",
            "loaded": bool(state.get("loaded")),
            "model": state.get("model"),
            "context": state.get("max_context"),
        },
    }


def print_list():
    models = REGISTRY.refresh(force=True)
    if not models:
        print("Keine Modelle gefunden.")
        return
    header = ("ID", "Backend", "Kontext", "t/s", "Größe", "Aufbau", "Vision", "Tools", "Thinking")
    rows = [
        (
            model.id,
            BACKEND_LABELS.get(model.backend, model.backend),
            str(model.context or "?"),
            str(model.tok_s or "-"),
            format_size(model.size_gb) if model.size_gb else "-",
            model.arch or "-",
            "ja" if model.vision else "nein",
            "ja" if model.tools else "nein",
            "ja" if model.thinking else "nein",
        )
        for model in models
    ]
    widths = [
        max(len(header[index]), *(len(row[index]) for row in rows))
        for index in range(len(header))
    ]
    line = "  ".join(value.ljust(widths[index]) for index, value in enumerate(header))
    print(line)
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def strip_jsonc(text):
    """Remove // and /* */ comments without touching string contents."""
    out = []
    index = 0
    length = len(text)
    in_string = False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < length:
                out.append(text[index + 1])
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < length and text[index + 1] == "/":
            end = text.find("\n", index)
            index = length if end < 0 else end
            continue
        if char == "/" and index + 1 < length and text[index + 1] == "*":
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


BACKEND_LABELS = {
    "router": "llama",
    "ollama": "ollama",
    "strata": "strata",
}


def display_name(model):
    """Model name for pickers: label quant t/s size arch (backend)."""
    parts = [model.label or model.id]
    if model.quant:
        parts.append(model.quant)
    if model.tok_s:
        parts.append("%dt/s" % model.tok_s)
    if model.size_gb:
        parts.append(format_size(model.size_gb))
    if model.arch:
        parts.append(model.arch)
    parts.append("(%s)" % BACKEND_LABELS.get(model.backend, model.backend))
    return " ".join(parts)


def vscode_entry(model, previous):
    entry = {
        "id": model.id,
        "name": display_name(model),
        "url": previous.get("url") or CHAT_URL,
    }
    if model.tools:
        entry["toolCalling"] = True
    entry["vision"] = bool(model.vision)
    if model.thinking:
        entry["thinking"] = True
    if model.efforts:
        entry["supportsReasoningEffort"] = list(model.efforts)
        if model.default_effort:
            entry["defaultReasoningEffort"] = model.default_effort
    if model.context:
        entry["maxInputTokens"] = model.context - MAX_OUTPUT_TOKENS
    entry["maxOutputTokens"] = MAX_OUTPUT_TOKENS
    return entry


def opencode_entry(model, previous):
    """Build an OpenCode model entry; keep fields mullmux does not manage."""
    entry = dict(previous)
    entry["name"] = display_name(model)
    capabilities = dict(previous.get("capabilities") or {})
    capabilities["tools"] = bool(model.tools)
    capabilities["input"] = ["text", "image"] if model.vision else ["text"]
    if model.efforts:
        capabilities["reasoning"] = {
            "supported": True,
            "effort": list(model.efforts),
            "toggle": True,
        }
    elif model.backend == "router":
        capabilities.pop("reasoning", None)
    entry["capabilities"] = capabilities
    if model.context:
        limit = dict(previous.get("limit") or {})
        limit["context"] = model.context
        limit["input"] = model.context - MAX_OUTPUT_TOKENS
        limit["output"] = MAX_OUTPUT_TOKENS
        entry["limit"] = limit
    return entry


def sync_models(check_only):
    models = REGISTRY.refresh(force=True)
    ids = [model.id for model in models]

    providers = json.loads(VSCODE_JSON.read_text(encoding="utf-8"))
    target = next(
        (item for item in providers if item.get("name") == "mullmux"), None
    )
    if target is None:
        print("VS Code: kein Provider mit name=\"mullmux\" gefunden.", file=sys.stderr)
        return 1

    config = json.loads(strip_jsonc(OPENCODE_JSONC.read_text(encoding="utf-8")))
    opencode_group = (config.get("providers") or {}).get("mullmux")
    if opencode_group is None:
        print(
            "OpenCode: kein Provider providers.mullmux gefunden.", file=sys.stderr
        )
        return 1

    previous = {item.get("id"): item for item in target.get("models") or []}
    proposed = [vscode_entry(model, previous.get(model.id, {})) for model in models]
    changed = proposed != target.get("models")
    added = [item["id"] for item in proposed if item["id"] not in previous]
    removed = [model_id for model_id in previous if model_id not in ids]

    if check_only:
        print(
            "VS Code: %s (%d Einträge, %d neu, %d entfallen)"
            % ("abweichend" if changed else "aktuell", len(proposed), len(added), len(removed))
        )
    elif changed:
        backup = VSCODE_JSON.with_name(
            VSCODE_JSON.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
        )
        shutil.copy2(VSCODE_JSON, backup)
        target["models"] = proposed
        VSCODE_JSON.write_text(
            json.dumps(providers, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            "VS Code: %d Modelle geschrieben, Backup %s"
            % (len(proposed), backup.name)
        )
    else:
        print("VS Code: aktuell, nichts geschrieben (%d Modelle)" % len(proposed))

    previous_models = opencode_group.get("models")
    if not isinstance(previous_models, dict):
        previous_models = {}
    proposed_models = {
        model.id: opencode_entry(model, previous_models.get(model.id) or {})
        for model in models
    }
    changed = proposed_models != previous_models
    added = [model_id for model_id in ids if model_id not in previous_models]
    removed = [model_id for model_id in previous_models if model_id not in ids]
    if check_only:
        print(
            "OpenCode: %s (%d Einträge, %d neu, %d entfallen)"
            % (
                "abweichend" if changed else "aktuell",
                len(proposed_models),
                len(added),
                len(removed),
            )
        )
        if added:
            print("  fehlt: " + ", ".join(added))
        if removed:
            print("  überzählig: " + ", ".join(removed))
    elif changed:
        backup = OPENCODE_JSONC.with_name(
            OPENCODE_JSONC.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
        )
        shutil.copy2(OPENCODE_JSONC, backup)
        opencode_group["models"] = proposed_models
        OPENCODE_JSONC.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            "OpenCode: %d Modelle geschrieben, Backup %s"
            % (len(proposed_models), backup.name)
        )
    else:
        print(
            "OpenCode: aktuell, nichts geschrieben (%d Modelle)"
            % len(proposed_models)
        )
    return 0


# --------------------------------------------------------------------------- #
# Throughput benchmark
# --------------------------------------------------------------------------- #


def bench_warmup(model_id):
    """Load the model through mullmux so the measured calls run warm."""
    http_json(
        CHAT_URL,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Antworte nur mit OK."}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
        },
        timeout=REQUEST_TIMEOUT,
    )


def bench_once(model):
    if model.backend == "ollama":
        response = http_json(
            OLLAMA + "/api/generate",
            {
                "model": model.id,
                "prompt": THROUGHPUT_PROMPT,
                "stream": False,
                "options": {"num_predict": BENCH_MAX_TOKENS, "temperature": 0},
            },
            timeout=600.0,
        )
        count = response.get("eval_count")
        duration = response.get("eval_duration")
        if not count or not duration:
            raise ValueError("Ollama response has no eval timing")
        return count / (duration / 1e9)
    payload = {
        "model": model.id,
        "messages": [{"role": "user", "content": THROUGHPUT_PROMPT}],
        "max_tokens": BENCH_MAX_TOKENS,
        "temperature": 0,
        "stream": False,
    }
    if model.backend == "strata":
        started = time.monotonic()
        response = http_json(CHAT_URL, payload, timeout=600.0)
        elapsed = time.monotonic() - started
        count = (response.get("usage") or {}).get("completion_tokens")
        if not count or elapsed <= 0:
            raise ValueError("Strata response has no completion_tokens")
        return count / elapsed
    response = http_json(CHAT_URL, payload, timeout=600.0)
    rate = (response.get("timings") or {}).get("predicted_per_second")
    if not rate:
        raise ValueError("response has no timings.predicted_per_second")
    return float(rate)


def bench_model(model):
    """Measure three runs; return (median int, raw rates)."""
    try:
        bench_warmup(model.id)
    except Exception as error:
        log("bench: %s warmup failed: %s" % (model.id, error))
        return None, []
    rates = []
    for attempt in range(BENCH_RUNS):
        try:
            rate = bench_once(model)
        except Exception as error:
            log("bench: %s run %d failed: %s" % (model.id, attempt + 1, error))
            rate = None
        if rate:
            rates.append(float(rate))
        time.sleep(BENCH_PAUSE)
    if not rates:
        return None, rates
    return int(round(statistics.median(rates))), rates


def bench_models(model_ids=None):
    models = REGISTRY.refresh(force=True)
    if model_ids:
        selected = []
        for model_id in model_ids:
            model = REGISTRY.get(model_id)
            if model is None:
                print("Unbekanntes Modell: %s" % model_id, file=sys.stderr)
                return 1
            selected.append(model)
        models = selected
    if not models:
        print("Keine Modelle gefunden.")
        return 0
    measurements = load_measurements()
    failures = 0
    for model in models:
        rate, rates = bench_model(model)
        if rate is None:
            failures += 1
            print("%s: keine Messung" % model.id)
            continue
        measurements[model.id] = rate
        save_measurements(measurements)
        print(
            "%s: %dt/s (%s)"
            % (model.id, rate, ", ".join("%.1f" % value for value in rates))
        )
    return 1 if failures else 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def serve():
    global MULLMUX_PORT, ROUTER_PORT

    REGISTRY.refresh(force=True)
    try:
        server = Server((MULLMUX_HOST, MULLMUX_PORT), Handler)
    except OSError as error:
        log(
            "cannot bind %s:%d (%s) - is another server still running?"
            % (MULLMUX_HOST, MULLMUX_PORT, error)
        )
        return 1

    def shutdown(signum, _frame):
        log("signal %d, shutting down" % signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    log(
        "mullmux listening on %s:%d, router port %d, %d models"
        % (MULLMUX_HOST, MULLMUX_PORT, ROUTER_PORT, len(REGISTRY.refresh()))
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        ROUTER.stop()
        log("mullmux stopped")
    return 0


def main(argv=None):
    global MULLMUX_PORT, ROUTER_PORT

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--version", action="version", version="mullmux %s" % __version__
    )
    subparsers = parser.add_subparsers(dest="command")
    serve_parser = subparsers.add_parser("serve", help="run the HTTP server")
    serve_parser.add_argument("--port", type=int, default=MULLMUX_PORT)
    serve_parser.add_argument("--router-port", type=int, default=ROUTER_PORT)
    subparsers.add_parser("list", help="print the model registry")
    sync_parser = subparsers.add_parser("sync", help="write VS Code and OpenCode models")
    sync_parser.add_argument("--check", action="store_true", help="write nothing")
    subparsers.add_parser("status", help="print loaded backend state")
    bench_parser = subparsers.add_parser(
        "bench", help="measure decode throughput into measurements.json"
    )
    bench_parser.add_argument("models", nargs="*", help="model IDs (default: all)")
    subparsers.add_parser(
        "unload", help="release GPU memory without stopping the service"
    )

    args = parser.parse_args(argv)
    command = args.command or "serve"

    if command == "serve":
        MULLMUX_PORT = args.port
        ROUTER_PORT = args.router_port
        return serve()
    if command == "list":
        print_list()
        return 0
    if command == "sync":
        return sync_models(args.check)
    if command == "status":
        print(json.dumps(status_payload(), ensure_ascii=False, indent=2))
        return 0
    if command == "bench":
        return bench_models(args.models)
    if command == "unload":
        return unload_all()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

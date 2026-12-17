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
  sync    write the VS Code model list, check the OpenCode model list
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
VSCODE_JSON = HOME / ".config" / "Code" / "User" / "chatLanguageModels.json"
OPENCODE_JSONC = HOME / ".config" / "opencode" / "opencode.jsonc"
LLAMA_BIN = Path(
    os.environ.get("MULLMUX_LLAMA_BIN", str(HOME / ".local" / "bin" / "llama"))
)
STRATA_BIN = Path(
    os.environ.get("MULLMUX_STRATA_BIN", str(HOME / ".local" / "bin" / "strata"))
)
STRATA_LAUNCH_DIR = HOME / ".local" / "state" / "strata" / "launch"
STRATA_DATA_DIR = os.environ.get(
    "MULLMUX_STRATA_DATA_DIR", str(HOME / "models-strata")
)
STRATA_FAMILY = os.environ.get("MULLMUX_STRATA_FAMILY", "qwen4-35b-a3b")
STRATA_MODEL = os.environ.get("MULLMUX_STRATA_MODEL", "UD-Q4_K_XL")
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


def read_presets():
    """Parse models.ini. `[*]` provides defaults for every preset."""
    text = PRESET_FILE.read_text(encoding="utf-8")
    presets = {}
    defaults = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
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
        context = next(
            (value for key, value in model_info.items() if key.endswith(".context_length")),
            0,
        )
        models.append(
            Model(
                id=name,
                backend="ollama",
                context=int(context or 0),
                vision="vision" in caps,
                tools="tools" in caps,
                thinking="thinking" in caps,
            )
        )
    return models


def strata_profile():
    """Newest Strata launch profile for our port: id, context, vision, thinking."""
    try:
        profiles = sorted(
            STRATA_LAUNCH_DIR.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    for path in profiles:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not data.get("model_name") or not data.get("args"):
            continue  # UI fragments such as *.choices.json carry neither
        if int(data.get("port") or 0) != STRATA_PORT:
            continue
        args = [str(item) for item in data.get("args") or []]
        context = 0
        if "--max-context" in args:
            index = args.index("--max-context") + 1
            if index < len(args):
                with contextlib.suppress(ValueError):
                    context = int(args[index])
        vision = False
        if "--vision" in args:
            index = args.index("--vision") + 1
            vision = index >= len(args) or args[index] != "off"
        return {
            "id": data.get("model_name") or path.stem,
            "context": context,
            "vision": vision,
            "thinking": bool(data.get("thinking") or data.get("effort")),
        }
    return None


def strata_models():
    """List the Strata model even when its server is stopped."""
    profile = strata_profile() or {}
    state = strata_state() or {}
    model_id = state.get("model") or profile.get("id")
    if not model_id:
        return []
    context = state.get("max_context") or profile.get("context") or 0
    return [
        Model(
            id=model_id,
            backend="strata",
            context=int(context),
            vision=bool(state.get("images")) or bool(profile.get("vision")),
            tools=True,
            thinking=bool(profile.get("thinking")),
        )
    ]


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
                models.append(
                    Model(
                        id=name,
                        backend="router",
                        context=int(config.get("c") or 0),
                        vision="mmproj" in config,
                        tools=True,
                        thinking="reasoning-effort" in config,
                    )
                )
            models.extend(ollama_models())
            models.extend(strata_models())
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


def strata_launch_command(port):
    return [
        str(STRATA_BIN),
        "launch",
        "--family",
        STRATA_FAMILY,
        "--model",
        STRATA_MODEL,
        "--data-dir",
        STRATA_DATA_DIR,
        "--context",
        STRATA_CONTEXT,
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


def strata_start():
    """Start the Strata server without a TUI; it keeps running after launch returns."""
    if strata_up():
        return
    if port_in_use(STRATA_PORT):
        if wait_for(strata_up, 15):
            return
        raise BackendError(
            "port %d is occupied by a process that does not answer /health"
            % STRATA_PORT
        )
    log("strata: starting on port %d" % STRATA_PORT)
    try:
        result = subprocess.run(
            strata_launch_command(STRATA_PORT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=STRATA_LOAD_TIMEOUT,
        )
    except subprocess.SubprocessError as error:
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


# --------------------------------------------------------------------------- #
# Serialized backend switching
# --------------------------------------------------------------------------- #


class BackendSwitcher:
    def __init__(self):
        self.condition = threading.Condition()
        self.current = None
        self.switching = False
        self.active = {"router": 0, "ollama": 0, "strata": 0}

    def acquire(self, target):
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
                    )
                else:
                    needs_switch = self.current != target
                if not needs_switch:
                    self.active[target] += 1
                    return
                self.switching = True
            try:
                self._switch_to(target)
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

    def _switch_to(self, target):
        if target == "router":
            strata_unload()
            unload_ollama()
            ROUTER.start()
        elif target == "strata":
            unload_ollama()
            ROUTER.stop()
            strata_start()
            strata_load()
        else:
            strata_unload()
            ROUTER.stop()
            time.sleep(1.0)

    @contextlib.contextmanager
    def use(self, target):
        self.acquire(target)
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
            with SWITCHER.use(model.backend):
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
        "router": {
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
    header = ("ID", "Backend", "Kontext", "Vision", "Tools", "Thinking")
    rows = [
        (
            model.id,
            model.backend,
            str(model.context or "?"),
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
    "router": "llama.cpp",
    "ollama": "Ollama",
    "strata": "Strata",
}


def display_name(model, previous_name):
    base = previous_name or model.id
    for label in BACKEND_LABELS.values():
        suffix = " (%s)" % label
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    label = BACKEND_LABELS.get(model.backend, model.backend)
    return "%s (%s)" % (base, label)


def vscode_entry(model, previous):
    entry = {
        "id": model.id,
        "name": display_name(model, previous.get("name")),
        "url": previous.get("url") or CHAT_URL,
    }
    if model.tools:
        entry["toolCalling"] = True
    entry["vision"] = bool(model.vision)
    if model.thinking:
        entry["thinking"] = True
    if model.context:
        entry["maxInputTokens"] = model.context - MAX_OUTPUT_TOKENS
    entry["maxOutputTokens"] = MAX_OUTPUT_TOKENS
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

    config = json.loads(strip_jsonc(OPENCODE_JSONC.read_text(encoding="utf-8")))
    opencode = (
        ((config.get("providers") or {}).get("mullmux") or {}).get("models") or {}
    )
    missing = [model_id for model_id in ids if model_id not in opencode]
    extra = [model_id for model_id in opencode if model_id not in ids]
    if not missing and not extra:
        print("OpenCode: aktuell (%d Modelle)" % len(opencode))
        return 0

    print(
        "OpenCode: %d fehlen, %d überzählig"
        % (len(missing), len(extra))
    )
    if missing:
        print("  fehlt: " + ", ".join(missing))
    if extra:
        print("  überzählig: " + ", ".join(extra))
    names = {item["id"]: item["name"] for item in proposed}
    print("  Vorschlag für providers.mullmux.models:")
    print('  "models": {')
    for index, model_id in enumerate(ids):
        comma = "," if index < len(ids) - 1 else ""
        print('    "%s": { "name": "%s" }%s' % (model_id, names[model_id], comma))
    print("  }")
    return 0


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
    sync_parser = subparsers.add_parser("sync", help="write VS Code models, check OpenCode")
    sync_parser.add_argument("--check", action="store_true", help="write nothing")
    subparsers.add_parser("status", help="print loaded backend state")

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
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

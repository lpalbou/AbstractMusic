"""The local HTTP server behind the page: a JSON API over `MusicManager`, plus the static files.

One model is resident at a time and one job (a load/download or a generation) runs at a time,
in a background thread the page polls. Everything the page shows about a model comes from
`catalogue`; everything it sends comes back as `MusicManager.generate_audio` keyword arguments.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, Callable, Dict, Optional
from urllib.parse import unquote, urlparse

from ..errors import AbstractMusicError, ModelWeightsMissingError
from ..model_capabilities import MusicModelCapabilitiesRegistry
from . import catalogue
from .engines import credential, make_manager

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
#: Generated clips kept in memory for the page's history.
CLIP_HISTORY = 20


@dataclass
class Job:
    id: str
    kind: str  # "load" | "generate"
    model_id: str
    state: str = "running"  # running | done | error
    started: float = field(default_factory=time.monotonic)
    finished: Optional[float] = None
    error: Optional[str] = None
    needs_download: bool = False
    progress: Dict[str, Any] = field(default_factory=dict)
    clip_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        end = self.finished if self.finished is not None else time.monotonic()
        return {
            "id": self.id, "kind": self.kind, "model_id": self.model_id, "state": self.state,
            "elapsed_s": round(end - self.started, 1), "error": self.error, "needs_download": self.needs_download,
            "progress": dict(self.progress), "clip_id": self.clip_id, "metadata": self.metadata,
        }


@dataclass
class Loaded:
    model_id: str
    backend_kind: str
    manager: Any


class WebUIState:
    """What the server knows: the registry, the resident model, the jobs and the clips."""

    def __init__(self, *, registry: Optional[MusicModelCapabilitiesRegistry] = None, manager_factory: Callable[..., Any] = make_manager) -> None:
        from ..model_capabilities import default_registry

        self.registry = registry if registry is not None else default_registry()
        self.manager_factory = manager_factory
        self.loaded: Optional[Loaded] = None
        self.jobs: Dict[str, Job] = {}
        self.clips: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._busy = threading.Lock()

    # ----------------------------------------------------------------- machine state

    def models(self) -> Any:
        from ..availability import cached_model_ids
        from ..integrations.abstractcore_plugin import _SNAPSHOT_CHECKS, _runtime_installed

        return catalogue.model_entries(
            self.registry,
            installed=_runtime_installed,
            cached=lambda model_id: model_id in cached_model_ids([model_id], snapshot_checks=_SNAPSHOT_CHECKS),
            credential_set=lambda names: credential(*names),
        )

    def form(self, model_id: str) -> Dict[str, Any]:
        return {"model_id": model_id, "fields": catalogue.form_fields(self.registry.capabilities(model_id))}

    def snapshot(self) -> Dict[str, Any]:
        running = next((j.to_dict() for j in self.jobs.values() if j.state == "running"), None)
        return {
            "loaded": {"model_id": self.loaded.model_id, "backend": self.loaded.backend_kind} if self.loaded else None,
            "running": running,
            "clips": [{k: v for k, v in clip.items() if k != "data"} for clip in reversed(self.clips.values())],
        }

    # ----------------------------------------------------------------- jobs

    def start(self, kind: str, model_id: str, work: Callable[[Job], None]) -> Job:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Another job is running; wait for it to finish.")
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, model_id=model_id)
        self.jobs[job.id] = job

        def run() -> None:
            try:
                work(job)
                job.state = "done"
            except ModelWeightsMissingError as error:
                job.state, job.error, job.needs_download = "error", str(error), True
            except Exception as error:  # noqa: BLE001 - reported to the page as is
                job.state, job.error = "error", f"{type(error).__name__}: {error}" if not isinstance(error, AbstractMusicError) else str(error)
            finally:
                job.finished = time.monotonic()
                self._busy.release()

        threading.Thread(target=run, name=f"webui-{kind}", daemon=True).start()
        return job

    def _manager_for(self, model_id: str, job: Job, *, allow_download: bool, api_key: Optional[str], base_url: Optional[str]) -> Any:
        """The resident manager for `model_id`, built (and loaded) when it is not the one resident."""

        if self.loaded is not None and self.loaded.model_id == model_id and not allow_download:
            return self.loaded.manager
        self.unload()
        spec = self.registry.get(model_id)
        kind = spec.backend_kinds[0]

        def progress(stage: str, done: int, total: int) -> None:
            job.progress = {"stage": stage, "done": int(done), "total": int(total)}

        manager = self.manager_factory(kind, model_id, allow_download=allow_download, api_key=api_key, base_url=base_url, progress=progress)
        job.progress = {"stage": "download and load" if allow_download else "load", "done": 0, "total": 0}
        manager.backend.preload()
        self.loaded = Loaded(model_id=model_id, backend_kind=kind, manager=manager)
        return manager

    def load(self, model_id: str, *, allow_download: bool, api_key: Optional[str] = None, base_url: Optional[str] = None) -> Job:
        return self.start("load", model_id, lambda job: self._manager_for(model_id, job, allow_download=allow_download, api_key=api_key, base_url=base_url))

    def generate(self, model_id: str, values: Dict[str, Any], *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> Job:
        fields = catalogue.form_fields(self.registry.capabilities(model_id))
        kwargs = catalogue.request_kwargs(fields, values)
        prompt = str(kwargs.pop("prompt", "") or "")

        def work(job: Job) -> None:
            manager = self._manager_for(model_id, job, allow_download=False, api_key=api_key, base_url=base_url)
            job.progress = {"stage": "generate", "done": 0, "total": 0}
            asset = manager.generate_audio(prompt, **kwargs)
            # The page's request names the model it runs: recorded as such on this surface.
            asset = replace(asset, metadata={**dict(asset.metadata or {}), "model_id_source": "request"})
            clip_id = uuid.uuid4().hex[:12]
            self.clips[clip_id] = {
                "id": clip_id, "model_id": model_id, "prompt": prompt, "mime_type": asset.mime_type,
                "metadata": _jsonable(asset.metadata), "data": bytes(asset.data), "created": time.time(),
            }
            while len(self.clips) > CLIP_HISTORY:
                self.clips.popitem(last=False)
            job.clip_id, job.metadata = clip_id, _jsonable(asset.metadata)

        return self.start("generate", model_id, work)

    def unload(self) -> None:
        if self.loaded is not None:
            try:
                self.loaded.manager.backend.unload()
            finally:
                self.loaded = None


def _jsonable(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------------------------------- HTTP


class WebUIHandler(BaseHTTPRequestHandler):
    state: WebUIState  # set on the server class

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: the CLI prints the URL once
        return

    # -- replies
    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data: bytes, mime: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8") or "{}")
        return payload if isinstance(payload, dict) else {}

    def _static(self, name: str) -> None:
        name = name.strip("/") or "index.html"
        if "/" in name or name.startswith("."):
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        root = resources.files("abstractmusic.webui").joinpath("static")
        path = root.joinpath(name)
        if not path.is_file():
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self._bytes(path.read_bytes(), f"{mime}; charset=utf-8" if mime.startswith("text/") or mime.endswith("javascript") else mime)

    # -- routes
    def do_GET(self) -> None:  # noqa: N802
        parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
        state = self.server.state  # type: ignore[attr-defined]
        try:
            if not parts or parts[0] != "api":
                return self._static("/".join(parts))
            if parts[1:] == ["models"]:
                return self._json({"models": state.models()})
            if len(parts) == 4 and parts[1] == "models" and parts[3] == "form":
                return self._json(state.form(parts[2]))
            if parts[1:] == ["state"]:
                return self._json(state.snapshot())
            if len(parts) == 3 and parts[1] == "jobs":
                job = state.jobs.get(parts[2])
                return self._json(job.to_dict()) if job else self._json({"error": "unknown job"}, HTTPStatus.NOT_FOUND)
            if len(parts) == 3 and parts[1] == "clips":
                clip = state.clips.get(parts[2])
                return self._bytes(clip["data"], clip["mime_type"]) if clip else self._json({"error": "unknown clip"}, HTTPStatus.NOT_FOUND)
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except AbstractMusicError as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:  # noqa: N802
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        state = self.server.state  # type: ignore[attr-defined]
        try:
            body = self._body()
            model_id = str(body.get("model_id") or "")
            api_key, base_url = body.get("api_key") or None, body.get("base_url") or None
            if parts == ["api", "load"]:
                job = state.load(model_id, allow_download=bool(body.get("download")), api_key=api_key, base_url=base_url)
                return self._json(job.to_dict(), HTTPStatus.ACCEPTED)
            if parts == ["api", "generate"]:
                job = state.generate(model_id, dict(body.get("values") or {}), api_key=api_key, base_url=base_url)
                return self._json(job.to_dict(), HTTPStatus.ACCEPTED)
            if parts == ["api", "unload"]:
                state.unload()
                return self._json(state.snapshot())
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except RuntimeError as error:  # a job is already running
            self._json({"error": str(error)}, HTTPStatus.CONFLICT)
        except (AbstractMusicError, ValueError, KeyError) as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, state: Optional[WebUIState] = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, int(port)), WebUIHandler)
    server.state = state if state is not None else WebUIState()  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, open_browser: bool = True) -> int:
    """Run the page until Ctrl-C. Returns the process exit status."""

    server = create_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"AbstractMusic web UI at {url} (Ctrl-C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.state.unload()  # type: ignore[attr-defined]
        server.server_close()
    return 0


__all__ = ["DEFAULT_HOST", "DEFAULT_PORT", "Job", "WebUIHandler", "WebUIState", "create_server", "serve"]

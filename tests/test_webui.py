"""The local web page: the model list and forms come from the registry, jobs run through
`MusicManager`, and the page's files are served from the package."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
import wave

import pytest

from abstractmusic.errors import ModelWeightsMissingError
from abstractmusic.model_capabilities import default_registry
from abstractmusic.types import GeneratedAsset
from abstractmusic.webui import WebUIState, create_server
from abstractmusic.webui.catalogue import form_fields, model_entries, request_kwargs

ACE15 = "ACE-Step/Ace-Step1.5"


def _wav(seconds: float = 0.1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * int(8000 * seconds))
    return buf.getvalue()


class FakeBackend:
    backend_id = "test:fake"

    def __init__(self, model_id: str, *, weights: bool):
        self.model_id = model_id
        self.weights = weights
        self.loaded = False
        self.requests = []

    def get_capabilities(self):
        from abstractmusic.types import MusicBackendCapabilities

        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=default_registry().capabilities(self.model_id))

    def preload(self):
        if not self.weights:
            raise ModelWeightsMissingError(f"{self.model_id} weights are not on this machine")
        self.loaded = True

    def unload(self):
        self.loaded = False

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"seed": 7, "duration_s": request.duration_s, "device": "cpu"})


class Factory:
    def __init__(self):
        self.calls = []
        self.weights = True
        self.backends = []

    def __call__(self, kind, model_id, *, allow_download=False, api_key=None, base_url=None, progress=None):
        from abstractmusic import MusicManager

        self.calls.append({"kind": kind, "model_id": model_id, "allow_download": allow_download, "api_key": api_key, "base_url": base_url})
        backend = FakeBackend(model_id, weights=self.weights or allow_download)
        self.backends.append(backend)
        if progress is not None:
            progress("encode", 1, 1)
        return MusicManager(backend=backend)


@pytest.fixture
def server():
    factory = Factory()
    state = WebUIState(manager_factory=factory)
    srv = create_server("127.0.0.1", 0, state=state)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, raw=False):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as res:
                data = res.read()
                return (res.status, data) if raw else (res.status, json.loads(data))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read())

    def wait(job):
        for _ in range(200):
            if job["state"] != "running":
                return job
            time.sleep(0.02)
            job = call(f"/api/jobs/{job['id']}")[1]
        raise AssertionError("job did not finish")

    yield call, wait, factory, state
    srv.shutdown()
    srv.server_close()


# --------------------------------------------------------------------------- catalogue


@pytest.mark.unit
def test_the_form_is_the_capability_block_in_fields():
    names = [f["name"] for f in form_fields(default_registry().capabilities(ACE15))]
    assert names == ["prompt", "lyrics", "instrumental", "vocal_language", "duration_s", "seed", "num_inference_steps",
                     "bpm", "keyscale", "timesignature", "positive_styles", "composition_plan", "planning"]
    by_name = {f["name"]: f for f in form_fields(default_registry().capabilities(ACE15))}
    duration = dict(by_name["duration_s"])
    assert duration.pop("note").startswith("The result has the requested length")  # the registry's own words, as a tooltip
    assert duration == {"name": "duration_s", "label": "Length (seconds)", "kind": "number", "min": 10.0, "max": 600.0, "default": 30.0, "step": 1,
                        "help": "Length of the result, in seconds."}
    assert by_name["bpm"]["min"] == 30 and by_name["bpm"]["max"] == 300 and by_name["bpm"]["support"] == "a direct input of the model"
    assert by_name["composition_plan"]["advanced"] is True and "hint" in by_name["composition_plan"]["support"]
    # A model that does not sing has no lyrics, instrumental or language field, and no negative prompt.
    sa3 = [f["name"] for f in form_fields(default_registry().capabilities("stabilityai/stable-audio-3-small-music"))]
    assert sa3 == ["prompt", "duration_s", "seed", "num_inference_steps", "guidance_scale", "planning"]
    # Measured adherence is said in words.
    minimax = {f["name"]: f for f in form_fields(default_registry().capabilities("MiniMaxAI/MiniMax-Music3"))}
    assert "followed on" in minimax["bpm"]["support"]


@pytest.mark.unit
def test_form_values_become_manager_keyword_arguments():
    fields = form_fields(default_registry().capabilities(ACE15))
    kwargs = request_kwargs(fields, {"prompt": "p", "lyrics": "", "seed": "12", "duration_s": "30", "bpm": "120.0", "instrumental": False,
                                     "planning": True, "positive_styles": "jazz, piano", "composition_plan": '{"sections": []}'})
    assert kwargs == {"prompt": "p", "seed": 12, "duration_s": 30.0, "bpm": 120, "planning": True, "positive_styles": "jazz, piano", "composition_plan": {"sections": []}}


@pytest.mark.unit
def test_model_entries_report_the_machine_state_per_model():
    entries = model_entries(default_registry(), installed=lambda extra: extra != "heartmula", cached=lambda m: m == ACE15, credential_set=lambda names: False)
    by_id = {e["id"]: e for e in entries}
    assert set(by_id) == {s.id for s in default_registry().find_models(include_unrunnable=False)}
    assert by_id[ACE15]["state"] == {"remote": False, "installed": True, "extra": "acestep15", "weights_present": True}
    heart = by_id["HeartMuLa/HeartMuLa-oss-3B-happy-new-year"]["state"]
    assert heart["installed"] is False and heart["weights_present"] is None  # not checked without the runtime
    eleven = by_id["elevenlabs/music_v1"]
    assert eleven["state"] == {"remote": True, "api_key_env": ["ELEVENLABS_API_KEY"], "api_key_set": False}
    assert by_id[ACE15]["licence"]["commercial_use"] == "allowed" and by_id[ACE15]["download_gb"] == 6.33 and by_id[ACE15]["sings"] is True


# --------------------------------------------------------------------------- server


@pytest.mark.unit
def test_the_page_and_its_files_are_served(server):
    call = server[0]
    status, html = call("/", raw=True)
    assert status == 200 and b"<title>AbstractMusic</title>" in html
    assert call("/app.js", raw=True)[0] == 200 and call("/style.css", raw=True)[0] == 200
    assert call("/../pyproject.toml", raw=True)[0] == 404
    status, data = call("/api/models")
    assert status == 200 and any(m["id"] == ACE15 for m in data["models"])
    status, form = call(f"/api/models/{urllib.request.quote(ACE15, safe='')}/form")
    assert status == 200 and form["fields"][0]["name"] == "prompt"


@pytest.mark.unit
def test_generate_loads_the_model_runs_the_manager_and_serves_the_clip(server):
    call, wait, factory, state = server
    status, job = call("/api/generate", {"model_id": ACE15, "values": {"prompt": "warm synth pop", "duration_s": "12", "seed": "3", "lyrics": "[verse]\nla"}})
    assert status == 202
    job = wait(job)
    assert job["state"] == "done", job
    assert factory.calls == [{"kind": "acestep15", "model_id": ACE15, "allow_download": False, "api_key": None, "base_url": None}]
    request = factory.backends[0].requests[0]
    assert (request.prompt, request.duration_s, request.seed, request.lyrics) == ("warm synth pop", 12.0, 3, "[verse]\nla")
    assert job["metadata"]["seed"] == 7
    status, audio = call(f"/api/clips/{job['clip_id']}", raw=True)
    assert status == 200 and audio[:4] == b"RIFF"
    snap = call("/api/state")[1]
    assert snap["loaded"] == {"model_id": ACE15, "backend": "acestep15"} and snap["clips"][0]["prompt"] == "warm synth pop"
    # The resident model is reused; a second generation builds no second backend.
    job = wait(call("/api/generate", {"model_id": ACE15, "values": {"prompt": "again", "duration_s": "10"}})[1])
    assert job["state"] == "done" and len(factory.backends) == 1
    call("/api/unload", {})
    assert call("/api/state")[1]["loaded"] is None and factory.backends[0].loaded is False


@pytest.mark.unit
def test_a_request_the_model_cannot_honour_is_an_error_not_a_crash(server):
    call, wait, factory, _ = server
    job = wait(call("/api/generate", {"model_id": ACE15, "values": {"prompt": "x", "duration_s": "5"}})[1])
    assert job["state"] == "error" and "at least 10 s" in job["error"] and job["needs_download"] is False
    assert factory.backends[0].requests == []


@pytest.mark.unit
def test_missing_weights_are_reported_and_download_is_explicit(server):
    call, wait, factory, _ = server
    factory.weights = False
    job = wait(call("/api/generate", {"model_id": ACE15, "values": {"prompt": "x", "duration_s": "12"}})[1])
    assert job["state"] == "error" and job["needs_download"] is True
    assert factory.calls[-1]["allow_download"] is False
    job = wait(call("/api/load", {"model_id": ACE15, "download": True})[1])
    assert job["state"] == "done" and factory.calls[-1]["allow_download"] is True
    assert call("/api/state")[1]["loaded"]["model_id"] == ACE15


@pytest.mark.unit
def test_one_job_at_a_time_and_unknown_routes(server):
    call, wait, factory, state = server
    started = threading.Event()
    release = threading.Event()

    def slow(job):
        started.set()
        release.wait(5)

    state.start("load", ACE15, slow)
    started.wait(2)
    status, body = call("/api/load", {"model_id": ACE15})
    assert status == 409 and "Another job" in body["error"]
    release.set()
    assert call("/api/nothing")[0] == 404 and call("/api/jobs/zzz")[0] == 404 and call("/api/clips/zzz")[0] == 404
    assert call("/api/models/not%2Fa-model/form")[0] == 400


@pytest.mark.unit
def test_cli_has_the_webui_command(monkeypatch):
    from abstractmusic import cli

    seen = {}
    monkeypatch.setattr("abstractmusic.webui.serve", lambda host, port, *, open_browser: seen.update(host=host, port=port, open_browser=open_browser) or 0)
    assert cli.main(["webui", "--port", "9000", "--no-open"]) == 0
    assert seen == {"host": "127.0.0.1", "port": 9000, "open_browser": False}

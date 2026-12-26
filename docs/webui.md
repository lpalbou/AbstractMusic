# Web UI

`abstractmusic webui` serves a local page to try every model this package can run: pick a model,
see what it takes, download its weights when they are missing, generate, listen, and read what the
backend reported. It is also the shortest complete example of the public API: the model list and
every form field come from the capability registry, downloads follow each backend's own rules, and
generation goes through `MusicManager.generate_audio`. The server is the standard library's
`http.server`; the page is one HTML file with plain JavaScript and no build step.

```bash
pip install abstractmusic            # plus the extra of each local engine you want to run
abstractmusic webui                  # opens http://127.0.0.1:8765/
abstractmusic webui --port 9000 --no-open
python -m abstractmusic webui
```

![The web UI with ACE-Step 1.5 selected](assets/webui.png)

## What the page shows

**Models** (left): every registry model this package can run, with its engine, local or remote,
whether it sings lyrics, its maximum length, licence and commercial use, measured memory, and its
state on this machine:

| State | Meaning | Button |
| --- | --- | --- |
| weights on disk | the runtime extra is installed and the weights are complete in the Hugging Face cache | load |
| loaded | the model is resident in this server process | unload |
| weights not downloaded (N GB) | the extra is installed, the weights are not (or not completely) cached | download |
| install abstractmusic[extra] | the engine's runtime is not installed; nothing is checked further | |
| remote API, key set / API key missing | a remote model; the key comes from its environment variable or the page | |

**Form** (right): one field per capability cell the model supports, with a plain-language help
line and the registry's own note behind the ⓘ mark. A field the model has no channel for is not
shown, so a request made from the page is never refused for a field the model cannot take:

| Capability cell | Field | Shown when |
| --- | --- | --- |
| `inputs.prompt` | Description | always |
| `inputs.lyrics` | Lyrics | the model sings |
| `controls.instrumental_switch` | Instrumental | the model has a switch (an inherent one, MusicGen, needs none) |
| `inputs.vocal_language` | Vocal language (a list when the cell names the languages) | supported |
| `inputs.negative_prompt` | Avoid | supported |
| `output` | Length (the cell's minimum, maximum and default; a list when the model has fixed lengths), Output format (when there is a choice) | always |
| `controls.seed`, `inference_steps`, `guidance_scale`, `tempo`, `key`, `time_signature`, `style_tags` | Seed, Inference steps, Guidance scale, Tempo, Key, Time signature, Style words, each with its range and default | supported |
| `controls.early_end` | Let the song end early | supported |
| `inputs.composition_plan` | Composition plan (JSON), under Advanced | supported (`native` or `prompt`) |
| | Plan the text first (the built-in text planner), under Advanced | always |

A cell whose support is `prompt` says so next to the field ("read from the text as a hint"), with
the measured adherence when the registry has one.

**Generate** runs the request through `MusicManager`, which decides it against the model's
capability record before anything loads. The result card plays the clip, shows the key facts
(seed, length, device, precision, format, where the length came from) and, under "Everything the
backend reported", the whole metadata. Clips of the session stay listed below (the last 20, in
memory; use the download link to keep one).

## Downloads and residency

Nothing is fetched unasked. The download button builds the backend with `local_files_only=False`
and loads it, so the backend fetches exactly the files its documentation declares (ACE-Step 1.5:
6.3 GB, nine files; MOSS-SoundEffect: 11.2 GB, eleven files; HeartMuLa: 22.4 GB over three
repositories; MiniMax-Music3: the 8-bit package 12.6 GB or the published weights 28.6 GB). A generation on a model whose weights are missing ends
with the error the backend raises and a pointer to the button. One model is resident at a time:
selecting another model unloads the first when a job for the second starts; "unload" releases the
memory without leaving the page. One job (download, load or generation) runs at a time; a second
request answers HTTP 409 until it finishes.

Remote models need their credential: ElevenLabs reads `ELEVENLABS_API_KEY`, or a key pasted in
the page for the session (it is kept in the server's memory only); ACE Music needs the URL of your
own ACE-Step API server (the hosted API is retired).

## Safety and scope

The server binds `127.0.0.1` by default and has no authentication: anyone who reaches it can load
models and run generations on your machine. Bind another address (`--host 0.0.0.0`) only on a
network you trust. The page is a demonstrator, not a service: no queue, no users, no persistence
beyond the process. Settings that are not capability cells (device, precision, runtime, memory
mode, `shift`, `dcw`) keep their defaults; the CLI and the Python API expose them.

## The HTTP API

The page is a thin client of these routes; a script can use them the same way.

| Route | Returns |
| --- | --- |
| `GET /api/models` | `{"models": [...]}`: the entries described above (`id`, `provider`, `backend`, `status`, `licence`, `download_gb`, `memory_gb`, `state`, ...). |
| `GET /api/models/<id>/form` | `{"model_id", "fields": [{"name", "label", "kind", "help", "note", "support", "min", "max", "step", "default", "options", "advanced"}]}` (the id URL-encoded). |
| `GET /api/state` | the resident model, the running job, the clips of the session. |
| `POST /api/load` `{"model_id", "download": bool, "api_key"?, "base_url"?}` | HTTP 202 and a job; `download: true` allows the backend to fetch missing weights. |
| `POST /api/generate` `{"model_id", "values": {field: value}, "api_key"?, "base_url"?}` | HTTP 202 and a job; `values` are the form's fields. |
| `GET /api/jobs/<id>` | `{"state": "running" | "done" | "error", "elapsed_s", "progress": {"stage", "done", "total"}, "error", "needs_download", "clip_id", "metadata"}`. |
| `GET /api/clips/<id>` | the audio bytes with their MIME type. |
| `POST /api/unload` | releases the resident model. |

A request the model cannot honour is a job in state `error` whose `error` is the package's own
message (the same one the CLI prints); missing weights set `needs_download`.

## How it uses the package

Three small modules under `abstractmusic.webui`, in the order a reader should take them:

- `catalogue.py`: `model_entries(registry, ...)` turns `MusicModelSpec` records into the list
  above; `form_fields(block)` walks a `MusicModelCapabilities` block and returns the fields;
  `request_kwargs(fields, values)` turns submitted values into `generate_audio` keyword arguments.
- `engines.py`: `make_manager(kind, model_id, allow_download=...)` builds the backend of each
  engine from its config dataclass and wraps it in `MusicManager`. This is the whole "how do I
  construct a backend" answer for every engine.
- `server.py`: `WebUIState` holds the resident model, the jobs and the clips and runs each job in
  a thread; `WebUIHandler` maps the routes; `serve(host, port)` is what the CLI calls.

From Python, `from abstractmusic.webui import serve; serve("127.0.0.1", 8765)` runs the same page;
`create_server(host, port, state=WebUIState(manager_factory=...))` runs it over another backend
factory.

See [Getting started](getting-started.md) for the CLI and Python paths, [Capabilities](capabilities.md)
for the records the page reads, and [API](api.md) for `MusicManager`.

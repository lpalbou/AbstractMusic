# Completed: A local web page to try every model

## Metadata
- Created: 2026-12-24
- Status: Completed
- Completed: 2026-12-24
- Priority: P2

## Context

The package had a CLI, a REPL, a Python facade and an AbstractCore plugin, but no way to look at
the models, their state on the machine and their parameters without reading flags. The capability
registry already held everything a form needs (which inputs and controls a model takes, ranges,
defaults, choices, notes), and the backends already knew how to download and load their weights.

## Problem

Give people one place to experiment with the models and compare them, and give developers the
shortest complete example of the public API: list the compatible models, download the missing
ones, and generate with the parameters each model actually takes, in human-readable form.

## What was done

- `abstractmusic.webui` (three modules, no new dependency): `catalogue.py` (`model_entries` from
  `MusicModelSpec` records plus the machine state: runtime installed, weights cached through the
  plugin's declared-download checks, credential set; `form_fields` from a `MusicModelCapabilities`
  block, one field per supported cell with range, default, choices, a plain help line and the
  registry note; `request_kwargs` back to `generate_audio` keyword arguments), `engines.py`
  (`make_manager`: one config dataclass per engine, `local_files_only=False` only on an explicit
  download), `server.py` (`WebUIState` with one resident model, one job at a time in a thread,
  clips in memory; `WebUIHandler` routes; `create_server`, `serve`).
- `static/index.html`, `app.js`, `style.css`: the page (model cards with state and action
  buttons, the generated form with Advanced section, progress, result card with facts and the
  whole metadata, clip history; `#model=<id>` links to a model). Dark theme, system fonts, no
  build step.
- CLI `abstractmusic webui --host --port --no-open`; packaging (`abstractmusic.webui` package and
  its `static/*`); docs (`docs/webui.md` with a screenshot, README, getting started, architecture,
  API, troubleshooting, skill recipe 10, llms files); changelog 0.5.0.

## Validation

- `tests/test_webui.py` (9): the form of ACE-Step 1.5 and Stable Audio 3 from their blocks, form
  values to keyword arguments, model entries with the machine state, the page and its files served
  (path traversal refused), a generation through the server with a fake backend (request fields,
  clip bytes, residency reuse, unload), a refused request as a job error, missing weights with
  `needs_download` and an explicit download, one job at a time (HTTP 409), unknown routes, and the
  CLI command.
- Real run on this machine (Apple M5 Max, MPS): `abstractmusic webui --port 8799 --no-open`,
  `POST /api/generate` on `ACE-Step/Ace-Step1.5` (12 s, seed 5, instrumental, 84 BPM): job done in
  13.1 s (load included; 5.0 s of compute), a 12.00 s 48 kHz stereo WAV served by `/api/clips`,
  the model shown as loaded afterwards. Page rendered in headless Chrome for the screenshot.
- A wheel build includes the seven `abstractmusic/webui/*` files.

## Follow-ups (not blockers)

- Settings that are not capability cells (device, precision, runtime, memory mode, `shift`,
  `dcw`) keep their defaults on the page.
- Download progress is the backend's stage progress; byte-level progress of the Hugging Face
  fetch is not shown.

## Dependencies and related tasks

- `docs/backlog/completed/020_music_abstraction_and_capability_registry.md`
- `docs/backlog/completed/057_typed_request_fields_and_rendered_composition_plans.md`

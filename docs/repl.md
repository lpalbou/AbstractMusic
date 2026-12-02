# REPL Guide

The AbstractMusic REPL is an interactive shell for iterating on prompts, engines, models, and
generation parameters without restarting the process.

Launch it with either command (they are the same):

```bash
abstractmusic cli
abstractmusic repl
```

You can also set the starting engine and output directory:

```bash
abstractmusic cli --engine acemusic --duration 25 --out-dir smoke-artifacts/repl
abstractmusic cli --engine acestep --duration 25 --out-dir smoke-artifacts/repl
```

## Core concepts

- **Engine**: the backend implementation (`acemusic`, `acestep`, `stable-audio-3`,
  `minimax-music3`, …).
- **Model**: the provider model id from the packaged registry (for local engines, this is usually a
  Hugging Face repo id).

The REPL keeps an **engine + model** pair. If you pick a known model with `/model`, the REPL will
auto-switch to the correct engine when it can.

## Quick start

```text
/status
/prompt high-energy electronic synthwave track with heavy bass
/run
```

## Styles, instruments, and vocal traits

Use style tags to steer instrumentation and vocal character without rewriting your entire prompt.

```text
/style saxophone, brushed drums, female vocalist, smoky jazz club
/negative-style no autotune, no chipmunk voice
/prompt a clean jazz arrangement with a clear chorus lift
/run
```

Notes:

- For `elevenlabs`, style tags are passed as a provider-neutral `composition_plan` (so it will run in plan mode).
- For other engines, style tags are appended into the prompt text as lightweight “tags”.
- This is **not** voice cloning or a guaranteed vocalist identity selector. For explicit voice selection / cloning, use AbstractVoice.

## Discover engines and models

- `/engines` lists engines and their packaged default models.
- `/models` lists all known models, grouped by engine.
- `/model` shows the current model selection (or which default is in use).
- `/engine` shows the current engine selection (and the effective model).

Examples:

```text
/engines
/models
/engine stable-audio-3
/model stabilityai/stable-audio-3-medium
/status
```

## Switching engines and models (important)

Use `/model <id>` when you know which model you want. It will:

- set the model id
- auto-switch the engine if the model is known
- auto-clamp `/duration` if the model has a max duration (ex: Stable Audio Open Small)

Use `/engine <name>` when you want to force a backend implementation. If the current explicit model
belongs to a different engine, the REPL clears it back to that engine’s default to avoid accidental
mismatches.

## Downloads / offline mode

Local engines load Hugging Face weights. By default, downloads are **enabled** unless any of these
are set:

- `ABSTRACTMUSIC_LOCAL_FILES_ONLY=1`
- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`
- `DIFFUSERS_OFFLINE=1`

Within a REPL session, use:

```text
/download off
```

to require cache-only loading (useful for offline runs), or:

```text
/download on
```

to allow pulling missing files.

`minimax-music3` is the exception: its weights are about 28.6 GB, so it downloads only after an
explicit `/download on` (or `--download` at startup); `/download` and `/status` show
`off (minimax-music3 needs /download on)` until then.

## MiniMax-Music3 in the REPL

```text
/engine minimax-music3
/download on
/duration 30
/seed 7
/runtime auto
/memory-mode auto
/early-end off
/prompt Instrumental cinematic piece, solo piano and soft strings, no vocals
/run
```

- `/runtime <auto|mlx|torch>` chooses the runtime; `/device <auto|mps|cuda|cpu>` selects a torch
  device.
- `/memory-mode <auto|resident|staged>`: `auto` (default) picks resident when the device has room
  and staged otherwise; `staged` trades a little loading time for a lower memory peak.
- `/early-end <on|off>` lets the model end the song before the duration (off: the song is as long
  as `/duration` says).
- `/structure-fill <on|off>`, `/silence-after-end <on|off>` and `/fade-out <seconds|default>`
  control the handling of short lyrics and of the end of the clip (all on by default; changes take
  effect on the next run without reloading the model; see
  [Short lyrics and the end of the song](minimax-music3.md#short-lyrics-and-the-end-of-the-song)).
- `/lyrics <text>` reads `\n` (backslash, n) as a line break:
  `/lyrics [verse]\nMorning light across the harbor\n[chorus]\nCarry me home`.
  `/lyrics-file <path>` reads a UTF-8 file, one sung line per line. `/lyrics clear` removes them.
- Before each generation the REPL prints any `NOTE:` about the request (for example lyrics that
  are short for the duration). See [MiniMax-Music3](minimax-music3.md).

After each generation the REPL prints the output path and a run summary line (backend, model,
runtime, device, dtype, audio length, wall time, seed, stage timings).

## Duration limits

- `stable-audio` (Stable Audio Open Small) supports **up to 11 seconds**.
- `stable-audio-3` models support longer durations (Small Music up to 120s; Medium up to 380s).
- `minimax-music3` supports up to 360s; the result is as long as the duration unless `/early-end on`
  lets the model end the song itself.

Without `/duration` (or `--duration` at startup), the REPL uses `$ABSTRACTMUSIC_DURATION_S` when
set, otherwise the engine default: 30 s for `minimax-music3`, 10 s for the other engines.
`/duration default` returns to it, and `/status` and `/params` mark it "(engine default)".

If you request too long a duration for a model, `/model` may auto-adjust the current `/duration`
down to the model maximum.

## Common commands

```text
/help
/status
/prompt <text|clear>
/run
/duration <seconds|default>
/lyrics <text|clear>
/lyrics-file <path>
/style <tags|clear>
/negative-style <tags|clear>
/steps <n|auto>
/seed <n|auto>
/format <wav|mp3|flac>
/device <auto|mps|cuda|cpu>
/dtype <auto|float16|bfloat16|float32>
/runtime <auto|mlx|torch>
/memory-mode <auto|resident|staged>
/early-end <on|off>
/structure-fill <on|off>
/silence-after-end <on|off>
/fade-out <seconds|default>
/download <on|off>
/engine <name>
/model <id|default|clear>
/models
/engines
/params
/exit
```

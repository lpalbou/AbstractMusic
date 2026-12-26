# REPL Guide

The AbstractMusic REPL is an interactive shell for iterating on prompts, engines, models, and
generation parameters without restarting the process.

Launch it with an engine (`repl` and `cli` are the same command). Like `t2m`, the REPL has no
default engine: name one with `--backend` (alias `--engine`), or a registry model with `--model-id`.

```bash
abstractmusic --backend acestep repl
abstractmusic --engine minimax-music3 cli --duration 30 --out-dir renders
abstractmusic repl --model-id stabilityai/stable-audio-3-small-sfx --out-dir sfx
```

Without an engine, the REPL exits with status 2 and lists the engines and which of them are usable
on this machine. Settings are startup flags or REPL commands; environment variables carry
credentials only (`ELEVENLABS_API_KEY`, `ACEMUSIC_API_KEY`, the Hugging Face token). The `acemusic`
engine needs `--acemusic-base-url` of a self-hosted ACE-Step API server. See
[Getting started](getting-started.md) for the engines and [Capabilities](capabilities.md) for what
each model can do.

## Core concepts

- **Engine**: the backend implementation (`acestep`, `minimax-music3`, `stable-audio-3`,
  `elevenlabs`, …).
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

With the deterministic planner (the default), style tags are written into the prompt; negative
style tags go only into a composition plan, so an engine whose model has no negative-style channel
(every engine but ElevenLabs) refuses them at `/run`. This is not voice cloning or a guaranteed vocalist identity selector; for voices, use
AbstractVoice.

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
- lower `/duration` to the model's maximum when the current value exceeds it (for example Stable
  Audio Open Small, 11 s), and say so

Use `/engine <name>` when you want to force a backend implementation. If the current explicit model
belongs to a different engine, the REPL clears it back to that engine’s default to avoid accidental
mismatches.

## Requests the model cannot honour

The REPL applies the same capability rules as `t2m`. A `/run` whose request the model cannot honour
(lyrics to a model that does not sing, `/instrumental on` together with lyrics, a duration outside
its limits, a format it does not write, a tempo or key on a model without that control) prints one
`ERROR:` line with the reason and the REPL stays open: change the setting (for example
`/lyrics clear`) and `/run` again. Nothing is dropped or replaced to make a request pass.

## Downloads / offline mode

Local engines load Hugging Face weights and download missing ones by default. At startup,
`--no-download` (read by `acestep`, `acestep15`, `minimax-music3`, `heartmula` and `moss-soundeffect`) requires the cache. Within a REPL session,
use:

```text
/download off
```

to require cache-only loading (useful for offline runs), or:

```text
/download on
```

to allow pulling missing files.

The engines on the package's own runtimes are the exception: `minimax-music3` (12.6 GB for the
default 8-bit package on Apple silicon, 28.6 GB for the published weights), `heartmula` (22.4 GB),
`acestep15` (6.3 GB) and `moss-soundeffect` (11.2 GB) download only after an explicit `/download on` (or `--download` at startup); `/download` and
`/status` show `off (<engine> needs /download on)` until then.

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

## HeartMuLa in the REPL

```text
/engine heartmula
/download on
/duration 30
/seed 11
/memory-mode resident
/early-end off
/prompt indie folk, acoustic guitar, warm male vocals, mellow
/lyrics [verse]\nMorning light on the kitchen floor\n[chorus]\nStay a while, stay a while
/run
```

- The prompt is a comma-separated list of style tags; `/style` words are appended as tags.
- `/runtime` accepts `auto` or `torch` (no MLX runtime); `/device <auto|mps|cuda|cpu>` selects the
  torch device; `/memory-mode <resident|staged>` (`auto` means resident).
- `/early-end <on|off>` lets the model end the song before the duration; off (the default) makes
  the song exactly as long as `/duration` says.
- `/instrumental on` sends the `[instrumental]` marker; it is refused together with lyrics.
- `/bpm`, `/keyscale` and `/timesignature` are refused: the model has no such inputs. See
  [HeartMuLa](heartmula.md).

## ACE-Step 1.5 in the REPL

```text
/engine acestep15
/download on
/duration 30
/seed 42
/bpm 128
/keyscale F# minor
/prompt upbeat pop rock, female vocals, electric guitar, driving drums
/lyrics [Verse]\nWe ride the night on open roads\n[Chorus]\nHold on tight, we're never slowing down
/run
```

- The prompt is the caption, sent as written; `/style` words are appended after a comma.
- `/bpm` (30 to 300), `/keyscale` and `/timesignature` (2, 3, 4 or 6) are written into the prompt's
  metas; `/vocal-language` sets the lyrics' language header (default `en`).
- `/steps` is 1 to 20 Euler steps (default 8); `/runtime` accepts `auto` or `torch`; `/device
  <auto|mps|cuda|cpu>` selects the torch device. There is no `/memory-mode` or `/early-end` for this
  engine, and no guidance value: the turbo checkpoint is guidance-distilled.
- `/instrumental on` sends the `[Instrumental]` marker; it is refused together with lyrics.
- `/duration` is 10 to 600 s and exact. See [ACE-Step 1.5](acestep15.md).

## MOSS-SoundEffect in the REPL

```text
/engine moss-soundeffect
/download on
/duration 3
/steps 50
/seed 2
/negative music, speech
/prompt Glass shattering on a concrete floor.
/run
```

- The prompt is the description, sent as written with the duration tag appended; `/style` words are
  appended after a comma. English and Chinese prompts work.
- `/negative` sets the negative prompt and `/guidance` (1 to 20, default 4) how strongly the
  description is followed; 1 disables the negative prompt.
- `/steps` is 1 to 500 Euler steps (default 100); `/shift` 1 to 20 (default 5); `/runtime` accepts
  `auto` or `torch`; `/device <auto|mps|cuda|cpu>` selects the torch device.
- `/lyrics`, `/instrumental`, `/bpm`, `/keyscale`, `/timesignature` and `/vocal-language` are
  refused: the model has no such inputs.
- `/duration` is 0.1 to 30 s and exact (to a tenth of a second); every clip takes the same compute.
  See [MOSS-SoundEffect](moss-soundeffect.md).

## Duration limits

- `stable-audio` (Stable Audio Open Small) supports **up to 11 seconds**.
- `stable-audio-3` models support longer durations (Small Music up to 120s; Medium up to 380s).
- `minimax-music3` supports up to 360s; the result is as long as the duration unless `/early-end on`
  lets the model end the song itself.
- `heartmula` supports up to 480 s and `acestep15` 10 to 600 s, both exact (HeartMuLa may end
  earlier with `/early-end on`).
- `moss-soundeffect` makes 0.1 to 30 s, exact to a tenth of a second.

Without `/duration` (or `--duration` at startup), the REPL uses the model's own default length:
30 s for `minimax-music3`, `heartmula`, `acestep15` and the Stable Audio 3 music checkpoints, 5 s for
`stabilityai/stable-audio-3-small-sfx`, 11 s for Stable Audio Open Small, 10 s for the other
engines. `/duration default` returns to it, and `/status` and `/params` mark it "(engine default)".

When you switch models with `/model` and the current `/duration` exceeds the new model's maximum,
the REPL lowers it to that maximum and prints the new value. A duration outside a model's limits
at `/run` is an error.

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
/format <wav|mp3|flac>        (the model's own format when unset)
/device <auto|mps|cuda|cpu>
/dtype <auto|float16|bfloat16|float32>
/runtime <auto|mlx|torch>
/memory-mode <auto|resident|staged>
/early-end <on|off>
/structure-fill <on|off>
/silence-after-end <on|off>
/fade-out <seconds|default>
/download <on|off>
/bpm, /keyscale, /timesignature, /vocal-language <value>
/instrumental, /auto-lyrics, /enhance-prompt, /structure-prompt, /print-plan <on|off>
/text-planner <deterministic|auto|off>
/guidance <value>
/out-dir <directory>
/engine <name>
/model <id|default|clear>
/models
/engines
/params
/exit
```

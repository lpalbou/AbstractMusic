# Completed: MiniMax-Music3 local backend with package-owned MLX and torch runtimes

## Metadata
- Created: 2026-12-01
- Status: Completed
- Completed: 2026-12-01
- Priority: P1

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None. The backend follows the provider abstraction (unified request/result types,
  capability metadata, clear errors for unsupported inputs) and the dependency policy (lazy imports,
  explicit extras, no default change). The licence is not permissive-without-conditions, so the
  model is an explicit optional backend, default only for its own backend kind and not marked
  recommended.

## Context

AbstractMusic had no local backend that sings user-written lyrics as full songs. `MiniMaxAI/MiniMax-Music3`
publishes weights for lyrics + description to a song with vocals (or an instrumental), up to
360 s. Upstream inference code is a serving stack and an unmerged Diffusers integration; the
project rule is that generation runs on package-owned code over Hugging Face weights (the same rule
as `acestep` and `stable-audio-3`).

## Current code reality

- Backend: `src/abstractmusic/backends/minimax_music3.py` (`MiniMaxMusic3Backend`,
  `MiniMaxMusic3BackendConfig`, `MiniMaxMusic3RequestError`, `MiniMaxMusic3RuntimeError`).
- Runtimes: `src/abstractmusic/runtimes/minimax_music3/` (`contract.py`, `torch_runtime.py` +
  `torch_modules.py`, `mlx_runtime.py` + `mlx_models.py`, `mlx_loading.py`, `mlx_kernels.py`,
  `weights.py`); `select_runtime` / `create_runtime` in `__init__.py`.
- Registry record `MiniMaxAI/MiniMax-Music3` (with `license_conditions`, `license_url`), CLI
  (`--runtime`, `--memory-mode`, `--allow-early-end`, explicit `--download`), REPL commands, planner
  structured-caption target, AbstractCore plugin capability and partial-snapshot-aware discovery.
- Extras `minimax-music3` and `minimax-music3-mlx`; `tokenizers` added to the aggregate profiles.

## What was done

- Checkpoint contract (prompt format, reserved-token checks, sampling recipe, window plan) in plain
  Python, shared by both runtimes.
- PyTorch runtime (CUDA, MPS, CPU) and MLX runtime (Apple silicon), each an independent
  implementation; `resident` and `staged` memory modes; per-component dtype rule (bfloat16 large
  components, float32 condition encoder and vocoder, float16 refused); MLX 8-bit language model.
- Backend request mapping, lyric tag normalization, caption hints, instrumental lyrics block,
  typed errors, generation lock, licence metadata.
- One duration (owner decision during review): `duration_s` / `--duration` is the generated
  length (end token masked for the whole duration, seam overshoot trimmed); `--allow-early-end` /
  `allow_early_end` / `/early-end` / plugin `music_allow_early_end` is the single opt-in for a
  model-chosen ending; the earlier minimum-duration setting was removed before release. Short
  lyrics (fewer words than seconds) produce a `NOTE:` before generation and metadata `notes` +
  `lyrics_short_for_duration`; guidance reads 1.5 to 2.5 sung words per second.
- Review fixes: registry status, memory figures and CLI help text aligned with measurements
  (validated on Apple silicon MLX/MPS and CPU, CUDA not validated; MLX 29.0 / 17.5 GB, torch MPS
  about 22 GB, CPU 51 GB).
- Changes reaching other backends: CLI run summary line on stderr for every backend;
  `MusicManager(..., instrumental=True)` reaches the backend with planning off; explicit lyrics win
  over a prompt that mentions "instrumental"; planners keep prompt line breaks; `--download`
  defaults to "not said" so each backend applies its own default.

## Validation

Commits on `feat/minimax-music3` (`git log --oneline main..HEAD`):

- `ef4447b` checkpoint contract, weight resolution, backend, registry, CLI, plugin, planner target
- `4051ce7` MLX runtime; contract hardening
- `97f7fb6` integration fixes (no unasked download, explicit lyrics win, no invented caption facts,
  typed runtime errors, licence meaning, generation lock)
- `619db17` MLX hardening, cross-runtime parity test
- `4d883a8` torch runtime final (MPS acceptance, CPU mode)
- `646c9e4` instrumental lyrics default chosen by measurement
- `621d89d` documentation pass (parked work in progress)
- `4ca682e` one duration setting, `--allow-early-end`, short-lyrics note; registry and help text
  corrected to measured memory and validation status
- Further review, documentation and release commits: see `git log` at merge.

Tests: `tests/test_minimax_music3_backend.py` (72 tests), `tests/test_minimax_music3_mlx_runtime.py`
(57), `tests/test_minimax_music3_torch_runtime.py` (19), `tests/test_minimax_music3_cross_runtime.py`
(6, the two runtimes compared on a small random checkpoint), plus updates to the plugin, registry
and discovery tests (test-function counts at `4ca682e`; parametrized cases count more).

Real weights, Apple M5 Max, 128 GB, macOS, torch 2.12, mlx 0.31.2:

| Runtime | Request | Total time | Peak memory |
| --- | --- | --- | --- |
| MLX, resident | 20 s | 111 s | 29.0 GB |
| MLX, staged | 20 s | 106 s | 17.5 GB |
| MLX, 8-bit language model | 20 s | 92 s | 22.5 GB |
| MLX, resident | 30 s | 151 to 188 s (12 clips) | about 29 GB |
| MLX, resident | 60 s | 299 s | 29.0 GB |
| torch on MPS, resident | 30 s | 247 to 287 s (4 clips) | about 22 GB allocated (26 GB driver) |
| torch on MPS, staged | 8 s | 59 s | about 17 GB |
| torch on CPU (float32) | 8 s | 376 s | 51 GB RAM |
| MLX, resident | 180 s | 968 s of generation; returned 180.00 s, `ended_by_end_token=no` | not recorded |

- Parity on real weights: MLX within about 2e-6 relative of the reference computation (float32,
  CPU) on the language model, flow transformer and vocoder; torch within 1.3e-6 on the language
  model and bit-exact (bfloat16) on the condition encoder and flow transformer.
- Listening tools (Whisper large-v3 recognition, tempo and key estimation): MLX 60 s model-card
  example 95% of lyric words recognized, 93 bpm for 96 requested, C major as requested; torch/MPS
  4 of 4 clips sing the lyrics (single-pass recall 1.00, 0.47, 1.00, 1.00; speech recognition under-counts sung vocals, so these are lower bounds); seven vocal styles at 30 s with
  recognized words; English, Mandarin, Spanish, French, Japanese sung and detected; 120 s long form
  produced 82 s of recognized singing (169 words).
- Instrumental lyrics block (four section tags each followed by `(instrumental)`): 0 to 2 s of
  stray vocals on three 30 s instrumental prompts, against 6 to 15 s for a single `[instrumental]`
  tag.
- NVIDIA CUDA: implemented (same code path as MPS, bfloat16), not validated on NVIDIA hardware.

## Follow-ups

- Validate the CUDA path on NVIDIA hardware and publish timings; then reconsider the registry
  `status` and `recommended` flags for this model.
- Parameter sweep (flow steps, autoregressive guidance, temperature, top-k): the defaults are the
  model's reference recipe until measured alternatives exist.
- The automated quality gates do not check that requested lyrics were sung; a lyric-fidelity gate
  would need a speech recognizer and is out of the base package's dependency policy.

## Completion report (2026-12-01)

Released in 0.1.18 with user documentation in `docs/minimax-music3.md` (linked from README,
getting started, architecture, API, models, FAQ, troubleshooting, REPL guide), changelog section
0.1.18, and the package agent skill `skills/abstractmusic/`. The CLI run summary line delivers the
first part of `proposed/0092_cli_prints_no_device_dtype_stable_audio_float32_and_duration.md`; its
remaining parts stay proposed.

Full suite at merge (2026-12-02): 822 passed, 1 skipped (`.venv/bin/python -m pytest -q`, Apple silicon, Python 3.12).

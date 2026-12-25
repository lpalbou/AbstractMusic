# Completed: One engine table for every surface

## Metadata
- Created: 2026-12-25
- Status: Completed
- Completed: 2026-12-25
- Priority: P2

## Context

Adding an engine meant editing the same facts in six modules: the engine name list and its
aliases in the CLI, the sets saying which engine reads `--download`, `--revision`, `--dtype`
and the others, the per-engine config construction in the CLI and again in the web UI, the
backend kind list in the capability module, the plugin's backend ids, remote kinds, host config
prefixes and runtime import lists, and the lazy exports of `abstractmusic.backends`. HeartMuLa
appeared in about fifteen places. The next two engines (ElevenLabs music_v2_5, a permissive
sound-effects model) would have repeated that.

## What was done

- `src/abstractmusic/engines.py`: `EngineSpec` and `ENGINES`, one entry per engine with every
  fact the surfaces need; `engine`, `resolve_engine_name`, `option_owners`,
  `engine_for_backend_id`, `load_backend`. Import-light: classes are named as strings.
- `cli.py`: `SUPPORTED_BACKENDS`, `BACKEND_ALIASES`, `CHECKPOINT_ALIASES`, `ENGINE_FLAGS`, the
  local and length-line engine sets and `_native_lyrics_supported` derive from the table;
  `_make_manager_from_args` is one builder (model rule, download policy, duration, declared
  options and settings, credentials, hooks) instead of ten branches; `engine_status`,
  `_check_model_for_engine`, `_backend_extra_kwargs` and the REPL read `remote`, `generic` and
  `request_extras` instead of engine names.
- `webui/engines.py`: `make_manager` builds any engine from the table and the config's fields.
- `backends/__init__.py`, `model_capabilities.py` (`RUNNABLE_BACKEND_KINDS`,
  `GENERIC_BACKEND_KINDS`) and the plugin's `_BACKEND_ID_TO_KIND`, `_REMOTE_BACKEND_KINDS`,
  `_BACKEND_PREFIX` and `_RUNTIME_IMPORTS_BY_EXTRA` derive from the table.
- `HeartMuLaBackendConfig` accepts `memory_mode="auto"` (resident), so the CLI passes the value
  through like every other option.

## Validation

- `tests/test_engine_table.py`: every engine loads its classes with the declared `backend_id`;
  every declared option and setting names a real config field; names, aliases and checkpoint
  aliases resolve; option owners invert the declarations; the CLI, registry and plugin constants
  equal the table; the backends package exports every class lazily; the web UI factory builds
  every local engine without downloading.
- The full unit suite (CLI refusals, option ownership, download policy, REPL, web UI, plugin)
  passes unchanged apart from the HeartMuLa `memory_mode="auto"` case, now accepted.

## Follow-ups

- The plugin's per-engine builders and `_BACKEND_SETTINGS` (host config semantics) still live in
  the plugin; they could read the table's `options` next.
- `_default_model_id_for_backend` keeps MiniMax-Music3's runtime-dependent default rule as a
  named case.

## Dependencies and related tasks

- `docs/backlog/completed/058_webui_demonstrator.md`

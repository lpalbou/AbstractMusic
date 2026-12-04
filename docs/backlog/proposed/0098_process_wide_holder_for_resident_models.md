# Proposed: one process-wide holder for resident models

## Metadata
- Created: 2026-12-04
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None

## Context
A loaded model belongs to the AbstractCore plugin's capability INSTANCE, not to the process. Two
capability instances of one backend in one process (a host that builds two AbstractCore
registries) each build their own backend, and each backend its own runtime.

## Current code reality
Checked against the 0.3.0 tree (`fix/music-exposure`):
- `src/abstractmusic/integrations/abstractcore_plugin.py` `_AbstractMusicCapabilityBase.__init__`:
  `_backend`, `_state_lock`, `_model_use_lock`, `_own_model`, `_switch_from`, `_load_notes` are
  instance attributes.
- `src/abstractmusic/backends/minimax_music3.py`: each backend owns `self._runtime` (`__init__`);
  the only process-wide object is `_PROCESS_LOCK` (module level, assigned to `self._lock`), which
  makes loads, unloads and generations of all instances take turns. It shares no model.
- ACE-Step (`_pipe`), Stable Audio 3 (`_StableAudio3Runtime.model`), Stable Audio Open (`_model`)
  and Diffusers (`_pipe`) hold their model per backend instance and have no process-wide lock.
- AbstractCore caches capability instances per registry (`abstractcore/capabilities/registry.py`,
  `self._instances`). AbstractRuntime's standalone client builds a second set for residency calls
  (`abstractruntime/integrations/abstractcore/llm_client.py`, `_local_capability_residency_core`,
  `create_capability_generation_core()`).
- The plugin's residency records say `scope: null` (`_LOCAL_RESIDENCY_SCOPE`): AbstractCore's
  residency vocabulary has `process` and `remote`, and `process` would not be true.
- AbstractVoice shares one engine per configuration across instances: `_VM_CACHE` and
  `_VM_CACHE_LOCK` (`abstractvoice/integrations/abstractcore_plugin.py`, module level).

## Problem
A host with two registries in one process (AbstractRuntime's standalone client: one for
generations, one for residency) holds two copies of a model when it preloads through one and
generates through the other (MiniMax-Music3 resident: about 12.6 GB each with the 8-bit package),
and an unload through one frees only that one's copy, while each lists only its own. The gateway's
pooled path no longer splits (AbstractRuntime made residency act on the instances generations run
on); the standalone client still does.

## What we want to do
One holder per process for what local backends hold in memory, shared by every capability
instance, so one model is one copy whatever instance loaded it, every instance lists it, and an
unload through any instance frees it.

## Requirements
- Keyed by backend kind, model id and the settings that change what is loaded (runtime, device,
  dtype, memory mode, quantization).
- One model-use lock per backend kind, shared by every instance (replaces the per-instance
  `_model_use_lock` and MiniMax's `_PROCESS_LOCK`): a switch never unloads a model a generation of
  another instance is using.
- The existing guarantees stay: listing asks the backend (`loaded_state()`); a refused request
  never costs the resident model (`set_before_load`).
- Records then say `scope: "process"`.
- An injected backend (`music_backend_instance`/`music_backend_factory`) stays the host's: not
  shared.

## Suggested implementation
A module-level registry in the plugin, as AbstractVoice's `_VM_CACHE`, holding the backend
objects the plugin builds; `_get_backend` and `_build_backend_for_model` go through it.

## Scope
The AbstractCore plugin and the five local backends.

## Non-goals
No change to AbstractRuntime or AbstractCore; no sharing across processes.

## Dependencies and related tasks
- AbstractRuntime backlog `proposed/1216_one_owner_of_abstractcore_capabilities_for_residency_and_generation.md`
  (the standalone client's second set of capability instances). Either change removes the two
  copies for that client; this one also covers any other host with two registries.

## Expected outcomes
Two capability instances of a backend in one process: one load, one copy, both list it, one
unload frees it.

## Validation
A test with two capability instances (two registries) and recorder backends counting exactly one
load, a listing from each, and one unload freeing it for both; the existing residency tests.

## Progress checklist
- [ ] Re-check current code and docs before editing.
- [ ] Implement the smallest robust change.
- [ ] Add or update focused tests.
- [ ] Update user-facing docs if behavior changes.
- [ ] Run validation and record results in a completion report.

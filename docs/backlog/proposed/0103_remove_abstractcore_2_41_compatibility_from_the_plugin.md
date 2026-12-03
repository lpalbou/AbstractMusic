# Proposed: remove the AbstractCore 2.41.0 compatibility code from the plugin

## Metadata
- Created: 2026-12-03
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None

## Context
AbstractCore 2.41.0 selects a music backend only when a host preference names its full registered
id; a short name or a model named alone silently reaches the highest-priority backend. The plugin
compensates with code of its own: `_refuse_unresolved_preference` (with `_stated_music_preference`
and `_backend_named_by`, which read the host's configuration and private attributes of the
registry) and `_refuse_configured_model_elsewhere` for the shared `music_model_id` key.

AbstractCore releases after 2.41.0 resolve backend names against the registered backends, route a
request by its model from the declarations the plugin makes at registration, and refuse what
selects nothing. With such a registry the plugin steps aside. It recognises one by a single
predicate, `_registry_selects()` (the registry has `resolve_backend_id`), because AbstractMusic
does not depend on AbstractCore and so cannot require a version: an existing AbstractCore 2.41.0
install that upgrades AbstractMusic must stay safe.

## Problem
Two code paths for the same decision, one of them reading another package's private state.

## Proposal
When AbstractCore 2.41.0 no longer needs support (the root `abstractframework` profile and
AbstractGateway both require a later AbstractCore), delete the compatibility path:
`_refuse_unresolved_preference`, `_stated_music_preference`, `_backend_named_by`,
`_registry_selects` and the 2.41.0 branch of `_shared_model_for_another_backend`; make `register`
refuse a registry without `declare_models` with a message naming the minimum AbstractCore version;
and consider leaving the shared `music_model_id` key entirely to AbstractCore, which already hands
each request the model it resolved (check preload and residency first: they read the configured
model before any request).

## Acceptance
- One code path; no read of the registry's private attributes.
- The plugin's selection tests run against a real AbstractCore registry only.

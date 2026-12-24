"""The strict parser: every contradictory block is refused with the path of the value;
records in the old flat shape are an error naming the record; blocks are deeply
immutable; the flat view keeps unknown as None."""

from __future__ import annotations

import copy
import dataclasses
import json
from importlib import resources

import pytest

from abstractmusic.capabilities import CapabilitySchemaError, MusicModelCapabilities
from abstractmusic.model_capabilities import MusicModelCapabilitiesRegistry, default_registry


def _asset() -> dict:
    with resources.files("abstractmusic").joinpath("assets/music_model_capabilities.json").open() as fh:
        return json.load(fh)


def _record(model_id: str) -> dict:
    return copy.deepcopy(next(r for r in _asset()["models"] if r["id"] == model_id))


def _block(model_id: str) -> dict:
    return _record(model_id)["capabilities"]


def _set(block: dict, path: str, value):
    target = block
    keys = path.split(".")
    for key in keys[:-1]:
        target = target[int(key)] if isinstance(target, list) else target[key]
    target[keys[-1]] = value
    return block


def _refused(block: dict, needle: str):
    with pytest.raises(CapabilitySchemaError) as caught:
        MusicModelCapabilities.from_dict(block)
    assert needle in str(caught.value), str(caught.value)


EL, MM, MG, ACE, XL, HEART = (
    "elevenlabs/music_v1",
    "MiniMaxAI/MiniMax-Music3",
    "facebook/musicgen-small",
    "acemusic/ace-step-api",
    "ACE-Step/acestep-v15-xl-turbo-diffusers",
    "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
)
ADH = [{"condition": "plain request", "rate": 0.5, "n": 4, "metric": "share_of_clips", "note": None}]


# (model, path, value, message): one contradiction each.
CASES = [
    # cells: an unsupported feature describes nothing
    (EL, "controls.guidance_scale.range", [1, 2], "is unsupported but gives range"),
    (EL, "controls.guidance_scale.default", 1.0, "is unsupported but gives default"),
    (EL, "controls.guidance_scale.values", ["a"], "is unsupported but gives values"),
    (EL, "controls.guidance_scale.adherence", ADH, "is unsupported but gives adherence"),
    (EL, "controls.guidance_scale.requires", ["lyrics"], "is unsupported but gives requires"),
    (EL, "controls.guidance_scale.excludes", ["lyrics"], "is unsupported but gives excludes"),
    (ACE, "controls.structure.adherence", ADH, "support is not established but gives adherence"),
    (ACE, "controls.structure.requires", ["lyrics"], "support is not established but gives requires"),
    # adherence
    (MM, "controls.tempo.adherence.0.rate", 1.5, "between 0 and 1"),
    (MM, "controls.tempo.adherence.0.rate", -0.1, "between 0 and 1"),
    (MM, "controls.tempo.adherence.0.rate", None, "rate must be a number"),
    (MM, "controls.tempo.adherence.0.n", 0, "positive integer"),
    (MM, "controls.tempo.adherence.0.n", None, "positive integer"),
    (MM, "controls.tempo.adherence.0.n", True, "positive integer"),
    (MM, "controls.tempo.adherence.0.n", 2.5, "positive integer"),
    (MM, "controls.tempo.adherence.0.metric", "mean", "must be one of"),
    (MM, "controls.tempo.adherence.0.metric", None, "metric must be one of"),
    (MM, "controls.tempo.adherence.0.condition", None, "condition is required"),
    (MM, "controls.tempo.adherence.0.condition", "  ", "non-empty string"),
    (MM, "controls.tempo.adherence", [], "non-empty list of records"),
    (MM, "controls.tempo.adherence", {"condition": "x", "rate": 0.5, "n": 4, "metric": "share_of_clips", "note": None}, "non-empty list of records"),
    (MM, "controls.key.adherence.1.condition", "--keyscale (the backend writes 'key is X, and scale is Y.' into the caption)", "lists a condition twice"),
    # ranges, defaults, values
    (MM, "controls.tempo.range", [300, 20], "min <= max"),
    (MM, "controls.tempo.range", [20, 100, 300], "[min, max]"),
    (MM, "controls.tempo.range", [20, None], "must be a number"),
    (MM, "controls.tempo.default", 500, "outside its range"),
    (MM, "controls.tempo.default", "fast", "outside its range"),
    (MM, "controls.tempo.default", True, "boolean default"),
    (MM, "controls.tempo.default", [1], "scalar"),
    (MM, "inputs.section_tags.default", "coda", "is not one of its values"),
    (MM, "inputs.section_tags.values", [], "must not be empty"),
    (MM, "inputs.section_tags.values", ["verse", "Verse"], "lists a value twice"),
    (MM, "controls.seed.requires", ["tempos"], "not in"),
    (MM, "controls.seed.requires", [], "must not be empty"),
    (MM, "controls.seed.excludes", ["seed"], "names itself"),
    (MM, "controls.seed.model_supports", True, "evidence.controls must include documented"),
    (MM, "inputs.lyrics.model_supports", False, "native but model_supports is false"),
    (MM, "inputs.reference_audio.note", None, "None"),  # placeholder, replaced below
    (MM, "inputs.support_x", None, "unknown keys"),
    # content
    (MM, "content.instrumental.values", ["en"], "only vocals carry languages"),
    (MM, "content.vocals.values", ["French"], "ISO 639-1"),
    (MG, "content.vocals.values", ["en"], "values is given but support is 'unsupported'"),
    (MG, "content.vocals.how", "lyrics", "how is given but support is 'unsupported'"),
    (MM, "inputs.vocal_language.values", ["fr", "French"], "ISO 639-1"),
    # output
    (MM, "output.min_duration_s", 400, "above max_duration_s"),
    (MM, "output.max_duration_s", 0, "greater than zero"),
    (MM, "output.max_duration_s", -5, "greater than zero"),
    (MM, "output.min_duration_s", -1, "zero or more"),
    (MM, "output.default_duration_s", 400, "outside [min_duration_s, max_duration_s]"),
    (MM, "output.default_duration_s", 0.01, "outside [min_duration_s, max_duration_s]"),
    (MM, "output.duration_semantics", "fixed_set", "duration_set_s is given exactly when"),
    (MM, "output.duration_set_s", [10, 20], "duration_set_s is given exactly when"),
    (MM, "output.duration_semantics", "fixed_length", "must be one of"),
    (MM, "output.formats", [], "must not be empty"),
    (MM, "output.formats", ["wav", "wav"], "lists a value twice"),
    (MM, "output.formats", ["WAV"], "not in"),
    (MM, "output.formats", ["wave"], "not in"),
    (MM, "output.sample_rates_hz", [], "non-empty list"),
    (MM, "output.sample_rates_hz", [0], "positive integers"),
    (MM, "output.sample_rates_hz", [44100, 44100], "distinct"),
    (MM, "output.sample_rates_hz", [True], "positive integers"),
    (MM, "output.channels", 0, "positive integer"),
    (MM, "output.duration_semantics_by_format", {"mp3": None}, "not in formats"),
    (MM, "output.duration_semantics_by_format", {"wav": "exact"}, "repeats duration_semantics"),
    (MM, "output.duration_semantics_by_format", {"wav": "approximate"}, "lists every format"),
    (MM, "output.duration_semantics_by_format", {}, "non-empty object"),
    (ACE, "output.duration_semantics_by_format.mp3", "fixed_set", "fixed_set applies to every format"),
    # limits
    (MM, "limits.prompt.unit", None, "max and unit are given together"),
    (MM, "limits.prompt.max", 0, "positive integer"),
    (MM, "limits.prompt.unit", "words", "must be one of"),
    (MM, "limits.prompt.overflow", "ignored", "must be one of"),
    (MM, "limits.lyrics_words_per_second.max", 2.0, "below the top of its range"),
    (MM, "limits.lyrics_words_per_second.range", [0, 2], "must be positive"),
    # runtime
    (EL, "runtime.runtimes", {"torch": ["cpu"]}, "is remote but gives runtimes"),
    (EL, "runtime.download_gb", 1.0, "is remote but gives download_gb"),
    (EL, "runtime.validated_devices", ["cpu"], "is in no runtime's devices"),
    (EL, "runtime.api_key_env", None, "names its api_key_env"),
    (EL, "runtime.api_key_required", None, "states api_key_required"),
    (MM, "runtime.api_key_env", ["KEY"], "a local model has no api_key_env"),
    (MM, "runtime.api_key_required", True, "needs no API key"),
    (MM, "runtime.location", "cloud", "must be one of"),
    (MM, "runtime.location", None, "must be local or remote"),
    (MM, "runtime.runtimes", {"jax": ["cpu"]}, "is not one of"),
    (MM, "runtime.runtimes", {"torch": ["tpu"]}, "not in"),
    (MM, "runtime.runtimes", {"torch": []}, "must not be empty"),
    (MM, "runtime.runtimes", {}, "non-empty object"),
    (MM, "runtime.validated_devices", [], "must not be empty"),
    (MM, "runtime.validated_devices", ["cuda", "xpu"], "is in no runtime's devices"),
    (MM, "runtime.memory_gb.staged", None, "greater than zero, got null"),
    (MM, "runtime.memory_gb.staged", -1, "greater than zero"),
    (MM, "runtime.memory_measured_on", None, "memory_gb and memory_measured_on are given together"),
    (MM, "runtime.speed_measured_on", None, "compute_s_per_audio_s and speed_measured_on are given together"),
    (MM, "runtime.compute_s_per_audio_s.mlx_staged", [0, 1], "must be [low, high] > 0"),
    (MM, "runtime.compute_s_per_audio_s.mlx_staged", [6, 5], "min <= max"),
    (MM, "runtime.download_gb", 0, "greater than zero"),
    (MM, "runtime.seed_reproducibility.scope", "sometimes", "must be one of"),
    (MM, "runtime.seed_reproducibility.prefix_across_durations", "yes", "true, false or null"),
    # licence
    (MM, "licence.url", None, "documented but licence.url is null"),
    (MM, "licence.url", "http://example.org/LICENSE", "https URL"),
    (MM, "licence.conditions", [], "conditional but no condition is listed"),
    (MM, "licence.commercial_use", "yes", "must be one of"),
    (MM, "licence.components", [], "non-empty list or null"),
    (MM, "licence.components", [{"part": "code", "name": None, "url": None}], "part and name are required"),
    (MM, "licence.components", [{"part": "code", "name": "MIT", "url": "ftp://x"}], "https URL"),
    (ACE, "licence.name", None, "need a licence name"),
    # tasks and cross-group consistency
    (MM, "tasks", ["text_to_musik"], "not in"),
    (MM, "tasks", [], "must not be empty"),
    (MM, "tasks", ["text_to_music", "text_to_music"], "lists a value twice"),
    (MG, "tasks", ["lyrics_to_music"], "task lyrics_to_music needs inputs.lyrics"),
    (MG, "tasks", ["continuation"], "task continuation needs inputs.source_audio"),
    (MG, "content.vocals", {"support": "supported", "how": "lyrics", "values": None, "note": None}, "content.vocals.how is 'lyrics' but inputs.lyrics is unsupported"),
    (MM, "content.vocals", {"support": "unsupported", "how": None, "values": None, "note": None}, "inputs.lyrics is supported but content.vocals is unsupported"),
    (MM, "content.instrumental", {"support": "unsupported", "how": None, "values": None, "note": None}, "instrumental_switch is supported but content.instrumental is unsupported"),
    # evidence
    ("ACE-Step/acestep-v15-xl-sft-diffusers", "evidence.controls", ["measured"], "says measured, but the group carries no measurement"),
    (XL, "evidence.controls", ["code"], "must include documented: a cell states model_supports"),
    (MM, "evidence.content", ["measured"], "has no measurement slot"),
    (MM, "evidence.output", ["code", "measured"], "has no measurement slot"),
    (MG, "evidence.runtime", ["measured"], "memory_measured_on, speed_measured_on or validated_devices"),
    (MG, "evidence.limits", ["measured"], "lyrics_words_per_second"),
    (MM, "evidence.controls", ["not_established"], "not_established but the group has values"),
    (HEART, "runtime:all-null", None, "every value of the group is null"),  # evidence says code, the group says nothing
    (MM, "evidence.tasks", ["guessed"], "must name one or more of"),
    (MM, "evidence.tasks", [], "must name one or more of"),
    (MM, "evidence.tasks", "code", "list of strings"),
    (MM, "evidence.tasks", ["code", "not_established"], "cannot be combined"),
    (MM, "schema_version", 2, "is not supported"),
    (MM, "schema_version", True, "is not supported"),
]
CASES = [c for c in CASES if c[3] != "None"]
CASES.append((MM, "inputs.reference_audio.model_supports", True, "evidence.inputs must include documented"))
CASES.append((MM, "inputs.source_audio", {"support": "unsupported", "range": None, "default": None, "values": None, "adherence": None,
                                          "requires": None, "excludes": None, "model_supports": True, "note": None}, "without a note"))


@pytest.mark.unit
@pytest.mark.parametrize("model_id, path, value, needle", CASES, ids=[f"{c[1]}={c[2]!r}" for c in CASES])
def test_a_contradictory_block_is_refused(model_id, path, value, needle):
    block = _block(model_id)
    if path == "inputs.support_x":
        block["inputs"]["support_x"] = {}
    elif path == "runtime:all-null":
        # Since 0.4.0 no shipped record has an all-null runtime group: make one.
        for key, cell in block["runtime"].items():
            if key == "location":
                continue  # always stated; every other value is nulled
            block["runtime"][key] = {k: None for k in cell} if key == "seed_reproducibility" else None
        block["evidence"]["runtime"] = ["code"]
    else:
        _set(block, path, value)
    _refused(block, needle)


@pytest.mark.unit
def test_the_shipped_blocks_parse_and_round_trip():
    data = _asset()
    blocks = [r["capabilities"] for r in data["models"]] + list(data["generic_backends"].values())
    for block in blocks:
        caps = MusicModelCapabilities.from_dict(block)
        assert caps.to_dict() == block
        assert MusicModelCapabilities.from_dict(caps.to_dict()) == caps
        assert hash(caps) == hash(MusicModelCapabilities.from_dict(block))


# --------------------------------------------------------------------------- records


def _registry(*records, generic=None, **top):
    return MusicModelCapabilitiesRegistry(data={"version": 1, "models": list(records), **({"generic_backends": generic} if generic is not None else {}), **top})


@pytest.mark.unit
def test_a_record_in_the_old_flat_shape_is_an_error_naming_it():
    old = {k: v for k, v in _record(MG).items() if k != "capabilities"}
    old.update({"tasks": ["text_to_music"], "output_formats": ["wav"], "supports_lyrics": False})
    with pytest.raises(ValueError, match=r"model 'facebook/musicgen-small' has no capabilities block.*flat keys output_formats, supports_lyrics, tasks"):
        _registry(old)
    nulled = {**_record(MG), "capabilities": None}
    with pytest.raises(ValueError, match="model 'facebook/musicgen-small' has no capabilities block"):
        _registry(nulled)


@pytest.mark.unit
@pytest.mark.parametrize(
    "change, needle",
    [
        ({"recomended": True}, "unknown keys: recomended"),
        ({"status": "beta"}, "starts with none of"),
        ({"status": ""}, "starts with none of"),
        ({"backend_kinds": ["musicgen2"]}, "unknown backend kind musicgen2"),
        ({"backend_kinds": []}, "names no backend kind"),
        ({"backend_kinds": ["yue"]}, "no backend of this package runs it"),
        ({"recommended": "yes"}, "recommended must be true or false"),
        ({"deprecation": {"date": "31/01/2027", "replacement": None, "url": "https://x"}}, "YYYY-MM-DD"),
        ({"deprecation": {"date": "2027-01-31", "url": "https://x"}}, "deprecation must be null or"),
        ({"deprecation": {"date": "2027-01-31", "replacement": None, "url": "http://x"}}, "https source"),
        ({"deprecation": {"date": "2027-01-31", "replacement": "", "url": "https://x"}}, "replacement must be"),
        ({"supports_lyrics": True}, "flat keys supports_lyrics"),
        ({"status": "research", "recommended": True}, "not runnable\) and cannot be recommended"),
        ({"status": "retired-hosted-endpoint", "recommended": True}, "cannot be recommended"),
    ],
)
def test_record_level_errors(change, needle):
    record = {**_record(MG), **change}
    with pytest.raises(ValueError, match=needle):
        _registry(record)


@pytest.mark.unit
def test_registry_level_errors():
    record = _record(MG)
    without = {k: v for k, v in record.items() if k != "deprecation"}
    with pytest.raises(ValueError, match="is missing deprecation"):
        _registry(without)
    with pytest.raises(ValueError, match="duplicate model id"):
        _registry(record, copy.deepcopy(record))
    with pytest.raises(ValueError, match="not a backend that runs arbitrary checkpoints"):
        _registry(record, generic={"musicgen": _asset()["generic_backends"]["diffusers"]})
    with pytest.raises(ValueError, match="unknown top-level keys: model"):
        _registry(record, model=[])
    with pytest.raises(ValueError, match="version must be an integer"):
        MusicModelCapabilitiesRegistry(data={"version": True, "models": [record]})
    with pytest.raises(CapabilitySchemaError, match="generic_backends.diffusers"):
        _registry(record, generic={"diffusers": {**_asset()["generic_backends"]["diffusers"], "tasks": []}})
    deprecated = _registry(_record(EL)).get(EL)
    assert dict(deprecated.deprecation) == {"date": "2027-01-31", "replacement": "music_v2_5", "url": "https://elevenlabs.io/docs/overview/models"}
    assert _registry(record).get(MG).deprecation is None


@pytest.mark.unit
def test_runnable_status_is_an_allow_list():
    from abstractmusic.model_capabilities import is_runnable_status

    assert [is_runnable_status(s) for s in ("validated-mps", "remote-api-configured", "implemented-unvalidated",
                                            "configured-unvalidated-gated", "smoke-validated-mps")] == [True] * 5
    assert [is_runnable_status(s) for s in ("planned-research", "research", "incompatible-x", "retired-hosted-endpoint",
                                            "beta", "", None)] == [False] * 7
    assert default_registry().get(ACE).status == "retired-hosted-endpoint"


# --------------------------------------------------------------------------- immutability and the flat view


@pytest.mark.unit
def test_blocks_from_the_registry_are_deeply_immutable():
    caps = default_registry().capabilities(MM)
    with pytest.raises(TypeError):
        caps.runtime.memory_gb["staged"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        caps.runtime.runtimes["torch"] = ("cpu",)  # type: ignore[index]
    with pytest.raises((TypeError, AttributeError)):
        caps.output.duration_semantics_by_format  # noqa: B018 (None here; mapping on ACE Music below)
        default_registry().capabilities(ACE).output.duration_semantics_by_format["mp3"] = "exact"  # type: ignore[index]
    with pytest.raises(AttributeError):
        caps.runtime.memory_gb._data = {}  # type: ignore[attr-defined]
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.inputs.lyrics.support = "unsupported"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.output.max_duration_s = 1  # type: ignore[misc]
    assert isinstance(caps.inputs.section_tags.values, tuple) and isinstance(caps.licence.conditions, tuple)
    assert isinstance(caps.runtime.compute_s_per_audio_s["mlx_resident"], tuple)
    assert default_registry().capabilities(MM).runtime.memory_gb["staged"] == 17.5  # measured (MLX), not rounded
    assert {caps: 1}[default_registry().capabilities(MM)] == 1  # hashable, equal blocks hash alike


@pytest.mark.unit
def test_the_flat_view_keeps_unknown_as_none():
    reg = default_registry()
    native = reg.get("ACE-Step/acestep-v15-base")  # negative prompt: not established for the DiT
    assert native.supports_negative_prompt is None and native.raw["supports_negative_prompt"] is None
    generic = reg.generic_capabilities("diffusers").legacy_fields()
    assert generic["supports_negative_prompt"] is None and generic["supports_reference_audio"] is None
    assert generic["supports_guidance_scale"] is None and generic["supports_video"] is False
    assert generic["supports_vocals"] is None and generic["supports_instrumental"] is None
    musicgen = reg.get(MG)
    assert musicgen.supports_lyrics is False and musicgen.supports_guidance_scale is True
    assert musicgen.raw["supports_vocals"] is False and musicgen.raw["supports_instrumental"] is True
    assert reg.get(MM).sample_rate_hz == 44100 and reg.get(ACE).sample_rate_hz is None
    assert reg.get(ACE).raw["remote"] is True and reg.get(ACE).raw["local"] is False
    assert reg.get(MM).raw["local"] is True and reg.get(MM).raw["remote"] is False
    assert reg.get(MM).max_duration_s == 360 and reg.get(ACE).max_duration_s is None
    assert reg.get(EL).raw["license_url"] == "https://elevenlabs.io/music-terms"
    assert reg.get("Dalision/Omni2Sound").input_modalities == ("text", "video")
    assert reg.get(HEART).input_modalities == ("text", "lyrics", "tags", "composition_plan")
    assert reg.get(EL).input_modalities == ("text", "lyrics", "composition_plan")
    assert reg.get(EL).raw["supports_reference_audio"] is False and reg.get(EL).raw["supports_video"] is False
    assert reg.get(XL).raw["supports_reference_audio"] is False
    # The licence projection: allowed -> True, not_allowed and conditional -> False, null -> None.
    assert [reg.get(m).commercial_allowed for m in (XL, MG, MM, "LH-Tech-AI/TinyMozart_v2_85M")] == [True, False, False, None]


@pytest.mark.unit
def test_post_and_inherent_count_as_supported_and_unknown_content_is_none():
    reg = default_registry()
    packages = {"AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit"}
    assert {s.id for s in reg.find_models(needs=("fade",))} == {MM} | packages  # MiniMax-Music3 fades after generation
    assert MG in {s.id for s in reg.find_models(needs=("instrumental_switch",))}  # inherent: instrumental only
    assert reg.capabilities(MM).has("fade") is True and reg.capabilities(MG).has("instrumental_switch") is True
    assert reg.capabilities(XL).has("instrumental") is None  # content not established
    assert reg.capabilities(MG).has("vocals") is False


@pytest.mark.unit
def test_two_rates_have_no_single_flat_rate_and_any_language_is_sung():
    block = _block(MM)
    block["output"]["sample_rates_hz"] = [44100, 48000]
    block["content"]["vocals"]["values"] = "any"
    caps = MusicModelCapabilities.from_dict(block)
    assert caps.legacy_fields()["sample_rate_hz"] is None
    assert caps.sings_language("de") is True and caps.sings_language("Klingon") is True


@pytest.mark.unit
def test_no_unrunnable_record_is_recommended():
    reg = default_registry()
    assert reg.get(ACE).recommended is False
    from abstractmusic.model_capabilities import is_runnable_status

    assert all(is_runnable_status(s.status) for s in reg.list_models() if s.recommended)


@pytest.mark.unit
def test_no_shipped_text_cites_a_scratch_path():
    """Users read the registry through `abstractmusic models --json` and the plugin: no string in
    it, and no file under src/, may point into the untracked scratch area."""

    from pathlib import Path

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    assert [s for s in strings(_asset()) if "untracked/" in s] == []
    src = Path(__file__).resolve().parents[1] / "src"
    offenders = [str(path.relative_to(src)) for path in src.rglob("*")
                 if path.is_file() and path.suffix in {".py", ".json", ".md", ".txt", ".toml"}
                 and "untracked/" in path.read_text(encoding="utf-8", errors="replace")]
    assert offenders == []



@pytest.mark.unit
def test_adherence_is_one_record_per_condition_and_the_first_is_the_default_request():
    caps = default_registry().capabilities(MM)
    lyrics, key, tempo = caps.inputs.lyrics.adherence, caps.controls.key.adherence, caps.controls.tempo.adherence
    assert [(a.rate, a.n) for a in lyrics] == [(0.55, 28), (0.97, 12)] and "one-line caption" in lyrics[0].condition
    assert "not a comparison of caption forms" in lyrics[1].note  # two samples, other lyrics
    assert [(a.rate, a.n) for a in key] == [(0.75, 8), (0, 6), (0.5, 6)] and key[0].condition.startswith("--keyscale")
    assert caps.controls.key.primary_adherence is key[0] and len(tempo) == 1 and caps.controls.seed.primary_adherence is None
    assert caps.controls.time_signature.adherence is None

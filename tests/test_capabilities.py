"""The typed capability block: schema, registry migration, queries, backends, manager
checks, plugin surfaces and the CLI `models` listing."""

from __future__ import annotations

import copy
import json
import warnings
from importlib import resources

import pytest

from abstractmusic.capabilities import (
    CONTROL_NAMES,
    EVIDENCE_GROUPS,
    INPUT_NAMES,
    MATRIX_COLUMNS,
    TOP_KEYS,
    Adherence,
    CapabilityQuery,
    CapabilitySchemaError,
    Content,
    ContentMode,
    Controls,
    Feature,
    Inputs,
    Licence,
    MusicModelCapabilities,
    Output,
    Runtime,
    language_code,
)
from abstractmusic.model_capabilities import LEGACY_KEYS, MusicModelCapabilitiesRegistry, default_registry
from abstractmusic.prompt_planner import MusicRequestError, MusicRequestWarning
from abstractmusic.types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities


def _asset() -> dict:
    with resources.files("abstractmusic").joinpath("assets/music_model_capabilities.json").open() as fh:
        return json.load(fh)


def _keyset(cls) -> set:
    return set(cls.KEYS)


# --------------------------------------------------------------------------- #
# Every record answers every key
# --------------------------------------------------------------------------- #


def _assert_complete(block: dict, where: str) -> None:
    assert set(block) == set(TOP_KEYS), where
    assert set(block["inputs"]) == set(INPUT_NAMES), where
    assert set(block["controls"]) == set(CONTROL_NAMES), where
    assert set(block["content"]) == {"vocals", "instrumental"}, where
    for name in INPUT_NAMES:
        assert set(block["inputs"][name]) == _keyset(Feature), f"{where}.inputs.{name}"
    for name in CONTROL_NAMES:
        assert set(block["controls"][name]) == _keyset(Feature), f"{where}.controls.{name}"
        adherence = block["controls"][name]["adherence"]
        if adherence is not None:
            assert isinstance(adherence, list) and adherence, f"{where}.controls.{name}"
            assert all(set(record) == _keyset(Adherence) for record in adherence)
    for name in ("vocals", "instrumental"):
        assert set(block["content"][name]) == _keyset(ContentMode), f"{where}.content.{name}"
    assert set(block["output"]) == _keyset(Output), where
    assert set(block["runtime"]) == _keyset(Runtime), where
    assert set(block["licence"]) == _keyset(Licence), where
    assert set(block["limits"]) == {"prompt", "lyrics", "lyrics_words_per_second"}, where
    for name in ("prompt", "lyrics"):
        assert set(block["limits"][name]) == {"max", "unit", "overflow", "note"}, where
    assert set(block["runtime"]["seed_reproducibility"]) == {"scope", "prefix_across_durations", "note"}, where
    assert set(block["evidence"]) == set(EVIDENCE_GROUPS), where


@pytest.mark.unit
def test_every_registry_record_carries_every_schema_key():
    data = _asset()
    assert len(data["models"]) == 19
    for record in data["models"]:
        assert "deprecation" in record, record["id"]
        assert "capabilities" in record, f"{record['id']} has no capabilities block"
        _assert_complete(record["capabilities"], record["id"])
    for kind, block in data["generic_backends"].items():
        _assert_complete(block, f"generic {kind}")


@pytest.mark.unit
def test_the_asset_is_canonical_and_has_no_flat_duplicates():
    for record in _asset()["models"]:
        assert not set(LEGACY_KEYS) & set(record), f"{record['id']} repeats flat keys the block derives"
        block = record["capabilities"]
        assert MusicModelCapabilities.from_dict(block).to_dict() == block, record["id"]


@pytest.mark.unit
def test_omitting_a_key_is_refused_and_null_is_accepted():
    record = _asset()["models"][0]
    block = record["capabilities"]
    for path in (("inputs", "lyrics", "note"), ("controls", "tempo"), ("output", "channels"), ("evidence", "licence")):
        broken = copy.deepcopy(block)
        target = broken
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
        with pytest.raises(CapabilitySchemaError, match="missing"):
            MusicModelCapabilities.from_dict(broken)
    ok = copy.deepcopy(block)
    ok["inputs"]["lyrics"]["support"] = None
    ok["output"]["max_duration_s"] = None
    assert MusicModelCapabilities.from_dict(ok).inputs.lyrics.supported is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "path, value, message",
    [
        (("inputs", "lyrics", "support"), "yes", "must be one of"),
        (("controls", "seed", "adherence"), [{"condition": "plain", "rate": 2, "n": 3, "metric": "share_of_clips", "note": None}], "between 0 and 1"),
        (("output", "duration_semantics"), "fixed_set", "duration_set_s"),
        (("output", "channels"), 0, "positive integer"),
        (("evidence", "tasks"), ["code", "not_established"], "cannot be combined"),
        (("runtime", "location"), "cloud", "must be one of"),
        (("controls", "seed", "extra"), 1, "unknown keys"),
    ],
)
def test_bad_values_are_refused(path, value, message):
    block = copy.deepcopy(_asset()["models"][0]["capabilities"])
    target = block
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(CapabilitySchemaError, match=message):
        MusicModelCapabilities.from_dict(block)


@pytest.mark.unit
def test_a_record_with_both_the_block_and_flat_keys_is_refused():
    record = copy.deepcopy(_asset()["models"][0])
    record["supports_lyrics"] = True
    with pytest.raises(ValueError, match="flat keys"):
        MusicModelCapabilitiesRegistry(data={"version": 1, "models": [record]})


# --------------------------------------------------------------------------- #
# Legacy view derived from the block (one source of truth)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_flat_keys_are_derived_from_the_block():
    reg = MusicModelCapabilitiesRegistry()
    ace = reg.get("acemusic/ace-step-api")
    assert ace.raw["remote"] is True and ace.raw["local"] is False and set(ace.output_formats) == {"wav", "mp3", "flac"}
    eleven = reg.get("elevenlabs/music_v1")
    assert list(eleven.input_modalities) == ["text", "lyrics", "composition_plan"] and eleven.supports_negative_prompt
    musicgen = reg.get("facebook/musicgen-small")
    assert musicgen.max_duration_s == 30.0 and musicgen.sample_rate_hz == 32000  # the backend caps at 30 s
    mini = reg.get("MiniMaxAI/MiniMax-Music3")
    assert mini.raw["supports_vocals"] is True and mini.raw["license_url"].endswith("/LICENSE")
    # commercial_use "conditional" (USD 20M threshold): the 0.1.18 boolean is its restrictive projection.
    assert len(mini.license_conditions) == 6 and mini.commercial_allowed is False
    assert mini.capabilities.licence.commercial_use == "conditional"
    assert reg.get("facebook/musicgen-small").commercial_allowed is False
    assert reg.get("ACE-Step/acestep-v15-xl-turbo-diffusers").commercial_allowed is True
    assert reg.get("stabilityai/stable-audio-open-small").commercial_allowed is False
    assert reg.get("LH-Tech-AI/TinyMozart_v2_85M").commercial_allowed is None
    heart = reg.get("HeartMuLa/HeartMuLa-oss-3B-happy-new-year")
    assert list(heart.input_modalities) == ["text", "lyrics", "tags", "composition_plan"]  # a plan is rendered into lyrics and tags
    mozart = reg.get("LH-Tech-AI/TinyMozart_v2_85M")
    assert list(mozart.input_modalities) == [] and mozart.tasks == ("unconditional_midi",)
    # Changing the block changes the flat view.
    record = copy.deepcopy(next(r for r in _asset()["models"] if r["id"] == "facebook/musicgen-small"))
    record["capabilities"]["output"]["max_duration_s"] = 12
    assert MusicModelCapabilitiesRegistry(data={"version": 1, "models": [record]}).get(record["id"]).max_duration_s == 12


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_the_owner_question_has_a_true_answer():
    reg = MusicModelCapabilitiesRegistry()
    found = reg.find_models(needs=("lyrics", "key"), language="fr", min_duration_s=180)
    # ACE-Step XL: French is named by the Diffusers documentation, key is a pipeline argument,
    # 10 to 600 s; MiniMax-Music3: French measured, key written into the caption.
    assert {spec.id for spec in found} == {
        "ACE-Step/Ace-Step1.5",  # French in the reference's language list, key in the metas block, 10 to 600 s
        "MiniMaxAI/MiniMax-Music3",
        "AbstractFramework/minimax-music3-8bit",  # its pre-quantized MLX packages: the same model, the same capabilities
        "AbstractFramework/minimax-music3-4bit",
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers",
        "ACE-Step/acestep-v15-xl-base-diffusers",
    }


@pytest.mark.unit
def test_not_established_never_meets_a_requirement():
    reg = MusicModelCapabilitiesRegistry()
    # ACE Music takes a vocal language, but which ones it sings is not established.
    assert "acemusic/ace-step-api" not in {s.id for s in reg.find_models(language="fr", include_unrunnable=True)}
    reasons = CapabilityQuery(language="fr").failures(reg.capabilities("acemusic/ace-step-api"))
    assert reasons == ["language fr: not established"]
    # A language MiniMax-Music3 was not measured in is not established either (not "no").
    assert reg.capabilities("MiniMaxAI/MiniMax-Music3").sings_language("German") is None
    assert reg.capabilities("MiniMaxAI/MiniMax-Music3").sings_language("Mandarin") is True
    assert reg.capabilities("facebook/musicgen-small").sings_language("en") is False
    # max duration unknown: never meets a length (ACE Music: the protocol states none).
    assert reg.capabilities("acemusic/ace-step-api").output.max_duration_s is None
    assert "acemusic/ace-step-api" not in {s.id for s in reg.find_models(min_duration_s=10, include_unrunnable=True)}
    assert CapabilityQuery(duration_s=10).failures(reg.capabilities("acemusic/ace-step-api")) == ["not established: duration_s"]


@pytest.mark.unit
def test_query_filters():
    reg = MusicModelCapabilitiesRegistry()
    ids = lambda **kw: [s.id for s in reg.find_models(**kw)]  # noqa: E731
    assert set(ids(location="remote")) == {"elevenlabs/music_v1"}  # ACE Music: hosted endpoint retired
    assert set(ids(location="remote", include_unrunnable=True)) == {"acemusic/ace-step-api", "elevenlabs/music_v1"}
    assert ids(format="flac") == [] and ids(format="flac", include_unrunnable=True) == ["acemusic/ace-step-api"]
    assert ids(format="FLAC", include_unrunnable=True) == ["acemusic/ace-step-api"]  # format names fold case
    assert set(ids(device="apple-gpu")) == {"MiniMaxAI/MiniMax-Music3", "AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit"}
    assert "facebook/musicgen-small" not in ids(commercial=True) and "MiniMaxAI/MiniMax-Music3" not in ids(commercial=True)
    assert "MiniMaxAI/MiniMax-Music3" in ids(commercial="conditional") and "facebook/musicgen-small" in ids(commercial=False)
    assert set(ids(needs="negative_prompt")) == {"elevenlabs/music_v1", "OpenMOSS-Team/MOSS-SoundEffect-v2.0"}
    assert set(ids(exact_duration=True, min_duration_s=120)) == {
        "ACE-Step/Ace-Step1.5",
        "MiniMaxAI/MiniMax-Music3",
        "AbstractFramework/minimax-music3-8bit",
        "AbstractFramework/minimax-music3-4bit",
        "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers",
        "ACE-Step/acestep-v15-xl-base-diffusers",
        "stabilityai/stable-audio-3-small-music",
        "stabilityai/stable-audio-3-small-sfx",
        "stabilityai/stable-audio-3-medium",
    }
    default = ids(needs="lyrics")
    assert "HeartMuLa/HeartMuLa-oss-3B-happy-new-year" in default and "ACE-Step/acestep-v15-base" not in default
    assert default == ids(needs="lyrics", runnable=True)
    assert "m-a-p/YuE-s1-7B-anneal-en-cot" in ids(needs="lyrics", include_unrunnable=True)
    assert set(ids(needs="lyrics", runnable=False)) == {
        "acemusic/ace-step-api", "ACE-Step/acestep-v15-base", "ACE-Step/acestep-v15-sft",
        "m-a-p/YuE-s1-7B-anneal-en-cot",
    }
    assert ids(backend="acemusic") == [] and ids(backend="acemusic", include_unrunnable=True) == ["acemusic/ace-step-api"]
    assert set(ids(task="text_to_audio")) == {
        "stabilityai/stable-audio-open-small", "stabilityai/stable-audio-3-small-music",
        "stabilityai/stable-audio-3-small-sfx", "stabilityai/stable-audio-3-medium",
        "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
    }


@pytest.mark.unit
def test_unknown_names_are_errors_that_list_the_known_ones():
    reg = MusicModelCapabilitiesRegistry()
    with pytest.raises(ValueError, match="Known: acemusic, acestep"):
        reg.find_models(backend="minimax")
    with pytest.raises(ValueError, match="unknown capability tempos; known: prompt"):
        reg.find_models(needs=("tempos",))
    with pytest.raises(Exception, match="Known: .*MiniMaxAI/MiniMax-Music3"):
        reg.capabilities("MiniMax/Music3")
    with pytest.raises(Exception, match="Known: diffusers"):
        reg.generic_capabilities("musicgen")
    with pytest.raises(ValueError, match="unrecognised language"):
        CapabilityQuery(language="Klingon")


@pytest.mark.unit
def test_language_codes():
    assert [language_code(v) for v in ("fr", "fr-FR", "French", "Mandarin", "pt_BR", "zz", "yue", "Cantonese")] == ["fr", "fr", "fr", "zh", "pt", None, "yue", "yue"]


# --------------------------------------------------------------------------- #
# Matrix (the docs page is generated from this)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_the_matrix_is_generated_from_the_blocks():
    reg = MusicModelCapabilitiesRegistry()
    text = reg.capability_matrix()
    lines = text.strip().splitlines()
    assert lines[0] == "| " + " | ".join(MATRIX_COLUMNS) + " |"
    assert len(lines) == 2 + len(reg.find_models())  # the runnable models by default
    assert len(reg.capability_matrix(include_unrunnable=True).strip().splitlines()) == 2 + len(reg.list_models())
    row = next(line for line in lines if line.startswith("| MiniMaxAI/MiniMax-Music3 "))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    by_column = dict(zip(MATRIX_COLUMNS, cells))
    assert by_column["tempo"] == "prompt (10% of 20)" and by_column["key"] == "prompt (75% of 8)"
    assert by_column["lyrics"] == "native (median recall 55%, n=28)" and by_column["instrumental_switch"] == "native (50% of 14)" and by_column["commercial"] == "conditional"
    assert by_column["languages"] == "en,zh,es,fr,ja" and by_column["max_s"] == "360" and by_column["fade"] == "post"
    full = reg.capability_matrix(include_unrunnable=True).strip().splitlines()
    ace = dict(zip(MATRIX_COLUMNS, [c.strip() for c in next(l for l in full if "| acemusic/" in l).strip("|").split("|")]))
    assert ace["languages"] == "?" and ace["inference_steps"] == "no" and ace["licence"] == "ACE Music API Terms"
    assert ace["duration"] == "exact (mp3: ?, flac: ?)" and ace["reference_audio"] == "not implemented here"
    mozart = dict(zip(MATRIX_COLUMNS, [c.strip() for c in next(l for l in full if "| LH-Tech-AI/" in l).strip("|").split("|")]))
    assert mozart["languages"] == "no" and mozart["commercial"] == "?" and mozart["duration"] == "?"
    mg = dict(zip(MATRIX_COLUMNS, [c.strip() for c in next(l for l in lines if "| facebook/" in l).strip("|").split("|")]))
    assert mg["commercial"] == "no" and mg["instrumental_switch"] == "inherent" and mg["duration"] == "exact"
    assert reg.capability_matrix(fmt="text").splitlines()[0].startswith("model")
    with pytest.raises(ValueError):
        reg.capability_matrix(fmt="html")


# --------------------------------------------------------------------------- #
# Backends: the block of the model they run
# --------------------------------------------------------------------------- #


def _backends():
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig
    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig
    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig
    from abstractmusic.backends.musicgen import MusicGenBackend
    from abstractmusic.backends.stable_audio import StableAudioBackend, StableAudioBackendConfig
    from abstractmusic.backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

    return {
        "acemusic/ace-step-api": AceMusicBackend(config=AceMusicBackendConfig()),
        "elevenlabs/music_v1": ElevenLabsMusicBackend(config=ElevenLabsMusicBackendConfig()),
        "ACE-Step/acestep-v15-xl-turbo-diffusers": AceStepBackend(config=AceStepBackendConfig()),
        "facebook/musicgen-small": MusicGenBackend(),
        "stabilityai/stable-audio-open-small": StableAudioBackend(config=StableAudioBackendConfig()),
        "stabilityai/stable-audio-3-small-music": StableAudio3Backend(config=StableAudio3BackendConfig()),
        "stabilityai/stable-audio-3-small-sfx": StableAudio3Backend(config=StableAudio3BackendConfig(model_id="small-sfx")),
        "MiniMaxAI/MiniMax-Music3": MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig()),
        "generic diffusers": DiffusersAudioBackend(config=DiffusersAudioBackendConfig(model_id="someone/audio-model")),
    }


@pytest.mark.unit
def test_every_backend_reports_the_block_of_its_model():
    reg = default_registry()
    found = {}
    for key, backend in _backends().items():
        caps = backend.get_capabilities()
        expected = reg.generic_capabilities("diffusers") if key == "generic diffusers" else reg.capabilities(key)
        assert caps.model_capabilities == expected, key
        block = caps.model_capabilities
        legacy = block.legacy_fields()
        checks = {
            "supported_tasks": (set(caps.supported_tasks), set(block.tasks)),
            "output_formats": (set(caps.output_formats), set(block.output.formats)),
            "supports_lyrics": (bool(caps.supports_lyrics), legacy["supports_lyrics"]),
            "supports_negative_prompt": (caps.supports_negative_prompt, block.inputs.negative_prompt.supported),
            "supports_guidance_scale": (caps.supports_guidance_scale, block.controls.guidance_scale.supported),
            "max_duration_s": (caps.max_duration_s, block.output.max_duration_s),
            # An instance reports the rate of its configuration (ElevenLabs: the configured mp3
            # output_format); it must be one the block lists.
            "sample_rates_hz": (
                (set(caps.sample_rates_hz) <= set(block.output.sample_rates_hz)) if caps.sample_rates_hz and block.output.sample_rates_hz
                else (tuple(caps.sample_rates_hz or ()) or None) == block.output.sample_rates_hz,
                True,
            ),
            "commercial_allowed": (caps.commercial_allowed, legacy["commercial_allowed"]),
        }
        for name, (old, new) in checks.items():
            if old != new:
                found[(key, name)] = (old, new)
    assert found == {}, found


@pytest.mark.unit
def test_a_model_the_registry_does_not_list_has_no_block():
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    assert AceMusicBackend(config=AceMusicBackendConfig(model="another-remote-model")).get_capabilities().model_capabilities is None
    unreviewed = AceStepBackend(config=AceStepBackendConfig(model_id="someone/acestep-finetune"))
    assert unreviewed.get_capabilities().model_capabilities is None


# --------------------------------------------------------------------------- #
# MusicManager: uniform refusals and notes
# --------------------------------------------------------------------------- #


class _Backend:
    backend_id = "test:fake"

    def __init__(self, block, *, own_notes=(), model_id="fake/model"):
        self.block = block
        self.own_notes = own_notes
        self.model_id = model_id
        self.requests = []

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=self.block, own_request_notes=self.own_notes)

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=b"RIFF", mime_type="audio/wav")


def _manager(model_id: str, **kw):
    from abstractmusic.music_manager import MusicManager

    backend = _Backend(default_registry().capabilities(model_id), model_id=model_id, **kw)
    return MusicManager(backend=backend), backend


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_id, kwargs, message",
    [
        ("stabilityai/stable-audio-3-small-music", {"lyrics": "[verse]\nla"}, "has no lyrics input"),
        ("MiniMaxAI/MiniMax-Music3", {"negative_prompt": "drums"}, "does not support negative_prompt"),
        ("MiniMaxAI/MiniMax-Music3", {"reference_audio": "ref.wav"}, "takes no reference audio input"),
        ("acemusic/ace-step-api", {"video": "clip.mp4"}, "takes no video input"),
        ("stabilityai/stable-audio-3-small-music", {"vocal_language": "fr"}, "has no vocal-language input"),
        ("elevenlabs/music_v1", {"vocal_language": "fr"}, "has no vocal-language input"),
        ("MiniMaxAI/MiniMax-Music3", {"format": "mp3"}, "writes wav"),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": 400}, "at most 360 s"),
        ("elevenlabs/music_v1", {"duration_s": 2}, "at least 3 s"),
        ("stabilityai/stable-audio-3-small-music", {"sample_rate": 48000}, "produces 44100 Hz"),
        ("facebook/musicgen-small", {"num_inference_steps": 20}, "no inference steps control"),
        ("acemusic/ace-step-api", {"num_inference_steps": 20}, "no inference steps control"),
        ("elevenlabs/music_v1", {"guidance_scale": 3.0}, "no guidance scale control"),
        ("stabilityai/stable-audio-3-small-music", {"bpm": 120}, "no tempo control"),
        ("facebook/musicgen-small", {"keyscale": "C major"}, "no key control"),
        ("stabilityai/stable-audio-open-small", {"timesignature": "3", "task": "text_to_audio"}, "no time signature control"),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"positive_styles": ["jazz"]}, "no style tags control"),
        ("acemusic/ace-step-api", {"allow_early_end": True}, "no early end control"),
        ("stabilityai/stable-audio-3-small-music", {"fade_out_s": 2.0}, "no fade control"),
        ("LH-Tech-AI/TinyMozart_v2_85M", {"lyrics": "la", "task": "unconditional_midi"}, "has no lyrics input"),
        ("stabilityai/stable-audio-3-small-sfx", {"task": "text_to_music"}, "does not do the task 'text_to_music'"),
        ("MiniMaxAI/MiniMax-Music3", {"task": "speech"}, "does not do the task 'speech'"),
        ("stabilityai/stable-audio-3-small-music", {"composition_plan": {"sections": []}}, "takes no composition plan"),
    ],
)
def test_a_feature_the_model_cannot_honour_is_refused_before_generation(model_id, kwargs, message):
    manager, backend = _manager(model_id)
    with pytest.raises(MusicRequestError, match=message) as caught:
        manager.generate_audio("a song", **kwargs)
    assert model_id in str(caught.value)
    assert backend.requests == [], "nothing was generated"


@pytest.mark.unit
@pytest.mark.parametrize("key", ["instrumental", "planning", "auto_lyrics", "enhance_prompt", "structure_prompt"])
def test_request_switches_are_parsed_strictly(key):
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    with pytest.raises(MusicRequestError, match=f"{key} must be true or false"):
        manager.generate_audio("a song", **{key: "nope"})
    manager.generate_audio("a song", **{key: "no"})
    assert len(backend.requests) == 1 and backend.requests[0].extra.get("instrumental") is None


@pytest.mark.unit
def test_an_instrumental_request_to_a_model_without_instrumentals_is_refused():
    block = default_registry().capabilities("MiniMaxAI/MiniMax-Music3")
    raw = block.to_dict()
    raw["content"]["instrumental"] = {"support": "unsupported", "how": None, "values": None, "note": None}
    raw["controls"]["instrumental_switch"] = {**raw["controls"]["instrumental_switch"], "support": "unsupported", "adherence": None, "excludes": None, "note": None}
    from abstractmusic.music_manager import MusicManager

    backend = _Backend(MusicModelCapabilities.from_dict(raw))
    with pytest.raises(MusicRequestError, match="cannot make an instrumental"):
        MusicManager(backend=backend).generate_audio("a song", instrumental=True)
    MusicManager(backend=_Backend(block)).generate_audio("a song", instrumental=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_id, kwargs",
    [
        ("MiniMaxAI/MiniMax-Music3", {"vocal_language": "de", "lyrics": "[verse]\nla", "keyscale": "C major"}),
        ("acemusic/ace-step-api", {"vocal_language": "fr", "bpm": 120, "seed": 3}),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"lyrics": "[verse]\nla", "bpm": 90}),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"bpm": 90, "instrumental": True}),  # with lyrics: excluded
        ("elevenlabs/music_v1", {"negative_prompt": "drums", "duration_s": 600, "format": "mp3"}),
        ("stabilityai/stable-audio-3-small-music", {"num_inference_steps": 8, "guidance_scale": 1.0, "seed": 1, "duration_s": 120, "sample_rate": 44100}),
        ("acemusic/ace-step-api", {"sample_rate": 22050}),  # rates not established: passed through
    ],
)
def test_supported_and_not_established_features_pass_through(model_id, kwargs):
    manager, backend = _manager(model_id)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.generate_audio("a song", **kwargs)
    assert len(backend.requests) == 1
    assert [w for w in caught if issubclass(w.category, MusicRequestWarning)] == []


@pytest.mark.unit
def test_a_control_that_is_not_established_is_passed_through():
    from abstractmusic.music_manager import MusicManager

    generic = default_registry().generic_capabilities("diffusers")
    assert generic.controls.seed.support is None and generic.inputs.negative_prompt.support is None
    backend = _Backend(generic)
    MusicManager(backend=backend).generate_audio(
        "a sound", seed=4, num_inference_steps=20, guidance_scale=2.0, negative_prompt="hiss"
    )
    assert backend.requests[0].seed == 4 and backend.requests[0].negative_prompt == "hiss"


@pytest.mark.unit
def test_planned_style_tags_are_carried_by_the_prompt():
    manager, backend = _manager("stabilityai/stable-audio-3-small-music")
    manager.generate_audio("a song", positive_styles=["jazz"], planning=True)
    assert "jazz" in backend.requests[0].prompt


@pytest.mark.unit
def test_a_loosely_followed_prompt_control_gets_one_note():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.generate_audio("a song", bpm=120, keyscale="C major")
    codes = [getattr(w.message, "code", "") for w in caught]
    assert codes == ["tempo_request_is_a_hint"], codes  # key: 75% is not low
    assert "10% of 20 clips" in str(caught[0].message) and "MiniMaxAI/MiniMax-Music3" in str(caught[0].message)
    # The backend that emits its own note is not repeated.
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3", own_notes=("tempo_request_is_a_hint",))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.generate_audio("a song", bpm=120)
    assert [getattr(w.message, "code", "") for w in caught] == []


@pytest.mark.unit
def test_the_real_minimax_backend_reports_its_own_tempo_note():
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    caps = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig()).get_capabilities()
    assert "tempo_request_is_a_hint" in caps.own_request_notes


@pytest.mark.unit
def test_capabilities_that_cannot_be_read_are_an_error_not_no_limits():
    from abstractmusic.music_manager import MusicManager

    class Broken(_Backend):
        def get_capabilities(self):
            raise RuntimeError("registry unreadable")

    backend = Broken(None)
    with pytest.raises(RuntimeError, match="registry unreadable"):
        MusicManager(backend=backend).generate_audio("a song")
    with pytest.raises(RuntimeError, match="registry unreadable"):
        MusicManager(backend=backend).generate_audio("a song", planning=True)
    assert backend.requests == []


@pytest.mark.unit
def test_a_backend_without_a_block_uses_the_named_model_and_an_unknown_name_is_an_error():
    from abstractmusic.errors import UnknownModelError
    from abstractmusic.music_manager import MusicManager

    backend = _Backend(None, model_id=None)
    with pytest.raises(MusicRequestError, match="no tempo control"):
        MusicManager(backend=backend, model_id="facebook/musicgen-small").generate_audio("x", bpm=100)
    with pytest.raises(UnknownModelError, match="Known: "):
        MusicManager(backend=backend, model_id="no/such-model").generate_audio("x")
    MusicManager(backend=backend).generate_audio("x", bpm=100)  # nothing named, nothing established
    assert len(backend.requests) == 1


# --------------------------------------------------------------------------- #
# AbstractCore plugin: the same block on every surface
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_plugin_records_carry_the_block(monkeypatch, cache_model):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    cache_model("ACE-Step/acestep-v15-xl-turbo-diffusers")

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    class Owner:
        config = {}

    registry = Registry()
    plugin.register(registry)
    capability = registry.factories["abstractmusic:acestep"](Owner())
    expected = default_registry().capabilities("ACE-Step/acestep-v15-xl-turbo-diffusers").to_dict()

    (record,) = [r for r in capability.list_models(task="text_to_music") if r["metadata"]["usable"]]
    assert record["capabilities"] == expected and record["metadata"]["capabilities"] == expected
    assert record["license"] == "MIT" and record["formats"] == ["wav"]  # today's keys kept
    assert capability.list_provider_models(task="text_to_music")[0]["capabilities"] == expected
    details = {d["provider_id"]: d for d in capability.provider_details(task="text_to_music")}
    acestep_caps = details["acestep"]["metadata"]["capabilities"]
    assert acestep_caps["ACE-Step/acestep-v15-xl-turbo-diffusers"] == expected
    assert set(acestep_caps) == set(details["acestep"]["metadata"]["models"])
    catalog = capability.capability_catalog(task="text_to_music")
    assert catalog["models"][0]["capabilities"] == expected
    assert catalog["providers"][0]["metadata"]["capabilities"]["ACE-Step/acestep-v15-xl-turbo-diffusers"] == expected
    json.dumps(catalog)  # JSON-serializable end to end


@pytest.mark.unit
def test_plugin_configured_diffusers_model_carries_the_generic_block(monkeypatch, cache_model):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    # The configured checkpoint is host config: ABSTRACTMUSIC_MODEL_ID no longer configures anything.
    cache_model("someone/custom-audio-model")

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    class Owner:
        config = {"music_model_id": "someone/custom-audio-model"}

    registry = Registry()
    plugin.register(registry)
    capability = registry.factories["abstractmusic:diffusers"](Owner())
    generic = default_registry().generic_capabilities("diffusers").to_dict()
    (record,) = [r for r in capability.list_models(task="text_to_audio") if r["metadata"]["usable"]]
    assert record["capabilities"] == generic and record["metadata"]["capabilities"] == generic
    (provider,) = capability.available_providers(task="text_to_audio")
    assert provider["metadata"]["capabilities"] == {"someone/custom-audio-model": generic}


# --------------------------------------------------------------------------- #
# CLI: abstractmusic models
# --------------------------------------------------------------------------- #


def _cli(argv, capsys):
    from abstractmusic.cli import main

    code = main(["models", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.mark.unit
def test_cli_models_answers_the_owner_question(capsys):
    code, out, _err = _cli(["--needs", "lyrics", "--needs", "key", "--language", "fr", "--min-duration", "180"], capsys)
    assert code == 0
    rows = out.strip().splitlines()
    assert rows[0].startswith("model") and {r.split()[0] for r in rows[1:]} == {
        "ACE-Step/Ace-Step1.5",
        "MiniMaxAI/MiniMax-Music3",
        "AbstractFramework/minimax-music3-8bit",
        "AbstractFramework/minimax-music3-4bit",
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers",
        "ACE-Step/acestep-v15-xl-base-diffusers",
    }


@pytest.mark.unit
def test_cli_models_json_is_the_typed_block(capsys):
    code, out, _err = _cli(["--json", "--needs", "lyrics", "--needs", "instrumental"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert {item["model_id"] for item in payload} == {
        "elevenlabs/music_v1", "MiniMaxAI/MiniMax-Music3", "AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit",
        "HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "ACE-Step/Ace-Step1.5",
    }
    code, out, _err = _cli(["--json", "--needs", "lyrics", "--runnable"], capsys)
    runnable = {item["model_id"] for item in json.loads(out)}
    assert "MiniMaxAI/MiniMax-Music3" in runnable
    assert "HeartMuLa/HeartMuLa-oss-3B-happy-new-year" in runnable
    assert not runnable & {"m-a-p/YuE-s1-7B-anneal-en-cot", "ACE-Step/acestep-v15-base"}
    for item in payload:
        assert item["capabilities"] == default_registry().capabilities(item["model_id"]).to_dict()


@pytest.mark.unit
def test_cli_models_markdown_is_the_registry_matrix(capsys):
    code, out, _err = _cli(["--markdown"], capsys)
    assert code == 0 and out == default_registry().capability_matrix(fmt="markdown")


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv, code, needle",
    [
        (["--engine", "minimax"], 2, "Unknown backend 'minimax'. Known: acemusic"),
        (["--language", "Klingon"], 2, "unrecognised language"),
        (["--needs", "lyrics", "--where", "local", "--format", "flac"], 1, "No registry model meets every requirement"),
    ],
)
def test_cli_models_errors(capsys, argv, code, needle):
    got, _out, err = _cli(argv, capsys)
    assert got == code and needle in err


@pytest.mark.unit
def test_the_documented_matrix_is_the_generated_one():
    """docs/capabilities.md carries `abstractmusic models --markdown` between its markers."""

    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "capabilities.md"
    if not page.is_file():
        pytest.skip("docs are not part of this checkout")
    text = page.read_text(encoding="utf-8")
    begin, end = "<!-- capability-matrix:begin -->", "<!-- capability-matrix:end -->"
    assert text.count(begin) == 1 and text.count(end) == 1
    documented = text.split(begin, 1)[1].split(end, 1)[0].strip()
    generated = MusicModelCapabilitiesRegistry().capability_matrix(fmt="markdown").strip()
    assert documented == generated, "regenerate the matrix: abstractmusic models --markdown"

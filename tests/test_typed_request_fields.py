"""Typed request fields (instrumental, styles, tempo, key, metre) and composition plans rendered
for the models that read [section] tags and style words instead of taking a plan."""

from __future__ import annotations

import pytest

from abstractmusic.composition import (
    NOTE_DURATION_FROM_PLAN,
    NOTE_SECTION_STYLES_FOLDED,
    coerce_composition_plan,
    render_composition_plan,
)
from abstractmusic.errors import MusicRequestError
from abstractmusic.model_capabilities import default_registry
from abstractmusic.music_manager import MusicManager
from abstractmusic.types import (
    PROMOTED_REQUEST_FIELDS,
    AudioGenerationRequest,
    GeneratedAsset,
    MusicBackendCapabilities,
    MusicCompositionPlan,
    MusicSectionPlan,
)


class _Backend:
    backend_id = "test:fake"

    def __init__(self, model_id):
        self.block = default_registry().capabilities(model_id)
        self.model_id = model_id
        self.requests = []

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=self.block)

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=b"RIFF", mime_type="audio/wav")


def _manager(model_id):
    backend = _Backend(model_id)
    return MusicManager(backend=backend), backend


PLAN = {
    "positive_styles": ["dreamy", "synth pop"],
    "sections": [
        {"name": "Verse", "duration_ms": 10000, "lines": ["first line", "second line"]},
        {"name": "Chorus", "duration_ms": 20000, "lines": ["hook"], "positive_styles": ["anthemic"]},
    ],
}


# --------------------------------------------------------------------------- the type


@pytest.mark.unit
def test_promoted_fields_are_typed_and_default_to_unset():
    req = AudioGenerationRequest(prompt="p")
    assert PROMOTED_REQUEST_FIELDS == ("instrumental", "positive_styles", "negative_styles", "bpm", "keyscale", "timesignature")
    assert (req.instrumental, req.positive_styles, req.negative_styles, req.bpm, req.keyscale, req.timesignature) == (None, (), (), None, None, None)
    req = AudioGenerationRequest(prompt="p", instrumental=True, positive_styles=["jazz"], bpm=90, keyscale="C major", timesignature=4)
    assert (req.instrumental, tuple(req.positive_styles), req.bpm, req.keyscale, req.timesignature) == (True, ("jazz",), 90, "C major", 4)


@pytest.mark.unit
def test_a_promoted_key_under_extra_is_moved_to_the_field():
    req = AudioGenerationRequest(prompt="p", extra={"bpm": 90, "instrumental": True, "positive_styles": ["jazz"], "shift": 2})
    assert (req.bpm, req.instrumental, tuple(req.positive_styles)) == (90, True, ("jazz",))
    assert req.extra == {"shift": 2}


@pytest.mark.unit
def test_the_same_value_twice_is_refused_when_it_differs():
    with pytest.raises(ValueError, match="bpm was given twice"):
        AudioGenerationRequest(prompt="p", bpm=90, extra={"bpm": 100})
    req = AudioGenerationRequest(prompt="p", bpm=90, extra={"bpm": 90})  # the same value: no conflict
    assert req.bpm == 90 and "bpm" not in req.extra


@pytest.mark.unit
def test_a_misspelt_field_is_a_type_error():
    with pytest.raises(TypeError):
        AudioGenerationRequest(prompt="p", bpn=90)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- through the manager


@pytest.mark.unit
def test_the_manager_sends_the_typed_fields_not_extra_keys():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    manager.generate_audio("a song", lyrics="la", bpm=100, keyscale="D minor", timesignature="4/4", positive_styles="jazz, piano; jazz", planning=False)
    req = backend.requests[0]
    assert (req.bpm, req.keyscale, req.timesignature) == (100, "D minor", "4/4")
    assert req.positive_styles == ("jazz", "piano")  # one string: split and deduplicated
    assert not {"bpm", "keyscale", "timesignature", "positive_styles", "instrumental"} & set(req.extra)
    manager.generate_audio("a piece", instrumental=True, planning=False)
    assert backend.requests[1].instrumental is True and backend.requests[1].lyrics is None


@pytest.mark.unit
def test_style_words_must_be_strings():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    with pytest.raises(MusicRequestError, match="positive_styles must be words"):
        manager.generate_audio("a song", positive_styles=[1, 2], planning=False)
    assert backend.requests == []


@pytest.mark.unit
def test_a_backend_refuses_a_typed_field_it_does_not_read():
    from abstractmusic.backends._request_checks import refuse_unsupported_fields

    req = AudioGenerationRequest(prompt="p", negative_styles=["noise"], bpm=90)
    with pytest.raises(MusicRequestError, match=r"Fake does not use the request field\(s\) bpm, negative_styles: they would be ignored"):
        refuse_unsupported_fields(req, ("instrumental", "positive_styles"), backend="Fake")
    refuse_unsupported_fields(req, ("negative_styles", "bpm"), backend="Fake")  # all read: nothing to refuse
    with pytest.raises(MusicRequestError, match="instrumental"):  # an explicit False is a value too
        refuse_unsupported_fields(AudioGenerationRequest(prompt="p", instrumental=False), (), backend="Fake")


# --------------------------------------------------------------------------- rendering a plan


@pytest.mark.unit
def test_render_sections_into_tagged_lyrics_and_styles():
    rendered = render_composition_plan(PLAN)
    assert rendered.lyrics == "[Verse]\nfirst line\nsecond line\n\n[Chorus]\nhook"
    assert rendered.positive_styles == ("dreamy", "synth pop", "anthemic")
    assert rendered.negative_styles == ()
    assert rendered.duration_s == 30.0
    assert rendered.notes == (NOTE_SECTION_STYLES_FOLDED, NOTE_DURATION_FROM_PLAN)
    assert rendered.sections == ({"name": "Verse", "lines": 2, "duration_ms": 10000}, {"name": "Chorus", "lines": 1, "duration_ms": 20000})
    assert rendered.as_metadata()["duration_s"] == 30.0


@pytest.mark.unit
def test_render_accepts_the_typed_plan_and_the_elevenlabs_spellings():
    typed = MusicCompositionPlan(positive_styles=("lo-fi",), sections=(MusicSectionPlan(name="Intro", lines=("hum",)),))
    assert render_composition_plan(typed).lyrics == "[Intro]\nhum"
    eleven = {"positive_global_styles": ["lo-fi"], "negative_global_styles": ["noise"], "sections": [{"section_name": "Intro", "lines": ["hum"], "positive_local_styles": ["soft"]}]}
    rendered = render_composition_plan(eleven)
    assert rendered.positive_styles == ("lo-fi", "soft") and rendered.negative_styles == ("noise",)
    assert rendered.duration_s is None  # no durations stated: the request's own length stands
    assert coerce_composition_plan(eleven).sections[0].name == "Intro"


@pytest.mark.unit
def test_render_refuses_what_it_cannot_carry():
    with pytest.raises(MusicRequestError, match="composition_plan and lyrics were both given"):
        render_composition_plan(PLAN, lyrics="my own words")
    with pytest.raises(MusicRequestError, match="duration_s=20 but the composition plan's sections total 30 s"):
        render_composition_plan(PLAN, duration_s=20)
    render_composition_plan(PLAN, duration_s=30.2)  # within half a second: agrees
    with pytest.raises(MusicRequestError, match="unknown key"):
        render_composition_plan({"sectionz": []})
    with pytest.raises(MusicRequestError, match="has no name"):
        render_composition_plan({"sections": [{"lines": ["la"]}]})
    with pytest.raises(MusicRequestError, match="duration_ms"):
        render_composition_plan({"sections": [{"name": "A", "duration_ms": -1}]})
    with pytest.raises(MusicRequestError, match="must be a MusicCompositionPlan or a dict"):
        render_composition_plan("verse, chorus")


@pytest.mark.unit
def test_styles_only_plan_renders_no_lyrics():
    rendered = render_composition_plan({"positive_styles": ["jazz"]}, lyrics="keep my words")
    assert rendered.lyrics is None and rendered.positive_styles == ("jazz",) and rendered.duration_s is None


# --------------------------------------------------------------------------- the registry and the manager


@pytest.mark.unit
def test_the_registry_says_which_models_render_a_plan():
    reg = default_registry()
    prompt = sorted(m.id for m in reg.list_models() if reg.capabilities(m.id).inputs.composition_plan.support == "prompt")
    assert prompt == sorted([
        "AbstractFramework/minimax-music3-4bit",  # the two packaged MiniMax-Music3 records inherit
        "AbstractFramework/minimax-music3-8bit",
        "ACE-Step/Ace-Step1.5",
        "ACE-Step/acestep-v15-xl-base-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers",
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
        "MiniMaxAI/MiniMax-Music3",
    ])
    assert reg.capabilities("elevenlabs/music_v1").inputs.composition_plan.support == "native"
    assert reg.capabilities("stabilityai/stable-audio-3-small-music").inputs.composition_plan.support == "unsupported"


@pytest.mark.unit
def test_a_plan_to_a_song_model_with_a_style_input_becomes_lyrics_styles_and_length():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    asset = manager.generate_audio("a dreamy song", composition_plan=PLAN, planning=False)
    req = backend.requests[0]
    assert req.composition_plan is None  # rendered: the backend never sees a plan
    assert req.lyrics == "[Verse]\nfirst line\nsecond line\n\n[Chorus]\nhook"
    assert req.positive_styles == ("dreamy", "synth pop", "anthemic")
    assert req.prompt == "a dreamy song"
    assert req.duration_s == 30.0
    assert asset.metadata["duration_source"] == "composition_plan"
    assert asset.metadata["composition_plan_rendered"]["sections"][1] == {"name": "Chorus", "lines": 1, "duration_ms": 20000}


@pytest.mark.unit
def test_a_plan_to_a_model_without_a_style_input_puts_the_styles_in_the_prompt():
    manager, backend = _manager("ACE-Step/acestep-v15-xl-turbo-diffusers")
    manager.generate_audio("a dreamy song", composition_plan=PLAN, planning=False)
    req = backend.requests[0]
    assert req.prompt == "a dreamy song, dreamy, synth pop, anthemic"
    assert req.positive_styles == () and req.lyrics.startswith("[Verse]\n") and req.duration_s == 30.0


@pytest.mark.unit
def test_plan_refusals_through_the_manager():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    with pytest.raises(MusicRequestError, match="names negative styles \\(noise\\) and this model has no channel"):
        manager.generate_audio("a song", composition_plan={**PLAN, "negative_styles": ["noise"]}, planning=False)
    with pytest.raises(MusicRequestError, match="composition_plan and lyrics were both given"):
        manager.generate_audio("a song", composition_plan=PLAN, lyrics="la", planning=False)
    with pytest.raises(MusicRequestError, match="sections total 30 s"):
        manager.generate_audio("a song", composition_plan=PLAN, duration_s=12, planning=False)
    assert backend.requests == []
    # A model with no plan channel at all still refuses the plan before generation.
    manager, backend = _manager("stabilityai/stable-audio-3-small-music")
    with pytest.raises(MusicRequestError, match="takes no composition plan"):
        manager.generate_audio("a piece", composition_plan=PLAN, planning=False)
    assert backend.requests == []


@pytest.mark.unit
def test_a_plan_duration_over_the_model_limit_is_refused_by_the_capability_decision():
    manager, backend = _manager("MiniMaxAI/MiniMax-Music3")
    long_plan = {"sections": [{"name": "Verse", "duration_ms": 400_000, "lines": ["la"]}]}
    with pytest.raises(MusicRequestError, match="at most 360 s"):
        manager.generate_audio("a song", composition_plan=long_plan, planning=False)
    assert backend.requests == []


@pytest.mark.unit
def test_the_elevenlabs_plan_still_travels_as_written():
    manager, backend = _manager("elevenlabs/music_v1")
    manager.generate_audio("", composition_plan=PLAN, duration_s=30, planning=False)
    req = backend.requests[0]
    assert req.composition_plan == PLAN and req.lyrics is None and req.positive_styles == ()

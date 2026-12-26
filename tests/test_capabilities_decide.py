"""`decide_request`: one answer for "what does MusicManager do with this request on this
model", shared by `find_models`; and the manager itself agrees with it."""

from __future__ import annotations

import copy
import warnings

import pytest

from abstractmusic.capabilities import (
    CapabilityQuery,
    MusicModelCapabilities,
    RequestDecision,
    decide_request,
    request_features,
)
from abstractmusic.model_capabilities import default_registry
from abstractmusic.types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities


def _caps(model_id):
    reg = default_registry()
    return reg.generic_capabilities("diffusers") if model_id == "generic:diffusers" else reg.capabilities(model_id)


def _edit(model_id, path, value):
    raw = copy.deepcopy(_caps(model_id).to_dict())
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return MusicModelCapabilities.from_dict(raw)


# --------------------------------------------------------------------------- decide_request


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_id, req, verdict, needle",
    [
        ("MiniMaxAI/MiniMax-Music3", {}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"negative_prompt": "drums"}, "refuse", "does not support negative_prompt"),
        ("MiniMaxAI/MiniMax-Music3", {"reference_audio": "r.wav"}, "refuse", "takes no reference audio input"),
        ("MiniMaxAI/MiniMax-Music3", {"source_audio": "s.wav"}, "refuse", "takes no source audio input"),
        ("MiniMaxAI/MiniMax-Music3", {"composition_plan": {"sections": []}}, "accept", None),  # rendered into lyrics/caption
        ("stabilityai/stable-audio-3-small-music", {"composition_plan": {"sections": []}}, "refuse", "takes no composition plan"),
        ("MiniMaxAI/MiniMax-Music3", {"format": "mp3"}, "refuse", "writes wav"),
        ("MiniMaxAI/MiniMax-Music3", {"format": "WAV"}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"sample_rate": 48000}, "refuse", "produces 44100 Hz"),
        ("MiniMaxAI/MiniMax-Music3", {"sample_rate": 44100}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": 361}, "refuse", "at most 360 s"),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": 360}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": 0.01}, "refuse", "at least 0.04 s"),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": "abc"}, "refuse", "must be a number"),
        ("MiniMaxAI/MiniMax-Music3", {"duration_s": -5}, "refuse", "positive number"),
        ("MiniMaxAI/MiniMax-Music3", {"bpm": 19}, "refuse", "between 20 and 300"),
        ("MiniMaxAI/MiniMax-Music3", {"bpm": 301}, "refuse", "between 20 and 300"),
        ("MiniMaxAI/MiniMax-Music3", {"bpm": 300}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"fade_out_s": 0}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"vocal_language": "fr", "lyrics": "[verse]\nla"}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"vocal_language": "de", "lyrics": "[verse]\nla"}, "unknown", None),
        ("MiniMaxAI/MiniMax-Music3", {"vocal_language": "Klingon"}, "refuse", "not a language code"),
        ("MiniMaxAI/MiniMax-Music3", {"task": "speech"}, "refuse", "does not do the task 'speech'"),
        ("MiniMaxAI/MiniMax-Music3", {"task": "lyrics_to_music", "lyrics": "la"}, "accept", None),
        ("MiniMaxAI/MiniMax-Music3", {"negative_styles": ["drums"]}, "refuse", "input of the planning step"),
        ("MiniMaxAI/MiniMax-Music3", {"instrumental": "maybe"}, "refuse", "instrumental must be true or false"),
        ("facebook/musicgen-small", {"lyrics": "la"}, "refuse", "has no lyrics input"),
        ("facebook/musicgen-small", {"auto_lyrics": True}, "refuse", "generated lyrics (auto_lyrics)"),
        ("facebook/musicgen-small", {"lyrics": "auto"}, "refuse", "generated lyrics (auto_lyrics)"),
        ("facebook/musicgen-small", {"lyrics": "[Instrumental]"}, "accept", None),
        ("facebook/musicgen-small", {"instrumental": True}, "accept", None),
        ("facebook/musicgen-small", {"bpm": 120}, "refuse", "no tempo control"),
        ("facebook/musicgen-small", {"num_inference_steps": 20}, "refuse", "no inference steps control"),
        ("facebook/musicgen-small", {"duration_s": 31}, "refuse", "at most 30 s"),
        ("facebook/musicgen-small", {"vocal_language": "fr"}, "refuse", "no vocal-language input"),
        ("facebook/musicgen-small", {"video": "v.mp4"}, "refuse", "takes no video input"),
        ("stabilityai/stable-audio-3-small-music", {"instrumental": True}, "refuse", "no instrumental switch"),
        ("stabilityai/stable-audio-3-small-sfx", {"instrumental": True, "task": "text_to_audio"}, "refuse", "cannot make an instrumental piece"),
        ("stabilityai/stable-audio-3-small-sfx", {"task": "text_to_music"}, "refuse", "does not do the task 'text_to_music'"),
        ("stabilityai/stable-audio-3-small-sfx", {}, "accept", None),
        ("stabilityai/stable-audio-3-small-music", {}, "accept", None),
        ("stabilityai/stable-audio-3-small-music", {"positive_styles": ["jazz"]}, "refuse", "no style tags control"),
        ("stabilityai/stable-audio-3-small-music", {"allow_early_end": True}, "refuse", "no early end control"),
        ("stabilityai/stable-audio-3-small-music", {"fade_out_s": 2}, "refuse", "no fade control"),
        ("stabilityai/stable-audio-3-small-music", {"guidance_scale": 1.0, "seed": 3}, "accept", None),
        ("elevenlabs/music_v1", {"seed": 3}, "refuse", "seed is honoured only together with lyrics or negative_prompt or composition_plan"),
        ("elevenlabs/music_v1", {"seed": 3, "lyrics": "[verse]\nla"}, "accept", None),
        ("elevenlabs/music_v1", {"seed": 3, "composition_mode": "plan"}, "accept", None),
        ("elevenlabs/music_v1", {"seed": 2147483648, "lyrics": "la"}, "refuse", "between 0 and 2147483647"),
        ("elevenlabs/music_v1", {"instrumental": True, "lyrics": "[verse]\nla"}, "refuse", "instrumental_switch cannot be combined with lyrics"),
        ("elevenlabs/music_v1", {"instrumental": True, "lyrics": "[Instrumental]"}, "accept", None),
        ("elevenlabs/music_v1", {"composition_plan": {"sections": []}, "prompt": "x"}, "refuse", "composition_plan cannot be combined with prompt"),
        ("elevenlabs/music_v1", {"composition_plan": {"sections": []}, "prompt": ""}, "accept", None),
        ("elevenlabs/music_v1", {"duration_s": 2}, "refuse", "at least 3 s"),
        ("elevenlabs/music_v1", {"format": "wav"}, "refuse", "writes mp3"),
        ("elevenlabs/music_v1", {}, "accept", None),
        ("elevenlabs/music_v1", {"vocal_language": "fr"}, "refuse", "no vocal-language input"),
        ("elevenlabs/music_v1", {"negative_styles": ["drums"]}, "refuse", "input of the planning step"),
        ("acemusic/ace-step-api", {"duration_s": 30}, "unknown", None),
        ("acemusic/ace-step-api", {"sample_rate": 22050}, "unknown", None),
        ("acemusic/ace-step-api", {"vocal_language": "fr", "lyrics": "la"}, "unknown", None),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"duration_s": 9}, "refuse", "at least 10 s"),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"bpm": 29}, "refuse", "between 30 and 300"),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"instrumental": True}, "unknown", None),
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", {"reference_audio": "r.wav"}, "refuse", "takes no reference audio input"),
        ("generic:diffusers", {"seed": 4, "negative_prompt": "hiss"}, "unknown", None),
        ("generic:diffusers", {"duration_s": 10}, "unknown", None),
    ],
)
def test_decide_request(model_id, req, verdict, needle):
    decision = decide_request(_caps(model_id), req, model_id=model_id)
    assert decision.verdict == verdict, decision
    if needle is not None:
        assert any(needle in message for message in decision.refusals), decision.refusals
    if verdict == "refuse":
        assert decision.refused and model_id in " ".join(decision.refusals) or "must be" in decision.refusals[0]
    else:
        assert decision.refusals == ()


@pytest.mark.unit
def test_planned_styles_and_negative_styles():
    sa3 = _caps("stabilityai/stable-audio-3-small-music")
    assert decide_request(sa3, {"positive_styles": ["jazz"]}, planned=True).verdict == "accept"
    assert decide_request(sa3, {"negative_styles": ["x"]}, planned=True).refusals[0].endswith(
        "Remove them, or use negative_prompt where the model has one."
    )
    eleven = _caps("elevenlabs/music_v1")
    assert decide_request(eleven, {"negative_styles": ["x"]}, planned=True).verdict == "accept"
    unknown = _edit("elevenlabs/music_v1", ("controls", "negative_styles"), {
        "support": None, "range": None, "default": None, "values": None, "adherence": None,
        "requires": None, "excludes": None, "model_supports": None, "note": None})
    assert decide_request(unknown, {"negative_styles": ["x"]}, planned=True).verdict == "unknown"


@pytest.mark.unit
def test_low_adherence_notes():
    mini = _caps("MiniMaxAI/MiniMax-Music3")
    decision = decide_request(mini, {"bpm": 120, "keyscale": "C major"}, model_id="M")
    assert [code for code, _ in decision.notes] == ["tempo_request_is_a_hint"]  # key: 75% is not low
    assert "10% of 20 clips" in decision.notes[0][1] and decision.notes[0][1].startswith("M treats")
    assert decide_request(mini, {"bpm": 120}, own_notes=("tempo_request_is_a_hint",)).notes == ()
    # A median-recall figure is not a share of clips: no "followed on x% of n clips" note from it.
    assert decide_request(mini, {"lyrics": "la"}).notes == ()


@pytest.mark.unit
def test_unknown_is_never_refused_and_every_relation_is_checked():
    raw = _caps("MiniMaxAI/MiniMax-Music3").to_dict()
    for name in raw["controls"]:
        raw["controls"][name] = {**raw["controls"][name], "support": None, "range": None, "default": None, "values": None,
                                 "adherence": None, "requires": None, "excludes": None, "model_supports": None}
    blank = MusicModelCapabilities.from_dict({**raw, "evidence": {**raw["evidence"], "controls": ["not_established"]}})
    decision = decide_request(blank, {"seed": 1, "bpm": 500, "fade_out_s": 3})
    assert decision.verdict == "unknown" and decision.refusals == () and set(decision.unknowns) == {"seed", "tempo", "fade"}


@pytest.mark.unit
def test_request_features_reads_fields_and_extra():
    req = AudioGenerationRequest(prompt="p", seed=3, format="wav", extra={"bpm": 90, "seed": 99, "instrumental": True})
    features = request_features(req)
    assert features["seed"] == 3 and features["bpm"] == 90 and features["instrumental"] is True and features["prompt"] == "p"
    assert decide_request(_caps("facebook/musicgen-small"), features).refusals[0].startswith("This model has no tempo control")


# --------------------------------------------------------------------------- find_models agrees


ALL = [s.id for s in default_registry().list_models()] + ["generic:diffusers"]
QUERIES = [
    {"needs": ("lyrics",)},
    {"needs": ("seed",)},
    {"needs": ("seed", "lyrics")},
    {"needs": ("instrumental_switch",)},
    {"needs": ("instrumental_switch", "lyrics")},
    {"needs": ("tempo=140",)},
    {"needs": ("tempo=400",)},
    {"needs": ("vocal_language=fr", "lyrics")},
    {"needs": ("negative_styles",)},
    {"needs": ("composition_plan",)},
    {"needs": ("prompt", "composition_plan")},
    {"duration_s": 1.0},
    {"duration_s": 2.0},
    {"duration_s": 180.0},
    {"min_duration_s": 400.0},
    {"format": "mp3"},
    {"task": "text_to_audio"},
]


@pytest.mark.unit
@pytest.mark.parametrize("query", QUERIES, ids=[repr(q) for q in QUERIES])
def test_find_models_matches_exactly_when_decide_request_accepts(query):
    reg = default_registry()
    q = CapabilityQuery(**query)
    found = {s.id for s in reg.find_models(q, include_unrunnable=True)}
    for spec in reg.list_models():
        caps = spec.capabilities
        planned = any(str(n).startswith("negative_styles") for n in q.needs)
        accepted = decide_request(caps, q.request(caps), planned=planned).verdict == "accept"
        has_all = all(caps.has(str(n).split("=")[0]) is True for n in q.needs)
        assert (spec.id in found) == (accepted and has_all), (spec.id, query, decide_request(caps, q.request(caps)))


@pytest.mark.unit
def test_find_models_examples():
    reg = default_registry()
    ids = lambda **kw: {s.id for s in reg.find_models(**kw)}  # noqa: E731
    assert "elevenlabs/music_v1" not in ids(min_duration_s=1.0)  # refuses under 3 s
    assert "elevenlabs/music_v1" in ids(duration_s=3.0)
    assert "elevenlabs/music_v1" not in ids(needs=("seed",)) and "elevenlabs/music_v1" in ids(needs=("seed", "lyrics"))
    assert ids(needs=("tempo=400",)) == {"elevenlabs/music_v1"}  # a prompt hint without a range
    assert "MiniMaxAI/MiniMax-Music3" in ids(needs=("tempo=140",)) and "MiniMaxAI/MiniMax-Music3" not in ids(needs=("tempo=400",))
    assert ids(needs=("instrumental_switch", "lyrics")) == set()  # every singing model refuses the pair
    assert ids(needs=("negative_styles",)) == {"elevenlabs/music_v1"}
    packages = {"AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit"}  # staged: 10.2, 9.7 GB
    assert ids(fits_memory_gb=16) == packages | {"elevenlabs/music_v1", "stabilityai/stable-audio-3-small-music",
                                                 "stabilityai/stable-audio-3-small-sfx", "stabilityai/stable-audio-3-medium",
                                                 "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",  # 14.2 GB resident
                                                 "ACE-Step/Ace-Step1.5",  # 5.5 GB resident
                                                 "OpenMOSS-Team/MOSS-SoundEffect-v2.0"}  # 6.6 GB resident
    assert ids(fits_memory_gb=9.8) & packages == {"AbstractFramework/minimax-music3-4bit"}
    assert "MiniMaxAI/MiniMax-Music3" in ids(fits_memory_gb=17.5) and "MiniMaxAI/MiniMax-Music3" not in ids(fits_memory_gb=17.4)
    assert ids(exact_duration=True, format="mp3", include_unrunnable=True) == set()  # ACE Music mp3 length: the server's
    assert "acemusic/ace-step-api" in ids(format="mp3", include_unrunnable=True)
    with pytest.raises(ValueError, match="unknown task"):
        CapabilityQuery(task="text_to_musik")
    with pytest.raises(ValueError, match="unknown device"):
        CapabilityQuery(device="tpu")
    with pytest.raises(ValueError, match="positive number"):
        CapabilityQuery(duration_s=0)
    with pytest.raises(ValueError, match="commercial must be"):
        CapabilityQuery(commercial="maybe")
    with pytest.raises(ValueError, match="not two different values"):
        CapabilityQuery(duration_s=10, min_duration_s=20)
    with pytest.raises(ValueError, match="location must be local or remote"):
        CapabilityQuery(location="cloud")
    with pytest.raises(TypeError, match="not both"):
        reg.find_models(CapabilityQuery(), task="text_to_music")


@pytest.mark.unit
def test_registry_decide_request_names_the_model():
    decision = default_registry().decide_request("facebook/musicgen-small", {"bpm": 100})
    assert isinstance(decision, RequestDecision) and decision.refusals[0].startswith("facebook/musicgen-small has no tempo")


# --------------------------------------------------------------------------- the manager agrees


class _Backend:
    backend_id = "test:fake"

    def __init__(self, block, model_id):
        self.block, self.model_id, self.requests = block, model_id, []

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=self.block)

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=b"RIFF", mime_type="audio/wav")


#: Single-feature requests, as MusicManager.generate_audio keywords.
MANAGER_CALLS = [
    {}, {"lyrics": "[verse]\nla la"}, {"vocal_language": "fr"}, {"negative_prompt": "drums"},
    {"reference_audio": "r.wav"}, {"source_audio": "s.wav"}, {"video": "v.mp4"}, {"composition_plan": {"sections": []}},
    {"seed": 7}, {"num_inference_steps": 12}, {"guidance_scale": 2.0}, {"bpm": 120}, {"bpm": 5}, {"keyscale": "A minor"},
    {"timesignature": "3/4"}, {"positive_styles": ["jazz"]}, {"instrumental": True}, {"allow_early_end": True},
    {"fade_out_s": 1.0}, {"fade_out_s": 0}, {"format": "mp3"}, {"format": "flac"}, {"sample_rate": 44100},
    {"sample_rate": 48000}, {"duration_s": 2}, {"duration_s": 30}, {"duration_s": 400}, {"negative_styles": ["drums"]},
    {"seed": 7, "lyrics": "[verse]\nla la"}, {"instrumental": True, "lyrics": "[verse]\nla la"},
]


def _manager_outcome(model_id, call):
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.prompt_planner import MusicRequestError

    caps = _caps(model_id)
    backend = _Backend(caps, None if model_id == "generic:diffusers" else model_id)
    kwargs = dict(call)
    if "text_to_music" not in caps.tasks:
        kwargs.setdefault("task", caps.tasks[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            MusicManager(backend=backend).generate_audio("a calm piano piece", **kwargs)
        except MusicRequestError:
            return "refuse"
    return "pass"


RUNNABLE = [s.id for s in default_registry().find_models()] + ["generic:diffusers"]


def _manager_cases():
    for model_id in RUNNABLE:
        for call in MANAGER_CALLS:
            yield pytest.param(model_id, call, id=f"{model_id}:{sorted(call)}:{list(call.values())}")


@pytest.mark.unit
@pytest.mark.parametrize("model_id, call", list(_manager_cases()))
def test_the_manager_refuses_exactly_what_decide_request_refuses(model_id, call):
    """The drift guard: MusicManager and decide_request give the same answer on every
    single-feature request (until the manager calls decide_request itself)."""

    caps = _caps(model_id)
    request = {"prompt": "a calm piano piece", **call}
    if "text_to_music" not in caps.tasks:
        request["task"] = caps.tasks[0]
    decision = decide_request(caps, request)
    assert _manager_outcome(model_id, call) == ("refuse" if decision.refused else "pass"), decision


@pytest.mark.unit
def test_lyrics_to_music_is_derived_the_same_way_in_find_models_and_decide_request():
    """lyrics_to_music is not listed in the blocks of the runnable models: a model that lists
    text_to_music and has a native lyrics input does it (the manager's rule)."""

    reg = default_registry()
    found = {s.id for s in reg.find_models(task="lyrics_to_music")}
    assert found == {
        "elevenlabs/music_v1", "MiniMaxAI/MiniMax-Music3", "AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit",
        "HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "ACE-Step/Ace-Step1.5",
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers", "ACE-Step/acestep-v15-xl-base-diffusers",
    }
    for spec in reg.find_models():
        assert "lyrics_to_music" not in spec.capabilities.tasks
        decision = decide_request(spec.capabilities, {"task": "lyrics_to_music", "lyrics": "la"})
        assert (spec.id in found) == (decision.verdict == "accept"), spec.id


@pytest.mark.unit
def test_constructed_edge_cases():
    # Unknown lyrics support: passed through as not established, never refused.
    blank_lyrics = _edit("MiniMaxAI/MiniMax-Music3", ("inputs", "lyrics"), {
        "support": None, "range": None, "default": None, "values": None, "adherence": None,
        "requires": None, "excludes": None, "model_supports": None, "note": None})
    decision = decide_request(blank_lyrics, {"lyrics": "[verse]\nla"})
    assert decision.verdict == "unknown" and decision.unknowns == ("lyrics",)
    # A vocal-language input with a listed set refuses a code outside it.
    listed = _edit("MiniMaxAI/MiniMax-Music3", ("inputs", "vocal_language", "values"), ["en", "fr"])
    assert decide_request(listed, {"vocal_language": "de"}).refusals[0] == "This model takes vocal_language in en, fr; got 'de'."
    assert decide_request(listed, {"vocal_language": "French", "lyrics": "la"}).verdict == "accept"
    # A query never matches a model without a block; commercial=False never matches an unknown licence.
    assert CapabilityQuery().matches(None) is False
    reg = default_registry()
    assert "LH-Tech-AI/TinyMozart_v2_85M" not in {s.id for s in reg.find_models(commercial=False, include_unrunnable=True)}
    assert "Dalision/Omni2Sound" in {s.id for s in reg.find_models(commercial=False, include_unrunnable=True)}


@pytest.mark.unit
def test_a_median_recall_on_a_control_gives_no_hint_note():
    raw = _caps("MiniMaxAI/MiniMax-Music3").to_dict()
    raw["controls"]["key"]["adherence"] = [{"condition": "plain", "rate": 0.3, "n": 9, "metric": "median_word_recall", "note": None}]
    caps = MusicModelCapabilities.from_dict(raw)
    assert decide_request(caps, {"keyscale": "C major"}).notes == ()
    raw["controls"]["key"]["adherence"][0]["metric"] = "share_of_clips"
    assert [c for c, _ in decide_request(MusicModelCapabilities.from_dict(raw), {"keyscale": "C major"}).notes] == ["key_request_is_a_hint"]



@pytest.mark.unit
def test_the_hint_note_reads_the_first_condition_only():
    raw = _caps("MiniMaxAI/MiniMax-Music3").to_dict()
    raw["controls"]["key"]["adherence"] = [
        {"condition": "default", "rate": 0.9, "n": 9, "metric": "share_of_clips", "note": None},
        {"condition": "other", "rate": 0.1, "n": 9, "metric": "share_of_clips", "note": None},
    ]
    assert decide_request(MusicModelCapabilities.from_dict(raw), {"keyscale": "C major"}).notes == ()
    raw["controls"]["key"]["adherence"].reverse()
    assert [c for c, _ in decide_request(MusicModelCapabilities.from_dict(raw), {"keyscale": "C major"}).notes] == ["key_request_is_a_hint"]

"""`request_parameter_schema`: the operation schema a host reads through the AbstractCore plugin
is derived from the models' capability blocks, so it names exactly the fields the models take."""

import pytest

from abstractmusic.capabilities import request_parameter_schema
from abstractmusic.model_capabilities import default_registry


def _block(model_id):
    return default_registry().get(model_id).capabilities


@pytest.mark.unit
def test_acestep15_schema_names_its_typed_fields_and_nothing_it_refuses():
    props = request_parameter_schema([_block("ACE-Step/Ace-Step1.5")], formats=["wav"])["properties"]
    assert props["bpm"]["minimum"] == 30 and props["bpm"]["maximum"] == 300 and "description" in props["bpm"]
    assert "enum" not in props["vocal_language"] and "Known values: ar, az" in props["vocal_language"]["description"]
    assert {"type": ["integer", "null"], "minimum": 0, "maximum": 4294967295}.items() <= props["seed"].items()
    assert "enum" not in props["timesignature"] and "Known values: 2, 3, 4, 6" in props["timesignature"]["description"]
    assert {"keyscale", "composition_plan", "lyrics", "instrumental", "positive_styles", "num_inference_steps"} <= set(props)
    # Refused by name at generation, so not offered: no channel for them on this model.
    assert "negative_styles" not in props and "negative_prompt" not in props and "guidance_scale" not in props
    assert props["duration_s"] == {"type": ["number", "null"], "exclusiveMinimum": 0, "minimum": 10.0, "maximum": 600.0, "default": 30.0}
    assert props["seconds"]["maximum"] == 600.0 and props["format"] == {"type": "string", "enum": ["wav"]}


@pytest.mark.unit
def test_a_sound_effect_model_offers_no_song_fields():
    props = request_parameter_schema([_block("stabilityai/stable-audio-3-small-sfx")], formats=["wav"])["properties"]
    for absent in ("lyrics", "instrumental", "bpm", "keyscale", "timesignature", "positive_styles", "composition_plan", "vocal_language"):
        assert absent not in props, absent
    assert {"prompt", "duration_s", "seconds", "seed", "guidance_scale", "num_inference_steps", "planning"} <= set(props)
    assert props["duration_s"]["default"] == 5.0 and props["duration_s"]["maximum"] == 120.0


@pytest.mark.unit
def test_elevenlabs_offers_the_plan_channel_fields():
    props = request_parameter_schema([_block("elevenlabs/music_v1")], formats=["mp3"])["properties"]
    assert {"negative_styles", "negative_prompt", "composition_plan", "bpm", "keyscale", "timesignature"} <= set(props)
    assert "positive_styles" not in props  # styles travel in the plan, not as tags
    assert "num_inference_steps" not in props and "default" not in props["duration_s"]


@pytest.mark.unit
def test_several_blocks_merge_to_the_widest_range_and_the_union_of_fields():
    props = request_parameter_schema([_block("ACE-Step/Ace-Step1.5"), _block("AbstractFramework/minimax-music3-8bit")])["properties"]
    assert props["bpm"]["minimum"] == 20 and props["bpm"]["maximum"] == 300  # MiniMax widens the floor
    assert "fade_out_s" in props and "allow_early_end" in props  # MiniMax only, still offered
    assert "format" not in props  # no formats given
    assert props["duration_s"]["maximum"] == 600.0 and "default" in props["duration_s"]


@pytest.mark.unit
def test_the_plugin_publishes_one_schema_per_task_from_the_runnable_models():
    from abstractmusic.integrations import abstractcore_plugin as plugin

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    class Owner:
        config = {}

    registry = Registry()
    plugin.register(registry)
    ops = {op["task"]: op for op in registry.factories["abstractmusic:stable-audio-3"](Owner()).list_operations()}
    assert set(ops) == {"text_to_audio", "text_to_music"}
    assert "lyrics" not in ops["text_to_audio"]["parameter_schema"]["properties"]
    # Three SA3 models do text_to_audio with two different default lengths (5 s SFX, 30 s music):
    # no single default is stated; the two music models agree on 30 s.
    assert "default" not in ops["text_to_audio"]["parameter_schema"]["properties"]["duration_s"]
    assert ops["text_to_music"]["parameter_schema"]["properties"]["duration_s"]["default"] == 30.0
    song = registry.factories["abstractmusic:acestep15"](Owner()).list_operations(task="text_to_music")[0]
    assert "composition_plan" in song["parameter_schema"]["properties"] and song["parameter_schema"]["required"] == ["prompt"]


@pytest.mark.unit
def test_moss_soundeffect_offers_the_sound_effect_fields_and_nothing_else():
    props = request_parameter_schema([_block("OpenMOSS-Team/MOSS-SoundEffect-v2.0")], formats=["wav"])["properties"]
    for absent in ("lyrics", "instrumental", "bpm", "keyscale", "timesignature", "composition_plan", "vocal_language", "negative_styles"):
        assert absent not in props, absent
    assert {"prompt", "duration_s", "seconds", "seed", "guidance_scale", "num_inference_steps", "negative_prompt", "positive_styles", "planning"} <= set(props)
    assert props["duration_s"] == {"type": ["number", "null"], "exclusiveMinimum": 0, "minimum": 0.1, "maximum": 30.0, "default": 10.0}
    assert props["num_inference_steps"]["maximum"] == 500 and "100 is the reference's default" in props["num_inference_steps"]["description"]
    assert props["guidance_scale"]["minimum"] == 1 and props["guidance_scale"]["maximum"] == 20 and "4.0 is the reference's default" in props["guidance_scale"]["description"]
    assert props["format"] == {"type": "string", "enum": ["wav"]}


@pytest.mark.unit
def test_the_moss_capability_publishes_text_to_audio_only():
    from abstractmusic.integrations import abstractcore_plugin as plugin

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    class Owner:
        config = {}

    registry = Registry()
    plugin.register(registry)
    ops = registry.factories["abstractmusic:moss-soundeffect"](Owner()).list_operations()
    assert [op["task"] for op in ops] == ["text_to_audio"]
    props = ops[0]["parameter_schema"]["properties"]
    assert "lyrics" not in props and props["duration_s"]["default"] == 10.0 and ops[0]["parameter_schema"]["required"] == ["prompt"]

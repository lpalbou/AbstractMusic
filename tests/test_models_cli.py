"""`abstractmusic models`: the shared registry query on the command line."""

from __future__ import annotations

import json

import pytest


def _models(argv, capsys):
    from abstractmusic.cli import main

    code = main(["models", "--json", *argv])
    captured = capsys.readouterr()
    ids = {item["model_id"] for item in json.loads(captured.out)} if code == 0 and captured.out.strip() else set()
    return code, ids, captured.err


@pytest.mark.unit
def test_needs_takes_a_value_that_the_model_must_accept(capsys):
    code, ids, _err = _models(["--needs", "tempo=140"], capsys)
    assert code == 0 and "MiniMaxAI/MiniMax-Music3" in ids
    code, ids, _err = _models(["--needs", "tempo=5"], capsys)  # outside MiniMax-Music3's 20 to 300
    assert "MiniMaxAI/MiniMax-Music3" not in ids
    code, _ids, err = _models(["--needs", "tempos=140"], capsys)
    assert code == 2 and "unknown capability tempos" in err


@pytest.mark.unit
def test_the_shown_set_is_runnable_by_default_and_said(capsys):
    code, ids, err = _models([], capsys)
    assert code == 0 and "acemusic/ace-step-api" not in ids and "m-a-p/YuE-s1-7B-anneal-en-cot" not in ids
    assert "HeartMuLa/HeartMuLa-oss-3B-happy-new-year" in ids  # runnable since 0.4.0
    assert "showing: models this package can run (--all for the whole catalogue)" in err
    code, runnable_ids, _err = _models(["--runnable"], capsys)
    assert runnable_ids == ids
    code, all_ids, err = _models(["--all"], capsys)
    assert {"acemusic/ace-step-api", "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"} <= all_ids and ids < all_ids
    assert "showing: the whole catalogue (--all)" in err


@pytest.mark.unit
def test_duration_memory_and_commercial_filters(capsys):
    _code, ids, _err = _models(["--duration", "400"], capsys)
    assert "MiniMaxAI/MiniMax-Music3" not in ids  # at most 360 s
    _code, ids, _err = _models(["--duration", "300"], capsys)
    assert "MiniMaxAI/MiniMax-Music3" in ids
    _code, ids, _err = _models(["--fits-memory", "18"], capsys)
    assert "MiniMaxAI/MiniMax-Music3" in ids  # staged: 17.5 GB measured
    _code, ids, _err = _models(["--fits-memory", "17"], capsys)
    assert "MiniMaxAI/MiniMax-Music3" not in ids
    _code, ids, _err = _models(["--commercial", "conditional"], capsys)
    assert "MiniMaxAI/MiniMax-Music3" in ids and "facebook/musicgen-small" not in ids
    _code, ids, _err = _models(["--commercial", "not-allowed"], capsys)
    assert "facebook/musicgen-small" in ids and "MiniMaxAI/MiniMax-Music3" not in ids
    with pytest.raises(SystemExit) as info:  # argparse: the two are mutually exclusive
        _models(["--runnable", "--all"], capsys)
    assert info.value.code == 2


@pytest.mark.unit
def test_an_abbreviated_option_is_refused_not_guessed(capsys):
    """Options are matched by full name on every Python version: `--dur` is not `--duration`."""

    from abstractmusic.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["t2m", "a song", "--backend", "acestep", "--dur", "10"])
    assert exit_info.value.code == 2 and "unrecognized arguments: --dur" in capsys.readouterr().err

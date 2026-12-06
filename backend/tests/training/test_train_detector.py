from types import SimpleNamespace

import pytest

from training.train_detector import main, parse_args, summarize, train_options


def test_defaults_follow_the_plan():
    options = train_options(parse_args([]))
    assert (options["imgsz"], options["batch"], options["epochs"], options["seed"]) == (
        640,
        8,
        60,
        42,
    )
    assert "device" not in options


def test_summarize():
    box = SimpleNamespace(mp=0.9, mr=0.8, map50=0.95, map=0.612345)
    assert summarize(SimpleNamespace(box=box))["mAP50_95"] == 0.6123


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_detector"):
        main(["--data", str(tmp_path / "data.yaml")])

import json
from pathlib import Path

import pytest

from training.lsc70 import (
    DYNAMIC_LETTERS,
    STATIC_LETTERS,
    materialize,
    scan,
    split_by_person,
)
from training.prepare_lsc70 import main


def make_dataset(root: Path, persons: int = 10, signs=("A", "B", "J", "5"), frames: int = 6):
    """Crea un LSC70ANH falso con la misma estructura que el real."""
    for i in range(1, persons + 1):
        person = f"Per{i:02d}"
        for sign in signs:
            folder = root / person / sign
            folder.mkdir(parents=True)
            for f in range(frames):
                (folder / f"{person}_{sign}_{f}.jpg").write_bytes(b"jpg")
    return root


def test_static_letters_exclude_dynamic_ones():
    assert not set(STATIC_LETTERS) & DYNAMIC_LETTERS
    assert len(STATIC_LETTERS) == 21


def test_scan_keeps_only_requested_letters(tmp_path):
    root = make_dataset(tmp_path / "ANH")
    samples = scan(root)  # por defecto: letras estáticas
    assert {s.label for s in samples} == {"A", "B"}  # ni J (dinámica) ni 5 (número)
    assert len(samples) == 10 * 2 * 6


def test_scan_rejects_unknown_letters(tmp_path):
    with pytest.raises(ValueError, match="desconocidas"):
        scan(make_dataset(tmp_path / "ANH"), ["A", "ZZ"])


def test_scan_fails_on_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "no-existe")


def test_split_has_no_person_in_two_partitions():
    persons = [f"Per{i:02d}" for i in range(1, 71)]
    split = split_by_person(persons)
    sets = [set(split[k]) for k in ("train", "val", "test")]
    assert (
        sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    )
    assert set().union(*sets) == set(persons)
    assert [len(s) for s in sets] == [50, 10, 10]


def test_split_is_reproducible_and_depends_on_seed():
    persons = [f"Per{i:02d}" for i in range(1, 71)]
    assert split_by_person(persons, seed=1) == split_by_person(persons, seed=1)
    assert split_by_person(persons, seed=1) != split_by_person(persons, seed=2)


def test_split_validates_ratios():
    with pytest.raises(ValueError):
        split_by_person(["a", "b", "c"], ratios=(0.5, 0.5, 0.5))


def test_materialize_writes_imagefolder_and_manifest(tmp_path):
    samples = scan(make_dataset(tmp_path / "ANH"))
    persons = split_by_person([s.person for s in samples], seed=0)
    out = tmp_path / "split"

    summary = materialize(samples, persons, out)

    assert sum(summary.total(s) for s in ("train", "val", "test")) == len(samples)
    for split, people in persons.items():
        files = list((out / split).rglob("*.jpg"))
        assert {f.name.split("_")[0] for f in files} == set(people)
    manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["persons"] == persons
    assert json.loads((out / "labels.json").read_text(encoding="utf-8"))["labels"] == ["A", "B"]


def test_materialize_refuses_to_overwrite_by_default(tmp_path):
    samples = scan(make_dataset(tmp_path / "ANH"))
    persons = split_by_person([s.person for s in samples])
    out = tmp_path / "split"
    materialize(samples, persons, out)
    with pytest.raises(FileExistsError):
        materialize(samples, persons, out)
    materialize(samples, persons, out, overwrite=True)


def test_cli_end_to_end(tmp_path, capsys):
    root = make_dataset(tmp_path / "ANH")
    main(["--src", str(root), "--out", str(tmp_path / "out"), "--seed", "7"])
    assert "train" in capsys.readouterr().out
    assert (tmp_path / "out" / "train").is_dir()

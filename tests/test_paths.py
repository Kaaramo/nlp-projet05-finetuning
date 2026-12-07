import os
import re
from pathlib import Path

import pytest

from dialsum.paths import (
    PROJECT_DIRNAME,
    SUBDIRS,
    configure_hf_cache,
    drive_root,
    results_dir,
    run_dir,
)


def mounted(tmp_path: Path) -> Path:
    mount = tmp_path / "drive"
    (mount / "MyDrive").mkdir(parents=True)
    return mount


def test_drive_absent_message_exact(tmp_path: Path) -> None:
    mount = tmp_path / "drive"
    message = f"Google Drive n'est pas monté sur {mount.as_posix()}."
    with pytest.raises(RuntimeError, match=re.escape(message)):
        drive_root(mount)
    assert not mount.exists()


def test_drive_root_cree_les_sous_dossiers(tmp_path: Path) -> None:
    root = drive_root(mounted(tmp_path))
    assert root == tmp_path / "drive" / "MyDrive" / PROJECT_DIRNAME
    assert all((root / name).is_dir() for name in SUBDIRS)


def test_drive_root_idempotent(tmp_path: Path) -> None:
    mount = mounted(tmp_path)
    first = drive_root(mount)
    (first / "runs" / "garde.txt").write_text("conservé", encoding="utf-8")
    second = drive_root(mount)
    assert second == first
    assert (second / "runs" / "garde.txt").read_text(encoding="utf-8") == "conservé"


def test_drive_root_partiellement_cree(tmp_path: Path) -> None:
    mount = mounted(tmp_path)
    (mount / "MyDrive" / PROJECT_DIRNAME / "runs").mkdir(parents=True)
    root = drive_root(mount)
    assert all((root / name).is_dir() for name in SUBDIRS)


def test_run_dir_refuse_traversee(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape("run_id invalide : '../x'")):
        run_dir("../x", tmp_path)
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "x").exists()


def test_run_dir_cree_le_dossier(tmp_path: Path) -> None:
    path = run_dir("ft-10-s42", tmp_path)
    assert path == tmp_path / "runs" / "ft-10-s42"
    assert path.is_dir()


def test_configure_hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    cache = configure_hf_cache(tmp_path)
    assert cache == tmp_path / "cache" / "huggingface"
    assert cache.is_dir()
    assert os.environ["HF_HOME"] == str(cache)


def test_results_dir(tmp_path: Path) -> None:
    assert results_dir(2, tmp_path) == tmp_path / "results" / "sprint02"
    assert (tmp_path / "results" / "sprint02").is_dir()


@pytest.mark.parametrize("sprint", [0, 6])
def test_results_dir_hors_bornes(tmp_path: Path, sprint: int) -> None:
    with pytest.raises(ValueError, match=re.escape(f"sprint invalide : {sprint} (1 à 5)")):
        results_dir(sprint, tmp_path)

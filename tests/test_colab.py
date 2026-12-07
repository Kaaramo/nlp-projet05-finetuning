import os
import re
from pathlib import Path

import pytest

from dialsum import env
from dialsum.colab import prepare_session
from dialsum.env import NO_GPU_MESSAGE
from dialsum.paths import PROJECT_DIRNAME, SUBDIRS

REPO = Path(__file__).resolve().parents[1]


def test_prepare_session_sans_gpu_n_ecrit_rien(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env, "_gpu", lambda: (None, None))
    mount = tmp_path / "drive"
    (mount / "MyDrive").mkdir(parents=True)
    with pytest.raises(RuntimeError, match=re.escape(NO_GPU_MESSAGE)):
        prepare_session(REPO, mount_point=mount)
    assert not (mount / "MyDrive" / PROJECT_DIRNAME).exists()


def test_prepare_session_cree_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "_gpu", lambda: ("Tesla T4", 15.0))
    monkeypatch.delenv("HF_HOME", raising=False)
    mount = tmp_path / "drive"
    (mount / "MyDrive").mkdir(parents=True)
    root = prepare_session(REPO, mount_point=mount)
    assert root == mount / "MyDrive" / PROJECT_DIRNAME
    assert all((root / name).is_dir() for name in SUBDIRS)
    assert os.environ["HF_HOME"] == str(root / "cache" / "huggingface")
    out = capsys.readouterr().out
    assert "GPU          : Tesla T4, 15.0 Go" in out
    assert f"Drive        : {root.as_posix()}" in out

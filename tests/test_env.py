import re
from pathlib import Path

import pytest
import torch

from dialsum import env
from dialsum.env import (
    NO_GPU_MESSAGE,
    REQUIRED_PACKAGES,
    environment_info,
    git_commit,
    pinned_requirements,
    seed_everything,
    session_card,
)

REPO = Path(__file__).resolve().parents[1]


def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "_gpu", lambda: (None, None))


def t4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "_gpu", lambda: ("Tesla T4", 15.0))


def test_message_sans_gpu_mot_pour_mot() -> None:
    assert NO_GPU_MESSAGE == (
        "Aucun GPU CUDA : recrée le serveur Colab avec un GPU "
        "(Select Kernel > Colab > New Colab Server > GPU)."
    )


def test_sans_gpu_message_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    no_gpu(monkeypatch)
    with pytest.raises(RuntimeError, match=re.escape(NO_GPU_MESSAGE)):
        session_card(REPO)


def test_sans_gpu_tolere(monkeypatch: pytest.MonkeyPatch) -> None:
    no_gpu(monkeypatch)
    card = session_card(REPO, require_gpu=False)
    assert card.splitlines()[0] == "GPU          : aucun"


def test_carte_avec_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    t4(monkeypatch)
    lines = session_card(REPO).splitlines()
    assert lines[0] == "GPU          : Tesla T4, 15.0 Go"
    assert lines[-1].startswith("commit       : ")


def test_carte_liste_les_paquets(monkeypatch: pytest.MonkeyPatch) -> None:
    t4(monkeypatch)
    card = session_card(REPO)
    for name in REQUIRED_PACKAGES:
        assert re.search(rf"^{name}\s+: \S+", card, flags=re.MULTILINE), name


def test_vrai_gpu_absent_en_local() -> None:
    # Sur le poste de vérification il n'y a pas de CUDA : la vraie détection doit le voir.
    if torch.cuda.is_available():
        pytest.skip("un GPU CUDA est présent sur cette machine")
    with pytest.raises(RuntimeError, match=re.escape(NO_GPU_MESSAGE)):
        session_card(REPO)


def test_commit_inconnu_hors_depot(tmp_path: Path) -> None:
    assert git_commit(tmp_path) == "inconnu"


def test_commit_du_depot() -> None:
    assert re.fullmatch(r"[0-9a-f]{7,}", git_commit(REPO))


def test_graines_reproductibles() -> None:
    seed_everything(1)
    first = torch.rand(3)
    seed_everything(1)
    assert torch.equal(first, torch.rand(3))


def test_pinned_absent() -> None:
    assert pinned_requirements(["paquet-inexistant-xyz"]) == "# absent : paquet-inexistant-xyz"


def test_pinned_present_et_trie() -> None:
    lines = pinned_requirements(["pyyaml", "numpy"]).splitlines()
    assert [line.split("==")[0] for line in lines] == ["numpy", "pyyaml"]
    assert all(re.fullmatch(r"[a-z_-]+==\S+", line) for line in lines)


def test_environment_info_cles() -> None:
    info = environment_info(REPO)
    assert set(info) == {"python", "gpu", "gpu_memory_gb", "packages", "commit", "date"}
    assert set(info["packages"]) == set(REQUIRED_PACKAGES)

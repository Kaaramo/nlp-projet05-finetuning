import json
from pathlib import Path
from typing import Any

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
AMORCE = (NOTEBOOKS / "amorce_cellule.py").read_text(encoding="utf-8")


def experiment_notebooks() -> list[Path]:
    paths = sorted(NOTEBOOKS.glob("0*.ipynb"))
    assert paths, "aucun notebook trouvé"
    return paths


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def code_cells(notebook: dict[str, Any]) -> list[dict[str, Any]]:
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_premiere_cellule_identique_partout() -> None:
    for path in experiment_notebooks():
        first = code_cells(load(path))[0]
        assert "".join(first["source"]).strip() == AMORCE.strip(), path.name


def test_amorce_sans_jeton_en_dur() -> None:
    for text in [AMORCE] + [path.read_text(encoding="utf-8") for path in experiment_notebooks()]:
        assert "ghp_" not in text
        assert "github_pat_" not in text


def test_amorce_retire_le_jeton_du_remote() -> None:
    assert '"remote", "set-url", "origin", f"https://{URL}"' in AMORCE
    assert '"pull", "--ff-only"' in AMORCE
    assert "del _jeton" in AMORCE
    assert "getpass.getpass(" in AMORCE


def test_notebooks_sans_sorties() -> None:
    for path in experiment_notebooks():
        for cell in code_cells(load(path)):
            assert cell["outputs"] == [], path.name
            assert cell["execution_count"] is None, path.name


def test_notebooks_json_valides() -> None:
    for path in experiment_notebooks():
        notebook = load(path)
        assert notebook["nbformat"] == 4, path.name
        assert notebook["metadata"]["kernelspec"]["name"] == "python3", path.name

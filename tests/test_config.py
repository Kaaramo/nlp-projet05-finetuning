import re
import shutil
from pathlib import Path

import pytest
import yaml

from dialsum.config import (
    GenerationConfig,
    LoraSettings,
    config_to_dict,
    load_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write_config(tmp_path: Path, content: str, name: str = "x.yaml") -> Path:
    """Écrit une config d'expérience à côté d'une copie du generation.yaml réel."""
    shutil.copy(CONFIGS / "generation.yaml", tmp_path / "generation.yaml")
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def raises(message: str) -> pytest.RaisesContext[ValueError]:
    return pytest.raises(ValueError, match=re.escape(message))


def test_baseline_reelle_se_charge() -> None:
    cfg = load_config(CONFIGS / "baseline.yaml")
    assert cfg.run_id == "baseline" and cfg.method == "baseline"
    assert cfg.model_name == "google/flan-t5-small"
    assert cfg.dataset_name == "knkarthick/dialogsum"
    assert cfg.generation == GenerationConfig(4, 128, 3, 1.0, True, 32)
    assert cfg.lora is None


def test_notation_scientifique_convertie(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: ft-10-s42\nmethod: full\nlearning_rate: 3e-4\n")
    cfg = load_config(path)
    assert isinstance(cfg.learning_rate, float)
    assert cfg.learning_rate == pytest.approx(0.0003)


def test_cle_inconnue_refusee(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\nlearnig_rate: 0.001\n")
    with raises("Clés inconnues dans x.yaml : learnig_rate"):
        load_config(path)


def test_generation_dans_experience_refusee(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\ngeneration:\n  num_beams: 1\n")
    with raises(
        "Les réglages de génération sont communs : "
        "modifie configs/generation.yaml, pas la config d'expérience."
    ):
        load_config(path)


@pytest.mark.parametrize("key", ["run_id", "method"])
def test_cle_obligatoire_absente(tmp_path: Path, key: str) -> None:
    other = {"run_id": "method: full", "method": "run_id: a"}[key]
    path = write_config(tmp_path, other + "\n")
    with raises(f"Clé obligatoire absente dans x.yaml : {key}"):
        load_config(path)


@pytest.mark.parametrize("run_id", ["", "FT-10", "ft_10", "../x", "ft--10", "-ft"])
def test_run_id_invalide(tmp_path: Path, run_id: str) -> None:
    path = write_config(tmp_path, f"run_id: '{run_id}'\nmethod: full\n")
    with raises(f"run_id invalide : '{run_id}' (lettres minuscules, chiffres et tirets)"):
        load_config(path)


def test_methode_invalide(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: qlora\n")
    with raises("method invalide : 'qlora' (baseline, full ou lora)"):
        load_config(path)


@pytest.mark.parametrize("fraction", ["0", "-0.1", "1.5"])
def test_fraction_hors_bornes(tmp_path: Path, fraction: str) -> None:
    path = write_config(tmp_path, f"run_id: a\nmethod: full\ntrain_fraction: {fraction}\n")
    with raises(f"train_fraction doit être dans ]0, 1] : {yaml.safe_load(fraction)}"):
        load_config(path)


def test_lora_sans_bloc(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: lora\n")
    with raises("method 'lora' exige un bloc lora"):
        load_config(path)


def test_bloc_lora_sans_methode_lora(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\nlora:\n  r: 8\n")
    with raises("Un bloc lora n'est permis qu'avec method 'lora'"):
        load_config(path)


def test_lora_complet(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        "run_id: lora-100-s42\nmethod: lora\nlearning_rate: 1e-3\n"
        "lora:\n  r: 16\n  alpha: 32\n  dropout: 0.05\n  target_modules: [q, v]\n",
    )
    cfg = load_config(path)
    assert cfg.lora == LoraSettings(16, 32, 0.05, ("q", "v"))
    assert cfg.learning_rate == pytest.approx(0.001)


def test_cle_inconnue_dans_bloc_lora(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: lora\nlora:\n  rank: 8\n")
    with raises("Clés inconnues dans x.yaml (bloc lora) : rank"):
        load_config(path)


def test_nombre_non_numerique(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\nlearning_rate: vite\n")
    with raises("learning_rate doit être un nombre : 'vite'"):
        load_config(path)


def test_booleen_refuse_pour_entier(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\nmax_epochs: true\n")
    with raises("max_epochs doit être un entier positif : True"):
        load_config(path)


def test_entier_nul_refuse(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\ntrain_batch_size: 0\n")
    with raises("train_batch_size doit être un entier positif : 0"):
        load_config(path)


def test_graine_nulle_acceptee(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\nseed: 0\n")
    assert load_config(path).seed == 0


def test_fichier_vide(tmp_path: Path) -> None:
    path = write_config(tmp_path, "")
    with raises("x.yaml est vide"):
        load_config(path)


def test_cle_inconnue_dans_generation(tmp_path: Path) -> None:
    path = write_config(tmp_path, "run_id: a\nmethod: full\n")
    (tmp_path / "generation.yaml").write_text("num_beam: 4\n", encoding="utf-8")
    with raises("Clés inconnues dans generation.yaml : num_beam"):
        load_config(path)


def test_config_to_dict_aller_retour(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        "run_id: lora-30-s43\nmethod: lora\ntrain_fraction: 0.3\nseed: 43\n"
        "lora:\n  r: 8\n  target_modules: [q, k, v]\n",
    )
    original = load_config(path)
    data = config_to_dict(original)
    assert data["lora"]["target_modules"] == ["q", "k", "v"]
    assert data["generation"]["num_beams"] == 4
    # La config résolue d'un run garde ses réglages de génération pour la trace ;
    # pour la relire comme config d'expérience, on retire ce bloc commun.
    data.pop("generation")
    again = write_config(tmp_path, yaml.safe_dump(data, allow_unicode=True), name="y.yaml")
    assert load_config(again) == original

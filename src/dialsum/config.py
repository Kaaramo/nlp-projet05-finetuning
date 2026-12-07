"""Configurations d'expérience : dataclasses, lecture YAML et validation."""

from __future__ import annotations

import dataclasses
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

RUN_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
METHODS = ("baseline", "full", "lora")
GENERATION_FILENAME = "generation.yaml"


@dataclass(frozen=True)
class GenerationConfig:
    num_beams: int = 4
    max_new_tokens: int = 128
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.0
    early_stopping: bool = True
    batch_size: int = 32


@dataclass(frozen=True)
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q", "v")


@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str
    method: Literal["baseline", "full", "lora"]
    model_name: str = "google/flan-t5-small"
    dataset_name: str = "knkarthick/dialogsum"
    train_fraction: float = 1.0
    seed: int = 42
    max_input_tokens: int = 512
    max_target_tokens: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    train_batch_size: int = 16
    max_epochs: int = 4
    early_stopping_patience: int = 2
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    lora: LoraSettings | None = None


# Champs entiers qui acceptent 0 ; tous les autres entiers doivent être >= 1.
_NON_NEGATIVE_INTS = {"seed"}


def validate_run_id(run_id: str) -> str:
    """Rend le run_id s'il est sûr comme nom de dossier, sinon lève ValueError."""
    if not isinstance(run_id, str) or not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise ValueError(
            f"run_id invalide : '{run_id}' (lettres minuscules, chiffres et tirets)"
        )
    return run_id


def _read_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if data is None:
        raise ValueError(f"{path.name} est vide")
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} doit contenir un dictionnaire de clés")
    return data


def _check_unknown(data: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Clés inconnues dans {name} : {', '.join(sorted(unknown))}")


def _coerce_float(key: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} doit être un nombre : '{value}'")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise ValueError(f"{key} doit être un nombre : '{value}'")


def _coerce_int(key: str, value: Any) -> int:
    allow_zero = key in _NON_NEGATIVE_INTS
    minimum = 0 if allow_zero else 1
    label = "un entier positif ou nul" if allow_zero else "un entier positif"
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key} doit être {label} : {value}")
    return value


def _coerce_bool(key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{key} doit être true ou false : {value}")
    return value


def _coerce_str(key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} doit être un texte non vide : {value}")
    return value


def _coerce_fields(cls: type, data: dict[str, Any], skip: set[str]) -> dict[str, Any]:
    """Convertit chaque valeur selon le type annoté du champ de la dataclass."""
    hints = typing.get_type_hints(cls)
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name in skip or f.name not in data:
            continue
        value = data[f.name]
        hint = hints[f.name]
        if hint is float:
            out[f.name] = _coerce_float(f.name, value)
        elif hint is bool:
            out[f.name] = _coerce_bool(f.name, value)
        elif hint is int:
            out[f.name] = _coerce_int(f.name, value)
        elif hint is str:
            out[f.name] = _coerce_str(f.name, value)
        elif typing.get_origin(hint) is tuple:
            if not isinstance(value, list) or not value:
                raise ValueError(f"{f.name} doit être une liste non vide : {value}")
            out[f.name] = tuple(_coerce_str(f.name, v) for v in value)
        else:
            out[f.name] = value
    return out


def _build(cls: type, data: dict[str, Any], name: str) -> Any:
    _check_unknown(data, {f.name for f in dataclasses.fields(cls)}, name)
    return cls(**_coerce_fields(cls, data, skip=set()))


def load_generation_config(path: str | Path) -> GenerationConfig:
    path = Path(path)
    config: GenerationConfig = _build(GenerationConfig, _read_mapping(path), path.name)
    return config


def load_config(path: str | Path) -> ExperimentConfig:
    """Lit une config d'expérience et le generation.yaml commun du même dossier."""
    path = Path(path)
    name = path.name
    data = _read_mapping(path)

    if "generation" in data:
        raise ValueError(
            "Les réglages de génération sont communs : "
            "modifie configs/generation.yaml, pas la config d'expérience."
        )
    allowed = {f.name for f in dataclasses.fields(ExperimentConfig)} - {"generation"}
    _check_unknown(data, allowed, name)
    for key in ("run_id", "method"):
        if key not in data:
            raise ValueError(f"Clé obligatoire absente dans {name} : {key}")

    validate_run_id(data["run_id"])
    method = data["method"]
    if method not in METHODS:
        raise ValueError(f"method invalide : '{method}' (baseline, full ou lora)")

    values = _coerce_fields(ExperimentConfig, data, skip={"run_id", "method", "lora"})
    fraction = values.get("train_fraction", 1.0)
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction doit être dans ]0, 1] : {data['train_fraction']}")

    lora_block = data.get("lora")
    if method == "lora" and lora_block is None:
        raise ValueError("method 'lora' exige un bloc lora")
    if method != "lora" and lora_block is not None:
        raise ValueError("Un bloc lora n'est permis qu'avec method 'lora'")
    lora: LoraSettings | None = None
    if lora_block is not None:
        if not isinstance(lora_block, dict):
            raise ValueError(f"Le bloc lora de {name} doit être un dictionnaire de clés")
        lora = _build(LoraSettings, lora_block, f"{name} (bloc lora)")

    generation = load_generation_config(path.parent / GENERATION_FILENAME)
    return ExperimentConfig(
        run_id=data["run_id"],
        method=method,
        generation=generation,
        lora=lora,
        **values,
    )


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    """Dictionnaire sérialisable en YAML (les tuples deviennent des listes)."""

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        return value

    result: dict[str, Any] = convert(dataclasses.asdict(config))
    return result

"""Environnement d'exécution : graines, versions, commit, GPU et carte de session."""

from __future__ import annotations

import platform
import random
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_PACKAGES = ("torch", "transformers", "datasets", "evaluate", "peft", "accelerate")
PINNED_PACKAGES = (
    "transformers",
    "datasets",
    "evaluate",
    "peft",
    "accelerate",
    "rouge_score",
    "bert_score",
    "pyyaml",
    "scikit-learn",
)
NO_GPU_MESSAGE = (
    "Aucun GPU CUDA : recrée le serveur Colab avec un GPU "
    "(Select Kernel > Colab > New Colab Server > GPU)."
)
_LABEL_WIDTH = 12


def seed_everything(seed: int) -> None:
    """Fixe les graines de random, numpy et torch (CUDA compris s'il est présent)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def package_versions(names: Sequence[str] = REQUIRED_PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absent"
    return versions


def git_commit(repo: Path) -> str:
    """Hash court du commit courant, ou « inconnu » hors dépôt git."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"
    return result.stdout.strip() or "inconnu"


def _gpu() -> tuple[str | None, float | None]:
    try:
        import torch
    except ImportError:
        return None, None
    if not torch.cuda.is_available():
        return None, None
    props = torch.cuda.get_device_properties(0)
    return props.name, round(props.total_memory / 1024**3, 1)


def environment_info(repo: Path) -> dict[str, Any]:
    gpu, memory = _gpu()
    return {
        "python": platform.python_version(),
        "gpu": gpu,
        "gpu_memory_gb": memory,
        "packages": package_versions(),
        "commit": git_commit(repo),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def session_card(repo: Path, require_gpu: bool = True) -> str:
    """Carte lisible de la session ; sans GPU et require_gpu, lève RuntimeError."""
    info = environment_info(repo)
    if info["gpu"] is None and require_gpu:
        raise RuntimeError(NO_GPU_MESSAGE)
    gpu = "aucun" if info["gpu"] is None else f"{info['gpu']}, {info['gpu_memory_gb']} Go"
    rows = [("GPU", gpu), ("Python", info["python"])]
    rows += list(info["packages"].items())
    rows.append(("commit", info["commit"]))
    return "\n".join(f"{label:<{_LABEL_WIDTH}} : {value}" for label, value in rows)


def pinned_requirements(names: Sequence[str] = PINNED_PACKAGES) -> str:
    """Lignes nom==version triées, prêtes pour requirements-colab.txt."""
    lines = []
    for name, version in sorted(package_versions(names).items()):
        lines.append(f"# absent : {name}" if version == "absent" else f"{name}=={version}")
    return "\n".join(lines)

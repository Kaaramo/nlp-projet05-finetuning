"""Dossiers du projet : Google Drive (runs, cache, évaluation humaine) et résultats du dépôt."""

from __future__ import annotations

import os
from pathlib import Path

from dialsum.config import validate_run_id

PROJECT_DIRNAME = "nlp-projet05"
SUBDIRS = ("runs", "cache", "human_eval")
DEFAULT_MOUNT_POINT = Path("/content/drive")


def drive_root(mount_point: Path = DEFAULT_MOUNT_POINT) -> Path:
    """Rend MyDrive/nlp-projet05 en créant ses sous-dossiers ; idempotent."""
    my_drive = mount_point / "MyDrive"
    if not my_drive.is_dir():
        raise RuntimeError(f"Google Drive n'est pas monté sur {mount_point.as_posix()}.")
    root = my_drive / PROJECT_DIRNAME
    for name in SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def run_dir(run_id: str, root: Path) -> Path:
    """Crée et rend le dossier d'un run, après validation du run_id."""
    path = root / "runs" / validate_run_id(run_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_hf_cache(root: Path) -> Path:
    """Place le cache Hugging Face sur Drive pour ne pas retélécharger à chaque session."""
    cache = root / "cache" / "huggingface"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    return cache


def results_dir(sprint: int, repo_root: Path) -> Path:
    """Crée et rend results/sprintNN du dépôt, où vont les petits fichiers du rapport."""
    if isinstance(sprint, bool) or not isinstance(sprint, int) or not 1 <= sprint <= 5:
        raise ValueError(f"sprint invalide : {sprint} (1 à 5)")
    path = repo_root / "results" / f"sprint{sprint:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path

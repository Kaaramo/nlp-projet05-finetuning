"""Préparation d'une session Colab, appelée par la cellule d'amorce des notebooks."""

from __future__ import annotations

from pathlib import Path

from dialsum.env import session_card
from dialsum.paths import DEFAULT_MOUNT_POINT, configure_hf_cache, drive_root


def prepare_session(
    repo: Path, mount_point: Path = DEFAULT_MOUNT_POINT, require_gpu: bool = True
) -> Path:
    """Vérifie le GPU, prépare Drive et le cache HF, affiche la carte ; rend la racine Drive.

    La carte est calculée avant toute écriture : sans GPU, rien n'est créé sur Drive.
    """
    card = session_card(repo, require_gpu=require_gpu)
    root = drive_root(mount_point)
    configure_hf_cache(root)
    print(card)
    print(f"{'Drive':<12} : {root.as_posix()}")
    return root

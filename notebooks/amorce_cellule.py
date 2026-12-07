# Amorce de session : identique dans tous les notebooks (texte de référence : notebooks/amorce_cellule.py)
import os
import subprocess
import sys
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
REPO = Path("/content/projet05")
URL = "https://github.com/Kaaramo/nlp-projet05-finetuning.git"
if (REPO / ".git").exists():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", URL, str(REPO)], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-colab.txt")],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO)], check=True)
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from dialsum.colab import prepare_session

DRIVE = prepare_session(REPO)

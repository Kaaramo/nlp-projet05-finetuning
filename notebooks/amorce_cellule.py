# Amorce de session : identique dans tous les notebooks (texte de référence : notebooks/amorce_cellule.py)
import getpass
import os
import subprocess
import sys
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
REPO = Path("/content/projet05")
URL = "github.com/Kaaramo/nlp-projet05-finetuning.git"
_jeton = getpass.getpass("Jeton GitHub (lecture seule) : ")
if (REPO / ".git").exists():
    subprocess.run(
        ["git", "-C", str(REPO), "pull", "--ff-only", f"https://{_jeton}@{URL}", "main"],
        check=True,
    )
else:
    subprocess.run(["git", "clone", "--depth", "1", f"https://{_jeton}@{URL}", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "remote", "set-url", "origin", f"https://{URL}"], check=True)
del _jeton
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-colab.txt")],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO)], check=True)
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from dialsum.colab import prepare_session

DRIVE = prepare_session(REPO)

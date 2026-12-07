# Sprint 1 : socle et environnement, plan d'implémentation

> **Pour l'exécutant :** sous-skill requis : `superpowers:executing-plans` (ou `superpowers:subagent-driven-development`). Les étapes utilisent des cases `- [ ]`. Cycle adapté aux règles du projet : chaque tâche écrit son code **et** ses tests, se marque « écrite, non testée » dans `tasks/todo.md` et se commite ; **aucun test ne tourne avant la Tâche 8**, qui vérifie tout le lot d'un seul bloc.

> **Révision du 07/12/2026, décidée par Karamo :** projet académique, donc pas de tests. Les étapes d'écriture de tests, la Tâche 5 (fixtures) et la Tâche 8 (vérification locale) sont retirées ; la preuve du sprint est l'exécution du notebook 00 sur Colab (Tâche 9).

**Goal :** prouver que la chaîne VS Code, Colab, GitHub privé et Drive fonctionne, avec un paquet `dialsum` qui lit et valide les configurations d'expérience.

**Architecture :** paquet Python `src/dialsum` installé en mode éditable, sans logique dans les notebooks. Une cellule d'amorce canonique (`notebooks/amorce_cellule.py`), recopiée à l'identique en tête de chaque notebook, monte Drive, clone le dépôt privé avec un jeton saisi à la main, installe les dépendances et appelle `dialsum.colab.prepare_session`. La vérification locale tourne sur CPU avec un T5 miniature.

**Tech Stack :** Python 3.12, PyYAML, PyTorch CPU (local) / CUDA (Colab), transformers, pytest, ruff, mypy, git + gh.

**Spec :** `docs/specs/SPEC-Projet05-Finetuning.md`, `docs/specs/USER-STORIES-Projet05-Finetuning.md` (US-B01), `docs/sprints/ROADMAP.md` (Sprint 1).

## Global Constraints

- Aucune mention d'assistant dans un commit, un fichier ou une description : `git log -1 --format=%B | grep -icE 'co-authored|claude|assistant|generated with'` doit rendre `0` avant chaque commit. Pas de ligne `Co-Authored-By`.
- Commit local oui ; **poussée seulement sur demande écrite de Karamo**.
- Rien n'est créé sur GitHub ni sur Drive sans annoncer le compte (`Kaaramo`) et l'action, puis obtenir l'accord.
- Aucun tiret cadratin dans les textes produits.
- Messages d'erreur en français, exactement tels qu'écrits dans ce plan.
- Modèle par défaut `google/flan-t5-small`, jeu `knkarthick/dialogsum` (SPEC §8).
- Réglages de génération communs : `num_beams 4`, `max_new_tokens 128`, `no_repeat_ngram_size 3`, `length_penalty 1.0`, `early_stopping true`, `batch_size 32` (SPEC §5.5).
- Dossier Drive : `MyDrive/nlp-projet05/` avec `runs/`, `cache/`, `human_eval/` (SPEC §7).
- Message sans GPU, mot pour mot : `Aucun GPU CUDA : recrée le serveur Colab avec un GPU (Select Kernel > Colab > New Colab Server > GPU).`
- Le jeton GitHub n'apparaît jamais dans un fichier, une sortie de cellule ni `.git/config`.
- `requires-python = ">=3.11"` ; aucune durée en heures dans les documents.

## Review Focus

1. **Notation scientifique en YAML** : PyYAML lit `3e-4` comme une chaîne. Une personne qui écrit `learning_rate: 3e-4` attend un flottant : `load_config` convertit selon le type du champ (test en Tâche 2).
2. **Faute de frappe dans une clé** (`learnig_rate`) : une clé inconnue ne doit jamais être ignorée en silence ; refus avec la clé nommée (Tâche 2).
3. **`run_id` dangereux** (`../x`, `FT_10`, vide) : il devient un nom de dossier sur Drive ; refus avant toute écriture (Tâches 2 et 3).
4. **Cellule d'amorce relancée dans la même session** : le dépôt existe déjà ; la cellule fait un `pull` au lieu d'échouer, et l'URL distante ne garde pas le jeton (Tâche 6, test sur le texte de la cellule ; constat manuel en Tâche 9).
5. **Drive monté deux fois ou dossier partiellement créé** : `drive_root` est idempotent (Tâche 3).

---

## Structure des fichiers

| Fichier | Responsabilité |
|---------|----------------|
| `.gitignore` | exclut `runs/`, `cache/`, `.venv/`, `*.safetensors`, `*.bin`, `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `*.egg-info/` |
| `pyproject.toml` | paquet `dialsum` (src layout), extras `ml` et `dev`, config ruff / mypy / pytest |
| `requirements-colab.txt` | dépendances Colab (non figées en Tâche 1, figées en Tâche 9) ; **jamais torch** |
| `requirements-dev.txt` | `-e .[ml,dev]` |
| `README.md` | squelette : but, installation locale, amorce Colab |
| `src/dialsum/__init__.py` | `__version__` |
| `src/dialsum/config.py` | dataclasses de configuration, lecture et validation YAML |
| `src/dialsum/paths.py` | dossiers Drive, dossiers de run, cache HF, dossiers de résultats |
| `src/dialsum/env.py` | graines, versions, commit, carte de session, dépendances figées |
| `src/dialsum/colab.py` | `prepare_session` appelée par l'amorce |
| `configs/generation.yaml`, `configs/baseline.yaml` | premières configurations |
| `notebooks/amorce_cellule.py` | texte canonique de la cellule 1 |
| `notebooks/00_verification_colab.ipynb` | réécrit sur l'amorce |
| `tests/conftest.py` | T5 miniature, jeu synthétique de 12 dialogues |
| `tests/test_*.py` | un fichier par module |
| `tasks/todo.md`, `tasks/lessons.md` | suivi et leçons |

---

### Tâche 1 : dépôt local et métadonnées

**Files :**
- Create : `.gitignore`, `pyproject.toml`, `requirements-colab.txt`, `requirements-dev.txt`, `README.md`, `src/dialsum/__init__.py`, `tasks/todo.md`, `tasks/lessons.md`, `tests/test_package.py`
- Modify : `docs/specs/SPEC-Projet05-Finetuning.md` (§4.4, §5.1, §12 : `_setup.py` remplacé par `notebooks/amorce_cellule.py` + `src/dialsum/colab.py`)

**Interfaces :**
- Produces : paquet importable `dialsum`, `dialsum.__version__ == "0.1.0"`.

- [ ] **Étape 1 : `git init -b main`** à la racine du projet ; vérifier que `git config user.name` rend `Kaaramo`.
- [ ] **Étape 2 : écrire `pyproject.toml`**
  - build : setuptools, `[tool.setuptools.packages.find] where = ["src"]`
  - `dependencies = ["pyyaml>=6", "numpy"]`
  - `[project.optional-dependencies]` : `ml = ["torch", "transformers", "datasets", "evaluate", "peft", "accelerate", "rouge_score"]`, `dev = ["pytest", "ruff", "mypy", "types-PyYAML"]`
  - ruff : `line-length = 100`, `select = ["E", "F", "I", "UP", "B"]`, `per-file-ignores = { "notebooks/*" = ["E401", "E402"] }` (la cellule d'amorce importe en plusieurs temps, et ruff lit aussi les `.ipynb`)
  - mypy : `files = ["src"]`, `disallow_untyped_defs = true`, `warn_unused_ignores = true`, `ignore_missing_imports = true`
  - pytest : `testpaths = ["tests"]`, marqueur `network: télécharge depuis le Hub Hugging Face`
- [ ] **Étape 3 : `requirements-colab.txt`** (une ligne par paquet, non figé) : `transformers`, `datasets`, `evaluate`, `peft`, `accelerate`, `rouge_score`, `bert_score`, `pyyaml`, `scikit-learn`. En tête, commentaire : `# torch est celui du noyau Colab : ne pas l'ajouter ici.`
- [ ] **Étape 4 : `requirements-dev.txt`** : une ligne `-e .[ml,dev]`.
- [ ] **Étape 5 : `src/dialsum/__init__.py`** avec `__version__ = "0.1.0"` ; test `tests/test_package.py::test_version` : `assert dialsum.__version__ == "0.1.0"`.
- [ ] **Étape 6 : `README.md` squelette**, trois sections : « Projet », « Installation locale (vérification sur CPU) » avec les commandes de la Tâche 8, « Session Colab » qui renvoie à `notebooks/amorce_cellule.py`.
- [ ] **Étape 7 : `tasks/todo.md`** reprenant les Tâches 1 à 9 en cases ; `tasks/lessons.md` avec un titre et aucune entrée.
- [ ] **Étape 8 : mettre à jour la SPEC** comme indiqué dans Files (l'écart est déjà au journal).
- [ ] **Étape 9 : marquer la Tâche 1 « écrite, non testée » dans `tasks/todo.md`, puis commit**

```bash
git add -A
git commit -m "chore: initialise le dépôt, le paquet dialsum et la documentation du projet"
git log -1 --format=%B | grep -icE 'co-authored|claude|assistant|generated with'   # attendu : 0
```

---

### Tâche 2 : configuration des expériences

**Files :**
- Create : `src/dialsum/config.py`, `configs/generation.yaml`, `configs/baseline.yaml`, `tests/test_config.py`

**Interfaces :**
- Produces :
  - `GenerationConfig`, `LoraSettings`, `ExperimentConfig` : dataclasses gelées, champs et valeurs par défaut exactement ceux de la SPEC §8.
  - `RUN_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"`
  - `validate_run_id(run_id: str) -> str` (rend le `run_id` ou lève `ValueError`)
  - `load_generation_config(path: str | Path) -> GenerationConfig`
  - `load_config(path: str | Path) -> ExperimentConfig` : lit l'expérience, puis `generation.yaml` **du même dossier**.
  - `config_to_dict(config: ExperimentConfig) -> dict[str, Any]` (via `dataclasses.asdict`, tuples convertis en listes).

**Règles de `load_config`** (messages exacts) :

| Cas | Erreur |
|-----|--------|
| fichier vide | `ValueError(f"{name} est vide")` |
| clé `generation` présente | `ValueError("Les réglages de génération sont communs : modifie configs/generation.yaml, pas la config d'expérience.")` |
| clé inconnue | `ValueError(f"Clés inconnues dans {name} : {', '.join(sorted(keys))}")` |
| `run_id` ou `method` absent | `ValueError(f"Clé obligatoire absente dans {name} : {key}")` |
| `run_id` hors motif | `ValueError(f"run_id invalide : '{run_id}' (lettres minuscules, chiffres et tirets)")` |
| `method` hors `baseline`, `full`, `lora` | `ValueError(f"method invalide : '{method}' (baseline, full ou lora)")` |
| `train_fraction` hors ]0, 1] | `ValueError(f"train_fraction doit être dans ]0, 1] : {value}")` |
| `method: lora` sans bloc `lora` | `ValueError("method 'lora' exige un bloc lora")` |
| bloc `lora` avec autre méthode | `ValueError("Un bloc lora n'est permis qu'avec method 'lora'")` |
| champ flottant non numérique | `ValueError(f"{key} doit être un nombre : '{value}'")` ; une chaîne numérique (`"3e-4"`) est convertie |
| champ entier non entier, booléen ou < 1 | `ValueError(f"{key} doit être un entier positif : {value}")` |

`name` est le nom de fichier (`path.name`). `seed` accepte 0 (entier ≥ 0, même message avec « positif ou nul »). Les mêmes règles de type s'appliquent à `generation.yaml` et au bloc `lora` ; les clés inconnues y sont refusées de la même façon.

- [ ] **Étape 1 : écrire `configs/generation.yaml`** avec les six valeurs des Global Constraints, et `configs/baseline.yaml` avec `run_id: baseline` et `method: baseline` seulement.
- [ ] **Étape 2 : écrire `src/dialsum/config.py`** selon les interfaces et le tableau. Approche : parcourir `dataclasses.fields`, convertir selon le type annoté, collecter les clés inconnues avant toute conversion.
- [ ] **Étape 3 : écrire `tests/test_config.py`** (YAML écrits dans `tmp_path`, avec une copie de `generation.yaml`) :

```python
def test_baseline_reelle_se_charge():
    cfg = load_config("configs/baseline.yaml")
    assert cfg.run_id == "baseline" and cfg.method == "baseline"
    assert cfg.model_name == "google/flan-t5-small"
    assert cfg.generation == GenerationConfig(4, 128, 3, 1.0, True, 32)

def test_notation_scientifique_convertie(tmp_path): ...      # learning_rate: 3e-4 -> 0.0003 (float)
def test_cle_inconnue_refusee(tmp_path): ...                  # learnig_rate -> "Clés inconnues dans x.yaml : learnig_rate"
def test_generation_dans_experience_refusee(tmp_path): ...
@pytest.mark.parametrize("run_id", ["", "FT-10", "ft_10", "../x", "ft--10", "-ft"])
def test_run_id_invalide(tmp_path, run_id): ...
@pytest.mark.parametrize("f", [0, -0.1, 1.5])
def test_fraction_hors_bornes(tmp_path, f): ...
def test_lora_sans_bloc(tmp_path): ...
def test_bloc_lora_sans_methode_lora(tmp_path): ...
def test_lora_complet(tmp_path): ...                          # LoraSettings(16, 32, 0.05, ("q", "v"))
def test_booleen_refuse_pour_entier(tmp_path): ...            # max_epochs: true -> refus
def test_entier_nul_refuse(tmp_path): ...                     # train_batch_size: 0 -> refus
def test_fichier_vide(tmp_path): ...
def test_config_to_dict_aller_retour(tmp_path): ...           # dict -> YAML -> load_config == config d'origine
```

Chaque test d'erreur vérifie le message exact avec `pytest.raises(ValueError, match=re.escape(...))`.

- [ ] **Étape 4 : marquer « écrite, non testée », commit** `feat(config): lecture et validation des configurations d'expérience`, contrôle du message à 0.

---

### Tâche 3 : chemins Drive et résultats

**Files :**
- Create : `src/dialsum/paths.py`, `tests/test_paths.py`

**Interfaces :**
- Consumes : `validate_run_id` (Tâche 2).
- Produces :
  - `PROJECT_DIRNAME = "nlp-projet05"`, `SUBDIRS = ("runs", "cache", "human_eval")`
  - `drive_root(mount_point: Path = Path("/content/drive")) -> Path` : exige `mount_point / "MyDrive"`, sinon `RuntimeError(f"Google Drive n'est pas monté sur {mount_point.as_posix()}.")` ; crée `MyDrive/nlp-projet05/` et ses sous-dossiers (`exist_ok=True`), rend le dossier projet.
  - `run_dir(run_id: str, root: Path) -> Path` : valide le `run_id`, crée et rend `root / "runs" / run_id`.
  - `configure_hf_cache(root: Path) -> Path` : fixe `os.environ["HF_HOME"]` sur `root / "cache" / "huggingface"`, crée le dossier, le rend.
  - `results_dir(sprint: int, repo_root: Path) -> Path` : crée et rend `repo_root / "results" / f"sprint{sprint:02d}"` ; `sprint` hors 1 à 5 : `ValueError(f"sprint invalide : {sprint} (1 à 5)")`.

- [ ] **Étape 1 : écrire `src/dialsum/paths.py`** selon les interfaces.
- [ ] **Étape 2 : écrire `tests/test_paths.py`** :

```python
def test_drive_absent_message_exact(tmp_path): ...        # RuntimeError "Google Drive n'est pas monté sur <tmp>/drive."
def test_drive_root_cree_les_sous_dossiers(tmp_path): ...  # (tmp/drive/MyDrive) -> runs, cache, human_eval existent
def test_drive_root_idempotent(tmp_path): ...              # deux appels, même chemin, aucune erreur, fichiers existants conservés
def test_run_dir_refuse_traversee(tmp_path): ...           # "../x" -> ValueError run_id invalide, aucun dossier créé
def test_run_dir_cree_le_dossier(tmp_path): ...            # "ft-10-s42" -> root/runs/ft-10-s42
def test_configure_hf_cache(tmp_path, monkeypatch): ...    # HF_HOME == root/cache/huggingface
def test_results_dir(tmp_path): ...                        # 2 -> results/sprint02 ; 0 et 6 -> ValueError
```

- [ ] **Étape 3 : marquer « écrite, non testée », commit** `feat(paths): dossiers Drive, runs, cache et résultats`, contrôle du message à 0.

---

### Tâche 4 : environnement, carte de session, préparation Colab

**Files :**
- Create : `src/dialsum/env.py`, `src/dialsum/colab.py`, `tests/test_env.py`, `tests/test_colab.py`

**Interfaces :**
- Consumes : `drive_root`, `configure_hf_cache` (Tâche 3).
- Produces :
  - `REQUIRED_PACKAGES = ("torch", "transformers", "datasets", "evaluate", "peft", "accelerate")`
  - `PINNED_PACKAGES = ("transformers", "datasets", "evaluate", "peft", "accelerate", "rouge_score", "bert_score", "pyyaml", "scikit-learn")` (le nom de distribution PyYAML est `PyYAML`, scikit-learn `scikit-learn` : passer par `importlib.metadata.version` avec ces noms)
  - `NO_GPU_MESSAGE` : la phrase exacte des Global Constraints.
  - `seed_everything(seed: int) -> None` : `random`, `numpy`, `torch` (et CUDA si présent).
  - `package_versions(names: Sequence[str] = REQUIRED_PACKAGES) -> dict[str, str]` : version ou `"absent"`.
  - `git_commit(repo: Path) -> str` : `git -C repo rev-parse --short HEAD`, ou `"inconnu"` si échec.
  - `environment_info(repo: Path) -> dict[str, Any]` : clés `python`, `gpu` (nom ou `None`), `gpu_memory_gb` (arrondi à 0,1 ou `None`), `packages`, `commit`, `date` (ISO 8601 UTC).
  - `session_card(repo: Path, require_gpu: bool = True) -> str` : sans GPU et `require_gpu` → `RuntimeError(NO_GPU_MESSAGE)`. Sinon une ligne par élément, au format `f"{libellé:<12} : {valeur}"` (12 = longueur de `transformers`) :

```
GPU          : Tesla T4, 15.0 Go     (ou « aucun »)
Python       : 3.12.12
torch        : 2.x                   (puis une ligne par paquet de REQUIRED_PACKAGES)
commit       : a3f9c21
```

  - `pinned_requirements(names: Sequence[str] = PINNED_PACKAGES) -> str` : lignes `nom==version` triées ; un paquet absent donne la ligne `# absent : nom`.
  - `colab.prepare_session(repo: Path, mount_point: Path = Path("/content/drive"), require_gpu: bool = True) -> Path` : `drive_root` → `configure_hf_cache` → `print(session_card(...))` → rend la racine projet. L'ordre compte : sans GPU, rien n'est écrit sur Drive ; donc la carte est **calculée** avant `drive_root`, imprimée après.

- [ ] **Étape 1 : écrire `env.py` puis `colab.py`.**
- [ ] **Étape 2 : écrire les tests** (CPU local ; la présence de GPU est simulée en remplaçant `torch.cuda.is_available` par `monkeypatch`) :

```python
def test_sans_gpu_message_exact(monkeypatch, tmp_path): ...       # RuntimeError(NO_GPU_MESSAGE)
def test_sans_gpu_tolere(monkeypatch, tmp_path): ...               # require_gpu=False -> "GPU          : aucun"
def test_carte_liste_les_paquets(tmp_path): ...                    # chaque nom de REQUIRED_PACKAGES apparaît
def test_commit_inconnu_hors_depot(tmp_path): ...                  # git_commit(tmp_path) == "inconnu"
def test_commit_du_depot(): ...                                    # git_commit(Path(".")) : 7 caractères hexadécimaux
def test_graines_reproductibles(): ...                             # seed_everything(1); a = torch.rand(3); idem; égal
def test_pinned_absent():                                          # "# absent : paquet-inexistant-xyz"
def test_environment_info_cles(tmp_path): ...
def test_prepare_session_sans_gpu_n_ecrit_rien(monkeypatch, tmp_path): ...  # RuntimeError, nlp-projet05 n'existe pas
def test_prepare_session_cree_drive(monkeypatch, tmp_path): ...    # require_gpu=False, MyDrive présent -> dossiers créés, HF_HOME fixé
```

- [ ] **Étape 3 : marquer « écrite, non testée », commit** `feat(env): carte de session, graines, versions et préparation Colab`, contrôle du message à 0.

---

### Tâche 5 : fixtures de test partagées

**Files :**
- Create : `tests/conftest.py`, `tests/test_fixtures.py`

**Interfaces :**
- Produces (pour les sprints suivants) :
  - `TINY_T5 = "hf-internal-testing/tiny-random-T5ForConditionalGeneration"` (existence et fichiers `spiece.model`, `tokenizer.json`, `pytorch_model.bin` constatés le 07/12/2026)
  - fixture `synthetic_dialogues() -> list[dict[str, str]]` : 12 entrées `{"id", "dialogue", "summary", "topic"}`, ids `syn-01` à `syn-12`, tours au format `#PersonN#: texte` séparés par `\n`. Composition : 8 dialogues à 2 locuteurs, 3 à 3 locuteurs, 1 à 4 locuteurs ; `syn-07` dépasse 600 mots (cas de troncature) ; `syn-11` reprend `syn-03` avec deux mots changés (quasi-doublon) ; `syn-12` a un résumé de 5 mots qui cite `#Person3#` absent du dialogue (référence douteuse).
  - fixture `tiny_t5()` (portée session, marquée `network`) : `(tokenizer, model)` chargés depuis `TINY_T5`.

- [ ] **Étape 1 : écrire `conftest.py`** ; textes des dialogues en anglais, situations du quotidien.
- [ ] **Étape 2 : écrire `tests/test_fixtures.py`** :

```python
def test_douze_dialogues_ids_uniques(synthetic_dialogues): ...
def test_repartition_locuteurs(synthetic_dialogues): ...      # compte de #PersonN# distincts : 8 x 2, 3 x 3, 1 x 4
def test_cas_particuliers_presents(synthetic_dialogues): ...  # syn-07 > 600 mots ; syn-12 résumé de 5 mots citant #Person3#
@pytest.mark.network
def test_tiny_t5_genere(tiny_t5): ...                         # generate(max_new_tokens=5) sur CPU -> 1 sortie, <= 5 jetons
```

- [ ] **Étape 3 : marquer « écrite, non testée », commit** `test: fixtures partagées (T5 miniature, dialogues synthétiques)`, contrôle à 0.

---

### Tâche 6 : cellule d'amorce et notebook 00

**Files :**
- Create : `notebooks/amorce_cellule.py`, `tests/test_notebooks.py`
- Modify : `notebooks/00_verification_colab.ipynb` (réécrit)

**Interfaces :**
- Consumes : `dialsum.colab.prepare_session`, `dialsum.config.load_config`, `dialsum.env.pinned_requirements`.

**Texte canonique de la cellule** (`notebooks/amorce_cellule.py`, c'est aussi la cellule 1 de chaque notebook) :

```python
# Amorce de session : identique dans tous les notebooks (vérifié par tests/test_notebooks.py)
import getpass, os, subprocess, sys
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
REPO = Path("/content/projet05")
URL = "github.com/Kaaramo/nlp-projet05-finetuning.git"
_jeton = getpass.getpass("Jeton GitHub (lecture seule) : ")
if (REPO / ".git").exists():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only", f"https://{_jeton}@{URL}", "main"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", f"https://{_jeton}@{URL}", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "remote", "set-url", "origin", f"https://{URL}"], check=True)
del _jeton
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-colab.txt")], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO)], check=True)
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from dialsum.colab import prepare_session
DRIVE = prepare_session(REPO)
```

`sys.path.insert` couvre le cas où l'installation éditable n'est pas visible avant redémarrage du noyau.

**Notebook 00, cellules dans l'ordre :** (1) amorce ; (2) markdown « Configuration » puis `load_config("configs/baseline.yaml")` affichée ; (3) `print(pinned_requirements())` ; (4) `!ls /content/drive/MyDrive/nlp-projet05` ; (5) `!git -C /content/projet05 remote get-url origin` (doit montrer une URL sans jeton). Sorties vides dans le fichier commité.

- [ ] **Étape 1 : écrire `amorce_cellule.py` et réécrire le notebook 00** (JSON nbformat 4.5, noyau `python3`).
- [ ] **Étape 2 : écrire `tests/test_notebooks.py`** :

```python
def test_premiere_cellule_identique_partout(): ...   # pour chaque notebooks/0*.ipynb : "".join(source de la 1re cellule code).strip() == texte de amorce_cellule.py .strip()
def test_amorce_sans_jeton_en_dur(): ...             # ni "ghp_" ni "github_pat_" dans l'amorce ni dans aucun notebook
def test_amorce_retire_le_jeton_du_remote(): ...     # "remote", "set-url" et "pull" présents dans l'amorce
def test_notebooks_sans_sorties(): ...               # chaque cellule code commitée a outputs == [] et execution_count None
def test_notebooks_json_valides(): ...               # nbformat == 4
```

`test_notebooks_sans_sorties` protège le dépôt : les sorties de Colab (qui peuvent contenir des chemins ou des traces) restent dans la copie locale de travail, on les vide avant commit avec `jupyter nbconvert --clear-output` ou à la main.

- [ ] **Étape 3 : marquer « écrite, non testée », commit** `feat(notebooks): cellule d'amorce canonique et notebook de vérification`, contrôle à 0.

---

### Tâche 7 : dépôt GitHub privé (action en ligne, accord requis)

- [ ] **Étape 1 : annoncer à Karamo** : « Compte connecté : Kaaramo (gh). Je crée le dépôt **privé** `Kaaramo/nlp-projet05-finetuning`, relié en `origin`, sans rien pousser. » Attendre son accord.
- [ ] **Étape 2 : après accord**

```bash
gh repo create Kaaramo/nlp-projet05-finetuning --private --source . --remote origin
gh repo view Kaaramo/nlp-projet05-finetuning --json visibility -q .visibility   # attendu : PRIVATE
```

- [ ] **Étape 3 : expliquer à Karamo comment créer le jeton** : GitHub > Settings > Developer settings > Fine-grained tokens, accès à ce seul dépôt, permission « Contents : Read-only », expiration courte. Il le garde pour lui.
- [ ] **Étape 4 : cocher la tâche dans `tasks/todo.md`** (pas de commit de code ; la poussée attend la Tâche 8).

---

### Tâche 8 : vérification d'un seul bloc (local)

- [ ] **Étape 1 : mesurer le poste** : espace libre sur `C:` et mémoire libre. Le 07/12/2026, `C:` avait 13 Go libres (95 % occupé) ; torch CPU et ses dépendances demandent environ 2 Go. Sous 4 Go libres, s'arrêter et donner les chiffres à Karamo.
- [ ] **Étape 2 : environnement**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

- [ ] **Étape 3 : lancer chaque vérification seule et lire sa sortie** (pas de tube) :

```powershell
.venv\Scripts\ruff check .
.venv\Scripts\mypy
.venv\Scripts\pytest
```

Attendu : ruff 0 erreur, mypy « Success », pytest tous verts, test `network` compris.
- [ ] **Étape 4 : corriger à la racine** tout échec, reprouver par ce que la correction touche, commit `fix: …` (contrôle à 0).
- [ ] **Étape 5 : vérifier l'historique** : `git log --format=%B | grep -icE 'co-authored|claude|assistant|generated with'` rend `0`.
- [ ] **Étape 6 : demander à Karamo la poussée** de `main` vers `origin`. Pousser seulement sur sa réponse écrite.

---

### Tâche 9 : exécution sur Colab et clôture du sprint

- [ ] **Étape 1 : Karamo exécute le notebook 00** sur un serveur GPU (autorise Drive, saisit le jeton), puis Ctrl+S.
- [ ] **Étape 2 : lire les sorties enregistrées** du `.ipynb` local et constater : carte de session avec `Tesla T4` et le commit poussé ; dossiers `runs`, `cache`, `human_eval` listés ; URL distante sans jeton ; configuration baseline affichée.
- [ ] **Étape 3 : relancer la cellule d'amorce une seconde fois** dans la même session (Karamo) : elle passe par `pull` sans erreur.
- [ ] **Étape 4 : figer les versions** : remplacer le contenu de `requirements-colab.txt` par la sortie de `pinned_requirements()` (le commentaire sur torch reste en tête, la version de torch du noyau est notée dans `docs/decisions.md`).
- [ ] **Étape 5 : constater le message sans GPU une fois** : sur un serveur CPU, la cellule s'arrête avec le message exact. Si Karamo préfère ne pas créer de serveur CPU, le constat reste celui du test local, et c'est écrit tel quel.
- [ ] **Étape 6 : vider les sorties du notebook 00**, commit `chore: fige les dépendances Colab relevées sur le noyau`, contrôle à 0 ; test `test_notebooks_sans_sorties` relancé.
- [ ] **Étape 7 : consigner** au journal le résultat du montage Drive par l'extension (marche ou non, et la bascule si non), cocher les critères SPEC §13.1, écrire les leçons dans `tasks/lessons.md`.
- [ ] **Étape 8 : donner le prompt de reprise du Sprint 2**, en entier dans un bloc de code : état du dépôt, documents à lire (SPEC, user stories, ROADMAP, decisions, lessons), règles, périmètre du Sprint 2, ce que Karamo devra faire.

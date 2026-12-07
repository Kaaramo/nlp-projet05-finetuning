# Feuille de route : projet 05 en cinq sprints

**Statut :** validé par Karamo le 7 décembre 2026
**Spec :** `docs/specs/SPEC-Projet05-Finetuning.md` et `docs/specs/USER-STORIES-Projet05-Finetuning.md`

## Pourquoi cinq sprints

Le découpage suit trois contraintes. Chaque sprint doit se vérifier d'un seul bloc : un lot de code, une passe ruff + mypy + pytest en local, puis l'exécution de son notebook sur Colab. Chaque sprint ne doit dépendre que de sprints déjà terminés. Et le risque le plus incertain passe en premier : la chaîne VS Code, Colab, GitHub privé et Drive n'a jamais tourné, donc elle est prouvée seule avant que la moindre expérience en dépende.

Deux regroupements comptent. Le fine-tuning complet et LoRA partagent le même code d'entraînement (une option `method`) et le même protocole : ils forment un seul sprint, sinon le second ne ferait que rejouer le premier avec un paramètre. À l'inverse, l'évaluation finale et le rapport sont séparés, parce que la notation humaine en aveugle doit être terminée avant d'écrire la moindre conclusion.

| Sprint | Nom | Questions | User stories | Runs GPU | Notebook |
|--------|-----|-----------|--------------|----------|----------|
| 1 | Socle et environnement | aucune (prérequis) | US-B01 | aucun (vérification de session) | `00_verification_colab.ipynb` |
| 2 | Données et baseline | Q1, Q2 | US-B02 à US-B07 | génération baseline (validation + test) | `01_donnees_et_baseline.ipynb` |
| 3 | Entraînement : complet et LoRA | Q3, Q4 | US-F01 à US-F05, US-L01 à US-L03 | 5 runs complets + 1 run LoRA | `02_finetuning_complet.ipynb`, `03_lora.ipynb` |
| 4 | Évaluation finale | Q5 | US-E01 à US-E04 | BERTScore sur 4 systèmes | `04_evaluation_finale.ipynb` |
| 5 | Rendu | livrables | US-E05, US-E06 | une reproduction de contrôle (`ft-10-s42`) | aucun nouveau |

## Le déroulé commun à chaque sprint

1. Plan d'implémentation avec `superpowers:writing-plans`, dans `docs/superpowers/plans/2026-MM-JJ-sprint-N-{sujet}.md`.
2. `tasks/todo.md` réécrit pour le sprint, cases cochées au fil de l'eau.
3. Écriture de tout le lot : code et tests de chaque tâche, marqués « écrite, non testée », commit local par tâche.
4. Vérification d'un seul bloc en local : `ruff check .`, `mypy src`, `pytest`.
5. Poussée sur GitHub, sur demande écrite de Karamo.
6. Exécution du notebook du sprint sur Colab par Karamo, sorties enregistrées (Ctrl+S).
7. Lecture des résultats sur Drive, export des petits fichiers vers `results/sprintN/`, décisions au journal, leçons dans `tasks/lessons.md`.
8. Prompt de reprise du sprint suivant, donné en entier, à coller dans une conversation neuve.

---

## Sprint 1 : socle et environnement

**But.** Prouver que la chaîne complète fonctionne avant d'y mettre une expérience : le code écrit en local arrive sur le serveur Colab, s'installe, voit le GPU, écrit sur Drive, et la configuration d'une expérience se lit et se valide.

**Ce qui est construit.**

- Le dépôt GitHub privé `Kaaramo/nlp-projet05-finetuning` (création annoncée puis faite avec ton accord), `.gitignore`, `pyproject.toml` (paquet `dialsum`, ruff, mypy, pytest).
- `src/dialsum/config.py` : dataclasses et `load_config` avec ses refus.
- `src/dialsum/paths.py` : racine Drive, dossiers de runs.
- `src/dialsum/env.py` : `session_card()`, `seed_everything()`, carte d'environnement d'un run.
- `notebooks/_setup.py` et la cellule d'amorce ; `00_verification_colab.ipynb` réécrit pour l'utiliser.
- `requirements-dev.txt`, `.venv` local avec torch CPU, et `tests/conftest.py` avec le T5 miniature et un jeu synthétique de 12 dialogues.
- `configs/generation.yaml`, `configs/baseline.yaml`.
- `docs/decisions.md` complété, `README.md` (squelette : installation, amorce).

**Ce que tu fais.** Créer un jeton GitHub à grain fin, en lecture seule sur ce dépôt. Exécuter le notebook 00 sur un serveur GPU, autoriser Drive, saisir le jeton, enregistrer.

**Terminé quand.**

- ruff, mypy et pytest passent en local.
- La carte de session s'affiche sur le T4 avec le commit cloné.
- Le dossier `MyDrive/nlp-projet05/` existe avec `runs/`, `cache/`, `human_eval/`.
- `requirements-colab.txt` fige les versions relevées sur le noyau.
- Un serveur sans GPU donne le message d'erreur prévu (vérifié une fois).

**Risque principal.** Le montage de Drive par l'extension VS Code. S'il échoue, on le constate, on l'écrit au journal et on bascule sur l'écriture des résultats dans `/content` avec un export manuel de fin de session, avant d'aller plus loin.

---

## Sprint 2 : données et baseline (Q1, Q2)

**But.** Savoir sur quoi on travaille et poser le point de référence de toutes les comparaisons.

**Ce qui est construit.**

- `src/dialsum/data.py` : chargement, normalisation, `profile`, `flag_references`, `leakage_report`, `nested_subset`, tokenisation.
- `src/dialsum/prompts.py` : `build_input`, `show_prepared`.
- `src/dialsum/generate.py` : génération par lots aux réglages figés, `predictions.jsonl`.
- `src/dialsum/metrics.py` : ROUGE (multi-références si le test en a plusieurs).
- `src/dialsum/plots.py` : histogrammes du profil.
- `notebooks/01_donnees_et_baseline.ipynb`.

**Ce que tu fais.** Exécuter le notebook 01. Relire les 20 références douteuses et les 10 paires les plus proches, et trancher ce qui sort de l'entraînement. Choisir et annoter les 8 exemples de la baseline.

**Terminé quand.**

- La structure réelle de DialogSum est constatée et écrite au journal.
- Le profil des trois partitions, ses figures, le rapport de fuite et la décision de filtrage sont dans `results/sprint02/` et au journal.
- Un exemple court et un exemple tronqué sont affichés par `show_prepared`.
- La baseline a ses prédictions et métriques sur validation et test.
- `baseline_annotated.md` contient les 8 exemples annotés.

---

## Sprint 3 : entraînement, complet et LoRA (Q3, Q4)

**But.** Mesurer ce que le fine-tuning change, selon la quantité de données, puis ce que LoRA conserve pour un coût moindre.

**Ce qui est construit.**

- `src/dialsum/train.py` : `run_experiment` pour `full` et `lora`, arrêt précoce, sortie complète de run, reprise depuis checkpoint si une session coupe.
- `src/dialsum/resources.py` : paramètres entraînables, temps, mémoire de pointe, taille, débit.
- `src/dialsum/plots.py` : courbes d'apprentissage, barres par quantité.
- Les six configurations `ft-10-s42`, `ft-10-s43`, `ft-30-s42`, `ft-30-s43`, `ft-100-s42`, `lora-100-s42`.
- `notebooks/02_finetuning_complet.ipynb`, `notebooks/03_lora.ipynb`.

**Ce que tu fais.** Lancer les six runs, sur plusieurs sessions Colab si besoin, en commençant par `ft-10-s42` qui sert aussi à mesurer la durée d'un run. Choisir les 6 dialogues avant / après avant de lire les sorties affinées. Relever les unités Colab consommées.

**Terminé quand.**

- Les six runs ont toutes leurs sorties sur Drive.
- L'inclusion 10 % dans 30 % est vérifiée.
- Les courbes, le tableau des quantités (moyenne et écart des graines), les 6 cas avant / après et le tableau qualité / coût FT contre LoRA sont dans `results/sprint03/`.
- La recommandation sous budget limité est écrite au journal.

**Risque principal.** Une session Colab qui coupe pendant un run long : l'entraînement reprend depuis le dernier checkpoint Drive, sans repartir de zéro.

---

## Sprint 4 : évaluation finale (Q5)

**But.** Établir si les résumés sont réellement meilleurs, au-delà du recouvrement de mots, et dire où chaque modèle échoue.

**Ce qui est construit.**

- `src/dialsum/metrics.py` : BERTScore, bootstrap apparié.
- `src/dialsum/human_eval.py` : tirage stratifié, fiche anonymisée, clé séparée, levée de l'anonymat, agrégats et corrélations.
- `notebooks/04_evaluation_finale.ipynb`.

**Ce que tu fais.** Noter les 120 résumés anonymisés (30 dialogues × 4 systèmes) avec la grille, sans ouvrir la clé. Choisir les 4 désaccords ROUGE / grille à présenter.

**Terminé quand.**

- Les scores automatiques des quatre systèmes et les intervalles appariés de chaque paire sont calculés.
- La fiche est notée en entier, puis seulement l'anonymat est levé.
- Les corrélations, les 4 désaccords et l'analyse d'erreurs par locuteurs, longueur et troncature sont dans `results/sprint04/`.
- Le modèle retenu est choisi et son motif écrit au journal.

---

## Sprint 5 : rendu

**But.** Rendre un dépôt qu'un correcteur rejoue sans aide et un rapport qu'il lit en un quart d'heure.

**Ce qui est construit.**

- `README.md` complet : environnement, versions du modèle et du jeu, configurations, commandes, chargement du modèle complet et de l'adaptateur, génération sur un dialogue libre.
- Le rapport dans `report/`, organisé selon Q1 à Q5 et une conclusion, rédigé au « je », passé par `humanizer`, composé avec `document-premium`.
- Un contrôle de reproduction : `ft-10-s42` rejoué depuis une session neuve en suivant le README à la lettre.

**Ce que tu fais.** Confirmer la langue du rapport avant sa rédaction. Relire le rapport. Demander la poussée finale et rendre.

**Terminé quand.**

- La reproduction de contrôle donne des métriques proches du run d'origine, l'écart est écrit.
- Le rapport couvre les cinq questions avec profil, comparaisons, courbes, ressources et sorties annotées, et dit quel modèle est retenu, pourquoi et ce qui manque.
- Le dépôt final ne contient aucune mention d'assistant, aucun jeton, aucun fichier lourd.

---

## Hors feuille de route

Les ajouts écartés par la SPEC §14 (autres modèles, FLAN-T5-base affiné, QLoRA, recherche d'hyperparamètres, plusieurs annotateurs, démo) ne rentrent dans aucun sprint. Si le budget Colab le permet en fin de Sprint 3, une graine supplémentaire pour `ft-100` serait le seul ajout utile : elle renforcerait la conclusion la plus fragile.

# Journal des décisions : projet 05

Chaque entrée : date, décision, motif, statut (décidé par Karamo, ou proposé en attente).

| Date | Décision | Motif | Statut |
|------|----------|-------|--------|
| 07/12/2026 | Exécution sur Google Colab GPU, depuis VS Code (extension `google.colab`) | aucun GPU NVIDIA sur le poste ; T4 gratuit suffisant pour FLAN-T5-small | remplacée le 07/12/2026 (Colab dans le navigateur) |
| 07/12/2026 | Code dans un dépôt GitHub privé cloné dans Colab, modèles et résultats dans un dossier Google Drive | le noyau Colab ne voit pas les fichiers locaux et s'efface à la fermeture | décidé par Karamo |
| 07/12/2026 | Jeton GitHub saisi par `getpass` à chaque session, jamais enregistré | `google.colab.userdata` non garanti dans l'extension VS Code ; aucun secret dans le dépôt | remplacée le 07/12/2026 (dépôt public) |
| 07/12/2026 | Projet découpé en cinq sprints (socle, données et baseline, entraînement complet et LoRA, évaluation finale, rendu) | voir `docs/sprints/ROADMAP.md` : vérification d'un bloc par sprint, risque d'infrastructure prouvé en premier, FT et LoRA partagent le même code | décidé par Karamo |
| 07/12/2026 | Modèle `google/flan-t5-small`, entraîné en fp32 | suggéré par l'énoncé ; sept runs tenables sur T4 ; T5 instable en fp16 et pas de bf16 sur T4 | proposé |
| 07/12/2026 | Jeu `knkarthick/dialogsum`, structure à constater en machine au Sprint 2 | ne rien supposer sur le nombre de références du test | proposé |
| 07/12/2026 | Rapport en français | habitude des rendus BDAI3 ; à confirmer avant le Sprint 5 | proposé |
| 07/12/2026 | Le `notebooks/_setup.py` de la SPEC devient `notebooks/amorce_cellule.py` (texte canonique de la cellule 1, vérifié par test) et `src/dialsum/colab.py` | un fichier du dépôt ne peut pas servir à cloner le dépôt ; la partie avant le clone doit vivre dans la cellule | proposé (plan Sprint 1) |
| 07/12/2026 | Vérification locale sous WSL Ubuntu (venv `~/.venvs/projet05`), pas sous Windows | Smart App Control (activé) bloque les DLL de `kernels` et de pandas 3.1.2 : transformers ne s'importe pas. La protection n'est pas touchée ; Linux est en plus l'environnement de Colab | remplacée le 07/12/2026 (voir ligne suivante) |
| 07/12/2026 | Pas de suite de tests ni de vérification locale (pytest, ruff, mypy, WSL retirés) ; la preuve d'un sprint est l'exécution de son notebook sur Colab, sorties enregistrées | projet académique : la note porte sur les expériences et le rapport, pas sur l'outillage | décidé par Karamo |
| 07/12/2026 | Dépôt GitHub rendu public ; la cellule d'amorce clone sans jeton | supprime la création et la saisie d'un jeton à chaque session ; aucun secret dans le dépôt (vérifié avant publication). Les commits portent l'adresse e-mail personnelle de Karamo, désormais visible | décidé par Karamo |
| 07/12/2026 | Colab dans le navigateur (navigateur intégré de l'application), notebooks ouverts depuis GitHub (`colab.research.google.com/github/...`), cellules exécutées une par une | dans l'extension VS Code, `drive.mount()` échoue (« credentials propagation unsuccessful ») et la saisie au clavier est impossible ; dans le navigateur, Drive se monte | décidé par Karamo |
| 07/12/2026 | Message sans GPU réécrit pour Colab web : « Aucun GPU CUDA : passe la session sur un GPU T4 (Exécution > Modifier le type d'exécution > GPU T4). » | l'ancien message renvoyait au menu de l'extension VS Code | décidé en clôture du Sprint 1 |
| 07/12/2026 | `requirements-colab.txt` figé sur les versions du noyau Colab (transformers 5.24.0, datasets 4.8.5, peft 0.22.0, accelerate 1.16.0, evaluate 0.4.6, rouge_score 0.1.2, bert_score 0.3.13, pyyaml 6.0.4, scikit-learn 1.6.1 ; torch 2.14.1 du noyau) | reproductibilité | constaté au notebook 00 |
| 07/12/2026 | Contrôle GPU du Sprint 1 reporté au début du Sprint 2 | aucun T4 attribué au compte gratuit ce jour-là (deux demandes de plus d'une minute et demie, alors que le CPU arrive en quelques secondes) | constaté |
| 07/12/2026 | Fin des sprints : trois notebooks autonomes, code dans les cellules (1 données et baseline, 2 fine-tuning complet et LoRA, 3 évaluation finale), exécutés sur Colab cellule par cellule. SPEC, feuille de route et plans restent comme trace, sans suite | projet académique, le cycle SPEC et sprints ralentissait tout (« on est très lent ») | décidé par Karamo |
| 07/12/2026 | Modèle `google/flan-t5-small` retenu | suggéré par l'énoncé, entraînable plusieurs fois sur un T4 gratuit | retenu au passage aux notebooks |
| 07/12/2026 | Poussée autorisée en continu sur ce dépôt : chaque notebook est poussé dès qu'il est écrit | Colab lit les notebooks depuis GitHub | décidé par Karamo (« oui, pousse toujours ») |

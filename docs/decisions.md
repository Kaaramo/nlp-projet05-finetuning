# Journal des décisions : projet 05

Chaque entrée : date, décision, motif, statut (décidé par Karamo, ou proposé en attente).

| Date | Décision | Motif | Statut |
|------|----------|-------|--------|
| 07/12/2026 | Exécution sur Google Colab GPU, depuis VS Code (extension `google.colab`) | aucun GPU NVIDIA sur le poste ; T4 gratuit suffisant pour FLAN-T5-small | décidé par Karamo |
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

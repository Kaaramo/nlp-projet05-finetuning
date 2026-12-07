# Sprint 1 : socle et environnement

Plan : `docs/superpowers/plans/2026-12-07-sprint-1-socle.md` (révisé : tests retirés, voir en tête du plan)

- [x] Tâche 1 : dépôt local et métadonnées
- [x] Tâche 2 : configuration des expériences
- [x] Tâche 3 : chemins Drive et résultats
- [x] Tâche 4 : environnement, carte de session, préparation Colab
- [x] Tâche 5 : fixtures de test partagées (retirée avec les tests)
- [x] Tâche 6 : cellule d'amorce et notebook 00
- [x] Tâche 7 : dépôt GitHub privé et poussée (créé et poussé le 07/12/2026, PRIVATE)
- [x] Tâche 8 : vérification locale (retirée : projet académique)
- [ ] Tâche 9 : exécution du notebook 00 sur Colab et clôture

## Décisions d'exécution

- Tâche 2 : `config_to_dict` garde le bloc `generation` (trace du run) ; pour relire un `config.yaml` de run avec `load_config`, il faut retirer ce bloc, refusé dans une config d'expérience.
- Tâche 2 : ajout de `.gitattributes` (`eol=lf`) : le dépôt est lu sur Colab (Linux) et le poste convertit en CRLF.
- Tâche 4 : `prepare_session` affiche en plus une ligne `Drive` avec la racine créée.
- Tâche 6 : imports de l'amorce écrits un par ligne ; le notebook 00 est généré à partir de `amorce_cellule.py`.
- 07/12/2026 : tests, ruff, mypy et vérification locale retirés sur décision de Karamo (projet académique). La preuve est l'exécution sur Colab.

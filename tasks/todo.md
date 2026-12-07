# Sprint 1 : socle et environnement

Plan : `docs/superpowers/plans/2026-12-07-sprint-1-socle.md`

- [x] Tâche 1 : dépôt local et métadonnées (écrite, non testée)
- [x] Tâche 2 : configuration des expériences (écrite, non testée)
- [x] Tâche 3 : chemins Drive et résultats (écrite, non testée)
- [x] Tâche 4 : environnement, carte de session, préparation Colab (écrite, non testée)
- [x] Tâche 5 : fixtures de test partagées (écrite, non testée)
- [x] Tâche 6 : cellule d'amorce et notebook 00 (écrite, non testée)
- [ ] Tâche 7 : dépôt GitHub privé (accord requis)
- [ ] Tâche 8 : vérification d'un seul bloc
- [ ] Tâche 9 : exécution sur Colab et clôture

## Décisions d'exécution

(Écarts au plan décidés pendant l'exécution, avec leur motif.)
- Tâche 2 : `config_to_dict` garde le bloc `generation` (trace du run) ; la relecture via `load_config` exige de le retirer, puisque ce bloc est refusé dans une config d'expérience. Coût si faux : un `config.yaml` de run ne se recharge pas tel quel, il faut un `pop`.
- Tâche 2 : ajout de `.gitattributes` (`eol=lf`) : le dépôt est lu sur Colab (Linux) et le poste convertit en CRLF.
- Tâche 4 : la présence d'un GPU est simulée en remplaçant `dialsum.env._gpu` (plutôt que `torch.cuda.is_available`), pour fournir aussi un nom et une mémoire ; un test séparé vérifie la vraie détection sur le poste sans CUDA. `prepare_session` affiche en plus une ligne `Drive` avec la racine créée.
- Tâche 5 : `generate(max_new_tokens=5)` rend au plus 6 identifiants (le jeton de départ du décodeur est compris) ; l'assertion du plan « <= 5 jetons » est lue ainsi.
- Tâche 6 : imports de l'amorce écrits un par ligne (le plan les groupait sur une ligne) pour satisfaire le tri des imports de ruff ; seul E402 reste ignoré pour `notebooks/*`. Le notebook 00 est généré à partir de `amorce_cellule.py`, avec des identifiants de cellule fixes.

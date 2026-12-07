# SPEC : Projet 05, fine-tuning d'un résumeur de dialogues

**Projet :** Projet 05 · Fine-Tuning a Dialogue Summarizer (CS 351 · NLP, BDAI3)
**Version :** 1.0
**Priorité :** Critique (projet noté)
**Responsable spec :** Karamo Sylla
**Responsable implémentation :** Karamo Sylla, avec l'outillage du dépôt
**Date :** 7 décembre 2026
**Source (tient lieu de PRD) :** énoncé officiel, https://anassbelcaid.github.io/nlp-course-2026/projects/05-finetuning-lab/
**Document compagnon :** `docs/specs/USER-STORIES-Projet05-Finetuning.md`

---

## 1. Objectif

Construire un système de résumé de dialogues à partir d'un modèle pré-entraîné de Hugging Face, puis établir par l'expérience, avec des preuves, ce que le fine-tuning apporte réellement : qualité, fidélité au dialogue et coût de calcul. Le projet répond aux cinq questions de l'énoncé (ce que sait déjà le modèle, ce qu'enseignent les données, l'effet du fine-tuning complet et de la quantité de données, l'alternative LoRA, l'évaluation finale) et produit les deux livrables demandés : une implémentation reproductible et un rapport technique court organisé autour de ces cinq questions.

Le résultat attendu n'est pas un score élevé mais un raisonnement expérimental propre : comparaisons équitables, conditions consignées, incertitude chiffrée, exemples réels à l'appui. Une absence d'amélioration bien établie est un résultat acceptable.

**Ce qui existe déjà.** Le couple FLAN-T5 + DialogSum + LoRA est un exercice classique (laboratoire DeepLearning.AI « Generative AI with LLMs », plusieurs checkpoints affinés sur le Hub). Ce projet ne s'en inspire pas : sa valeur tient au protocole (quantités de données emboîtées, plusieurs graines, intervalles de confiance appariés, grille humaine en aveugle, mesures de ressources directes), pas à l'idée.

---

## 2. User Stories (résumé)

| # | En tant que... | Je veux... | Afin de... |
|---|----------------|-----------|-----------|
| US-B01 | Étudiant | démarrer une session Colab prête en une cellule | ne jamais travailler sur un environnement non vérifié |
| US-B02 | Étudiant | profiler DialogSum (longueurs, locuteurs, détail des résumés) | savoir ce que les données enseignent vraiment |
| US-B03 | Étudiant | repérer les résumés de référence douteux | savoir quelle supervision je donne au modèle |
| US-B04 | Étudiant | prouver qu'aucun dialogue de test ne fuit dans l'entraînement | que l'évaluation finale mesure la généralisation |
| US-B05 | Étudiant | voir l'entrée et la cible d'un exemple préparé, et ce que coûte la troncature | rendre ma préparation inspectable |
| US-B06 | Étudiant | mesurer le modèle d'origine dans des conditions figées | avoir un point de référence comparable |
| US-B07 | Étudiant | annoter des résumés réussis et ratés du modèle d'origine | montrer ce qu'il sait faire et ce qu'il rate |
| US-F01 | Étudiant | lancer un fine-tuning complet depuis un fichier de configuration | que chaque expérience soit rejouable |
| US-F02 | Étudiant | suivre les courbes d'entraînement et de validation | savoir quand l'entraînement n'aide plus |
| US-F03 | Étudiant | comparer 10 %, 30 % et 100 % des données à conditions égales | mesurer l'effet de la quantité de données |
| US-F04 | Étudiant | répéter les petites quantités avec deux graines | savoir si l'écart observé tient au hasard |
| US-F05 | Étudiant | lire les mêmes dialogues avant et après fine-tuning | voir les erreurs corrigées et les régressions |
| US-L01 | Étudiant | entraîner un adaptateur LoRA dans les mêmes conditions | comparer à budget réduit |
| US-L02 | Étudiant | mesurer directement temps, mémoire, taille et paramètres | chiffrer le coût de chaque méthode |
| US-L03 | Étudiant | une recommandation fondée sur un tableau qualité / coût | choisir la méthode sous budget limité |
| US-E01 | Étudiant | des scores automatiques avec intervalles de confiance | dire si un écart est solide |
| US-E02 | Étudiant | noter en aveugle les résumés avec une grille fixe | juger fidélité, couverture, attribution et concision |
| US-E03 | Étudiant | confronter scores et jugement humain | montrer où ROUGE se trompe |
| US-E04 | Étudiant | une analyse d'erreurs par type de conversation | savoir où chaque modèle peine |
| US-E05 | Correcteur | reproduire une expérience et générer un résumé depuis le README | vérifier que l'implémentation tient |
| US-E06 | Correcteur | lire un rapport court organisé selon les cinq questions | évaluer le raisonnement expérimental |

Le cahier détaillé est dans `docs/specs/USER-STORIES-Projet05-Finetuning.md`.

---

## 3. Découpage en sprints et notebooks concernés

| Sprint | Contenu | Questions de l'énoncé | Notebook Colab | Dépend de |
|--------|---------|----------------------|----------------|-----------|
| Sprint 1 | Socle et environnement (dépôt, paquet, amorce Colab, Drive) | prérequis | `notebooks/00_verification_colab.ipynb` | aucun |
| Sprint 2 | Données et baseline | Q1, Q2 | `notebooks/01_donnees_et_baseline.ipynb` | Sprint 1 |
| Sprint 3 | Entraînement : fine-tuning complet, quantités de données, LoRA, ressources | Q3, Q4 | `notebooks/02_finetuning_complet.ipynb`, `notebooks/03_lora.ipynb` | Sprint 2 |
| Sprint 4 | Évaluation finale et grille humaine | Q5 | `notebooks/04_evaluation_finale.ipynb` | Sprint 3 |
| Sprint 5 | Rendu : README, reproduction de contrôle, rapport | livrables | aucun nouveau | Sprint 4 |

Le détail de chaque sprint (ce qui est construit, ce que fait Karamo, quand il est terminé) est dans `docs/sprints/ROADMAP.md`.

Chaque sprint suit le cycle : plan d'implémentation, `tasks/todo.md`, écriture du lot, vérification d'un seul bloc (ruff, mypy, pytest en local sur CPU), puis exécution des notebooks sur Colab GPU. Les notebooks sont minces : ils appellent le paquet `dialsum` et affichent les résultats, ils ne contiennent pas de logique.

**Persona principal :** Karamo, étudiant en BDAI3, qui conduit les expériences depuis VS Code sur un noyau Colab. **Persona secondaire :** le correcteur, qui relit le rapport et rejoue le code.

---

## 4. Livrables techniques

| # | Livrable | Fichier(s) | Description |
|---|----------|-----------|-------------|
| 4.1 | Dépôt GitHub privé | `Kaaramo/nlp-projet05-finetuning` (nom proposé) | Code, configs, notebooks, rapport ; cloné dans Colab à chaque session |
| 4.2 | Paquet Python | `src/dialsum/` | Toute la logique : données, prompts, génération, entraînement, métriques, ressources, évaluation humaine |
| 4.3 | Configurations | `configs/*.yaml` | Une config par expérience (baseline, ft-10-s42, ft-10-s43, ft-30-s42, ft-30-s43, ft-100-s42, lora-100-s42) |
| 4.4 | Amorce de session | `notebooks/amorce_cellule.py` (première cellule de chaque notebook) + `src/dialsum/colab.py` | Montage Drive, clone du dépôt, installation, vérification GPU, carte d'environnement |
| 4.5 | Notebooks d'expérience | `notebooks/01` à `04` | Un par sprint, exécutés sur Colab GPU, sorties conservées dans le `.ipynb` |
| 4.6 | Tests | `tests/` | pytest sur CPU avec un T5 miniature, sans réseau autre que le Hub |
| 4.7 | Dépendances figées | `requirements-colab.txt`, `requirements-dev.txt` | Versions relevées sur le noyau Colab au Sprint 1 |
| 4.8 | README de reproduction | `README.md` | Environnement, versions, commandes, chargement du modèle ou de l'adaptateur retenu |
| 4.9 | Journal des décisions | `docs/decisions.md` | Chaque choix d'expérience avec son motif et sa date |
| 4.10 | Résultats exportés | `results/` | Petits fichiers ramenés de Drive pour le rapport : `metrics.json`, `log_history.json`, `predictions.jsonl`, `resources.json`, figures |
| 4.11 | Rapport technique | `report/` | Rapport court en français (hypothèse, voir §17), composé avec le skill `document-premium`, organisé selon Q1 à Q5 |

---

## 5. Comportements attendus

### 5.1 Amorce de session Colab (`notebooks/amorce_cellule.py`)

Toute session commence par la même cellule, identique dans les quatre notebooks. Son texte de référence est `notebooks/amorce_cellule.py` ; un test vérifie que la première cellule de chaque notebook lui est identique. Elle monte Drive, demande le jeton, clone le dépôt (ou fait un `pull` s'il est déjà cloné dans la session), retire le jeton de l'URL distante, installe `requirements-colab.txt` puis le paquet, et appelle `dialsum.colab.prepare_session`, qui vérifie le GPU avant d'écrire quoi que ce soit sur Drive, crée les dossiers et affiche la carte de session.

| Événement | Comportement attendu |
|-----------|---------------------|
| GPU présent | `session_card()` affiche le nom du GPU, sa mémoire, les versions de torch, transformers, datasets, evaluate, peft, accelerate, le commit git cloné |
| Aucun GPU | `session_card()` lève `RuntimeError("Aucun GPU CUDA : recrée le serveur Colab avec un GPU (Select Kernel > Colab > New Colab Server > GPU).")` |
| Drive non monté | `dialsum.paths.drive_root()` lève `RuntimeError("Google Drive n'est pas monté sur /content/drive.")` |
| Jeton refusé | le `git clone` échoue avec son message d'origine, rien n'est écrit |
| Dossier projet sur Drive absent | `drive_root()` crée `MyDrive/nlp-projet05/` et ses sous-dossiers `runs/`, `cache/`, `human_eval/` |

Le jeton n'est jamais affiché, jamais écrit dans un fichier, jamais conservé dans une sortie de cellule.

### 5.2 Profil des données (Q2)

**Source :** jeu DialogSum sur le Hub. Identifiant proposé : `knkarthick/dialogsum` (colonnes attendues `id`, `dialogue`, `summary`, `topic`). La structure réelle (nombre de lignes par partition, nombre de résumés de référence par dialogue de test) est **constatée en machine au Sprint 2** et consignée au journal ; la SPEC ne la suppose pas.

**Statistiques produites** (`dialsum.data.profile(split) -> pd.DataFrame`, une ligne par partition) :

| Statistique | Définition |
|-------------|------------|
| `n_lignes`, `n_dialogues_uniques` | lignes et dialogues distincts après normalisation |
| `tours_moyen`, `tours_p50`, `tours_p95` | nombre de tours de parole (lignes commençant par `#PersonN#:`) |
| `locuteurs_moyen`, distribution 2 / 3 / 4+ | nombre de balises `#PersonN#` distinctes |
| `tokens_dialogue_p50`, `p95`, `max` | longueur en jetons du tokenizer du modèle, prompt compris |
| `pct_tronque_512` | part des entrées qui dépassent 512 jetons |
| `tokens_resume_p50`, `p95` | longueur des résumés de référence |
| `ratio_compression` | jetons du résumé / jetons du dialogue |
| `top_topics` | 10 thèmes les plus fréquents |

Figures : histogrammes des longueurs (dialogue, résumé) et nombre de locuteurs, enregistrées en PNG dans `results/sprint02/`.

**Résumés de référence douteux** (`dialsum.data.flag_references(df) -> pd.DataFrame`) :

| Drapeau | Règle |
|---------|-------|
| `trop_court` | résumé de moins de 8 mots |
| `locuteur_absent` | le résumé cite un `#PersonN#` qui n'apparaît pas dans le dialogue |
| `peu_couvrant` | ratio de compression sous le 1er centile |
| `copie` | plus de 80 % des trigrammes du résumé présents tels quels dans le dialogue |

Les exemples marqués sont comptés, 20 sont relus à la main et classés (utilisable, ambigu, incomplet, faux). La décision (garder ou exclure de l'entraînement) s'écrit au journal avec ses chiffres. Les partitions de validation et de test ne sont jamais filtrées.

### 5.3 Séparation des données et contrôle de fuite

| Rôle | Partition | Usage |
|------|-----------|-------|
| Entraînement | `train` (après décision §5.2) | seule source d'apprentissage ; sous-ensembles 10 % et 30 % tirés dedans |
| Sélection de modèle | `validation` | arrêt précoce, choix du meilleur checkpoint, réglage éventuel |
| Évaluation finale | `test` | touchée une seule fois par modèle retenu, jamais pendant l'entraînement |

**Contrôle de fuite** (`dialsum.data.leakage_report(train, other) -> LeakageReport`) :

1. Doublons exacts : empreinte SHA-1 du dialogue normalisé (minuscules, espaces réduits) ; tout dialogue de validation ou de test présent dans `train` est listé.
2. Quasi-doublons : similarité cosinus TF-IDF sur trigrammes de caractères, plus proche voisin de chaque dialogue de test dans `train` ; seuil d'alerte 0,85 ; les 10 paires les plus proches sont affichées côte à côte.
3. Décision : un quasi-doublon confirmé à la lecture est retiré de `train` (jamais du test). Le nombre retiré s'écrit au journal.

**Sous-ensembles emboîtés** (`dialsum.data.nested_subset(train, fraction, seed)`) : mélange de `train` avec la graine, puis les N premiers ; l'ensemble 10 % d'une graine est contenu dans son ensemble 30 %. Les identifiants retenus sont enregistrés dans `runs/{run_id}/train_ids.json`.

### 5.4 Préparation des exemples

**Prompt unique** pour la baseline et tous les modèles entraînés (`dialsum.prompts.build_input(dialogue)`) :

```
Summarize the following conversation.

{dialogue}

Summary:
```

| Paramètre | Valeur | Motif |
|-----------|--------|-------|
| `max_input_tokens` | 512 | longueur d'entraînement de FLAN-T5 ; la part tronquée est mesurée (§5.2) |
| Troncature | à droite, le prompt d'instruction reste entier | la fin du dialogue est ce qui se perd ; analysée à part au Sprint 4 |
| `max_target_tokens` | 128 | à confirmer contre le p95 mesuré des résumés |
| Étiquettes | `labels` du tokenizer, remplissage à `-100` par `DataCollatorForSeq2Seq` | perte ignorée sur le remplissage |

`dialsum.prompts.show_prepared(example, tokenizer)` affiche, pour un exemple : le texte d'entrée exact, sa longueur en jetons, s'il est tronqué et ce qui est perdu, la cible exacte, et les identifiants décodés. Le notebook 01 l'appelle sur un exemple court et sur un exemple tronqué.

### 5.5 Baseline (Q1)

**Modèle proposé :** `google/flan-t5-small` (77 M de paramètres). Motifs : suggéré par l'énoncé, déjà ajusté sur instructions (la collection FLAN contient des tâches de résumé, ce qui gonfle la baseline et doit être dit), entraînement complet en fp32 tenable sur un T4 pour sept runs. FLAN-T5-base est écarté comme modèle principal : environ trois fois plus de calcul par run, incompatible avec plusieurs graines sur Colab gratuit. Ce choix est **proposé** et s'écrit au journal une fois validé.

**Réglages de génération figés** (`configs/generation.yaml`, communs à tous les modèles et toutes les évaluations) :

| Paramètre | Valeur |
|-----------|--------|
| `num_beams` | 4 |
| `max_new_tokens` | 128 |
| `no_repeat_ngram_size` | 3 |
| `length_penalty` | 1.0 |
| `early_stopping` | true |
| `do_sample` | false |
| `batch_size` | 32 |

**Sortie :** `runs/baseline/predictions.jsonl` (une ligne par dialogue : `id`, `dialogue`, `reference(s)`, `prediction`, `n_tokens_pred`) et `metrics.json` sur validation et test, mesurés avec exactement les mêmes fonctions que les modèles affinés (§5.8).

**Exemples annotés :** 8 dialogues de validation choisis pour couvrir réussite, omission, invention, confusion de locuteurs, décision changée. Chacun est présenté dialogue complet à côté du résumé, avec une étiquette d'erreur et une phrase d'explication, dans `results/sprint02/baseline_annotated.md`.

### 5.6 Fine-tuning complet (Q3)

**Expériences :**

| Run | Données | Graine | Remarque |
|-----|---------|--------|----------|
| `ft-10-s42` | 10 % de train | 42 | |
| `ft-10-s43` | 10 % de train | 43 | autre sous-ensemble, autre ordre |
| `ft-30-s42` | 30 % de train | 42 | contient `ft-10-s42` |
| `ft-30-s43` | 30 % de train | 43 | contient `ft-10-s43` |
| `ft-100-s42` | 100 % de train | 42 | une seule graine (budget), limite dite au rapport |

**Hyperparamètres communs** (`configs/ft-*.yaml`) :

| Paramètre | Valeur | Motif |
|-----------|--------|-------|
| Précision | fp32 | T5 diverge en fp16 et le T4 n'a pas de bf16 natif |
| Optimiseur | AdamW, `learning_rate` 3e-4, `weight_decay` 0.01, warmup 5 % | taux usuel pour T5 en fine-tuning complet |
| `per_device_train_batch_size` | 16 | tient en mémoire sur 15 Go |
| Époques max | 10 (10 %), 6 (30 %), 4 (100 %) | assez de pas pour que chaque run plafonne |
| Évaluation | à chaque époque sur `validation` : perte + ROUGE avec les réglages figés | même protocole pour tous |
| Sélection | `metric_for_best_model="rougeL"`, `load_best_model_at_end=True` | on retient le meilleur checkpoint de validation |
| Arrêt précoce | patience 2 époques sans gain de ROUGE-L | « l'entraînement n'aide plus » est défini |
| `save_total_limit` | 2 | espace Drive |

L'équité est définie ainsi : même modèle, prompt, tokenizer, hyperparamètres, réglages de génération, partition de validation et métrique de sélection ; seule la quantité de données (et la graine) change, et chaque run est entraîné jusqu'à son plateau. Ce choix compare « le meilleur qu'on obtient avec N exemples », pas « N exemples pendant le même nombre de pas » ; il est écrit au rapport.

**Sorties par run :** `config.yaml` résolue, `train_ids.json`, `log_history.json` (perte d'entraînement par pas, perte et ROUGE de validation par époque), `resources.json` (§5.7), meilleur modèle `model/` sur Drive, `predictions.jsonl` sur test.

**Comparaison :** tableau baseline / 10 % / 30 % / 100 % avec moyenne et écart des deux graines quand elles existent, courbes d'apprentissage superposées, et 6 dialogues de test identiques lus avant et après (baseline puis `ft-100-s42`) avec les améliorations et les régressions nommées.

### 5.7 LoRA et ressources (Q4)

**Expérience :** `lora-100-s42`, mêmes données, prompt, réglages de génération, validation, sélection et arrêt précoce que `ft-100-s42`.

| Paramètre LoRA | Valeur |
|----------------|--------|
| `task_type` | `SEQ_2_SEQ_LM` |
| `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | `["q", "v"]` |
| `learning_rate` | 1e-3 (les adaptateurs supportent un taux plus fort) |
| Époques max | 6 |

Le taux d'apprentissage et le nombre d'époques diffèrent du fine-tuning complet : c'est la limite à la comparaison stricte, écrite dans le rapport.

**Mesures directes** (`dialsum.resources`) :

| Mesure | Méthode | Directe ou estimée |
|--------|---------|-------------------|
| Paramètres entraînables et proportion | somme des `numel()` avec `requires_grad` | directe |
| Temps d'entraînement | `time.perf_counter()` autour de `trainer.train()` | directe |
| Mémoire GPU de pointe | `torch.cuda.reset_peak_memory_stats()` puis `max_memory_allocated()` | directe |
| Taille sauvegardée | somme des fichiers de `model/` (complet) ou `adapter/` (LoRA) | directe |
| Débit d'inférence | temps de génération de 200 dialogues de test, réglages figés | directe |
| Coût en calcul Colab | unités affichées par l'extension | estimée, relevée à la main |

Tableau final : une ligne par méthode (baseline, FT 100 %, LoRA 100 %) avec ROUGE-1/2/L sur test, intervalle de confiance, paramètres entraînables (nombre et %), temps, mémoire de pointe, taille, débit, GPU utilisé.

### 5.8 Évaluation finale (Q5)

**Systèmes évalués :** baseline, meilleur run 10 %, `ft-100-s42`, `lora-100-s42`.

**Mesures automatiques** (`dialsum.metrics`) :

| Mesure | Outil | Ce qu'elle capte | Ce qu'elle rate |
|--------|-------|------------------|-----------------|
| ROUGE-1, 2, L, Lsum | `evaluate.load("rouge")`, `use_stemmer=True`, multi-références si le test en contient plusieurs | recouvrement lexical avec la référence | paraphrases justes, inventions qui reprennent les mots du dialogue |
| BERTScore F1 | `evaluate.load("bertscore")`, `lang="en"` | proximité sémantique | inversion de locuteur, négation, chiffre faux |
| Longueur moyenne | jetons générés | concision | justesse |

**Incertitude :** bootstrap apparié sur les dialogues de test (1 000 rééchantillonnages, graine 0) pour chaque paire de systèmes ; on rapporte l'écart de ROUGE-L, son intervalle à 95 % et la part des rééchantillonnages où l'ordre s'inverse.

**Grille humaine** (`dialsum.human_eval`) : 30 dialogues de test tirés au hasard (graine 7), stratifiés par nombre de locuteurs et longueur. Pour chacun, les 4 résumés sont mélangés et anonymisés (`A`, `B`, `C`, `D`), la correspondance est rangée à part dans `human_eval/key.json` et n'est lue qu'après la notation.

| Critère | 1 | 2 | 3 |
|---------|---|---|---|
| Fidélité | contient une information fausse ou inventée | une imprécision mineure | rien de faux |
| Couverture | l'issue principale manque | issue présente, un élément important manque | issue et éléments importants présents |
| Attribution | un locuteur est confondu ou une action mal attribuée | attribution floue | chacun fait et dit ce qu'il a fait et dit |
| Concision | redondant ou hors sujet | un peu long | direct |

Fiche de notation : `human_eval/sheet.csv` (colonnes `item_id, dialogue, label, summary, fidelite, couverture, attribution, concision, note_libre`). Le notateur est l'étudiant seul : limite écrite au rapport.

**Confrontation :** corrélation de Spearman entre ROUGE-L par résumé et chaque critère humain ; 4 exemples où ROUGE et la grille s'opposent, montrés en entier.

**Analyse d'erreurs :** taux d'erreur par critère et par système, ventilés par nombre de locuteurs (2 / 3+), longueur du dialogue (tercile) et troncature (oui / non).

### 5.9 Rapport (livrable)

Rapport court en français (hypothèse §17), organisé en cinq parties qui reprennent Q1 à Q5, plus une conclusion : modèle retenu, motif, preuves qui manqueraient pour renforcer la conclusion. Contenu imposé par l'énoncé : profil des données, comparaisons, courbes, mesures de ressources, sorties annotées. Rédaction au « je », passage par le skill `humanizer`, composition avec `document-premium`, quinze pages environ. Le rapport ne parle ni de l'outillage ni de la fabrication.

---

## 6. Modules du paquet `dialsum`

| # | Module | Fichier | Responsabilité |
|---|--------|---------|----------------|
| 1 | Configuration | `src/dialsum/config.py` | dataclasses `ExperimentConfig`, `GenerationConfig`, `LoraSettings` ; lecture YAML ; validation |
| 2 | Chemins | `src/dialsum/paths.py` | racine Drive, dossiers de runs, export vers `results/` |
| 3 | Environnement | `src/dialsum/env.py` | `session_card()`, graines, carte d'environnement d'un run |
| 3 bis | Session Colab | `src/dialsum/colab.py` | `prepare_session()` appelée par la cellule d'amorce |
| 4 | Données | `src/dialsum/data.py` | chargement, normalisation, profil, drapeaux, fuite, sous-ensembles, tokenisation |
| 5 | Prompts | `src/dialsum/prompts.py` | `build_input`, `show_prepared` |
| 6 | Génération | `src/dialsum/generate.py` | génération par lots avec réglages figés, écriture `predictions.jsonl` |
| 7 | Entraînement | `src/dialsum/train.py` | `run_experiment(config)` pour `full` et `lora`, arrêt précoce, sorties de run |
| 8 | Métriques | `src/dialsum/metrics.py` | ROUGE, BERTScore, bootstrap apparié |
| 9 | Ressources | `src/dialsum/resources.py` | paramètres, temps, mémoire, taille, débit |
| 10 | Évaluation humaine | `src/dialsum/human_eval.py` | tirage stratifié, fiche anonymisée, levée de l'anonymat, agrégats |
| 11 | Figures | `src/dialsum/plots.py` | histogrammes, courbes d'apprentissage, barres avec intervalles |

---

## 7. Stockage et circulation des fichiers

Décidé le 7 décembre 2026 : dépôt GitHub privé + dossier Google Drive.

| Quoi | Où | Comment ça circule |
|------|----|--------------------|
| Code, configs, notebooks, tests, rapport | dépôt GitHub privé | édité en local, commité en local ; chaque poussée sur demande écrite de Karamo ; cloné en lecture dans Colab |
| Modèles, checkpoints, adaptateurs | `MyDrive/nlp-projet05/runs/{run_id}/` | écrits par Colab, jamais commités |
| Métriques, historiques, prédictions, ressources | `MyDrive/nlp-projet05/runs/{run_id}/` | copiés vers `results/` du dépôt local en fin de sprint (téléchargement Drive, avec l'accord de Karamo) |
| Fiche de notation humaine | `MyDrive/nlp-projet05/human_eval/` | remplie par Karamo, copiée vers `results/sprint04/` |
| Cache Hugging Face | `MyDrive/nlp-projet05/cache/` | évite de retélécharger le jeu et le modèle |

Rien n'est créé sur GitHub ni sur Drive sans que le compte et l'action aient été annoncés à Karamo et acceptés.

---

## 8. Contrats de données

```python
# src/dialsum/config.py
from dataclasses import dataclass, field
from typing import Literal

@dataclass(frozen=True)
class GenerationConfig:
    num_beams: int = 4
    max_new_tokens: int = 128
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.0
    early_stopping: bool = True
    batch_size: int = 32

@dataclass(frozen=True)
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q", "v")

@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str                                   # ex. "ft-30-s43"
    method: Literal["baseline", "full", "lora"]
    model_name: str = "google/flan-t5-small"
    dataset_name: str = "knkarthick/dialogsum"
    train_fraction: float = 1.0                    # 0 < f <= 1
    seed: int = 42
    max_input_tokens: int = 512
    max_target_tokens: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    train_batch_size: int = 16
    max_epochs: int = 4
    early_stopping_patience: int = 2
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    lora: LoraSettings | None = None               # obligatoire si method == "lora"

def load_config(path: str) -> ExperimentConfig: ...
# Lève ValueError si : train_fraction hors ]0, 1] ; method == "lora" sans bloc lora ;
# method != "lora" avec bloc lora ; run_id vide ou avec caractères hors [a-z0-9-].
```

Format d'une ligne de `predictions.jsonl` :

```json
{"id": "test_12_1", "dialogue": "...", "references": ["..."], "prediction": "...", "n_tokens_pred": 31, "truncated_input": false}
```

---

## 9. Interfaces principales

```python
# src/dialsum/train.py
def run_experiment(config: ExperimentConfig) -> RunResult:
    # 1. Fixer les graines (env.seed_everything)
    # 2. Charger train/validation/test (data.load_splits), appliquer la décision de filtrage du journal
    # 3. Tirer le sous-ensemble emboîté (data.nested_subset), écrire train_ids.json
    # 4. Tokeniser avec prompts.build_input et les longueurs max
    # 5. Charger le modèle ; si lora : get_peft_model(LoraConfig(...))
    # 6. Compter les paramètres entraînables (resources.count_parameters)
    # 7. Seq2SeqTrainer : eval_strategy="epoch", save_strategy="epoch",
    #    predict_with_generate=True, metric_for_best_model="rougeL",
    #    load_best_model_at_end=True, EarlyStoppingCallback(patience)
    # 8. Mesurer temps et mémoire de pointe autour de trainer.train()
    # 9. Sauver le meilleur modèle (complet) ou l'adaptateur (lora) sur Drive, mesurer la taille
    # 10. Générer sur test avec GenerationConfig, écrire predictions.jsonl et metrics.json
    # 11. Écrire log_history.json, resources.json, config.yaml, run_card.json
    # 12. Retourner RunResult(run_id, metrics, resources, paths)

# src/dialsum/metrics.py
def rouge_scores(predictions: list[str], references: list[list[str]]) -> dict[str, float]: ...
def bertscore_f1(predictions: list[str], references: list[list[str]]) -> float: ...
def paired_bootstrap(scores_a: list[float], scores_b: list[float],
                     n_resamples: int = 1000, seed: int = 0) -> BootstrapResult: ...
# BootstrapResult : diff_moyenne, ic95_bas, ic95_haut, part_inversions

# src/dialsum/data.py
def leakage_report(train: Dataset, other: Dataset, threshold: float = 0.85) -> LeakageReport: ...
def nested_subset(train: Dataset, fraction: float, seed: int) -> Dataset: ...
```

Chaque run écrit `run_card.json` : commit git, versions des bibliothèques, GPU, date, durée, configuration résolue.

---

## 10. Sécurité et hygiène

| Aspect | Mesure | Implémentation |
|--------|--------|----------------|
| Jeton GitHub | jeton à grain fin, lecture seule sur ce seul dépôt, saisi par Karamo | `getpass`, supprimé après le clone, jamais dans une sortie |
| Jeton Hugging Face | non requis (modèle et jeu publics) | aucun |
| Fichiers lourds | jamais commités | `.gitignore` : `runs/`, `*.safetensors`, `*.bin`, `cache/`, `.venv/` |
| Données | jamais commitées | rechargées depuis le Hub, cache sur Drive |
| Anonymat de la grille | clé séparée de la fiche | `key.json` lu après notation seulement |
| Messages de commit | aucune mention d'assistant | contrôle `grep -icE 'co-authored|claude|assistant|generated with'` à 0 avant chaque commit |

---

## 11. Stack imposée

| Technologie | Usage |
|-------------|-------|
| Python 3.12 (Colab) | langage |
| PyTorch (version Colab) | calcul GPU |
| transformers | `AutoModelForSeq2SeqLM`, `Seq2SeqTrainer`, `DataCollatorForSeq2Seq` |
| datasets | DialogSum |
| evaluate + rouge_score + bert_score | métriques |
| peft | LoRA |
| accelerate | requis par le Trainer |
| pandas, matplotlib, scikit-learn, pyyaml | profil, figures, TF-IDF, configs |
| pytest, ruff, mypy | vérification locale |
| Google Colab dans VS Code (extension `google.colab`), GPU T4 | exécution |

---

## 12. Arborescence

```
.
├── README.md
├── requirements-colab.txt
├── requirements-dev.txt
├── pyproject.toml                 ← config ruff, mypy, pytest ; paquet dialsum
├── configs/
│   ├── generation.yaml
│   ├── baseline.yaml
│   ├── ft-10-s42.yaml  ft-10-s43.yaml  ft-30-s42.yaml  ft-30-s43.yaml  ft-100-s42.yaml
│   └── lora-100-s42.yaml
├── src/dialsum/
│   ├── __init__.py  config.py  paths.py  env.py  colab.py  data.py  prompts.py
│   ├── generate.py  train.py  metrics.py  resources.py  human_eval.py  plots.py
├── notebooks/
│   ├── 00_verification_colab.ipynb
│   ├── amorce_cellule.py
│   ├── 01_donnees_et_baseline.ipynb
│   ├── 02_finetuning_complet.ipynb
│   ├── 03_lora.ipynb
│   └── 04_evaluation_finale.ipynb
├── tests/
│   ├── conftest.py                ← T5 miniature, jeu synthétique de 12 dialogues
│   ├── test_config.py  test_data.py  test_prompts.py  test_metrics.py
│   ├── test_resources.py  test_human_eval.py  test_train_smoke.py
├── results/sprint02/ … sprint04/
├── report/
├── docs/
│   ├── specs/SPEC-Projet05-Finetuning.md  USER-STORIES-Projet05-Finetuning.md
│   ├── superpowers/plans/
│   └── decisions.md
└── tasks/todo.md  lessons.md
```

---

## 13. Critères d'acceptation

### 13.1 Sprint 1 : socle et environnement

- [ ] Le dépôt privé existe, son premier historique ne contient aucune mention d'assistant
- [ ] La cellule d'amorce monte Drive, clone, installe et affiche la carte de session sur un T4 ; elle échoue avec le message prévu sans GPU
- [ ] `MyDrive/nlp-projet05/` existe avec `runs/`, `cache/`, `human_eval/`
- [ ] `requirements-colab.txt` fige les versions relevées sur le noyau
- [ ] `load_config` lit `baseline.yaml` et refuse chaque configuration incohérente de la SPEC §8

### 13.2 Sprint 2 : données et baseline

- [ ] La structure réelle de DialogSum (lignes, références par dialogue de test) est constatée et écrite au journal
- [ ] Le profil des trois partitions et ses figures existent dans `results/sprint02/`
- [ ] Les drapeaux de références sont comptés, 20 exemples relus et classés, la décision est au journal
- [ ] Le rapport de fuite liste doublons exacts et quasi-doublons au-dessus de 0,85, avec les 10 paires les plus proches affichées
- [ ] Un exemple court et un exemple tronqué sont affichés par `show_prepared`
- [ ] La baseline a ses prédictions et métriques sur validation et test, avec les réglages de `generation.yaml`
- [ ] 8 exemples annotés de la baseline couvrent au moins réussite, omission, invention et confusion de locuteurs

### 13.3 Sprint 3 : entraînement, fine-tuning complet

- [ ] Les cinq runs `ft-*` ont chacun `config.yaml`, `train_ids.json`, `log_history.json`, `resources.json`, `predictions.jsonl`, `metrics.json`, `run_card.json`
- [ ] Les identifiants du sous-ensemble 10 % d'une graine sont inclus dans ceux du 30 % de la même graine (vérifié par test et par le notebook)
- [ ] Les courbes perte d'entraînement, perte et ROUGE-L de validation sont tracées pour chaque run
- [ ] Chaque run s'est arrêté par plateau ou a atteint son maximum ; le cas est indiqué
- [ ] Le tableau baseline / 10 % / 30 % / 100 % donne moyenne et écart des deux graines
- [ ] 6 dialogues de test identiques sont présentés avant / après avec améliorations et régressions nommées

### 13.4 Sprint 3 : entraînement, LoRA et ressources

- [ ] `lora-100-s42` a les mêmes sorties qu'un run complet, avec `adapter/` au lieu de `model/`
- [ ] Le nombre et la proportion de paramètres entraînables sont mesurés pour les deux méthodes
- [ ] Temps, mémoire de pointe, taille et débit sont mesurés directement ; ce qui est estimé est marqué comme tel
- [ ] Les différences de réglages entre FT et LoRA sont listées avec leur effet sur la comparaison
- [ ] Une recommandation sous budget limité est écrite avec ses preuves

### 13.5 Sprint 4 : évaluation finale

- [ ] ROUGE-1/2/L/Lsum, BERTScore et longueur sont calculés pour les quatre systèmes sur tout le test
- [ ] Le bootstrap apparié donne écart, intervalle à 95 % et part d'inversions pour chaque paire
- [ ] La fiche humaine de 30 × 4 résumés anonymisés est notée, la clé n'est appliquée qu'ensuite
- [ ] Les corrélations de Spearman et 4 désaccords ROUGE / grille sont présentés en entier
- [ ] L'analyse d'erreurs est ventilée par locuteurs, longueur et troncature
- [ ] Le modèle retenu et son motif sont écrits au journal

### 13.6 Sprint 5 : rendu

- [ ] Le README permet de rejouer n'importe quelle expérience et de générer un résumé avec le modèle retenu, chargement de l'adaptateur compris
- [ ] `ft-10-s42` rejoué depuis une session neuve en suivant le README donne des métriques proches du run d'origine ; l'écart est écrit
- [ ] Le rapport suit Q1 à Q5, dit quel modèle est retenu, pourquoi, et ce qui manque comme preuve
- [ ] Le dépôt final ne contient ni mention d'assistant, ni jeton, ni fichier lourd

### 13.7 Qualité technique (tous sprints)

- [ ] `ruff check .` : 0 erreur
- [ ] `mypy src` : 0 erreur
- [ ] `pytest` : tous les tests passent en local sur CPU
- [ ] Aucune logique dans les notebooks au-delà de l'appel aux fonctions et de l'affichage
- [ ] Aucune valeur d'expérience en dur hors de `configs/`
- [ ] Toutes les expériences sont rejouables à partir de leur `config.yaml` et du commit de leur `run_card.json`

---

## 14. Hors scope

| Élément | Raison |
|---------|--------|
| Autres familles de modèles (BART, Pegasus, LLM décodeurs) | l'énoncé demande une comparaison de méthodes d'adaptation, pas de modèles |
| FLAN-T5-base ou plus grand en fine-tuning | budget de calcul Colab gratuit ; évoqué en perspective |
| QLoRA, quantification | le T4 tient le modèle en fp32 ; hors questions |
| Recherche d'hyperparamètres étendue | une seule configuration justifiée par méthode ; dit au rapport |
| Plusieurs annotateurs humains | projet individuel ; limite écrite |
| Démo web ou API | non demandée |
| Poussée sur le Hub Hugging Face | non nécessaire ; Drive suffit |

---

## 15. Dépendances

```bash
# Colab (figées au Sprint 1 dans requirements-colab.txt)
pip install transformers datasets evaluate peft accelerate rouge_score bert_score pyyaml scikit-learn

# Local, vérification sur CPU (.venv)
pip install -e ".[dev]"   # torch CPU, transformers, datasets, evaluate, peft, rouge_score, pytest, ruff, mypy
```

---

## 16. Références

- **Énoncé** : https://anassbelcaid.github.io/nlp-course-2026/projects/05-finetuning-lab/ (Q1 à Q5, livrables)
- **Guide Hugging Face de résumé** : `Seq2SeqTrainer`, `DataCollatorForSeq2Seq`, `text_target`
- **PEFT** : `LoraConfig`, `get_peft_model`, `PeftModel.from_pretrained`
- **Hu et al., LoRA** (2021) : principe de l'adaptation de rang faible
- **Extension Colab pour VS Code** : guide utilisateur, https://github.com/googlecolab/colab-vscode/wiki/User-Guide
- **User Stories** : `docs/specs/USER-STORIES-Projet05-Finetuning.md`

---

## 17. Hypothèses ouvertes

| Hypothèse | Quand elle se tranche |
|-----------|----------------------|
| Identifiant du jeu `knkarthick/dialogsum` et sa structure | constatée en machine au début du Sprint 2 |
| Modèle `google/flan-t5-small` | validation de Karamo avant le plan du Sprint 1 |
| Rapport rédigé en français | confirmation de Karamo avant le Sprint 5 |
| Nom du dépôt `nlp-projet05-finetuning` | confirmation de Karamo à sa création |
| Durées de run compatibles avec les sessions Colab gratuites | mesurée sur `ft-10-s42` ; si un run dépasse une session, reprise depuis le dernier checkpoint Drive (`resume_from_checkpoint`) |

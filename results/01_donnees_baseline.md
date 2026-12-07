# Notebook 1 : résultats (Colab, GPU T4, 07/12/2026)

Relevés sur les sorties du notebook `notebooks/01_donnees_et_baseline.ipynb`. Fichiers complets sur Drive : `MyDrive/nlp-projet05/01_donnees_baseline/` (profil.csv, profil_train.png, train_ids_nettoyes.json, baseline_metrics.json, baseline_predictions_test.jsonl).

## Jeu de données (knkarthick/dialogsum)

| Partition | Lignes | Dialogues distincts | Remarque |
|-----------|--------|---------------------|----------|
| train | 12 460 | 12 458 | 2 doublons internes |
| validation | 500 | 500 | 1 référence par dialogue |
| test | 1 500 | 500 | 3 références par dialogue (`test_k_1..3`) |
| holdout | 100 | 100 | aucun résumé : inutilisable |

## Profil

| | dialogues | tours (médiane) | 2 locuteurs % | 3+ locuteurs % | entrée p50 | p95 | max | tronqués à 512 % | résumé p50 | p95 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 12 458 | 9 | 99,0 | 1,0 | 211 | 425 | 1 578 | 2,09 | 38 | 73 | 277 |
| validation | 500 | 9 | 99,0 | 1,0 | 207 | 410 | 796 | 1,60 | 35 | 70 | 113 |
| test | 500 | 9 | 99,2 | 0,8 | 221 | 429 | 1 466 | 2,60 | 30 | 57 | 117 |

Thèmes les plus fréquents (train) : shopping 174, job interview 161, daily casual talk 125, phone call 89.

## Références douteuses

| Signal | train | validation | test |
|--------|-------|------------|------|
| trop court (< 8 mots) | 142 | 9 | 46 |
| locuteur absent | 0 | 0 | 0 |
| peu couvrant (1er centile) | 125 | 5 | 15 |
| copie (> 80 % de trigrammes) | 0 | 0 | 1 |

Relecture de 8 cas marqués : courts mais justes (« #Person2# requests #Person1# to enlarge the picture. »). Gardés. Un dialogue du train contient un passage répété (train_6485) : bruit de collecte.

## Fuite entre partitions

- Doublons exacts train / validation : 33 ; train / test : 1.
- Quasi-doublons (TF-IDF trigrammes à 5-grammes de caractères, cosinus >= 0,85) : validation 108, test 7. Les 10 paires les plus proches sont la même conversation à la casse ou aux espaces près.
- Décision : 114 dialogues retirés du train (jamais de la validation ni du test). Train nettoyé : 12 346.

## Préparation

- Prompt : « Summarize the following conversation.\n\n{dialogue}\n\nSummary: », entrée tronquée à 512 jetons, cible à 128.
- Exemple court : 150 jetons, non tronqué, cible 24 jetons.
- Exemple le plus long : 1 578 jetons, tronqué à 512 ; les deux tiers du dialogue sont perdus, dont la décision finale ; sa cible est elle-même coupée à 128 jetons.

## Baseline (google/flan-t5-small, sans entraînement)

Génération : beams 4, max_new_tokens 128, no_repeat_ngram_size 3, length_penalty 1.0. Validation en 28 s, test en 22 s sur T4.

| | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---|---|---|---|
| validation (1 réf.) | 14,97 | 4,97 | 13,48 | n.r. |
| test (3 réf.) | 20,06 | 6,75 | 18,04 | 18,03 |

Constat : le modèle ne résume pas, il recopie ou reformule une réplique, souvent à la première personne, sans les balises #PersonN#.

| Exemple | ROUGE-L | Référence | Baseline | Erreur |
|---------|---------|-----------|----------|--------|
| dev_82 | 63,6 | #Person1# wants to find a job at the computer center. | I'd like to apply for a job at the computer center. | réplique recopiée, locuteur perdu |
| dev_322 | 66,7 | #Person1# urges #Person2# to get on the bus. | Get on the bus. | réplique recopiée |
| dev_0 | 0,0 | #Person2# has trouble breathing… pulmonary specialist. | How are you doing today? | omission totale |
| dev_485 | 0,0 | #Person1# assists Mr. Bradley to fill out a form to check-in… | Thank you, sir. | omission totale |
| dev_473 | 18,5 | #Person2# enjoys #Person2#'s weekend at the highland hotel… | By the way, did you enjoy your weekend at the hotel? | question recopiée |
| dev_132 | 4,7 | #Person1# interviews Peter Wilson… Green Peace… | Peter, thank you for your time. | omission |
| dev_472 | 11,1 | Mary and #Person1# recall the first time they met. | M: What did you do when you met Mary? | invention de locuteur (« M: ») |
| dev_46 | 6,5 | Lucy's dog Rusty was lost. Glenn… helps Lucy find Rusty… | Lucy, I'm sorry to hear that. | omission de l'issue |

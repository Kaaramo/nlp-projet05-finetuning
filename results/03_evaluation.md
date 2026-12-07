# Notebook 3 : résultats (Colab, GPU T4, 07/12/2026)

Relevés sur `MyDrive/nlp-projet05/03_evaluation/` (scores_automatiques.csv, bootstrap.csv, resume_eval.json). Test : 500 dialogues, 3 références ; pour chaque résumé, ROUGE et BERTScore gardent la meilleure des trois références. Le meilleur run à 10 % sur la validation est ft-10-s42 (val ROUGE-L 32,16 contre 32,06).

## Scores automatiques

| Système | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Mots par résumé |
|---|---|---|---|---|---|
| Baseline | 20,09 | 6,76 | 18,02 | 86,82 | 7,1 |
| FT 10 % (ft-10-s42) | 45,07 | 20,37 | 36,95 | 90,77 | 24,4 |
| FT 100 % | 46,65 | 22,73 | 38,99 | 91,15 | 24,2 |
| LoRA 100 % | 45,66 | 21,32 | 37,67 | 90,88 | 23,8 |

Longueur moyenne des références : 18,8 mots. Les modèles affinés écrivent des résumés plus longs que les références (environ 24 mots), la baseline beaucoup plus courts (7 mots).

Écart avec le notebook 2 (FT 100 % : ROUGE-L 39,07) : `evaluate` agrège les références autrement que le maximum par résumé de `rouge_score` utilisé ici ; l'ordre des systèmes est le même.

BERTScore (roberta-large, valeurs non recalibrées) varie peu : 86,8 pour une baseline qui recopie une réplique, 91,2 pour le meilleur modèle. Il rapproche des textes du même domaine même quand le sens diffère.

## Bootstrap apparié sur le ROUGE-L par dialogue (1 000 tirages, graine 0)

| Comparaison | Écart | IC 95 % | Tirages où l'ordre s'inverse |
|---|---|---|---|
| FT 100 % - baseline | +20,97 | [19,47 ; 22,42] | 0 % |
| FT 10 % - baseline | +18,92 | [17,43 ; 20,30] | 0 % |
| FT 100 % - FT 10 % | +2,05 | [1,08 ; 3,05] | 0 % |
| FT 100 % - LoRA 100 % | +1,32 | [0,38 ; 2,33] | 0,1 % |
| LoRA 100 % - baseline | +19,65 | [18,23 ; 21,06] | 0 % |

Le bootstrap mesure l'incertitude due au choix des 500 dialogues de test, pas celle due à l'entraînement : l'autre graine à 10 % (ft-10-s43) obtient 38,40 au notebook 2, plus près de FT 100 %.

## ROUGE-L moyen par type de conversation

| Groupe | Effectif | Baseline | FT 10 % | FT 100 % | LoRA 100 % |
|---|---|---|---|---|---|
| 2 locuteurs | 496 | 18,1 | 37,0 | 39,0 | 37,7 |
| 3 locuteurs | 4 | 7,7 | 33,8 | 38,8 | 37,0 |
| Dialogues courts (tiers) | 168 | 19,9 | 40,6 | 42,6 | 41,2 |
| Dialogues moyens | 166 | 18,1 | 37,3 | 39,3 | 38,2 |
| Dialogues longs | 166 | 16,1 | 32,9 | 35,1 | 33,6 |
| Non tronqués | 487 | 18,3 | 37,2 | 39,2 | 37,8 |
| Tronqués (> 512 jetons) | 13 | 9,5 | 26,7 | 32,4 | 33,2 |

Tous les modèles perdent environ 7 points du tiers le plus court au tiers le plus long. Les groupes 3 locuteurs (4 dialogues) et tronqués (13) sont trop petits pour conclure.

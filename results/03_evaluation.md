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

## Notation à l'aveugle (20 dialogues de test, 4 résumés chacun)

Tirage : graine 7, les 4 dialogues à 3 locuteurs et 2 dialogues tronqués forcés, le reste au hasard. Résumés mélangés et nommés A à D, clé lue après la notation. **Annotateur unique et automatique** (un modèle de langue, à la demande de l'auteur), pas un humain : ces notes donnent une tendance, pas une mesure humaine. Grille du notebook 3, de 1 à 3 ; conventions dans `docs/decisions.md`. Notes : `results/notation_notes.json` ; tableau complet : `results/notation_resultats.csv`.

| Système | Fidélité | Couverture | Attribution | Concision | ROUGE-L moyen sur ces 20 |
|---|---|---|---|---|---|
| Baseline | 1,75 | 1,10 | 1,95 | 2,50 | 16,6 |
| FT 10 % (ft-10-s42) | 1,45 | 1,65 | 1,55 | 2,35 | 33,5 |
| FT 100 % | 1,50 | 2,00 | 1,75 | 2,25 | 37,6 |
| LoRA 100 % | 1,50 | 1,90 | 1,85 | 2,35 | 35,7 |

Part des notes à 1 (erreur nette), en % :

| Système | Fidélité | Couverture | Attribution | Concision |
|---|---|---|---|---|
| Baseline | 35 | 90 | 5 | 25 |
| FT 10 % | 55 | 45 | 60 | 10 |
| FT 100 % | 70 | 15 | 50 | 15 |
| LoRA 100 % | 60 | 20 | 40 | 15 |

Résumés sans erreur nette (fidélité et attribution ≥ 2) et qui couvrent l'issue (couverture ≥ 2), sur 20 : baseline 1, FT 10 % 4, FT 100 % 5, LoRA 100 % 7. La baseline commet rarement d'erreur (13 résumés sur 20 sans erreur nette) parce qu'elle ne résume pas : elle recopie une réplique.

Corrélation de Spearman entre ROUGE-L et chaque critère, sur les 80 résumés : couverture +0,62 (p < 0,001) ; fidélité +0,03 (p = 0,79) ; attribution +0,10 (p = 0,40) ; concision +0,12 (p = 0,29). Sur les 60 résumés des modèles affinés seuls : fidélité +0,35, couverture +0,43, attribution +0,31, concision +0,34 (p < 0,02 pour les quatre).

Désaccords : sur les 20 résumés du quart supérieur en ROUGE-L (≥ 37,3), 12 ont une note de 1 en fidélité ou en attribution. Aucun résumé du quart inférieur n'obtient 3 partout. Exemples affichés par le notebook :
- D01, FT 10 %, ROUGE-L 42,5 : « #Por1# thinks she's pregnant because she was away the first week of February », c'est l'homme qui était absent ; l'issue (l'enfant n'est pas de lui) manque.
- D03, LoRA, 39,0 : « #Person2# orders a French Garden Restaurant and drinks bottled water, juice, and Coke », il commande une bouteille d'eau, un sandwich et une soupe.
- D04, FT 10 % (41,5) et FT 100 % (39,2) : « Mark calls Mark » et « Mark calls Jill… didn't come to David's birthday party », c'est Jill qui appelle et Mark était à la fête.
- D09, FT 100 %, 51,9 (le meilleur score du tirage) : il fait dire à #Person1# que l'anglais de #Person2# suffit, et affirme qu'il ne sait pas lire ni écrire l'anglais.

Lecture : ROUGE-L suit la couverture (les mots de l'issue sont là) mais ne voit ni les faits inventés ni les rôles inversés, qui sont l'erreur principale des modèles affinés. LoRA a le moins d'erreurs d'attribution dans ce tirage ; l'écart avec FT 100 % (8 résumés contre 10 à 1 en attribution) porte sur 20 dialogues et un seul annotateur, il ne suffit pas pour conclure.

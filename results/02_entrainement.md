# Notebook 2 : résultats (Colab, GPU T4, 07/12/2026)

Relevés sur les sorties de `notebooks/02_finetuning_et_lora.ipynb`. Fichiers complets sur Drive : `MyDrive/nlp-projet05/02_entrainement/` (un `.json` et un `_test_pred.json` par run, modèles et adaptateur).

Réglages communs : google/flan-t5-small, fp32, AdamW, batch 16, warmup 5 %, weight decay 0.01, entrée 512 / cible 128 jetons, évaluation de validation à chaque époque en génération gloutonne, meilleur checkpoint (ROUGE-L de validation) rechargé, puis génération finale beams 4 (réglages de la baseline). Test : 500 dialogues, 3 références.

| Run | Exemples | Époques | lr | Durée | Pic mémoire | Meilleure époque | Val ROUGE-L | Test ROUGE-1 | Test ROUGE-2 | Test ROUGE-L |
|-----|----------|---------|----|-------|-------------|------------------|-------------|--------------|--------------|--------------|
| baseline | 0 | - | - | - | - | - | 13,48 | 20,06 | 6,75 | 18,04 |
| ft-10-s42 | 1 235 | 8 | 3e-4 | 11,2 min | 6,73 Go | 4 | 32,16 | 45,09 | 20,36 | 36,98 |
| ft-10-s43 | 1 235 | 8 | 3e-4 | 11,1 min | 6,73 Go | 8 | 32,03 | 46,09 | 21,53 | 38,40 |
| ft-30-s42 | 3 704 | 5 | 3e-4 | 15,2 min | 6,73 Go | 3 | n.r. | 47,25 | 22,36 | 39,22 |
| ft-30-s43 | 3 704 | 5 | 3e-4 | 17,7 min | 6,74 Go | 2 | 33,64 | 46,18 | 21,98 | 38,83 |
| ft-100-s42 | 12 346 | 3 | 3e-4 | 26,1 min | 6,73 Go | 2 | 33,83 | 46,64 | 22,69 | 39,07 |

ROUGE-L de validation (glouton) par époque :
- ft-10-s42 : 32,98 ; 32,87 ; 33,98 ; 34,70 ; 34,43 ; 34,50 ; 34,09 ; 34,58 (plateau dès l'époque 4)
- ft-10-s43 : 33,03 ; 34,35 ; 34,12 ; 34,83 ; 34,84 ; 34,98 ; 34,94 ; 35,03 (encore en légère hausse à la fin)
- ft-30-s42 : 34,94 ; 34,84 ; 36,20 ; 35,64 ; 36,09 (meilleur à l'époque 3)

Modèle complet sauvegardé : 293,6 Mo ; 100 % des paramètres entraînés.

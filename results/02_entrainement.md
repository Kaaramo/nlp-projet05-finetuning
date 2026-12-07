# Notebook 2 : résultats (Colab, GPU T4, 07/12/2026)

Relevés sur les sorties de `notebooks/02_finetuning_et_lora.ipynb`. Fichiers complets sur Drive : `MyDrive/nlp-projet05/02_entrainement/` (un `.json` et un `_test_pred.json` par run, modèles et adaptateur).

Réglages communs : google/flan-t5-small, fp32, AdamW, batch 16, warmup 5 %, weight decay 0.01, entrée 512 / cible 128 jetons, évaluation de validation à chaque époque en génération gloutonne, meilleur checkpoint (ROUGE-L de validation) rechargé, puis génération finale beams 4 (réglages de la baseline). Test : 500 dialogues, 3 références.

| Run | Exemples | Époques | lr | Durée | Pic mémoire | Taille | Paramètres entraînés | Meilleure époque | Val R-L | Test R-1 | Test R-2 | Test R-L |
|-----|----------|---------|----|-------|-------------|--------|----------------------|------------------|---------|----------|----------|----------|
| baseline | 0 | - | - | - | - | - | - | - | 13,48 | 20,06 | 6,75 | 18,04 |
| ft-10-s42 | 1 235 | 8 | 3e-4 | 11,2 min | 6,73 Go | 293,6 Mo | 76 961 152 (100 %) | 4 | 32,16 | 45,09 | 20,36 | 36,98 |
| ft-10-s43 | 1 235 | 8 | 3e-4 | 11,1 min | 6,73 Go | 293,6 Mo | 76 961 152 (100 %) | 8 | 32,06 | 46,09 | 21,53 | 38,40 |
| ft-30-s42 | 3 704 | 5 | 3e-4 | 15,2 min | 6,73 Go | 293,6 Mo | 76 961 152 (100 %) | 3 | 33,71 | 47,25 | 22,36 | 39,22 |
| ft-30-s43 | 3 704 | 5 | 3e-4 | 17,7 min | 6,74 Go | 293,6 Mo | 76 961 152 (100 %) | 2 | 33,64 | 46,18 | 21,98 | 38,83 |
| ft-100-s42 | 12 346 | 3 | 3e-4 | 26,1 min | 6,73 Go | 293,6 Mo | 76 961 152 (100 %) | 2 | 33,83 | 46,64 | 22,69 | 39,07 |
| lora-100-s42 | 12 346 | 3 | 1e-3 | 22,1 min | 5,68 Go | 2,6 Mo | 688 128 (0,886 % de 77 649 280) | 2 | 32,24 | 45,64 | 21,29 | 37,70 |

Génération du test (500 dialogues, beams 4) : 54 à 63 s pour tous les modèles. Val R-L ci-dessus : génération beams 4 sur la validation après rechargement du meilleur checkpoint.

Moyennes sur graines (test ROUGE-L) : 10 % : 37,69 (écart 1,0) ; 30 % : 39,03 (écart 0,28) ; 100 % : 39,07 (une graine).

ROUGE-L de validation en glouton, par époque (perte de validation entre parenthèses) :
- ft-10-s42 : 32,98 (1,307) ; 32,87 (1,294) ; 33,98 (1,286) ; 34,70 (1,293) ; 34,43 ; 34,50 ; 34,09 ; 34,58 (1,321)
- ft-10-s43 : 33,03 (1,312) ; 34,35 (1,293) ; 34,12 (1,277) ; 34,83 ; 34,84 ; 34,98 ; 34,94 ; 35,03 (1,310)
- ft-30-s42 : 34,94 (1,248) ; 34,84 (1,234) ; 36,20 (1,215) ; 35,64 (1,221) ; 36,09 (1,221)
- ft-30-s43 : 33,88 (1,262) ; 36,30 (1,206) ; 35,07 (1,202) ; 35,87 (1,211) ; 35,58 (1,210)
- ft-100-s42 : 36,53 (1,190) ; 36,62 (1,151) ; 36,43 (1,144)
- lora-100-s42 : 34,99 (1,270) ; 36,07 (1,232) ; 35,78 (1,227)

La perte de validation remonte après 3 époques sur 10 % (1,286 puis 1,321) : début de sur-apprentissage, ROUGE-L stable.

## Six dialogues de test, avant et après (tirés avec la graine 7 avant lecture)

| id | Baseline | FT 100 % | LoRA 100 % | Lecture |
|----|----------|----------|------------|---------|
| test_288 (pluie) | How long does the rainy season last? | #Person1# thinks the rainy season will be over soon. #Per2# prefers warm weather but prefers warmer weather. | #Person1# thinks the rain will let up soon because the rainy season will be over soon and the weather will be warm. | FT : rôles inversés (c'est #Person2# qui pense que la saison finit, #Person1# qui préfère la chaleur), balise abîmée, répétition. LoRA : opinion attribuée au mauvais locuteur. |
| test_340 (chiot) | Jack! I'd like to see a picture of my new puppy. | #Person1# wants to see a picture of Jack's new puppy. Jack thinks it's cute. | #Person1# wants to see a picture of Jack's new puppy. | Les deux inversent : c'est le chiot de #Person1#, montré à Jack. |
| test_446 (restaurant) | We'll go to the Steakhouse. | #Person1# suggests going to the pizza experience this evening but Bridget doesn't eat meat. They decide to go to the Carrots tomorrow evening. | #Person2# and Bridget don't eat meat. They go to the Steakhouse and the Kingfisher. They will go tomorrow evening instead. | FT : décision juste (Carrots, demain soir). LoRA : invente (#Person2# ne mange pas de viande, ils vont au Steakhouse). |
| test_467 (occasion) | Tom, what are you thinking of buying second-hand goods? | #Person1# wants to buy a second-hand computer for Tom. Tom thinks the second - hand goods are better than the new ones. | identique à FT | Les deux : « for Tom » inventé et opinion contredite (Tom dit « ça dépend », il faut être prudent). |
| test_310 (cours) | What's your favorite course? | Daniel likes science most. #Person1# likes PE but is interested in science. Daniel's parents would be happy if they knew that. | Daniel likes science most. #Person1# likes PE and wants to learn more about the world around them clearly. Daniel's parents are happy if they knew that. | Fond juste mais Daniel et #Person1# sont la même personne, traités comme deux. |
| test_387 (écriture) | Don't worry about it. | #Person1# wants to improve the handwriting. # Person2# thinks it's important to be patient and perseverance. | #Person1# wants to improve his handwriting but it's still bad. #Paperson2# thinks perseverance is important and #Paper1# must stop complaining and stick to it. | FT et LoRA : contenu juste et complet ; balises abîmées (« # Person2# », « #Paperson2# »). |

## Coût : fine-tuning complet contre LoRA (100 %, graine 42, GPU Tesla T4)

| | Paramètres entraînés | % du modèle | Durée | Pic mémoire | Taille sauvegardée | Génération test | Test ROUGE-L |
|---|---|---|---|---|---|---|---|
| FT 100 % | 76 961 152 | 100 % | 26,1 min | 6,73 Go | 293,6 Mo | 62,0 s | 39,07 |
| LoRA 100 % | 688 128 | 0,886 % | 22,1 min | 5,68 Go | 2,6 Mo | 62,6 s | 37,70 |

Toutes ces mesures sont directes (chronomètre autour de l'entraînement, `torch.cuda.max_memory_allocated`, taille des fichiers sauvegardés). Le temps de LoRA reste proche du fine-tuning complet : la passe avant et l'essentiel de la rétropropagation traversent toujours tout le modèle ; seuls les gradients et l'état de l'optimiseur sont réduits. Différences de réglage : taux d'apprentissage 1e-3 (LoRA) contre 3e-4 (FT).

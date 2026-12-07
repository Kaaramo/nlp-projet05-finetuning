# Fine-tuning d'un résumeur de dialogues

Brouillon de contenu du rapport (la mise en page viendra ensuite). Chiffres relevés dans `results/`.

## Introduction

Un dialogue disperse l'information entre plusieurs personnes, avec des questions, des corrections et des répétitions. Le résumer, c'est retrouver ce qui compte, dire qui a fait ou décidé quoi, et ne rien inventer. J'ai cherché à savoir si un petit modèle de langue pré-entraîné, FLAN-T5-small, apprend mieux cette tâche lorsqu'on l'affine sur des exemples, quelle quantité d'exemples il faut, et si une adaptation légère (LoRA) suffit. Tout a été exécuté sur Google Colab avec un GPU T4.

## 1. Ce que le modèle d'origine sait déjà faire

### Le choix du modèle

J'ai retenu `google/flan-t5-small` (77 millions de paramètres). C'est le point de départ suggéré par l'énoncé, et sa taille permet d'entraîner plusieurs fois le modèle complet sur un GPU T4 gratuit, en précision fp32 (T5 est instable en fp16 et le T4 ne gère pas bf16). FLAN-T5 a déjà été ajusté sur des instructions, dont des tâches de résumé : la baseline n'est donc pas un modèle naïf, et l'écart mesuré après fine-tuning porte sur l'adaptation à ce type de conversation, pas sur l'apprentissage de la notion de résumé.

### La mesure

Le modèle reçoit l'instruction « Summarize the following conversation. » suivie du dialogue, tronquée à 512 jetons. La génération est figée pour tout le projet : recherche en faisceau à 4, 128 jetons au plus, pas de trigramme répété. Je mesure ROUGE-1, ROUGE-2 et ROUGE-L, sur la validation (une référence par dialogue) et sur le test (trois références par dialogue, on garde la plus proche).

| | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Validation (500 dialogues, 1 référence) | 15,0 | 5,0 | 13,5 |
| Test (500 dialogues, 3 références) | 20,1 | 6,8 | 18,0 |

### Ce que montrent les résumés

Le modèle d'origine ne résume pas : il recopie ou reformule une seule réplique, souvent la première ou la dernière, à la première personne, sans jamais utiliser les balises `#Person1#` et `#Person2#` des références.

- Quand une réplique contient l'essentiel, le score est bon par chance : « I'd like to apply for a job at the computer center. » pour la référence « #Person1# wants to find a job at the computer center. » (ROUGE-L 63,6). Le sens est juste mais le locuteur a disparu.
- Le plus souvent, l'issue manque entièrement : un dialogue chez le médecin qui se termine par un envoi chez un pneumologue devient « How are you doing today? » ; une arrivée à l'hôtel détaillée devient « Thank you, sir. » (ROUGE-L 0).
- Il arrive qu'il invente un locuteur : « M: What did you do when you met Mary? » pour deux personnes qui se rappellent leur rencontre.

Le point de départ est donc net : le modèle connaît la consigne mais ne sait pas condenser une conversation.

## 2. Ce que les données enseignent

### Le jeu DialogSum

| Partition | Lignes | Dialogues | Références |
|---|---|---|---|
| Entraînement | 12 460 | 12 458 | 1 |
| Validation | 500 | 500 | 1 |
| Test | 1 500 | 500 | 3 |

Le fichier `holdout` (100 dialogues) n'a aucun résumé : je ne l'ai pas utilisé. Les conversations sont courtes et quotidiennes : 9 tours en médiane, et 99 % n'ont que deux locuteurs. Les thèmes les plus fréquents sont les achats, les entretiens d'embauche et les appels téléphoniques. L'entrée fait 211 jetons en médiane et 425 au 95e centile ; seulement 2,1 % des dialogues dépassent 512 jetons. Les résumés font 38 jetons en médiane et 73 au 95e centile, ce qui rend la limite de 128 jetons suffisante.

### Les références

Les résumés de référence suivent une convention stable : troisième personne, locuteurs nommés `#Person1#`, `#Person2#` ou par leur prénom quand il est donné, une à trois phrases. J'ai cherché quatre signaux de référence douteuse : résumé de moins de 8 mots (142 dans le train), résumé très court par rapport au dialogue (125), locuteur cité absent du dialogue (0), recopie du dialogue (0). À la relecture, les cas courts sont justes (« #Person2# requests #Person1# to enlarge the picture. ») : je les ai gardés. Le seul défaut net trouvé est un dialogue dont un passage est répété (train_6485), un bruit de collecte sans effet sur la référence.

### Ce que le modèle reçoit et ce qu'il doit produire

L'entrée est l'instruction suivie du dialogue, la cible est le résumé de référence. Pour un dialogue typique (150 jetons), rien n'est perdu. Pour le plus long du train (1 578 jetons), la troncature à 512 supprime les deux tiers de la conversation, dont la décision finale, alors que la référence la résume en entier : ce type d'exemple apprend au modèle à résumer ce qu'il ne voit pas. Ils sont rares (2 %), mais je les ai suivis à part dans l'évaluation.

### Séparation et fuite

La séparation officielle n'est pas étanche. 33 dialogues de validation et 1 dialogue de test se retrouvent tels quels dans le train, et en comparant les dialogues par similarité (TF-IDF sur des morceaux de 3 à 5 caractères, cosinus de 0,85 ou plus), 108 dialogues de validation et 7 de test ont un quasi-double dans le train ; à la lecture, ce sont les mêmes conversations à la casse ou aux espaces près. Sans correction, la sélection du meilleur checkpoint et l'évaluation finale auraient récompensé la mémorisation. J'ai retiré ces 114 dialogues du train (jamais de la validation ni du test) : il passe à 12 346 dialogues. La validation sert à choisir le checkpoint, le test n'est utilisé qu'une fois par modèle.

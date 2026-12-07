# USER STORIES : Projet 05, fine-tuning d'un résumeur de dialogues

**Projet 05 · Fine-Tuning a Dialogue Summarizer (CS 351 · NLP, BDAI3)**
**7 décembre 2026**
**SPEC compagnon :** `docs/specs/SPEC-Projet05-Finetuning.md`

---

## PRÉAMBULE : CE QUE KARAMO DOIT PROUVER

Karamo est en troisième année de BDAI. Le projet 05 du cours de NLP lui demande de prendre un petit modèle de langue, de lui apprendre à résumer des conversations, puis de dire honnêtement si ça a servi à quelque chose. Le piège est connu : un modèle affiné écrit des résumés plus fluides, ROUGE monte de quelques points, et on conclut trop vite. Or un résumé fluide peut dire que Tom a accepté ce que Jane a refusé.

Karamo n'a pas de carte graphique sur son PC. Il travaille dans VS Code, branché sur un serveur Colab avec un GPU T4 qui disparaît dès que la session se ferme. Son code vit dans un dépôt GitHub privé, ses modèles et ses résultats dans un dossier Google Drive. Chaque session commence donc à vide, et chaque expérience doit pouvoir être rejouée telle quelle.

Derrière lui, il y a le correcteur. Il lira un rapport court, ouvrira peut-être le dépôt, relancera une expérience. Il ne cherche pas un gros score ; il cherche un raisonnement qu'on peut suivre et des preuves qu'on peut vérifier.

Ce cahier raconte le projet du point de vue de Karamo, de la première cellule exécutée jusqu'au rapport rendu. Les résultats évoqués dans les scénarios (écarts, erreurs, tendances) servent à illustrer le parcours : ce sont des hypothèses, pas des résultats, et les vrais chiffres ne viendront que des expériences.

---

## EPIC 1 : LE POINT DE DÉPART (Sprints 1 et 2, questions 1 et 2)

Avant de toucher au moindre poids, Karamo doit savoir sur quoi il travaille : un environnement fiable, des données comprises, et un modèle d'origine mesuré dans des conditions qui serviront à toutes les comparaisons suivantes.

---

### US-B01 : Démarrer une session prête en une cellule

**En tant que** Karamo, qui ouvre une nouvelle session Colab sur une machine vierge

**Je veux** une première cellule qui monte Drive, récupère le code, installe les dépendances et vérifie le GPU

**Afin de** ne jamais lancer une expérience sur un environnement que je n'ai pas vérifié.

**Scénario :**

Mardi soir, Karamo ouvre `01_donnees_et_baseline.ipynb` dans VS Code et choisit son serveur Colab GPU. Il lance la première cellule. Une fenêtre lui demande d'autoriser Drive ; il accepte. Un champ masqué affiche « Jeton GitHub (lecture seule) : » ; il colle son jeton, rien ne s'affiche. Le dépôt se clone, `pip` installe les versions figées. Moins de deux minutes plus tard, la carte de session apparaît : « GPU : Tesla T4, 15,0 Go », les versions de torch, transformers, peft, et le commit `a3f9c21` cloné. Il pense : « Je sais exactement sur quoi tourne ce que je vais mesurer. »

Une autre fois, il a créé le serveur sans GPU par erreur. La cellule s'arrête net : « Aucun GPU CUDA : recrée le serveur Colab avec un GPU (Select Kernel > Colab > New Colab Server > GPU). »

**Critères d'acceptation :**

- La même cellule d'amorce ouvre les quatre notebooks
- Drive est monté sur `/content/drive` ; `MyDrive/nlp-projet05/` et ses sous-dossiers sont créés s'ils manquent
- Le jeton est saisi par `getpass`, supprimé après le clone, absent de toute sortie de cellule
- Les dépendances viennent de `requirements-colab.txt`
- `session_card()` affiche GPU, mémoire, versions et commit
- Sans GPU, `RuntimeError` avec le message exact prévu dans la SPEC §5.1

---

### US-B02 : Profiler DialogSum

**En tant que** Karamo, qui veut comprendre les conversations avant d'entraîner quoi que ce soit

**Je veux** un profil chiffré de chaque partition

**Afin de** savoir quelles conversations le modèle va voir et si elles ressemblent à la tâche visée.

**Scénario :**

Karamo exécute la section « Profil des données ». Le notebook commence par constater la structure réelle du jeu : nombre de lignes par partition, et si chaque dialogue de test porte une ou plusieurs références. Il note le résultat au journal avant d'aller plus loin. Puis un tableau s'affiche, une ligne par partition : nombre de dialogues, tours de parole, répartition 2 / 3 / 4 locuteurs et plus, longueurs en jetons, part tronquée à 512, ratio de compression, thèmes fréquents. Trois histogrammes suivent. Il remarque que la grande majorité des dialogues ont deux locuteurs, et que quelques-uns dépassent largement 512 jetons. Il pense : « Les dialogues à trois personnes seront rares à l'entraînement. Il faudra regarder ce cas à part à la fin. »

**Critères d'acceptation :**

- La structure réelle du jeu est constatée par le code et écrite au journal des décisions
- `profile()` produit toutes les statistiques de la SPEC §5.2 pour train, validation et test
- Les longueurs sont mesurées avec le tokenizer du modèle, prompt compris
- Les histogrammes sont enregistrés en PNG dans `results/sprint02/`

---

### US-B03 : Repérer les résumés de référence douteux

**En tant que** Karamo, qui sait qu'un modèle apprend aussi les défauts de ses exemples

**Je veux** voir les références trop courtes, incohérentes ou recopiées

**Afin de** décider en connaissance de cause ce que j'utilise comme supervision.

**Scénario :**

La cellule `flag_references` compte les drapeaux : quelques dizaines de résumés de moins de 8 mots, une poignée qui citent un `#Person3#` absent du dialogue. Karamo en relit 20, tirés au hasard parmi les exemples marqués. Le notebook les affiche un par un, dialogue à gauche, résumé à droite. Il classe : 14 utilisables, 3 ambigus, 2 incomplets, 1 faux. Il écrit sa décision au journal avec les chiffres : les références fausses sont retirées de l'entraînement, le reste est gardé. Validation et test restent intacts.

**Critères d'acceptation :**

- Les quatre drapeaux de la SPEC §5.2 sont calculés et comptés par partition
- 20 exemples marqués sont relus, chacun classé utilisable, ambigu, incomplet ou faux
- La décision de filtrage est au journal avec ses chiffres et son motif
- Les partitions de validation et de test ne sont jamais filtrées

---

### US-B04 : Prouver qu'aucun dialogue de test ne fuit dans l'entraînement

**En tant que** Karamo, qui veut que son score final mesure la généralisation

**Je veux** un contrôle des doublons exacts et des quasi-doublons entre partitions

**Afin de** pouvoir écrire dans le rapport que la séparation tient, preuve à l'appui.

**Scénario :**

`leakage_report` calcule les empreintes, puis la similarité TF-IDF entre chaque dialogue de test et son plus proche voisin d'entraînement. Le résultat tient en trois lignes : doublons exacts, paires au-dessus de 0,85, similarité maximale. Les 10 paires les plus proches s'affichent côte à côte. Deux d'entre elles sont la même conversation à quelques mots près. Karamo les retire de l'entraînement et l'écrit au journal. Il pense : « Sans ça, j'aurais évalué une partie du test sur des dialogues que le modèle connaissait déjà. »

**Critères d'acceptation :**

- Les doublons exacts entre train et validation, et entre train et test, sont listés
- La similarité cosinus TF-IDF sur trigrammes de caractères est calculée, avec un seuil d'alerte de 0,85
- Les 10 paires les plus proches sont affichées en entier
- Un quasi-doublon confirmé est retiré de train, jamais du test, et le nombre retiré est au journal

---

### US-B05 : Voir exactement ce que le modèle reçoit et ce qu'il doit produire

**En tant que** Karamo, qui doit rendre sa préparation inspectable

**Je veux** afficher l'entrée et la cible d'un exemple préparé, et ce que la troncature fait perdre

**Afin de** montrer au correcteur ce qui entre dans le modèle, et pas seulement la liste des opérations.

**Scénario :**

`show_prepared` affiche un dialogue court : le texte d'entrée exact avec « Summarize the following conversation. » en tête, 187 jetons, non tronqué, puis la cible et ses identifiants décodés. Ensuite un dialogue long : 641 jetons, tronqué à 512, et en rouge les dernières répliques perdues. L'une d'elles contient la décision finale de la conversation. Karamo note dans le journal que les dialogues tronqués seront analysés à part à l'évaluation finale.

**Critères d'acceptation :**

- Le même prompt sert à la baseline et à tous les modèles entraînés
- `show_prepared` affiche entrée exacte, longueur, état de troncature, texte perdu, cible exacte
- Le notebook l'appelle sur un exemple court et un exemple tronqué
- `max_target_tokens` est confronté au p95 mesuré des résumés, et ajusté au journal si besoin

---

### US-B06 : Mesurer le modèle d'origine dans des conditions figées

**En tant que** Karamo, qui a besoin d'un point de référence honnête

**Je veux** générer et évaluer les résumés du modèle d'origine avec les réglages qui serviront partout

**Afin de** comparer ensuite chaque modèle affiné dans exactement les mêmes conditions.

**Scénario :**

Karamo lance la génération baseline sur validation puis sur test, avec `configs/generation.yaml` : quatre faisceaux, 128 jetons au plus, pas de trigramme répété. Quelques minutes plus tard, `predictions.jsonl` et `metrics.json` sont sur Drive. Le notebook rappelle que FLAN-T5 a déjà vu des tâches de résumé pendant son ajustement sur instructions : la baseline n'est pas un modèle naïf, et un écart modeste après fine-tuning ne serait pas surprenant. Il pense : « Ce chiffre-là, c'est la barre. Tout le reste se mesure contre lui. »

**Critères d'acceptation :**

- Le choix de `google/flan-t5-small` est justifié au journal (énoncé, matériel, ajustement sur instructions)
- Les réglages de génération sont lus dans `generation.yaml` et recopiés dans la carte du run
- Prédictions et métriques existent sur validation et test
- Les métriques sont calculées par les mêmes fonctions que pour les modèles affinés

---

### US-B07 : Annoter ce que le modèle d'origine réussit et rate

**En tant que** Karamo, qui veut montrer et pas seulement chiffrer

**Je veux** un petit recueil d'exemples annotés de la baseline

**Afin de** voir ce qu'elle garde, ce qu'elle oublie, et où elle invente.

**Scénario :**

Karamo parcourt une quarantaine de prédictions de validation et en retient 8. Dans l'une, le modèle écrit que « #Person1# will buy the blue shirt » alors que c'est #Person2# qui l'achète. Dans une autre, il se contente de reformuler la première réplique et ignore la décision. Une troisième est juste et concise. Pour chacune, `baseline_annotated.md` donne le dialogue entier, le résumé, l'étiquette d'erreur et une phrase d'explication.

**Critères d'acceptation :**

- 8 exemples, dialogue complet à côté du résumé
- Les étiquettes couvrent au moins : réussite, omission, invention, confusion de locuteurs
- Chaque exemple a une phrase d'explication
- Le fichier est dans `results/sprint02/baseline_annotated.md`

---

## EPIC 2 : CE QUE L'ENTRAÎNEMENT CHANGE (Sprint 3, question 3)

Karamo affine maintenant le modèle entier, avec des quantités de données croissantes. Il ne veut pas seulement savoir si le score monte : il veut savoir si les erreurs qu'il a vues reculent, et si l'écart résisterait à un autre tirage.

---

### US-F01 : Lancer un fine-tuning depuis une configuration

**En tant que** Karamo, qui veut pouvoir rejouer chaque run

**Je veux** lancer une expérience en donnant seulement le chemin de sa configuration

**Afin de** n'avoir aucune valeur cachée dans un notebook.

**Scénario :**

Dans `02_finetuning_complet.ipynb`, une cellule contient une seule ligne : `run_experiment(load_config("configs/ft-10-s42.yaml"))`. La barre de progression du Trainer avance, la perte d'entraînement s'affiche tous les 50 pas, puis l'évaluation de fin d'époque donne perte et ROUGE de validation. À la fin, le dossier `runs/ft-10-s42/` contient la configuration résolue, les identifiants d'entraînement, l'historique, les ressources, le meilleur modèle, les prédictions de test et la carte du run avec le commit `a3f9c21`.

**Critères d'acceptation :**

- `load_config` refuse une configuration incohérente avec un `ValueError` explicite
- Toutes les sorties de la SPEC §5.6 existent pour chaque run
- `run_card.json` contient commit, versions, GPU, date et durée
- Aucun hyperparamètre n'est écrit dans le notebook

---

### US-F02 : Savoir quand l'entraînement n'aide plus

**En tant que** Karamo, qui ne veut ni sous-entraîner ni sur-apprendre

**Je veux** voir la perte d'entraînement, la perte de validation et le ROUGE-L de validation au fil des époques

**Afin de** choisir le bon checkpoint et justifier l'arrêt.

**Scénario :**

Le run 10 % tourne sur dix époques au plus. À la sixième, la perte d'entraînement continue de baisser mais le ROUGE-L de validation recule pour la deuxième fois : l'arrêt précoce coupe le run et recharge le checkpoint de l'époque 4. La figure montre les trois courbes, le point retenu marqué. Karamo pense : « Après l'époque 4, le modèle apprenait le jeu d'entraînement, pas la tâche. »

**Critères d'acceptation :**

- L'évaluation de validation a lieu à chaque époque avec les réglages de génération figés
- L'arrêt précoce suit la patience de 2 époques sur ROUGE-L
- Le meilleur checkpoint est rechargé avant la génération sur test
- Chaque run indique s'il s'est arrêté par plateau ou par maximum d'époques
- Les trois courbes sont tracées par run, le checkpoint retenu est marqué

---

### US-F03 : Comparer les quantités de données à conditions égales

**En tant que** Karamo, qui veut savoir combien d'exemples il faut vraiment

**Je veux** entraîner sur 10 %, 30 % et 100 % des données avec le même protocole

**Afin de** relier la quantité de données à la qualité sans autre différence cachée.

**Scénario :**

Les cinq runs terminés, la cellule de comparaison affiche un tableau : baseline, 10 %, 30 %, 100 %, avec ROUGE-1/2/L sur test. Le gain le plus fort arrive dès 10 % ; la suite monte plus lentement. Sous le tableau, un paragraphe rappelle ce qui est identique entre les runs et ce qui change, et que chaque run a été entraîné jusqu'à son plateau.

**Critères d'acceptation :**

- Les sous-ensembles sont emboîtés : le 10 % d'une graine est inclus dans le 30 % de la même graine
- Modèle, prompt, hyperparamètres, réglages de génération, validation et critère de sélection sont identiques
- Le tableau inclut la baseline comme point zéro
- Le notebook énonce la définition d'équité retenue (chaque run jusqu'à son plateau)

---

### US-F04 : Mesurer l'effet du hasard

**En tant que** Karamo, qui craint qu'un écart de deux points ne soit qu'un tirage chanceux

**Je veux** répéter les runs 10 % et 30 % avec une deuxième graine

**Afin de** dire si les écarts entre quantités dépassent la variation entre graines.

**Scénario :**

Les deux graines du 10 % donnent des ROUGE-L proches, celles du 30 % aussi. Le tableau affiche moyenne et écart. L'écart entre 10 % et 30 % est plus grand que l'écart entre graines ; celui entre 30 % et 100 %, non, et une seule graine existe pour 100 %. Karamo l'écrit tel quel : la conclusion sur le passage de 30 % à 100 % est fragile.

**Critères d'acceptation :**

- `ft-10-s43` et `ft-30-s43` utilisent un autre sous-ensemble et un autre ordre que leurs jumeaux s42
- Le tableau donne moyenne et écart quand deux graines existent
- Le rapport dit explicitement que 100 % n'a qu'une graine

---

### US-F05 : Lire les mêmes dialogues avant et après

**En tant que** Karamo, qui sait qu'un score moyen peut cacher des régressions

**Je veux** comparer baseline et modèle affiné sur des dialogues de test identiques

**Afin de** nommer les erreurs qui reculent et celles qui apparaissent.

**Scénario :**

Le notebook affiche 6 dialogues de test, chacun avec la référence, le résumé baseline et le résumé de `ft-100-s42`. Sur l'échange à propos d'une réservation, la confusion de locuteurs a disparu. Sur un dialogue à trois personnes, le modèle affiné produit un résumé plus court et oublie la décision, alors que la baseline la donnait. Karamo étiquette chaque cas : amélioration, régression ou sans changement.

**Critères d'acceptation :**

- 6 dialogues de test identiques pour les deux modèles, choisis avant de lire les sorties affinées
- Chaque cas porte une étiquette et une phrase d'explication
- Au moins une régression est montrée si elle existe ; son absence est dite si aucune n'est trouvée

---

## EPIC 3 : FAIRE AUSSI BIEN AVEC MOINS (Sprint 3, question 4)

Karamo teste LoRA : figer le modèle, n'entraîner que de petites matrices ajoutées. La question est pratique : si son budget de calcul était serré, que choisirait-il, et qu'y perdrait-il ?

---

### US-L01 : Entraîner un adaptateur LoRA dans les mêmes conditions

**En tant que** Karamo, qui veut une comparaison aussi juste que possible

**Je veux** entraîner LoRA sur les mêmes données et avec le même protocole que le fine-tuning complet

**Afin de** n'attribuer les écarts qu'à la méthode.

**Scénario :**

`run_experiment(load_config("configs/lora-100-s42.yaml"))` démarre. La première ligne affiche les paramètres entraînables : quelques centaines de milliers sur 77 millions, moins de 1 %. Le run suit les mêmes époques d'évaluation et le même arrêt précoce. À la fin, `runs/lora-100-s42/adapter/` pèse quelques mégaoctets. Le notebook liste les deux réglages qui diffèrent du fine-tuning complet, taux d'apprentissage et époques maximales, et dit en une phrase ce que cela limite.

**Critères d'acceptation :**

- Mêmes données, prompt, génération, validation, sélection et patience que `ft-100-s42`
- `LoraConfig` : `SEQ_2_SEQ_LM`, r 16, alpha 32, dropout 0.05, modules `q` et `v`
- L'adaptateur est sauvegardé seul et rechargeable avec `PeftModel.from_pretrained`
- Les réglages différents sont listés avec leur effet sur la comparaison

---

### US-L02 : Chiffrer le coût de chaque méthode

**En tant que** Karamo, qui veut des mesures et pas des impressions

**Je veux** mesurer directement temps, mémoire, taille et paramètres pour les deux méthodes

**Afin de** remplir le tableau de coûts sans rien estimer de ce qui peut se mesurer.

**Scénario :**

Les `resources.json` des deux runs sont lus et alignés. Le fine-tuning complet a pris plus de temps et plus de mémoire de pointe que LoRA ; son modèle sauvegardé fait environ 300 Mo contre quelques Mo pour l'adaptateur. Le débit d'inférence est mesuré sur les 200 mêmes dialogues. Une seule colonne porte la mention « estimé » : les unités de calcul Colab, relevées à la main dans la barre d'état de VS Code.

**Critères d'acceptation :**

- Paramètres entraînables (nombre et %), temps, mémoire de pointe, taille, débit sont mesurés par le code
- Le GPU utilisé figure dans chaque ligne
- Toute valeur non mesurée est marquée « estimée » avec sa méthode

---

### US-L03 : Recommander une méthode sous budget limité

**En tant que** Karamo, qui doit trancher

**Je veux** un tableau qualité / coût et une recommandation argumentée

**Afin de** dire laquelle je choisirais avec peu de calcul, et ce qu'elle préserve.

**Scénario :**

Le tableau final aligne baseline, FT 100 % et LoRA 100 % : ROUGE avec intervalles, puis les colonnes de coût. Karamo écrit trois phrases : ce que LoRA conserve du gain, ce qu'il coûte en moins, et si les erreurs qui comptaient (attribution, décision manquée) reculent autant. Il ajoute ce qui l'empêche de conclure plus fort.

**Critères d'acceptation :**

- Le tableau couvre qualité et ressources pour les trois systèmes
- La recommandation s'appuie sur des chiffres du tableau et sur au moins deux exemples
- Les limites de la comparaison sont écrites

---

## EPIC 4 : LA PREUVE ET LE RENDU (Sprints 4 et 5, question 5 et livrables)

Il reste à prouver que les résumés sont réellement meilleurs, pas seulement plus proches des mots de la référence, puis à rendre un dépôt rejouable et un rapport qu'on lit vite.

---

### US-E01 : Dire si un écart de score est solide

**En tant que** Karamo, qui ne veut pas présenter un écart de bruit comme un progrès

**Je veux** des scores automatiques sur tout le test avec intervalles de confiance appariés

**Afin de** distinguer les écarts établis des écarts incertains.

**Scénario :**

`04_evaluation_finale.ipynb` calcule ROUGE, BERTScore et longueur pour les quatre systèmes. Pour chaque paire, le bootstrap apparié donne l'écart de ROUGE-L, son intervalle à 95 % et la part des tirages où l'ordre s'inverse. L'écart baseline / FT 100 % ne s'inverse jamais ; l'écart FT 100 % / LoRA s'inverse dans une part notable des tirages. Karamo l'écrit : ces deux-là ne se départagent pas sur ROUGE.

**Critères d'acceptation :**

- ROUGE-1/2/L/Lsum, BERTScore F1 et longueur moyenne pour les quatre systèmes
- Multi-références utilisées si le test en contient plusieurs
- Bootstrap apparié, 1 000 rééchantillonnages, graine 0, pour chaque paire
- Chaque mesure est accompagnée de ce qu'elle capte et de ce qu'elle rate

---

### US-E02 : Noter en aveugle avec une grille fixe

**En tant que** Karamo, qui sait qu'il préfère inconsciemment son modèle affiné

**Je veux** noter des résumés anonymisés avec une grille écrite à l'avance

**Afin de** juger fidélité, couverture, attribution et concision sans savoir qui les a produits.

**Scénario :**

Le notebook tire 30 dialogues de test stratifiés et écrit `human_eval/sheet.csv` sur Drive : pour chaque dialogue, quatre résumés marqués A, B, C, D dans un ordre mélangé. Karamo ouvre la fiche et note chaque résumé de 1 à 3 sur les quatre critères, avec la grille sous les yeux. Il ne voit jamais `key.json`. Une fois la fiche complète, la cellule suivante lève l'anonymat et calcule les moyennes par système et par critère.

**Critères d'acceptation :**

- 30 dialogues tirés avec la graine 7, stratifiés par locuteurs et longueur
- L'ordre des résumés est mélangé indépendamment pour chaque dialogue
- La clé est dans un fichier séparé, appliquée seulement après la notation complète
- La grille de la SPEC §5.8 est reproduite en tête de fiche
- Le rapport dit que le notateur est unique

---

### US-E03 : Montrer où ROUGE se trompe

**En tant que** Karamo, qui veut confronter le chiffre et le jugement

**Je veux** mesurer l'accord entre ROUGE et la grille, et montrer les désaccords

**Afin de** montrer concrètement ce que la métrique automatique ne voit pas.

**Scénario :**

La corrélation entre ROUGE-L et la couverture est nette ; celle avec l'attribution est faible. Le notebook affiche 4 cas de désaccord en entier. Dans l'un, un résumé obtient un bon ROUGE-L parce qu'il reprend les mots de la référence, mais il inverse qui invite qui : fidélité 1. Karamo pense : « Voilà pourquoi je ne pouvais pas m'arrêter à ROUGE. »

**Critères d'acceptation :**

- Corrélation de Spearman entre ROUGE-L par résumé et chacun des quatre critères
- 4 désaccords présentés avec dialogue, référence, résumé, score et notes
- Chaque désaccord est expliqué en une phrase

---

### US-E04 : Savoir où chaque modèle peine

**En tant que** Karamo, qui veut des conclusions situées

**Je veux** les erreurs ventilées par type de conversation

**Afin de** dire sur quelles conversations chaque modèle échoue.

**Scénario :**

Les taux d'erreur par critère s'affichent par système, puis ventilés : deux locuteurs contre trois et plus, terciles de longueur, dialogues tronqués ou non. Les dialogues tronqués font chuter la couverture de tous les systèmes, ce qui rejoint ce que Karamo avait vu en préparant les données. Les dialogues à trois locuteurs concentrent les erreurs d'attribution, mais ils sont peu nombreux dans l'échantillon : il l'écrit.

**Critères d'acceptation :**

- Ventilation par nombre de locuteurs, tercile de longueur et troncature
- Les effectifs de chaque case sont affichés à côté des taux
- Les conclusions tirées de petits effectifs sont signalées comme incertaines

---

### US-E05 : Reproduire une expérience depuis le README

**En tant que** correcteur, qui ouvre le dépôt sans connaître le projet

**Je veux** rejouer une expérience et générer un résumé avec le modèle retenu en suivant le README

**Afin de** vérifier que l'implémentation tient sans demander d'aide.

**Scénario :**

Le correcteur lit le README : environnement, versions, commandes. Il ouvre un notebook dans Colab, exécute l'amorce, lance `ft-10-s42` et obtient des métriques proches de celles du rapport. Puis il suit la section « Charger le modèle retenu » : trois lignes chargent le modèle de base et l'adaptateur, une quatrième résume un dialogue qu'il a écrit lui-même.

**Critères d'acceptation :**

- Le README donne environnement, versions du modèle et du jeu, configurations, commandes
- Il explique comment charger le modèle complet et l'adaptateur LoRA
- Un exemple de génération sur un dialogue libre fonctionne tel qu'écrit
- Les écarts attendus entre deux exécutions (non-déterminisme GPU) sont signalés

---

### US-E06 : Lire un rapport court organisé selon les cinq questions

**En tant que** correcteur, qui évalue un raisonnement

**Je veux** un rapport qui suit les cinq questions de l'énoncé, preuves à l'appui

**Afin de** voir ce qui a été testé, ce qui a été observé et ce qui en est déduit.

**Scénario :**

Le correcteur ouvre le PDF. Cinq parties, une par question, chacune avec ses tableaux, ses courbes et ses exemples réels. Les observations et les déductions sont séparées. La conclusion dit quel modèle est retenu, pourquoi, et ce qu'il faudrait de plus pour en être sûr : d'autres graines à 100 %, un second annotateur. Il referme le rapport en ayant compris le projet en un quart d'heure.

**Critères d'acceptation :**

- Une partie par question Q1 à Q5, plus une conclusion
- Profil des données, comparaisons, courbes, mesures de ressources et sorties annotées sont présents
- Le modèle retenu, son motif et les preuves manquantes sont écrits
- Rédaction au « je », sans mention de l'outillage, environ quinze pages

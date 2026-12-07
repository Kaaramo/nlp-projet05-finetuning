# Leçons du projet 05

Chaque leçon : la date, ce qui s'est passé, la règle qu'on en tire.

## 07/12/2026 : Smart App Control bloque les roues Python récentes

L'installation de transformers 5.26 dans un venv Windows a réussi, mais l'import a échoué : « Une stratégie de contrôle d'application a bloqué ce fichier », d'abord sur `kernels/_rust`, puis sur `pandas/_libs` (3.1.2), alors que le pandas 2.3.3 global passe. Smart App Control bloque les binaires sans réputation.

Règle : sur ce poste, l'environnement Python d'apprentissage automatique se monte sous WSL Ubuntu, jamais dans un venv Windows, et on ne désactive pas la protection pour contourner.

## 07/12/2026 : pas de tests sur un projet académique

J'avais prévu une suite pytest, ruff, mypy et un environnement local (Windows puis WSL) pour vérifier le code avant Colab. Karamo l'a arrêté : « c'est un projet académique », on écrit, on exécute sur Colab, et c'est fini.

Règle : sur un projet académique, pas de suite de tests ni d'outillage de vérification ; la preuve est l'exécution réelle (notebooks avec leurs sorties). On ne prévoit pas de tests dans la SPEC ni dans les plans.

## 07/12/2026 : Colab se pilote dans le navigateur, pas dans VS Code

Dans l'extension Colab de VS Code, `drive.mount()` échoue (« credentials propagation unsuccessful ») et l'outillage ne peut que cliquer dans un éditeur de code : chaque saisie (nom de serveur, Entrée) dépend de Karamo, et la fenêtre se ferme dès qu'il revient à la conversation. Dans Colab ouvert dans le navigateur intégré, le notebook s'ouvre depuis GitHub, Drive se monte, et tout se pilote.

Règle : les notebooks de ce projet s'ouvrent dans Colab sur le navigateur, depuis GitHub, et s'exécutent cellule par cellule. Une allocation GPU qui tourne plus d'une minute alors que le CPU arrive tout de suite veut dire : pas de GPU disponible pour le compte, on ne s'acharne pas.

## 07/12/2026 : une cellule à la fois

Karamo : « faut pas tout exécuter en même temps ». On exécute une cellule, on lit sa sortie, puis la suivante.

## 07/12/2026 : un projet de cours se fait en notebooks, pas en sprints

J'ai appliqué au projet la méthode des produits (SPEC, user stories, feuille de route, plans par sprint, paquet Python). Karamo : « on est très très lent ; d'habitude je lis les consignes, je mets ce qu'il faut dans mes notebooks, je les exécute ».

Règle : un projet académique se fait en notebooks autonomes qui suivent l'énoncé, exécutés pour de vrai ; pas de SPEC, de sprints ni de paquet.

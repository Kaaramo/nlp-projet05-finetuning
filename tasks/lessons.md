# Leçons du projet 05

Chaque leçon : la date, ce qui s'est passé, la règle qu'on en tire.

## 07/12/2026 : Smart App Control bloque les roues Python récentes

L'installation de transformers 5.26 dans un venv Windows a réussi, mais l'import a échoué : « Une stratégie de contrôle d'application a bloqué ce fichier », d'abord sur `kernels/_rust`, puis sur `pandas/_libs` (3.1.2), alors que le pandas 2.3.3 global passe. Smart App Control bloque les binaires sans réputation.

Règle : sur ce poste, l'environnement Python d'apprentissage automatique se monte sous WSL Ubuntu, jamais dans un venv Windows, et on ne désactive pas la protection pour contourner.

## 07/12/2026 : pas de tests sur un projet académique

J'avais prévu une suite pytest, ruff, mypy et un environnement local (Windows puis WSL) pour vérifier le code avant Colab. Karamo l'a arrêté : « c'est un projet académique », on écrit, on exécute sur Colab, et c'est fini.

Règle : sur un projet académique, pas de suite de tests ni d'outillage de vérification ; la preuve est l'exécution réelle (notebooks avec leurs sorties). On ne prévoit pas de tests dans la SPEC ni dans les plans.

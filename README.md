# Projet 05 : résumé de dialogues par fine-tuning

Adaptation de FLAN-T5 au résumé de conversations (jeu DialogSum), avec une comparaison entre le modèle d'origine, le fine-tuning complet sur différentes quantités de données et LoRA. Les expériences tournent sur Google Colab (GPU T4).

## Session Colab

Chaque notebook commence par la cellule d'amorce, dont le texte de référence est `notebooks/amorce_cellule.py`. Elle monte Google Drive, demande un jeton GitHub en lecture seule (jamais enregistré), récupère ce dépôt, installe les dépendances de `requirements-colab.txt` et affiche la carte de session (GPU, versions, commit). Les modèles et les résultats sont écrits dans `MyDrive/nlp-projet05/`.

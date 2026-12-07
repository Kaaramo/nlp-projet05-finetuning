# Notebook 4 : exécution (Colab, GPU T4, 07/12/2026)

Adaptateur téléchargé depuis le dépôt et chargé sur FLAN-T5-small : 688 128 paramètres LoRA (le même nombre qu'au notebook 2).

- test_387 (écriture) : modèle d'origine « Don't worry about it. » ; LoRA « #Person1# wants to improve his handwriting but it… », les mêmes sorties qu'au notebook 2.
- Dialogue nouveau (déplacement d'un rendez-vous chez le dentiste) : modèle d'origine « #Person1#: Is there anything else I can help you with? », réplique inventée ; LoRA « #Person1# calls to move the dentist appointment on Tuesday at 10 and #PA is booked for Thursday at 3. », juste, balise abîmée.

La dernière cellule (modèle complet depuis Drive) n'a pas été exécutée : elle demande l'autorisation Drive du compte qui a lancé le notebook 2.

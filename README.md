# Projet 05 : résumé de dialogues par fine-tuning

Adaptation de `google/flan-t5-small` au résumé de conversations (jeu DialogSum) : modèle d'origine, fine-tuning complet sur 10 %, 30 % et 100 % des données, LoRA, puis évaluation automatique et notation à l'aveugle. Tout s'exécute sur Google Colab avec un GPU T4.

## Reproduire

Les notebooks s'ouvrent dans Colab directement depuis GitHub, dans l'ordre, cellule par cellule (GPU : Exécution > Modifier le type d'exécution > GPU T4). Chacun installe ses dépendances dans sa première cellule de code et écrit ses sorties dans `MyDrive/nlp-projet05/`.

| Notebook | Questions | Ce qu'il produit |
|---|---|---|
| [01_donnees_et_baseline](https://colab.research.google.com/github/Kaaramo/nlp-projet05-finetuning/blob/main/notebooks/01_donnees_et_baseline.ipynb) | Q1, Q2 | profil des données, contrôle de fuite, train nettoyé, scores et prédictions du modèle d'origine |
| [02_finetuning_et_lora](https://colab.research.google.com/github/Kaaramo/nlp-projet05-finetuning/blob/main/notebooks/02_finetuning_et_lora.ipynb) | Q3, Q4 | six entraînements (FT 10 %, 30 % avec deux graines, 100 %, LoRA 100 %), courbes, comparaison, coûts |
| [03_evaluation_finale](https://colab.research.google.com/github/Kaaramo/nlp-projet05-finetuning/blob/main/notebooks/03_evaluation_finale.ipynb) | Q5 | ROUGE et BERTScore par résumé, bootstrap, scores par type de conversation, notation à l'aveugle et son analyse |
| [04_utiliser_le_modele](https://colab.research.google.com/github/Kaaramo/nlp-projet05-finetuning/blob/main/notebooks/04_utiliser_le_modele.ipynb) | livrable | charge l'adaptateur LoRA et résume un dialogue, sans Drive ni GPU |

Le notebook 2 lit la liste du train nettoyé écrite par le notebook 1 ; le notebook 3 lit les prédictions des notebooks 1 et 2. Les notes de la notation à l'aveugle sont dans `results/notation_notes.json` : le notebook 3 les reprend s'il n'en trouve pas sur Drive.

## Environnement

Colab, GPU Tesla T4, Python 3, torch 2.14.1 (celui du noyau Colab). Versions installées par les notebooks : transformers 5.24.0, datasets 4.8.5, peft 0.22.0, accelerate 1.16.0, evaluate 0.4.6, rouge_score 0.1.2, bert_score 0.3.13.

Données : `knkarthick/dialogsum` sur le Hub Hugging Face, chargé depuis les fichiers CSV (`hf://datasets/knkarthick/dialogsum/{train,validation,test}.csv`). Le test a trois résumés de référence par dialogue.

Réglages communs : consigne `Summarize the following conversation.\n\n{dialogue}\n\nSummary:`, entrée tronquée à 512 jetons, résumé limité à 128 ; fp32 ; AdamW, lots de 16, échauffement de 5 %, weight decay 0,01, taux 3e-4 (1e-3 pour LoRA) ; meilleur checkpoint choisi sur le ROUGE-L de validation. Génération identique pour tous les modèles : `num_beams=4, max_new_tokens=128, no_repeat_ngram_size=3, length_penalty=1.0, early_stopping=True`. LoRA : r = 16, alpha = 32, dropout 0,05, modules `q` et `v`.

## Charger un modèle entraîné

L'adaptateur LoRA (2,6 Mo) est dans `modeles/lora-100-s42/` :

```python
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
base = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
model = PeftModel.from_pretrained(base, "modeles/lora-100-s42").eval()
```

Le modèle complet `ft-100-s42` (294 Mo) n'est pas dans le dépôt : le notebook 2 l'enregistre dans `MyDrive/nlp-projet05/02_entrainement/ft-100-s42/modele`, et il se charge avec `AutoModelForSeq2SeqLM.from_pretrained(<ce dossier>)`.

## Dépôt

- `notebooks/` : les quatre notebooks ci-dessus.
- `results/` : chiffres relevés à chaque notebook, notes et résultats de la notation.
- `modeles/` : l'adaptateur LoRA.
- `report/` : le rapport.
- `docs/decisions.md` : les décisions prises en cours de projet et leurs raisons.

`notebooks/00_verification_colab.ipynb`, `notebooks/amorce_cellule.py`, `src/`, `configs/`, `pyproject.toml` et `requirements-colab.txt` viennent d'une première organisation du projet en modules Python ; les notebooks ci-dessus ne les utilisent pas.

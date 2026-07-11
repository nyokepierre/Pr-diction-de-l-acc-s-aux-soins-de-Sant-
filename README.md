# Application prédictive de l'accessibilité aux soins

## Fichiers

- `app.py` : application Streamlit.
- `app_config.json` : ordre des variables, modalités et bornes numériques.
- `modeles/random_forest_optimise_pipeline.joblib` : Pipeline final figé.
- `exemple_entree.json` : exemple d'observation valide.
- `smoke_test.py` : test du Pipeline sans interface.
- `requirements.txt` : dépendances Python.
- `MODEL_CARD.md` : fiche synthétique du modèle.

## Installation avec Anaconda

```bash
conda create -n acces_soins python=3.11 -y
conda activate acces_soins
pip install -r requirements.txt
```

## Vérifier le modèle

```bash
python smoke_test.py
```

## Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvrira dans le navigateur local.

## Interprétation

Le modèle estime une probabilité d'accessibilité structurelle/potentielle aux soins.

- Probabilité >= 0,50 : `Accès` prédit.
- Probabilité < 0,50 : `Non-accès` prédit.

Les niveaux de risque affichés par l'interface sont descriptifs. La classification officielle du modèle reste fondée sur le seuil de 0,50.

## Limites

L'application est un outil de recherche et d'aide à la décision. Elle ne constitue pas un diagnostic médical ni une décision administrative automatique. Le modèle a été développé à partir de ménages enquêtés à Kinshasa ; toute utilisation hors de ce contexte nécessite une validation externe.

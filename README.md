# Estimation du prix HT d’un ordinateur portable

Modèle XGBoost de référence : `resultats_modele_cv_pipeline/meilleur_modele.joblib`.

## Installation (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Interface de démonstration

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

## Prédiction

`demandes.json` :

```json
[{"id": "P1", "CPU": "Intel Core i5-13420H", "GPU": "Intel Iris Xe", "Etat": "Neuf", "Mois": 11}]
```

```powershell
.\.venv\Scripts\python.exe -m src.predict --input demandes.json --output resultats.json
```

Depuis Python : `from src.predict import predict`, puis `predict([demande])`.

Chaque résultat contient `id`, `statut` (`ok` ou `refuse`), `prix_ht_eur` et `motif`.
Les valeurs possibles de CPU et GPU, et les couples acceptés, sont dans `configs/catalogue.json`
(régénéré par `python -m src.build_catalog`).

## Performances et limites

- Test (couples CPU/GPU déjà vus) : erreur moyenne 56,84 € HT, R² 0,986.
- Une moyenne par CPU, GPU et état obtient une erreur comparable (56,76 €).
- Couples jamais vus (autre expérience) : 190 € d’erreur moyenne. Ils sont donc refusés.
- La marque, le modèle, la RAM et le stockage ne sont pas pris en compte.
- Les données semblent synthétiques : la précision sur de vrais prix n’est pas établie.
  Le prix est indicatif.

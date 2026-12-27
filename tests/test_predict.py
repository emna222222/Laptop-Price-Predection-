import json

import numpy as np
import pandas as pd
import pytest

from src.build_catalog import build
from src.predict import ROOT, load_catalog, predict

BASE = {"CPU": "Intel Core i5-13420H", "GPU": "Intel Iris Xe", "Etat": "Neuf", "Mois": 11}


def test_reproduit_les_predictions_de_reference():
    x = pd.read_csv(ROOT / "data_prep_modele_cv_pipeline" / "X_test_raw.csv")
    reference = pd.read_csv(ROOT / "resultats_modele_cv_pipeline" / "predictions_test.csv")
    items = [{"CPU": r["CPU"], "GPU": r["GPU"], "Mois": int(r["Mois"]),
              "Etat": "Reconditionné" if r["Etat_Reconditionne"] else "Neuf"}
             for r in x.to_dict(orient="records")]
    results = predict(items)
    assert all(r["statut"] == "ok" for r in results)
    prices = [r["prix_ht_eur"] for r in results]
    assert np.allclose(prices, reference["Prix prédit"], atol=0.01, rtol=0)


def test_catalogue_a_jour():
    assert load_catalog() == json.loads(json.dumps(build()))


@pytest.mark.parametrize("change", [
    {"CPU": "Intel Core Ultra 9"}, {"GPU": "NVIDIA RTX 5090"}, {"Etat": "Occasion"},
    {"Mois": 13}, {"Mois": True}, {"Cœurs": -4}, {"CPU": ""}, {"CPU": ["x"]},
    {"Couleur": "noir"},
])
def test_refuse_les_entrees_invalides(change):
    result = predict([{**BASE, **change}])[0]
    assert result["statut"] == "refuse" and result["prix_ht_eur"] is None and result["motif"]


def test_lot_mixte_garde_ordre_et_identifiants():
    results = predict([{**BASE, "id": "a"}, {"id": "b"}, {**BASE, "id": "c"}])
    assert [(r["id"], r["statut"]) for r in results] == [("a", "ok"), ("b", "refuse"), ("c", "ok")]

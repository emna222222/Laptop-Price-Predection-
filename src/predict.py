"""Estimation du prix HT d'un ordinateur portable avec contrôle des entrées.

Utilisation : python -m src.predict --input demandes.json --output resultats.json
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "resultats_modele_cv_pipeline" / "meilleur_modele.joblib"
CATALOG_PATH = ROOT / "configs" / "catalogue.json"
STATES = {"Neuf": 0, "Reconditionné": 1}
REQUIRED = ["CPU", "GPU", "Etat", "Mois"]


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_catalog():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def prepare(item):
    """Valide une demande et renvoie la ligne du modèle. Lève ValueError sinon."""
    catalog = load_catalog()
    if not isinstance(item, dict):
        raise ValueError("Chaque demande doit être un objet")
    missing = [name for name in REQUIRED if item.get(name) in (None, "")]
    if missing:
        raise ValueError(f"Champs manquants : {', '.join(missing)}")
    cpu, gpu, state, month = (item[name] for name in REQUIRED)
    if not isinstance(cpu, str) or cpu not in catalog["cpu"]:
        raise ValueError(f"CPU inconnu : {cpu}")
    if not isinstance(gpu, str) or gpu not in catalog["gpu"]:
        raise ValueError(f"GPU inconnu : {gpu}")
    if [cpu, gpu] not in catalog["couples"]:
        raise ValueError("Couple CPU/GPU jamais vu à l'entraînement")
    if not isinstance(state, str) or state not in STATES:
        raise ValueError("Etat doit être « Neuf » ou « Reconditionné »")
    if type(month) is not int or not 1 <= month <= 12:
        raise ValueError("Mois doit être un entier de 1 à 12")

    expected = {**catalog["cpu"][cpu], **catalog["gpu"][gpu]}
    for name, value in item.items():
        if name in expected:
            if value != expected[name]:
                raise ValueError(f"{name} = {value} ne correspond pas au matériel ({expected[name]})")
        elif name not in REQUIRED and name != "id":
            raise ValueError(f"Champ non reconnu : {name}")
    return {**expected, "Mois": month, "CPU": cpu, "GPU": gpu, "Etat_Reconditionne": STATES[state]}


def predict(items):
    """Renvoie un résultat par demande, dans le même ordre."""
    results, rows, positions = [], [], []
    for item in items:
        result = {"id": item.get("id") if isinstance(item, dict) else None,
                  "statut": "refuse", "prix_ht_eur": None, "motif": None}
        try:
            rows.append(prepare(item))
            positions.append(len(results))
        except ValueError as error:
            result["motif"] = str(error)
        results.append(result)
    if rows:
        model = load_model()
        frame = pd.DataFrame(rows)[list(model.feature_names_in_)]
        for position, price in zip(positions, model.predict(frame)):
            results[position].update(statut="ok", prix_ht_eur=round(float(price), 2))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="fichier JSON : liste de demandes")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    items = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    if not isinstance(items, list):
        raise SystemExit("Le fichier doit contenir une liste JSON.")
    Path(args.output).write_text(
        json.dumps(predict(items), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(items)} résultat(s) écrit(s) dans {args.output}")


if __name__ == "__main__":
    main()

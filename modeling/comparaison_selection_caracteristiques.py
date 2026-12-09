#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare leakage-safe feature-selection strategies on the saved splits."""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_SPLITS = 5
EXPERIENCES = ("Prix_HT", "log_Prix_HT")
NUM_COLS = ["Score CPU", "Cœurs", "Threads", "TDP (W)", "Cache (MB)",
            "Score GPU", "VRAM (GB)", "Mois"]
CAT_COLS = ["CPU", "GPU"]
SELECTORS = (
    "Corrélation f_regression",
    "Importance RF médiane",
    "RFE Ridge",
)
OUTPUT_FILES = (
    "comparaison_selection.csv",
    "stabilite_selection.csv",
    "selection_par_pli.csv",
    "resume_selection.csv",
    "variables_meilleure_selection.csv",
    "predictions_test_meilleure_selection.csv",
    "meilleur_modele_selection.joblib",
)


def lire(dossier, nom):
    return pd.read_csv(dossier / nom, encoding="utf-8")


def creer_preprocesseur(donnees):
    if donnees == "arbres":
        return ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
            remainder="passthrough", verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    if donnees == "lineaire":
        return ColumnTransformer(
            [("num", StandardScaler(), NUM_COLS),
             ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                                   sparse_output=False), CAT_COLS)],
            remainder="passthrough", verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    raise ValueError(f"Famille de prétraitement inconnue : {donnees}")


def creer_selecteur(nom):
    if nom == SELECTORS[0]:
        return SelectKBest(score_func=f_regression, k=10)
    if nom == SELECTORS[1]:
        return SelectFromModel(
            RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
            threshold="median",
        )
    if nom == SELECTORS[2]:
        return RFE(Ridge(alpha=1.0), n_features_to_select=10)
    raise ValueError(f"Sélecteur inconnu : {nom}")


def creer_modeles():
    return {
        "Ridge": (
            Ridge(), {"alpha": [0.1, 1.0, 10.0]}, "lineaire",
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
            {"max_depth": [None, 10], "min_samples_leaf": [1, 5]}, "arbres",
        ),
        "XGBoost": (
            XGBRegressor(n_estimators=300, random_state=SEED,
                         n_jobs=-1, verbosity=0),
            {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]}, "arbres",
        ),
        "LightGBM": (
            LGBMRegressor(n_estimators=300, random_state=SEED,
                          n_jobs=-1, verbose=-1),
            {"num_leaves": [15, 31], "learning_rate": [0.05, 0.1]}, "arbres",
        ),
    }


def construire(estimateur, grille, experience, donnees, selecteur):
    pipeline = Pipeline([
        ("pretraitement", creer_preprocesseur(donnees)),
        ("selection", creer_selecteur(selecteur)),
        ("modele", estimateur),
    ])
    prefixe = "modele__"
    if experience == "log_Prix_HT":
        pipeline = TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1,
        )
        prefixe = "regressor__modele__"
    return pipeline, {f"{prefixe}{nom}": valeurs for nom, valeurs in grille.items()}


def metriques(y_vrai, y_pred):
    return {
        "MAE test (€)": mean_absolute_error(y_vrai, y_pred),
        "RMSE test (€)": np.sqrt(mean_squared_error(y_vrai, y_pred)),
        "R2 test": r2_score(y_vrai, y_pred),
        "MAPE test (%)": 100 * mean_absolute_percentage_error(y_vrai, y_pred),
    }


def nom_variable_origine(nom):
    if nom.startswith("CPU_"):
        return "CPU"
    if nom.startswith("GPU_"):
        return "GPU"
    return nom


def stabilite_selection(X, y, groupes, scenario):
    lignes = []
    cv = GroupKFold(n_splits=N_SPLITS)
    for experience in EXPERIENCES:
        cible = np.log1p(y) if experience == "log_Prix_HT" else y
        for famille in ("lineaire", "arbres"):
            for pli, (idx_fit, _) in enumerate(cv.split(X, cible, groups=groupes), 1):
                X_fit = X.iloc[idx_fit]
                y_fit = cible.iloc[idx_fit]
                preprocesseur = creer_preprocesseur(famille)
                X_transforme = preprocesseur.fit_transform(X_fit)
                noms = preprocesseur.get_feature_names_out()
                for nom_selecteur in SELECTORS:
                    selecteur = creer_selecteur(nom_selecteur)
                    selecteur.fit(X_transforme, y_fit)
                    support = selecteur.get_support()
                    for nom, selectionne in zip(noms, support):
                        lignes.append({
                            "Scénario": scenario,
                            "Expérience": experience,
                            "Prétraitement": famille,
                            "Sélecteur": nom_selecteur,
                            "Pli": pli,
                            "Variable encodée": nom,
                            "Variable source": nom_variable_origine(nom),
                            "Sélectionnée": bool(selectionne),
                        })
    detail = pd.DataFrame(lignes)
    resume = (detail.groupby(
        ["Scénario", "Expérience", "Prétraitement", "Sélecteur",
         "Variable source", "Variable encodée"], as_index=False, dropna=False)
        .agg(**{"Plis disponibles": ("Sélectionnée", "size"),
                "Plis sélectionnés": ("Sélectionnée", "sum")}))
    resume["Fréquence sélection (%)"] = (
        100 * resume["Plis sélectionnés"] / resume["Plis disponibles"])
    return detail, resume


def executer(scenario):
    if scenario not in {"modele", "config"}:
        raise ValueError("Le scénario doit valoir 'modele' ou 'config'.")

    data_dir = PROJECT_ROOT / f"data_prep_{scenario}_cv_pipeline"
    reference_dir = PROJECT_ROOT / f"resultats_{scenario}_cv_pipeline"
    output_dir = PROJECT_ROOT / f"resultats_{scenario}_feature_selection_cv_pipeline"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Partitions versionnées absentes : {data_dir}")
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"Résultats de référence absents : {reference_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide; aucun résultat ne sera écrasé: "
            f"{output_dir}"
        )

    X_train = lire(data_dir, "X_train_raw.csv")
    X_test = lire(data_dir, "X_test_raw.csv")
    y_train = lire(data_dir, "y_train.csv")["Prix_HT"]
    y_test = lire(data_dir, "y_test.csv")["Prix_HT"]
    groups_train = lire(data_dir, "groups_train.csv")["groupe"]
    groups_test = lire(data_dir, "groups_test.csv")["groupe"]
    reference = lire(reference_dir, "comparaison_modeles.csv")

    if not (len(X_train) == len(y_train) == len(groups_train)):
        raise ValueError("Les partitions d'entraînement ne sont pas alignées.")
    if not (len(X_test) == len(y_test) == len(groups_test)):
        raise ValueError("Les partitions de test ne sont pas alignées.")
    if set(groups_train) & set(groups_test):
        raise ValueError("Les groupes train et test se recoupent.")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Les colonnes train et test diffèrent.")

    required = set(NUM_COLS + CAT_COLS + ["Etat_Reconditionne"])
    if required - set(X_train.columns):
        raise ValueError(f"Colonnes requises absentes : {sorted(required - set(X_train.columns))}")
    if scenario == "config":
        groups_from_features = X_test["CPU"].astype(str) + " | " + X_test["GPU"].astype(str)
        if not np.array_equal(groups_from_features.to_numpy(),
                              groups_test.astype(str).to_numpy()):
            raise ValueError("Les groupes CONFIG du test ne correspondent pas aux paires CPU/GPU.")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Le dossier de sortie n'est pas vide : {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cv = GroupKFold(n_splits=N_SPLITS)
    lignes = []
    estimateurs = {}
    for strategie in SELECTORS:
        for experience in EXPERIENCES:
            cible = y_train
            for nom_modele, (estimateur, grille, famille) in creer_modeles().items():
                modele, grille_pipeline = construire(
                    estimateur, grille, experience, famille, strategie)
                recherche = GridSearchCV(
                    modele, grille_pipeline, cv=cv,
                    scoring="neg_mean_absolute_error", n_jobs=1, refit=True,
                )
                debut = time.time()
                recherche.fit(X_train, cible, groups=groups_train)
                duree = round(time.time() - debut, 1)
                prediction = recherche.predict(X_test)
                ligne = {
                    "Scénario": scenario,
                    "Sélection": strategie,
                    "Expérience": experience,
                    "Modèle": nom_modele,
                    "MAE validation croisée (€)": -recherche.best_score_,
                    **metriques(y_test, prediction),
                    "Meilleurs paramètres": str(recherche.best_params_),
                    "Durée (s)": duree,
                }
                lignes.append(ligne)
                estimateurs[(strategie, experience, nom_modele)] = (
                    recherche.best_estimator_, prediction, recherche.best_params_)
                print(
                    f"{scenario} | {strategie} | {experience} | {nom_modele} | "
                    f"CV MAE={-recherche.best_score_:.2f} € | "
                    f"test MAE={ligne['MAE test (€)']:.2f} €"
                )

    reference = reference.copy()
    reference.insert(0, "Scénario", scenario)
    reference.insert(1, "Sélection", "Toutes les caractéristiques")
    nouvelles = pd.DataFrame(lignes)
    comparaison = pd.concat([reference, nouvelles], ignore_index=True, sort=False)

    meilleur_reference = reference.sort_values(
        "MAE validation croisée (€)").iloc[0]
    meilleure_selection = nouvelles.sort_values(
        "MAE validation croisée (€)").iloc[0]
    cle = (meilleure_selection["Sélection"], meilleure_selection["Expérience"],
           meilleure_selection["Modèle"])
    meilleur_estimateur, prediction_meilleure, _ = estimateurs[cle]
    resume = pd.DataFrame([
        {
            "Scénario": scenario,
            "Type": "Référence toutes caractéristiques",
            "Sélection": meilleur_reference["Sélection"],
            "Expérience": meilleur_reference["Expérience"],
            "Modèle": meilleur_reference["Modèle"],
            "MAE validation croisée (€)": meilleur_reference["MAE validation croisée (€)"],
            "MAE test (€)": meilleur_reference["MAE test (€)"],
            "RMSE test (€)": meilleur_reference["RMSE test (€)"],
            "R2 test": meilleur_reference["R2 test"],
            "MAPE test (%)": meilleur_reference["MAPE test (%)"],
            "Meilleurs paramètres": meilleur_reference["Meilleurs paramètres"],
        },
        {
            "Scénario": scenario,
            "Type": "Meilleure sélection, choisie par CV",
            "Sélection": meilleure_selection["Sélection"],
            "Expérience": meilleure_selection["Expérience"],
            "Modèle": meilleure_selection["Modèle"],
            "MAE validation croisée (€)": meilleure_selection["MAE validation croisée (€)"],
            "MAE test (€)": meilleure_selection["MAE test (€)"],
            "RMSE test (€)": meilleure_selection["RMSE test (€)"],
            "R2 test": meilleure_selection["R2 test"],
            "MAPE test (%)": meilleure_selection["MAPE test (%)"],
            "Meilleurs paramètres": meilleure_selection["Meilleurs paramètres"],
        },
    ])

    detail_stabilite, frequence_stabilite = stabilite_selection(
        X_train, y_train, groups_train, scenario)
    pipeline_final = (meilleur_estimateur.regressor_
                      if hasattr(meilleur_estimateur, "regressor_")
                      else meilleur_estimateur)
    preprocesseur_final = pipeline_final.named_steps["pretraitement"]
    selecteur_final = pipeline_final.named_steps["selection"]
    variables_finales = preprocesseur_final.get_feature_names_out()[
        selecteur_final.get_support()]
    variables_df = pd.DataFrame({
        "Sélection": meilleure_selection["Sélection"],
        "Expérience": meilleure_selection["Expérience"],
        "Modèle": meilleure_selection["Modèle"],
        "Variable encodée": variables_finales,
        "Variable source": [nom_variable_origine(nom) for nom in variables_finales],
    })

    predictions_df = pd.DataFrame({
        "Index partition test": np.arange(len(X_test)),
        "Groupe": groups_test.astype(str).to_numpy(),
        "Prix réel (€)": y_test.to_numpy(),
        "Prix prédit (€)": prediction_meilleure,
        "Erreur absolue (€)": np.abs(y_test.to_numpy() - prediction_meilleure),
        "CPU": X_test["CPU"].astype(str).to_numpy(),
        "GPU": X_test["GPU"].astype(str).to_numpy(),
    })

    for nom in OUTPUT_FILES:
        if (output_dir / nom).exists():
            raise FileExistsError(f"Refus d'écraser un résultat : {output_dir / nom}")

    comparaison.to_csv(output_dir / "comparaison_selection.csv",
                       index=False, encoding="utf-8")
    frequence_stabilite.to_csv(
        output_dir / "stabilite_selection.csv", index=False, encoding="utf-8")
    detail_stabilite.to_csv(
        output_dir / "selection_par_pli.csv", index=False, encoding="utf-8")
    resume.to_csv(output_dir / "resume_selection.csv", index=False, encoding="utf-8")
    variables_df.to_csv(output_dir / "variables_meilleure_selection.csv",
                        index=False, encoding="utf-8")
    predictions_df.to_csv(
        output_dir / "predictions_test_meilleure_selection.csv",
        index=False, encoding="utf-8",
    )
    joblib.dump(meilleur_estimateur, output_dir / "meilleur_modele_selection.joblib")

    print(f"\nMeilleure référence CV : {meilleur_reference['Modèle']} / "
          f"{meilleur_reference['Expérience']} | "
          f"MAE CV={meilleur_reference['MAE validation croisée (€)']:.2f} €")
    print(f"Meilleure sélection CV : {meilleure_selection['Sélection']} / "
          f"{meilleure_selection['Modèle']} / {meilleure_selection['Expérience']} | "
          f"MAE CV={meilleure_selection['MAE validation croisée (€)']:.2f} €")
    print(f"Sorties : {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("modele", "config"), required=True)
    args = parser.parse_args()
    executer(args.scenario)


if __name__ == "__main__":
    main()

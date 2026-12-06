#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modelisation_prix.py
Volet 1 : prédiction du Prix HT d'un laptop (régression).

Prérequis : avoir lancé pretraitement.py (dossier data_prep_<scénario>/ présent).

Étapes :
  1. Chargement des données préparées (+ groupes)
  2. Deux expériences : cible Prix_HT (brute) et cible log (retour en euros automatique)
  3. Comparaison de modèles : Baseline, Ridge, Random Forest, XGBoost, LightGBM
     - réglage des hyperparamètres par GroupKFold (aucun groupe partagé entre plis)
     - choix du meilleur modèle sur la VALIDATION CROISÉE (jamais sur le test)
  4. Évaluation finale sur le test (MAE, RMSE, R², MAPE en euros)
  5. Analyse des erreurs (par état, par CPU) et importance des variables
  6. Sauvegarde des résultats, des figures et du meilleur modèle

Installation si besoin : pip install xgboost lightgbm matplotlib
"""

import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# PARAMÈTRES
# ----------------------------------------------------------------------------
SCENARIO = "config"            # "modele" ou "config" (doit correspondre à pretraitement.py)
DATA_DIR = f"data_prep_{SCENARIO}"
OUT_DIR = f"resultats_{SCENARIO}"
SEED = 42
N_SPLITS = 5
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. CHARGEMENT
# ----------------------------------------------------------------------------
def lire(nom):
    return pd.read_csv(os.path.join(DATA_DIR, nom), encoding="utf-8")

X_tr_arb, X_te_arb = lire("X_train.csv"), lire("X_test.csv")
X_tr_lin, X_te_lin = lire("X_train_scaled.csv"), lire("X_test_scaled.csv")
y_tr, y_te = lire("y_train.csv")["Prix_HT"], lire("y_test.csv")["Prix_HT"]
g_tr = lire("groups_train.csv")["groupe"]

print(f"Scénario : découpage par '{SCENARIO}'")
print(f"Train : {len(X_tr_arb)} lignes | Test : {len(X_te_arb)} lignes | "
      f"groupes train : {g_tr.nunique()}")

# ----------------------------------------------------------------------------
# 2. MODÈLES ET GRILLES D'HYPERPARAMÈTRES (petites grilles, volontairement)
# ----------------------------------------------------------------------------
MODELES = {
    # nom : (estimateur, grille, version des données)
    "Baseline (moyenne)": (DummyRegressor(strategy="mean"), {}, "arbres"),
    "Ridge": (Ridge(), {"alpha": [0.1, 1.0, 10.0]}, "lineaire"),
    "Random Forest": (
        RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        {"max_depth": [None, 10], "min_samples_leaf": [1, 5]}, "arbres"),
    "XGBoost": (
        XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, verbosity=0),
        {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]}, "arbres"),
    "LightGBM": (
        LGBMRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, verbose=-1),
        {"num_leaves": [15, 31], "learning_rate": [0.05, 0.1]}, "arbres"),
}

EXPERIENCES = ["Prix_HT", "log_Prix_HT"]   # Expérience 1 : cible brute | Expérience 2 : cible log


def construire(estimateur, grille, experience):
    """Expérience 2 : on entraîne sur log1p(prix) et on revient en euros avec expm1.
    Le score de validation croisée reste donc toujours exprimé en euros."""
    if experience == "log_Prix_HT":
        estimateur = TransformedTargetRegressor(
            regressor=estimateur, func=np.log1p, inverse_func=np.expm1)
        grille = {f"regressor__{k}": v for k, v in grille.items()}
    return estimateur, grille


def metriques(y_vrai, y_pred):
    return {
        "MAE (€)": mean_absolute_error(y_vrai, y_pred),
        "RMSE (€)": np.sqrt(mean_squared_error(y_vrai, y_pred)),
        "R2": r2_score(y_vrai, y_pred),
        "MAPE (%)": 100 * mean_absolute_percentage_error(y_vrai, y_pred),
    }


# ----------------------------------------------------------------------------
# 3 + 4. ENTRAÎNEMENT (GroupKFold) PUIS ÉVALUATION SUR LE TEST
# ----------------------------------------------------------------------------
cv = GroupKFold(n_splits=N_SPLITS)
lignes, modeles_finaux, predictions = [], {}, {}

for experience in EXPERIENCES:
    print(f"\n=== Expérience : cible = {experience} ===")
    for nom, (estim, grille, donnees) in MODELES.items():
        X_tr = X_tr_lin if donnees == "lineaire" else X_tr_arb
        X_te = X_te_lin if donnees == "lineaire" else X_te_arb
        modele, param_grid = construire(estim, grille, experience)

        debut = time.time()
        recherche = GridSearchCV(modele, param_grid or {}, cv=cv,
                                 scoring="neg_mean_absolute_error",
                                 n_jobs=1, refit=True)
        recherche.fit(X_tr, y_tr, groups=g_tr)
        duree = time.time() - debut

        y_pred = recherche.predict(X_te)
        res = metriques(y_te, y_pred)
        res.update({"Expérience": experience, "Modèle": nom,
                    "MAE validation croisée (€)": -recherche.best_score_,
                    "Meilleurs paramètres": str(recherche.best_params_),
                    "Durée (s)": round(duree, 1)})
        lignes.append(res)
        modeles_finaux[(experience, nom)] = (recherche.best_estimator_, donnees)
        predictions[(experience, nom)] = y_pred
        print(f"{nom:20s} | MAE CV {-recherche.best_score_:7.1f} € | "
              f"MAE test {res['MAE (€)']:7.1f} € | R² {res['R2']:.4f} | {duree:5.1f}s")

resultats = pd.DataFrame(lignes)[
    ["Expérience", "Modèle", "MAE validation croisée (€)", "MAE (€)", "RMSE (€)",
     "R2", "MAPE (%)", "Durée (s)", "Meilleurs paramètres"]]
resultats = resultats.rename(columns={"MAE (€)": "MAE test (€)", "RMSE (€)": "RMSE test (€)",
                                      "R2": "R2 test", "MAPE (%)": "MAPE test (%)"})
resultats.to_csv(os.path.join(OUT_DIR, "comparaison_modeles.csv"),
                 index=False, encoding="utf-8")

# Meilleur modèle : choisi sur la validation croisée (jamais sur le test)
meilleur = resultats.sort_values("MAE validation croisée (€)").iloc[0]
cle = (meilleur["Expérience"], meilleur["Modèle"])
best_model, best_donnees = modeles_finaux[cle]
y_pred_best = predictions[cle]
print(f"\nMeilleur modèle (validation croisée) : {cle[1]} | cible {cle[0]}")
print(f"Test : MAE {meilleur['MAE test (€)']:.1f} € | RMSE {meilleur['RMSE test (€)']:.1f} € | "
      f"R² {meilleur['R2 test']:.4f} | MAPE {meilleur['MAPE test (%)']:.2f} %")

joblib.dump(best_model, os.path.join(OUT_DIR, "meilleur_modele.joblib"))

# ----------------------------------------------------------------------------
# 5. ANALYSE DES ERREURS
# ----------------------------------------------------------------------------
analyse = X_te_arb.copy()
analyse["Prix réel"] = y_te.values
analyse["Prix prédit"] = y_pred_best
analyse["Erreur abs (€)"] = (analyse["Prix réel"] - analyse["Prix prédit"]).abs()
analyse["Erreur relative (%)"] = 100 * analyse["Erreur abs (€)"] / analyse["Prix réel"]
analyse["État"] = np.where(analyse["Etat_Reconditionne"] == 1, "Reconditionné", "Neuf")

cols_cpu = [c for c in analyse.columns if c.startswith("CPU_")]
analyse["CPU"] = analyse[cols_cpu].idxmax(axis=1).str.replace("CPU_", "", regex=False)
# CPU jamais vu en train (scénario "config") -> toutes les colonnes CPU_ à 0
analyse.loc[analyse[cols_cpu].sum(axis=1) == 0, "CPU"] = "CPU inconnu du train"

analyse[["Prix réel", "Prix prédit", "Erreur abs (€)", "Erreur relative (%)",
         "État", "CPU"]].to_csv(os.path.join(OUT_DIR, "predictions_test.csv"),
                                index=False, encoding="utf-8")

par_etat = analyse.groupby("État")[["Erreur abs (€)", "Erreur relative (%)"]].mean().round(2)
par_cpu = (analyse.groupby("CPU")[["Erreur abs (€)", "Erreur relative (%)"]].mean()
           .round(2).join(analyse.groupby("CPU").size().rename("Nb lignes"))
           .sort_values("Erreur abs (€)", ascending=False))
par_etat.to_csv(os.path.join(OUT_DIR, "erreurs_par_etat.csv"), encoding="utf-8")
par_cpu.to_csv(os.path.join(OUT_DIR, "erreurs_par_cpu.csv"), encoding="utf-8")
print("\nErreur moyenne par état :\n", par_etat)
print("\nErreur moyenne par CPU :\n", par_cpu)

# ----------------------------------------------------------------------------
# 6. FIGURES
# ----------------------------------------------------------------------------
# a) Comparaison des modèles (MAE test)
fig, ax = plt.subplots(figsize=(9, 4.5))
pivot = resultats.pivot(index="Modèle", columns="Expérience", values="MAE test (€)")
pivot = pivot.loc[list(MODELES.keys())]
pivot.plot(kind="bar", ax=ax, rot=20)
ax.set_ylabel("MAE sur le test (€)")
ax.set_title(f"Comparaison des modèles (découpage par '{SCENARIO}')")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_comparaison_modeles.png"), dpi=150)
plt.close()

# b) Prix prédit vs prix réel
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(analyse["Prix réel"], analyse["Prix prédit"], s=6, alpha=0.4)
lim = [0, max(analyse["Prix réel"].max(), analyse["Prix prédit"].max())]
ax.plot(lim, lim, "r--", linewidth=1)
ax.set_xlabel("Prix HT réel (€)")
ax.set_ylabel("Prix HT prédit (€)")
ax.set_title(f"{cle[1]} : prédit vs réel")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_predit_vs_reel.png"), dpi=150)
plt.close()

# c) Importance des variables (si le modèle en fournit une)
modele_interne = getattr(best_model, "regressor_", best_model)
if hasattr(modele_interne, "feature_importances_"):
    noms = list(X_te_arb.columns if best_donnees == "arbres" else X_te_lin.columns)
    imp = pd.Series(modele_interne.feature_importances_, index=noms).sort_values()
    imp.to_csv(os.path.join(OUT_DIR, "importance_variables.csv"), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.tail(15).plot(kind="barh", ax=ax)
    ax.set_title(f"Importance des variables ({cle[1]})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_importance_variables.png"), dpi=150)
    plt.close()

print(f"\nTous les résultats sont dans '{OUT_DIR}/'.")
print("Rappel : le découpage par 'modele' donne un score élevé car toutes les "
      "configurations CPU+GPU du test existent déjà dans le train. "
      "Lance aussi SCENARIO = 'config' pour le test strict.")
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
residus_intervalles.py
Volet 1 (suite) : analyse des résidus + intervalles de prédiction.

Prérequis : avoir lancé pretraitement.py ET modelisation_prix.py
            (dossiers data_prep_<scénario>/ et resultats_<scénario>/ présents).

Partie A - Résidus (résidu = prix réel - prix prédit, modèle choisi par modelisation_prix.py)
  histogramme, résidus vs prix prédit, résidus par tranche de prix et par état

Partie B - Intervalles de prédiction à 90 %
  - régression quantile LightGBM (quantiles 5 % et 95 %)
  - calibration "conformalisée" (CQR) sur des groupes de calibration mis de côté
    pour corriger la couverture, qui est souvent trop faible avec les quantiles seuls
  - évaluation : couverture (part des prix réels dans l'intervalle), largeur moyenne,
    par état et par CPU

Sorties dans resultats_<scénario>/ :
  residus_par_tranche.csv, residus_par_etat.csv, intervalles_test.csv,
  couverture_intervalles.csv, fig_residus.png, fig_intervalles.png
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# PARAMÈTRES
# ----------------------------------------------------------------------------
SCENARIO = "config"            # "modele" ou "config" (comme dans les scripts précédents)
DATA_DIR = f"data_prep_{SCENARIO}"
OUT_DIR = f"resultats_{SCENARIO}"
SEED = 42
NIVEAU = 0.90                  # niveau de confiance visé (90 %)
ALPHA = 1 - NIVEAU
CALIB_SIZE = 0.20              # part des groupes du train réservée à la calibration


def lire(nom, dossier=DATA_DIR):
    return pd.read_csv(os.path.join(dossier, nom), encoding="utf-8")


def chemin(nom):
    return os.path.join(OUT_DIR, nom)


# ----------------------------------------------------------------------------
# 1. CHARGEMENT
# ----------------------------------------------------------------------------
X_tr, X_te = lire("X_train.csv"), lire("X_test.csv")
y_tr, y_te = lire("y_train.csv")["Prix_HT"], lire("y_test.csv")["Prix_HT"]
g_tr = lire("groups_train.csv")["groupe"]
pred = lire("predictions_test.csv", OUT_DIR)       # produit par modelisation_prix.py

assert len(pred) == len(y_te), "predictions_test.csv ne correspond pas au jeu de test"
print(f"Scénario : '{SCENARIO}' | Train : {len(X_tr)} | Test : {len(X_te)}")

# ----------------------------------------------------------------------------
# PARTIE A - ANALYSE DES RÉSIDUS
# ----------------------------------------------------------------------------
pred["Résidu (€)"] = pred["Prix réel"] - pred["Prix prédit"]      # > 0 : modèle sous-estime
pred["Tranche de prix prédit"] = pd.qcut(
    pred["Prix prédit"], 4, labels=["T1 (bas)", "T2", "T3", "T4 (haut)"])

res = pred["Résidu (€)"]
print("\n--- Résidus ---")
print(f"Moyenne (biais) : {res.mean():.2f} € | Écart-type : {res.std():.2f} € | "
      f"Asymétrie : {res.skew():.2f}")

par_tranche = pred.groupby("Tranche de prix prédit", observed=True).agg(
    **{"Prix prédit moyen (€)": ("Prix prédit", "mean"),
       "Biais moyen (€)": ("Résidu (€)", "mean"),
       "MAE (€)": ("Erreur abs (€)", "mean"),
       "Erreur relative (%)": ("Erreur relative (%)", "mean"),
       "Nb lignes": ("Résidu (€)", "size")}).round(2)
par_etat = pred.groupby("État").agg(
    **{"Biais moyen (€)": ("Résidu (€)", "mean"),
       "Écart-type résidus (€)": ("Résidu (€)", "std"),
       "MAE (€)": ("Erreur abs (€)", "mean"),
       "Nb lignes": ("Résidu (€)", "size")}).round(2)
par_tranche.to_csv(chemin("residus_par_tranche.csv"), encoding="utf-8")
par_etat.to_csv(chemin("residus_par_etat.csv"), encoding="utf-8")
print("\nPar tranche de prix prédit :\n", par_tranche)
print("\nPar état :\n", par_etat)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
axes[0].hist(res, bins=50, edgecolor="white")
axes[0].axvline(0, color="r", linestyle="--")
axes[0].set_xlabel("Résidu = réel - prédit (€)")
axes[0].set_ylabel("Nombre de laptops")
axes[0].set_title("Distribution des résidus")

couleurs = np.where(pred["État"] == "Reconditionné", "tab:orange", "tab:blue")
axes[1].scatter(pred["Prix prédit"], res, s=6, alpha=0.4, c=couleurs)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set_xlabel("Prix HT prédit (€)")
axes[1].set_ylabel("Résidu (€)")
axes[1].set_title("Résidus vs prédictions (orange = reconditionné)")

groupes = [g["Résidu (€)"].values for _, g in
           pred.groupby("Tranche de prix prédit", observed=True)]
axes[2].boxplot(groupes, showfliers=False)
axes[2].set_xticklabels(list(par_tranche.index))
axes[2].axhline(0, color="r", linestyle="--")
axes[2].set_ylabel("Résidu (€)")
axes[2].set_title("Résidus par tranche de prix prédit")
plt.tight_layout()
plt.savefig(chemin("fig_residus.png"), dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# PARTIE B - INTERVALLES DE PRÉDICTION (régression quantile + calibration CQR)
# ----------------------------------------------------------------------------
# a) Découpage du train en "fit" et "calibration", PAR GROUPES (pas de fuite)
gss = GroupShuffleSplit(n_splits=1, test_size=CALIB_SIZE, random_state=SEED)
idx_fit, idx_cal = next(gss.split(X_tr, y_tr, groups=g_tr))
X_fit, y_fit = X_tr.iloc[idx_fit], y_tr.iloc[idx_fit]
X_cal, y_cal = X_tr.iloc[idx_cal], y_tr.iloc[idx_cal]
print(f"\n--- Intervalles à {int(NIVEAU * 100)} % ---")
print(f"Fit : {len(X_fit)} lignes | Calibration : {len(X_cal)} lignes (groupes distincts)")


def modele_quantile(q):
    return LGBMRegressor(objective="quantile", alpha=q, n_estimators=300,
                         learning_rate=0.05, num_leaves=15, min_child_samples=20,
                         random_state=SEED, n_jobs=-1, verbose=-1)


# b) Deux modèles quantiles : borne basse (5 %) et borne haute (95 %)
m_bas = modele_quantile(ALPHA / 2).fit(X_fit, y_fit)
m_haut = modele_quantile(1 - ALPHA / 2).fit(X_fit, y_fit)

# c) Intervalles bruts sur le test (en forçant bas <= haut)
bas_brut = np.minimum(m_bas.predict(X_te), m_haut.predict(X_te))
haut_brut = np.maximum(m_bas.predict(X_te), m_haut.predict(X_te))

# d) Calibration conformalisée (CQR) : on mesure de combien les intervalles
#    ratent les prix de la calibration, puis on élargit du quantile de ces écarts
cal_bas = np.minimum(m_bas.predict(X_cal), m_haut.predict(X_cal))
cal_haut = np.maximum(m_bas.predict(X_cal), m_haut.predict(X_cal))
scores = np.maximum(cal_bas - y_cal.values, y_cal.values - cal_haut)
n = len(scores)
niveau_q = min(1.0, np.ceil((n + 1) * NIVEAU) / n)
correction = np.quantile(scores, niveau_q)
print(f"Correction de calibration : {correction:+.1f} € de chaque côté")

bas_cal = np.maximum(bas_brut - correction, 0)       # un prix HT ne peut pas être négatif
haut_cal = haut_brut + correction

# e) Évaluation sur le test
y_vrai = y_te.values
def evaluer(bas, haut):
    dedans = (y_vrai >= bas) & (y_vrai <= haut)
    return dedans, (haut - bas)

dedans_brut, larg_brut = evaluer(bas_brut, haut_brut)
dedans_cal, larg_cal = evaluer(bas_cal, haut_cal)

inter = pred[["Prix réel", "Prix prédit", "État", "CPU"]].copy()
inter["Borne basse brute (€)"] = bas_brut
inter["Borne haute brute (€)"] = haut_brut
inter["Borne basse calibrée (€)"] = bas_cal
inter["Borne haute calibrée (€)"] = haut_cal
inter["Dans l'intervalle calibré"] = dedans_cal
inter["Largeur calibrée (€)"] = larg_cal
inter.round(2).to_csv(chemin("intervalles_test.csv"), index=False, encoding="utf-8")

lignes = [
    {"Groupe": "Global", "Nb lignes": len(inter),
     "Couverture brute (%)": 100 * dedans_brut.mean(),
     "Couverture calibrée (%)": 100 * dedans_cal.mean(),
     "Largeur brute (€)": larg_brut.mean(),
     "Largeur calibrée (€)": larg_cal.mean()}]
for colonne in ["État", "CPU"]:
    for valeur in sorted(inter[colonne].unique()):
        m = (inter[colonne] == valeur).values
        lignes.append({"Groupe": f"{colonne} = {valeur}", "Nb lignes": int(m.sum()),
                       "Couverture brute (%)": 100 * dedans_brut[m].mean(),
                       "Couverture calibrée (%)": 100 * dedans_cal[m].mean(),
                       "Largeur brute (€)": larg_brut[m].mean(),
                       "Largeur calibrée (€)": larg_cal[m].mean()})
couverture = pd.DataFrame(lignes).round(2)
couverture.to_csv(chemin("couverture_intervalles.csv"), index=False, encoding="utf-8")
print(f"\nObjectif de couverture : {int(NIVEAU * 100)} %")
print(couverture.to_string(index=False))

# ----------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# a) 120 laptops du test tirés au hasard, triés par prix prédit
echantillon = inter.sample(n=min(120, len(inter)), random_state=SEED)
echantillon = echantillon.sort_values("Prix prédit").reset_index(drop=True)
x = np.arange(len(echantillon))
axes[0].fill_between(x, echantillon["Borne basse calibrée (€)"],
                     echantillon["Borne haute calibrée (€)"], alpha=0.3,
                     label=f"Intervalle {int(NIVEAU * 100)} % (calibré)")
axes[0].plot(x, echantillon["Prix prédit"], color="tab:blue", label="Prix prédit")
manque = ~echantillon["Dans l'intervalle calibré"].values
axes[0].scatter(x[~manque], echantillon["Prix réel"][~manque], s=12, color="green",
                label="Prix réel (dans l'intervalle)")
axes[0].scatter(x[manque], echantillon["Prix réel"][manque], s=22, color="red",
                label="Prix réel (hors intervalle)")
axes[0].set_xlabel("Laptops du test (triés par prix prédit)")
axes[0].set_ylabel("Prix HT (€)")
axes[0].set_title("Intervalles de prédiction (échantillon de 120)")
axes[0].legend(fontsize=8)

# b) Couverture par état : brute vs calibrée
c_etat = couverture[couverture["Groupe"].isin(["Global", "État = Neuf", "État = Reconditionné"])]
pos = np.arange(len(c_etat))
axes[1].bar(pos - 0.2, c_etat["Couverture brute (%)"], width=0.4, label="Brute")
axes[1].bar(pos + 0.2, c_etat["Couverture calibrée (%)"], width=0.4, label="Calibrée")
axes[1].axhline(100 * NIVEAU, color="r", linestyle="--", label=f"Objectif {int(NIVEAU * 100)} %")
axes[1].set_xticks(pos)
axes[1].set_xticklabels([g.replace("État = ", "") for g in c_etat["Groupe"]])
axes[1].set_ylabel("Couverture sur le test (%)")
axes[1].set_ylim(0, 105)
axes[1].set_title("Couverture des intervalles")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(chemin("fig_intervalles.png"), dpi=150)
plt.close()

print(f"\nFichiers créés dans '{OUT_DIR}/' : residus_par_tranche.csv, residus_par_etat.csv, "
      "intervalles_test.csv, couverture_intervalles.csv, fig_residus.png, fig_intervalles.png")
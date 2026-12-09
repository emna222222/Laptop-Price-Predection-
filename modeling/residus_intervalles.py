#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse des résidus et intervalles CQR sur les partitions _cv_pipeline.

MODELE : calibration conforme par ligne et analyse complémentaire par groupe.
CONFIG : analyse exploratoire, sans garantie de couverture à 90 %.

Prérequis : avoir préparé les partitions et exécuté modelisation_prix.py pour
le même scénario. Les résultats d'intervalle sont écrits dans un dossier
versionné distinct; un dossier de sortie non vide n'est jamais réutilisé.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ----------------------------------------------------------------------------
# PARAMÈTRES
# ----------------------------------------------------------------------------
SCENARIO = "config"            # "modele" ou "config"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / f"data_prep_{SCENARIO}_cv_pipeline"
MODEL_DIR = PROJECT_ROOT / f"resultats_{SCENARIO}_cv_pipeline"
OUT_DIR = PROJECT_ROOT / f"resultats_{SCENARIO}_intervalles_cv_pipeline"
SEED = 42
NIVEAU = 0.90
CALIB_SIZE = 0.20

NUM_COLS = ["Score CPU", "Cœurs", "Threads", "TDP (W)", "Cache (MB)",
            "Score GPU", "VRAM (GB)", "Mois"]
CAT_COLS = ["CPU", "GPU"]
BIN_COLS = ["Etat_Reconditionne"]

OUTPUT_FILES = (
    "residus_par_tranche.csv",
    "residus_par_etat.csv",
    "intervalles_test.csv",
    "couverture_intervalles.csv",
    "couverture_par_groupe.csv",
    "provenance_intervalles.csv",
    "fig_residus.png",
    "fig_intervalles.png",
)


def lire(nom, dossier=DATA_DIR):
    return pd.read_csv(dossier / nom, encoding="utf-8")


def quantile_conforme(scores, niveau):
    """Retourne la statistique d'ordre conforme finie-échantillon exacte."""
    valeurs = np.sort(np.asarray(scores, dtype=float))
    if valeurs.size == 0:
        raise ValueError("Aucun score de calibration disponible.")
    if not np.isfinite(valeurs).all():
        raise ValueError("Les scores de calibration doivent être finis.")
    rang = int(np.ceil((valeurs.size + 1) * niveau))
    if rang > valeurs.size:
        return np.inf, rang
    return float(valeurs[rang - 1]), rang


def appliquer_correction(bas, haut, correction):
    # Une correction négative est ramenée à zéro : elle ne rétrécit pas
    # l'intervalle et conserve une couverture au moins aussi conservatrice.
    correction_appliquee = max(0.0, correction)
    bas_corrige = np.maximum(np.asarray(bas, dtype=float) - correction_appliquee, 0)
    haut_corrige = np.asarray(haut, dtype=float) + correction_appliquee
    return bas_corrige, haut_corrige, correction_appliquee


def verifier_numerique(nom, valeurs, attendues):
    valeurs = pd.to_numeric(valeurs, errors="raise").to_numpy(dtype=float)
    attendues = np.asarray(attendues, dtype=float)
    if valeurs.shape != attendues.shape or not np.allclose(
            valeurs, attendues, rtol=1e-7, atol=1e-6, equal_nan=False):
        raise ValueError(
            f"Les valeurs de '{nom}' ne correspondent pas aux partitions "
            "et au modèle fournis; provenance ou ordre des lignes incohérent."
        )


def modele_quantile(quantile):
    preprocesseur = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
        remainder="passthrough",
    )
    estimateur = LGBMRegressor(
        objective="quantile", alpha=quantile, n_estimators=300,
        learning_rate=0.05, num_leaves=15, min_child_samples=20,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    return Pipeline([("pretraitement", preprocesseur), ("modele", estimateur)])


def resumer_intervalles(libelle, masque, vrai, bas_brut, haut_brut,
                        bas_cal, haut_cal, interpretation):
    couvert_brut = (vrai >= bas_brut) & (vrai <= haut_brut)
    couvert_cal = (vrai >= bas_cal) & (vrai <= haut_cal)
    largeur_brute = haut_brut - bas_brut
    largeur_cal = haut_cal - bas_cal
    return {
        "Groupe": libelle,
        "Nb lignes": int(masque.sum()),
        "Couverture brute (%)": 100 * couvert_brut[masque].mean(),
        "Couverture calibrée (%)": 100 * couvert_cal[masque].mean(),
        "Largeur brute moyenne (€)": largeur_brute[masque].mean(),
        "Largeur calibrée moyenne (€)": largeur_cal[masque].mean(),
        "Interprétation": interpretation,
    }


# ----------------------------------------------------------------------------
# 1. VALIDATION DE LA PROVENANCE ET DES PARTITIONS
# ----------------------------------------------------------------------------
if SCENARIO not in {"modele", "config"}:
    raise ValueError("SCENARIO doit valoir 'modele' ou 'config'.")

if not DATA_DIR.is_dir():
    raise FileNotFoundError(f"Partitions versionnées absentes : {DATA_DIR}")
if not MODEL_DIR.is_dir():
    raise FileNotFoundError(f"Résultats versionnés du modèle absents : {MODEL_DIR}")

if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
    raise FileExistsError(
        f"Le dossier de sortie n'est pas vide; aucun résultat ne sera écrasé : {OUT_DIR}"
    )

X_tr, X_te = lire("X_train_raw.csv"), lire("X_test_raw.csv")
y_tr = lire("y_train.csv")["Prix_HT"]
y_te = lire("y_test.csv")["Prix_HT"]
g_tr = lire("groups_train.csv")["groupe"]
g_te = lire("groups_test.csv")["groupe"]
pred = lire("predictions_test.csv", MODEL_DIR)
best_model = joblib.load(MODEL_DIR / "meilleur_modele.joblib")

colonnes_requises = set(NUM_COLS + CAT_COLS + BIN_COLS)
for nom, frame in (("X_train_raw.csv", X_tr), ("X_test_raw.csv", X_te)):
    manquantes = colonnes_requises - set(frame.columns)
    if manquantes:
        raise ValueError(f"{nom} ne contient pas les colonnes attendues : {sorted(manquantes)}")
if list(X_tr.columns) != list(X_te.columns):
    raise ValueError("Les colonnes ou leur ordre diffèrent entre X_train_raw et X_test_raw.")

if not (len(X_tr) == len(y_tr) == len(g_tr)):
    raise ValueError("Les lignes de train, cibles et groupes ne sont pas alignées.")
if not (len(X_te) == len(y_te) == len(g_te)):
    raise ValueError("Les lignes de test, cibles et groupes ne sont pas alignées.")
if g_tr.isna().any() or g_te.isna().any():
    raise ValueError("Les groupes contiennent des valeurs manquantes.")
if set(g_tr) & set(g_te):
    raise ValueError("Fuite : un groupe apparaît à la fois dans train et dans test.")

if SCENARIO == "config":
    groupes_train_recalcules = X_tr["CPU"].astype(str) + " | " + X_tr["GPU"].astype(str)
    groupes_recalcules = X_te["CPU"].astype(str) + " | " + X_te["GPU"].astype(str)
    if not np.array_equal(groupes_train_recalcules.to_numpy(), g_tr.astype(str).to_numpy()):
        raise ValueError("Les groupes train ne correspondent pas aux paires CPU/GPU.")
    if not np.array_equal(groupes_recalcules.to_numpy(), g_te.astype(str).to_numpy()):
        raise ValueError("Les groupes test ne correspondent pas aux paires CPU/GPU.")

colonnes_predictions = {
    "Prix réel", "Prix prédit", "Erreur abs (€)", "Erreur relative (%)", "État", "CPU"
}
if colonnes_predictions - set(pred.columns):
    raise ValueError(
        f"predictions_test.csv incomplet : {sorted(colonnes_predictions - set(pred.columns))}"
    )
if len(pred) != len(y_te):
    raise ValueError("predictions_test.csv ne correspond pas au nombre de lignes du test.")

verifier_numerique("Prix réel", pred["Prix réel"], y_te.to_numpy())
prediction_recalculee = np.asarray(best_model.predict(X_te), dtype=float)
verifier_numerique("Prix prédit", pred["Prix prédit"], prediction_recalculee)
erreur_abs = np.abs(y_te.to_numpy() - prediction_recalculee)
verifier_numerique("Erreur abs (€)", pred["Erreur abs (€)"], erreur_abs)
verifier_numerique(
    "Erreur relative (%)", pred["Erreur relative (%)"],
    100 * erreur_abs / y_te.to_numpy(),
)

etat_attendu = np.where(X_te["Etat_Reconditionne"].to_numpy() == 1,
                        "Reconditionné", "Neuf")
if not np.array_equal(pred["État"].astype(str).to_numpy(), etat_attendu):
    raise ValueError("L'état des lignes de prédictions ne correspond pas au test.")

cpus_connus_train = set(X_tr["CPU"].dropna().astype(str))
cpu_attendu = X_te["CPU"].astype(str).to_numpy()
cpu_attendu = np.where(np.isin(cpu_attendu, list(cpus_connus_train)),
                       cpu_attendu, "CPU inconnu du train")
if not np.array_equal(pred["CPU"].astype(str).to_numpy(), cpu_attendu):
    raise ValueError("Les CPU des prédictions ne correspondent pas au test.")

OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Scénario : {SCENARIO} | Train : {len(X_tr)} lignes | Test : {len(X_te)} lignes")
print(f"Groupes externes disjoints : {g_tr.nunique()} train / {g_te.nunique()} test")

# ----------------------------------------------------------------------------
# PARTIE A - ANALYSE DES RÉSIDUS DU MODÈLE PONCTUEL SÉLECTIONNÉ
# ----------------------------------------------------------------------------
pred = pred.copy()
pred["Résidu (€)"] = pred["Prix réel"] - pred["Prix prédit"]
pred["Tranche de prix prédit"] = pd.qcut(
    pred["Prix prédit"], 4, labels=["T1 (bas)", "T2", "T3", "T4 (haut)"])

res = pred["Résidu (€)"]
par_tranche = pred.groupby("Tranche de prix prédit", observed=True).agg(
    **{"Prix prédit moyen (€)": ("Prix prédit", "mean"),
       "Biais moyen (€)": ("Résidu (€)", "mean"),
       "MAE (€)": ("Erreur abs (€)", "mean"),
       "Erreur relative (%)": ("Erreur relative (%)", "mean"),
       "Nb lignes": ("Résidu (€)", "size")}).round(2).reset_index()
par_etat = pred.groupby("État").agg(
    **{"Biais moyen (€)": ("Résidu (€)", "mean"),
       "Écart-type résidus (€)": ("Résidu (€)", "std"),
       "MAE (€)": ("Erreur abs (€)", "mean"),
       "Nb lignes": ("Résidu (€)", "size")}).round(2).reset_index()

# ----------------------------------------------------------------------------
# PARTIE B - MODÈLES QUANTILES ET CALIBRATION CQR
# ----------------------------------------------------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=CALIB_SIZE, random_state=SEED)
idx_fit, idx_cal = next(gss.split(X_tr, y_tr, groups=g_tr))
X_fit, y_fit = X_tr.iloc[idx_fit], y_tr.iloc[idx_fit]
X_cal, y_cal = X_tr.iloc[idx_cal], y_tr.iloc[idx_cal]
g_fit, g_cal = g_tr.iloc[idx_fit], g_tr.iloc[idx_cal]

if set(g_fit) & set(g_cal) or set(g_fit) & set(g_te) or set(g_cal) & set(g_te):
    raise ValueError("Fuite : les groupes fit, calibration et test doivent être disjoints.")
if not (len(X_fit) == len(y_fit) == len(g_fit)
        and len(X_cal) == len(y_cal) == len(g_cal)):
    raise ValueError("Les lignes fit/calibration, cibles et groupes ne sont pas alignées.")

print(f"Fit : {len(X_fit)} lignes / {g_fit.nunique()} groupes")
print(f"Calibration : {len(X_cal)} lignes / {g_cal.nunique()} groupes")
if SCENARIO == "config":
    print("CONFIG : résultats exploratoires; aucune garantie de couverture à 90 % n'est revendiquée.")

alpha = 1 - NIVEAU
m_bas = modele_quantile(alpha / 2).fit(X_fit, y_fit)
m_haut = modele_quantile(1 - alpha / 2).fit(X_fit, y_fit)

bas_test_brut = np.minimum(m_bas.predict(X_te), m_haut.predict(X_te))
haut_test_brut = np.maximum(m_bas.predict(X_te), m_haut.predict(X_te))
bas_cal_brut = np.minimum(m_bas.predict(X_cal), m_haut.predict(X_cal))
haut_cal_brut = np.maximum(m_bas.predict(X_cal), m_haut.predict(X_cal))

scores_ligne = np.maximum(
    bas_cal_brut - y_cal.to_numpy(),
    y_cal.to_numpy() - haut_cal_brut,
)
correction_ligne_brute, rang_ligne = quantile_conforme(scores_ligne, NIVEAU)
bas_test_cal, haut_test_cal, correction_ligne = appliquer_correction(
    bas_test_brut, haut_test_brut, correction_ligne_brute)
print(f"Correction CQR ligne : {correction_ligne:+.2f} € "
      f"(rang {rang_ligne}/{len(scores_ligne) + 1})")

y_vrai = y_te.to_numpy(dtype=float)
couvert_cal = (y_vrai >= bas_test_cal) & (y_vrai <= haut_test_cal)
largeur_brute = haut_test_brut - bas_test_brut
largeur_cal = haut_test_cal - bas_test_cal

# Composants connus/inédits par rapport aux seules données ayant servi à ajuster
# les modèles quantiles, et non par rapport au train externe complet.
cpu_connus_fit = set(X_fit["CPU"].dropna().astype(str))
gpu_connus_fit = set(X_fit["GPU"].dropna().astype(str))
cpu_connu = X_te["CPU"].astype(str).isin(cpu_connus_fit).to_numpy()
gpu_connu = X_te["GPU"].astype(str).isin(gpu_connus_fit).to_numpy()
statut_composants = np.select(
    [cpu_connu & gpu_connu, ~cpu_connu & gpu_connu,
     cpu_connu & ~gpu_connu],
    ["CPU et GPU connus", "CPU inédit", "GPU inédit"],
    default="CPU et GPU inédits",
)

# MODELE : correction complémentaire fondée sur le score maximal de chaque groupe.
correction_groupe = None
if SCENARIO == "modele":
    scores_par_groupe = pd.DataFrame(
        {"groupe": g_cal.to_numpy(), "score": scores_ligne}
    ).groupby("groupe", sort=False)["score"].max()
    correction_groupe_brute, rang_groupe = quantile_conforme(
        scores_par_groupe.to_numpy(), NIVEAU)
    bas_test_groupe, haut_test_groupe, correction_groupe = appliquer_correction(
        bas_test_brut, haut_test_brut, correction_groupe_brute)
    print(f"Correction CQR max-groupe : {correction_groupe:+.2f} € "
          f"(rang {rang_groupe}/{len(scores_par_groupe) + 1})")

# ----------------------------------------------------------------------------
# 3. RAPPORTS DE COUVERTURE
# ----------------------------------------------------------------------------
interpretation = (
    "CQR ligne; garantie marginale conditionnée à l'échangeabilité des lignes"
    if SCENARIO == "modele"
    else "Exploratoire; aucune garantie de couverture à 90 %"
)

resume = [resumer_intervalles(
    "Global", np.ones(len(y_vrai), dtype=bool), y_vrai,
    bas_test_brut, haut_test_brut, bas_test_cal, haut_test_cal, interpretation)]
for colonne in ("État", "CPU"):
    for valeur in sorted(pred[colonne].astype(str).unique()):
        masque = pred[colonne].astype(str).to_numpy() == valeur
        resume.append(resumer_intervalles(
            f"{colonne} = {valeur}", masque, y_vrai,
            bas_test_brut, haut_test_brut, bas_test_cal, haut_test_cal, interpretation))

if SCENARIO == "config":
    for valeur in sorted(set(statut_composants)):
        masque = statut_composants == valeur
        resume.append(resumer_intervalles(
            f"Composants = {valeur}", masque, y_vrai,
            bas_test_brut, haut_test_brut, bas_test_cal, haut_test_cal,
            "Exploratoire; aucune garantie de couverture à 90 %"))

couverture = pd.DataFrame(resume).round(2)

inter = pd.DataFrame({
    "Index partition test": np.arange(len(X_te)),
    "Groupe": g_te.astype(str).to_numpy(),
    "Prix réel (€)": y_vrai,
    "Prix prédit modèle ponctuel (€)": pred["Prix prédit"].to_numpy(),
    "État": pred["État"].to_numpy(),
    "CPU": X_te["CPU"].astype(str).to_numpy(),
    "GPU": X_te["GPU"].astype(str).to_numpy(),
    "CPU connu du fit quantile": cpu_connu,
    "GPU connu du fit quantile": gpu_connu,
    "Statut composants": statut_composants,
    "Borne basse brute (€)": bas_test_brut,
    "Borne haute brute (€)": haut_test_brut,
    "Borne basse CQR ligne (€)": bas_test_cal,
    "Borne haute CQR ligne (€)": haut_test_cal,
    "Couvert CQR ligne": couvert_cal,
    "Largeur CQR ligne (€)": largeur_cal,
})
if SCENARIO == "modele":
    couvert_groupe = (y_vrai >= bas_test_groupe) & (y_vrai <= haut_test_groupe)
    largeur_groupe = haut_test_groupe - bas_test_groupe
    inter["Borne basse CQR groupe (€)"] = bas_test_groupe
    inter["Borne haute CQR groupe (€)"] = haut_test_groupe
    inter["Couvert CQR groupe"] = couvert_groupe
    inter["Largeur CQR groupe (€)"] = largeur_groupe

lignes_groupes = []
eval_groupes = inter.groupby("Groupe", sort=True)
for nom_groupe, lignes in eval_groupes:
    indices = lignes.index.to_numpy()
    ligne_resume = {
        "Groupe": nom_groupe,
        "Nb lignes": len(lignes),
        "Couverture CQR ligne (%)": 100 * couvert_cal[indices].mean(),
        "Largeur CQR ligne moyenne (€)": largeur_cal[indices].mean(),
        "Statut composants": ", ".join(sorted(set(lignes["Statut composants"]))),
    }
    if SCENARIO == "modele":
        ligne_resume["Couverture CQR groupe (%)"] = (
            100 * couvert_groupe[indices].mean())
        ligne_resume["Groupe entièrement couvert"] = bool(couvert_groupe[indices].all())
        ligne_resume["Largeur CQR groupe moyenne (€)"] = largeur_groupe[indices].mean()
    else:
        ligne_resume["CPU"] = lignes["CPU"].iloc[0]
        ligne_resume["GPU"] = lignes["GPU"].iloc[0]
        ligne_resume["CPU connu du fit"] = bool(lignes["CPU connu du fit quantile"].iloc[0])
        ligne_resume["GPU connu du fit"] = bool(lignes["GPU connu du fit quantile"].iloc[0])
        ligne_resume["Interprétation"] = (
            "Exploratoire; groupe test inédit, couverture descriptive uniquement")
    lignes_groupes.append(ligne_resume)
couverture_groupes = pd.DataFrame(lignes_groupes).round(2)

# ----------------------------------------------------------------------------
# 4. FIGURES ET ÉCRITURE VERSIONNÉE
# ----------------------------------------------------------------------------
fig_res, axes = plt.subplots(1, 3, figsize=(16, 4.8))
axes[0].hist(res, bins=50, edgecolor="white")
axes[0].axvline(0, color="r", linestyle="--")
axes[0].set_xlabel("Résidu = réel - prédit (€)")
axes[0].set_ylabel("Nombre de lignes")
axes[0].set_title("Distribution des résidus")

couleurs = np.where(pred["État"] == "Reconditionné", "tab:orange", "tab:blue")
axes[1].scatter(pred["Prix prédit"], res, s=6, alpha=0.4, c=couleurs)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set_xlabel("Prix HT prédit (€)")
axes[1].set_ylabel("Résidu (€)")
axes[1].set_title("Résidus vs prédictions")

groupes_residus = [g["Résidu (€)"].values for _, g in
                   pred.groupby("Tranche de prix prédit", observed=True)]
axes[2].boxplot(groupes_residus, showfliers=False)
axes[2].set_xticklabels(list(par_tranche["Tranche de prix prédit"]))
axes[2].axhline(0, color="r", linestyle="--")
axes[2].set_ylabel("Résidu (€)")
axes[2].set_title("Résidus par tranche de prix prédit")
fig_res.tight_layout()

echantillon = inter.sample(n=min(120, len(inter)), random_state=SEED)
echantillon = echantillon.sort_values("Prix prédit modèle ponctuel (€)").reset_index(drop=True)
x = np.arange(len(echantillon))
fig_inter, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(
    x, echantillon["Borne basse CQR ligne (€)"],
    echantillon["Borne haute CQR ligne (€)"], alpha=0.3,
    label="Intervalle CQR ligne (exploratoire pour CONFIG)"
    if SCENARIO == "config" else "Intervalle CQR ligne",
)
ax.plot(x, echantillon["Prix prédit modèle ponctuel (€)"],
        color="tab:blue", label="Prédiction du modèle sélectionné")
ax.scatter(x, echantillon["Prix réel (€)"], s=12, color="black", label="Prix réel")
ax.set_xlabel("Lignes de test triées par prix prédit")
ax.set_ylabel("Prix HT (€)")
ax.set_title(f"Intervalles de prédiction — {SCENARIO.upper()}")
ax.legend(fontsize=8)
fig_inter.tight_layout()

for nom in OUTPUT_FILES:
    if (OUT_DIR / nom).exists():
        raise FileExistsError(f"Refus d'écraser un résultat existant : {OUT_DIR / nom}")

par_tranche.to_csv(OUT_DIR / "residus_par_tranche.csv", index=False, encoding="utf-8")
par_etat.to_csv(OUT_DIR / "residus_par_etat.csv", index=False, encoding="utf-8")
inter.round(2).to_csv(OUT_DIR / "intervalles_test.csv", index=False, encoding="utf-8")
couverture.to_csv(OUT_DIR / "couverture_intervalles.csv", index=False, encoding="utf-8")
couverture_groupes.to_csv(
    OUT_DIR / "couverture_par_groupe.csv", index=False, encoding="utf-8")

provenance = pd.DataFrame([
    {"Clé": "Scénario", "Valeur": SCENARIO},
    {"Clé": "Partitions", "Valeur": str(DATA_DIR)},
    {"Clé": "Modèle ponctuel et prédictions", "Valeur": str(MODEL_DIR)},
    {"Clé": "Sorties d'intervalles", "Valeur": str(OUT_DIR)},
    {"Clé": "Niveau nominal (%)", "Valeur": 100 * NIVEAU},
    {"Clé": "Groupes fit", "Valeur": g_fit.nunique()},
    {"Clé": "Groupes calibration", "Valeur": g_cal.nunique()},
    {"Clé": "Groupes test", "Valeur": g_te.nunique()},
    {"Clé": "Correction CQR ligne brute (€)", "Valeur": correction_ligne_brute},
    {"Clé": "Correction CQR ligne appliquée (€)", "Valeur": correction_ligne},
    {"Clé": "Rang conforme ligne", "Valeur": rang_ligne},
    {"Clé": "Méthode d'interprétation", "Valeur": interpretation},
])
if SCENARIO == "modele":
    provenance = pd.concat([provenance, pd.DataFrame([
        {"Clé": "Correction CQR max-groupe brute (€)",
         "Valeur": correction_groupe_brute},
        {"Clé": "Correction CQR max-groupe appliquée (€)",
         "Valeur": correction_groupe},
        {"Clé": "Rang conforme groupe", "Valeur": rang_groupe},
    ])], ignore_index=True)
provenance.to_csv(OUT_DIR / "provenance_intervalles.csv", index=False, encoding="utf-8")

fig_res.savefig(OUT_DIR / "fig_residus.png", dpi=150)
fig_inter.savefig(OUT_DIR / "fig_intervalles.png", dpi=150)
plt.close(fig_res)
plt.close(fig_inter)

print(f"\nCouverture et largeur :\n{couverture.to_string(index=False)}")
print(f"\nRapports sauvegardés dans : {OUT_DIR}")

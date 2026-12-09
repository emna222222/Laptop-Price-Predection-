#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pretraitement.py  (version corrigée / renforcée)
Prétraitement du dataset_2026.csv pour prédire le PRIX HT d'un laptop.

Étapes :
  1. Chargement et vérification rapide
  2. Création de la cible (Prix HT + version log) et de la variable Mois
  3. Choix des colonnes (suppression des identifiants et des fuites de données)
  4. Découpage train/test GROUPÉ (aucun groupe présent des deux côtés)
  5. Encodage des variables catégorielles + normalisation (fit sur le train seulement)
  6. Sauvegarde des jeux de données, des groupes et des préprocesseurs

Nouveautés par rapport à la version précédente :
  - sauvegarde des groupes (groups_train.csv / groups_test.csv) -> nécessaire pour GroupKFold
  - sauvegarde des préprocesseurs ajustés (joblib) -> réutilisables pour de nouvelles prédictions
  - One-Hot avec drop="first" pour la version linéaire (évite la multicolinéarité parfaite)
  - un dossier de sortie par scénario de découpage (modele / config)
  - diagnostic : nombre de lignes distinctes et de configurations CPU+GPU communes train/test
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# PARAMÈTRES (à modifier si besoin)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "dataset_2026.csv"
SEED = 42
TEST_SIZE = 0.20
# "modele" : groupes = ID_Modèle (scénario principal)
# "config" : groupes = combinaison CPU + GPU (test strict : configurations jamais vues)
GROUP_BY = "config"
OUTPUT_DIR = PROJECT_ROOT / f"data_prep_{GROUP_BY}_cv_pipeline"

COL_DATE = "Date de sortie ou de collecte du prix"
COL_PRIX = "Prix (€)"
COL_TVA = "TVA (%)"

NUM_COLS = ["Score CPU", "Cœurs", "Threads", "TDP (W)", "Cache (MB)",
            "Score GPU", "VRAM (GB)", "Mois"]
CAT_COLS = ["CPU", "GPU"]          # variables texte -> One-Hot
BIN_COLS = ["Etat_Reconditionne"]  # variable binaire (0/1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. CHARGEMENT
# ----------------------------------------------------------------------------
df = pd.read_csv(INPUT_FILE, encoding="utf-8")
print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
print(f"Valeurs manquantes : {df.isnull().sum().sum()} | Doublons : {df.duplicated().sum()}")

# ----------------------------------------------------------------------------
# 2. CRÉATION DE LA CIBLE ET DES NOUVELLES VARIABLES
# ----------------------------------------------------------------------------
# Cible : prix hors taxes (neutralise l'effet du pays) et sa version logarithmique
# Pour revenir en euros après une prédiction sur le log : np.expm1(prediction)
df["Prix_HT"] = df[COL_PRIX] / (1 + df[COL_TVA] / 100)
df["log_Prix_HT"] = np.log1p(df["Prix_HT"])

# Date -> mois (1 à 12)
df["Mois"] = pd.to_datetime(df[COL_DATE]).dt.month

# État -> variable binaire (1 = Reconditionné, 0 = Neuf)
df["Etat_Reconditionne"] = (df["État"] == "Reconditionné").astype(int)

# ----------------------------------------------------------------------------
# 3. CHOIX DES COLONNES
# ----------------------------------------------------------------------------
# Colonnes volontairement EXCLUES des variables explicatives :
#   - ID_Modèle, Modèle      : simples identifiants
#   - Garantie (mois)        : dépend directement de l'état (fuite de données)
#   - Canal de vente, Vendeur: liés à l'état, sans effet sur le prix HT
#   - Pays, TVA (%)          : le prix HT est déjà hors taxe
#   - Prix (€)               : prix TTC = la cible elle-même (fuite directe !)
FEATURES = NUM_COLS + CAT_COLS + BIN_COLS
X = df[FEATURES].copy()
y = df[["Prix_HT", "log_Prix_HT"]].copy()

# Groupes pour le découpage
if GROUP_BY == "config":
    groups = df["CPU"] + " | " + df["GPU"]
elif GROUP_BY == "modele":
    groups = df["ID_Modèle"]
else:
    raise ValueError("GROUP_BY doit valoir 'modele' ou 'config'")
groups = groups.rename("groupe")

# Colonnes fortement corrélées (information pour le rapport)
corr = X[NUM_COLS].corr().abs()
paires = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(NUM_COLS)
          for b in NUM_COLS[i + 1:] if corr.loc[a, b] > 0.85]
print("Paires de variables corrélées (> 0.85) :", paires)

# ----------------------------------------------------------------------------
# 4. DÉCOUPAGE TRAIN / TEST GROUPÉ
# ----------------------------------------------------------------------------
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
idx_train, idx_test = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
g_train, g_test = groups.iloc[idx_train], groups.iloc[idx_test]

# Vérification : aucun groupe commun entre train et test
communs = set(g_train) & set(g_test)
assert len(communs) == 0, "Fuite : des groupes sont présents dans train ET test"
print(f"Découpage par '{GROUP_BY}'")
print(f"Train : {len(X_train)} lignes | Test : {len(X_test)} lignes "
      f"| groupes train/test : {g_train.nunique()}/{g_test.nunique()} "
      f"| groupes communs : {len(communs)}")

# Diagnostic : les configurations CPU+GPU du test existent-elles dans le train ?
cfg = df["CPU"] + " | " + df["GPU"]
cfg_train, cfg_test = set(cfg.iloc[idx_train]), set(cfg.iloc[idx_test])
print(f"Configurations CPU+GPU : {len(cfg_train)} en train, {len(cfg_test)} en test, "
      f"{len(cfg_test - cfg_train)} vues uniquement en test")
print(f"Lignes distinctes dans X_train : {X_train.drop_duplicates().shape[0]} / {len(X_train)} "
      "(beaucoup de lignes sont quasi identiques -> utiliser GroupKFold pour la validation)")

# ----------------------------------------------------------------------------
# 5. ENCODAGE + NORMALISATION (apprentissage sur le TRAIN uniquement)
# ----------------------------------------------------------------------------
# Les matrices transformees restent exportees pour compatibilite.
# La recherche de modeles lit les partitions brutes et ajuste les transformations
# dans chaque pli de validation croisee.
# a) Version NON normalisée -> arbres (Random Forest, Gradient Boosting, XGBoost)
prep_arbres = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
    remainder="passthrough", verbose_feature_names_out=False,
).set_output(transform="pandas")

# b) Version normalisée -> modèles linéaires, KNN, SVM
#    drop="first" : supprime une modalité par variable (évite la multicolinéarité parfaite)
prep_lineaire = ColumnTransformer(
    [("num", StandardScaler(), NUM_COLS),
     ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
      CAT_COLS)],
    remainder="passthrough", verbose_feature_names_out=False,
).set_output(transform="pandas")

X_train_arbres = prep_arbres.fit_transform(X_train)
X_test_arbres = prep_arbres.transform(X_test)

X_train_lin = prep_lineaire.fit_transform(X_train)
X_test_lin = prep_lineaire.transform(X_test)

print(f"Variables après encodage : arbres = {X_train_arbres.shape[1]} | "
      f"linéaire = {X_train_lin.shape[1]}")
print("Colonnes (arbres) :", list(X_train_arbres.columns))

# ----------------------------------------------------------------------------
# 6. SAUVEGARDE
# ----------------------------------------------------------------------------
def chemin(nom):
    return OUTPUT_DIR / nom

X_train.to_csv(chemin("X_train_raw.csv"), index=False, encoding="utf-8")
X_test.to_csv(chemin("X_test_raw.csv"), index=False, encoding="utf-8")
X_train_arbres.to_csv(chemin("X_train.csv"), index=False, encoding="utf-8")
X_test_arbres.to_csv(chemin("X_test.csv"), index=False, encoding="utf-8")
X_train_lin.to_csv(chemin("X_train_scaled.csv"), index=False, encoding="utf-8")
X_test_lin.to_csv(chemin("X_test_scaled.csv"), index=False, encoding="utf-8")
y_train.to_csv(chemin("y_train.csv"), index=False, encoding="utf-8")
y_test.to_csv(chemin("y_test.csv"), index=False, encoding="utf-8")

# Groupes (même ordre que les lignes de X_train / X_test) -> pour GroupKFold
g_train.to_csv(chemin("groups_train.csv"), index=False, encoding="utf-8")
g_test.to_csv(chemin("groups_test.csv"), index=False, encoding="utf-8")

# Préprocesseurs ajustés (pour transformer de nouvelles données plus tard)
joblib.dump(prep_arbres, chemin("prep_arbres.joblib"))
joblib.dump(prep_lineaire, chemin("prep_lineaire.joblib"))

print(f"\nFichiers créés dans '{OUTPUT_DIR}/' :")
print("  X_train_raw.csv, X_test_raw.csv,")
print("  X_train.csv, X_test.csv, X_train_scaled.csv, X_test_scaled.csv,")
print("  y_train.csv, y_test.csv, groups_train.csv, groups_test.csv,")
print("  prep_arbres.joblib, prep_lineaire.joblib")
print("Cibles disponibles : Prix_HT (en €) et log_Prix_HT (échelle logarithmique)")
print("Retour en euros depuis le log : np.expm1(prediction)")
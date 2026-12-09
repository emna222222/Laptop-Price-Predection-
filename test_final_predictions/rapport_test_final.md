# Rapport du test final des predictions MODELE

## Protocole

Modele charge depuis `resultats_modele_cv_pipeline/meilleur_modele.joblib`; 4003 lignes du test independant. Aucun entrainement ni GridSearchCV. Le modele a recu uniquement les 11 colonnes techniques de `X_test_raw.csv`; la cible Prix_HT a servi uniquement apres prediction pour evaluer les erreurs.
Le modele sauvegarde reproduit les predictions historiques avec un ecart maximal de 0.000111 EUR. Les partitions, modeles et resultats precedents n'ont pas ete reecrits.

## Metriques sur tout le jeu de test

| Indicateur | Valeur |
| --- | --- |
| N test | 4003 |
| MAE HT (EUR) | 56.84 |
| RMSE HT (EUR) | 76.24 |
| MAPE (%) | 5.22 |
| R2 | 0.98615 |
| Erreur relative <= 5% (%) | 53.51 |
| Erreur relative <= 10% (%) | 90.33 |
| Erreur relative <= 15% (%) | 96.65 |
| Predictions negatives / non finies | 0 / 0 |
| Predictions hors plage des prix reels test | 0 |
| Plage des predictions HT (EUR) | 419.19 a 3,689.93 |

## Echantillon test stratifie

Deux profils distincts par tranche de prix reel et etat lorsque disponibles. La tranche sert uniquement a construire un echantillon d evaluation; aucun prix reel n est transmis au modele.

| Tranche | Etat | CPU | GPU | Coeurs | Threads | Score CPU | Score GPU | VRAM (GB) | Reel HT (EUR) | Predit HT (EUR) | Erreur (EUR) | Erreur (%) | Appreciation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entree (<1000 EUR) | Neuf | Intel Core i3-1315U | Intel Iris Xe | 6 | 8 | 8,500.00 | 2,500.00 | 0.00 | 584.79 | 603.32 | 18.53 | 3.17 | Tres bonne (<=5%) |
| Entree (<1000 EUR) | Neuf | Intel Core i5-13420H | Intel Iris Xe | 8 | 12 | 14,500.00 | 2,500.00 | 0.00 | 901.25 | 914.66 | 13.41 | 1.49 | Tres bonne (<=5%) |
| Entree (<1000 EUR) | Reconditionne | Intel Core i3-1315U | Intel Iris Xe | 6 | 8 | 8,500.00 | 2,500.00 | 0.00 | 406.64 | 421.05 | 14.41 | 3.54 | Tres bonne (<=5%) |
| Entree (<1000 EUR) | Reconditionne | AMD Ryzen 5 7640U | NVIDIA RTX 3050 Laptop | 6 | 12 | 16,000.00 | 6,500.00 | 4.00 | 920.57 | 874.42 | 46.15 | 5.01 | Bonne (<=10%) |
| Haut (>=2000 EUR) | Neuf | Intel Core i9-13900H | NVIDIA RTX 4070 Laptop | 14 | 20 | 28,000.00 | 16,000.00 | 8.00 | 2,601.20 | 2,723.96 | 122.76 | 4.72 | Tres bonne (<=5%) |
| Haut (>=2000 EUR) | Neuf | AMD Ryzen 9 7940HS | NVIDIA RTX 4080 Laptop | 8 | 16 | 27,000.00 | 22,000.00 | 12.00 | 3,279.16 | 3,292.36 | 13.20 | 0.40 | Tres bonne (<=5%) |
| Haut (>=2000 EUR) | Reconditionne | Intel Core i9-13900H | NVIDIA RTX 4090 Laptop | 14 | 20 | 28,000.00 | 28,000.00 | 16.00 | 2,361.07 | 2,667.54 | 306.46 | 12.98 | Acceptable (<=15%) |
| Haut (>=2000 EUR) | Reconditionne | AMD Ryzen 7 7840HS | NVIDIA RTX 4080 Laptop | 8 | 16 | 24,000.00 | 22,000.00 | 12.00 | 2,084.06 | 2,135.37 | 51.31 | 2.46 | Tres bonne (<=5%) |
| Milieu (1000-1999 EUR) | Neuf | AMD Ryzen 5 7640U | NVIDIA RTX 3050 Laptop | 6 | 12 | 16,000.00 | 6,500.00 | 4.00 | 1,154.32 | 1,254.71 | 100.40 | 8.70 | Bonne (<=10%) |
| Milieu (1000-1999 EUR) | Neuf | Intel Core i5-13420H | NVIDIA RTX 3050 Laptop | 8 | 12 | 14,500.00 | 6,500.00 | 4.00 | 1,213.67 | 1,202.63 | 11.04 | 0.91 | Tres bonne (<=5%) |
| Milieu (1000-1999 EUR) | Reconditionne | AMD Ryzen 5 7640U | NVIDIA RTX 4060 Laptop | 6 | 12 | 16,000.00 | 12,000.00 | 8.00 | 1,186.22 | 1,121.47 | 64.75 | 5.46 | Bonne (<=10%) |
| Milieu (1000-1999 EUR) | Reconditionne | AMD Ryzen 5 7640U | NVIDIA RTX 4060 Laptop | 6 | 12 | 16,000.00 | 12,000.00 | 8.00 | 1,063.24 | 1,123.35 | 60.10 | 5.65 | Bonne (<=10%) |

## Erreurs par tranche et etat

| Tranche | Etat | N | MAE EUR | MAPE % | Erreur <=10% (%) |
| --- | --- | --- | --- | --- | --- |
| Entree (<1000 EUR) | Neuf | 1068 | 27.14 | 4.02 | 100.00 |
| Entree (<1000 EUR) | Reconditionne | 795 | 52.81 | 8.28 | 63.27 |
| Haut (>=2000 EUR) | Neuf | 283 | 112.23 | 3.94 | 100.00 |
| Haut (>=2000 EUR) | Reconditionne | 57 | 187.56 | 7.98 | 64.91 |
| Milieu (1000-1999 EUR) | Neuf | 1552 | 57.26 | 4.17 | 100.00 |
| Milieu (1000-1999 EUR) | Reconditionne | 248 | 101.74 | 7.89 | 69.76 |

## Types de materiel avec MAE la plus elevee (N >= 20)

### CPU

| CPU | N | MAE EUR | MAPE % |
| --- | --- | --- | --- |
| Intel Core i9-13900H | 77 | 141.56 | 6.25 |
| AMD Ryzen 7 7840HS | 143 | 128.13 | 5.47 |
| AMD Ryzen 9 7940HS | 113 | 123.01 | 4.98 |
| Intel Core i7-13700H | 114 | 110.25 | 4.94 |
| Apple M3 | 55 | 86.38 | 4.84 |

### GPU

| GPU | N | MAE EUR | MAPE % |
| --- | --- | --- | --- |
| NVIDIA RTX 4090 Laptop | 113 | 161.50 | 5.33 |
| NVIDIA RTX 4070 Laptop | 37 | 133.35 | 5.94 |
| NVIDIA RTX 4080 Laptop | 104 | 130.92 | 5.10 |
| Apple M3 GPU (10 cœurs) | 55 | 86.38 | 4.84 |
| NVIDIA RTX 4060 Laptop | 838 | 74.12 | 5.19 |

### Combinaisons CPU/GPU

| Configuration | N | MAE EUR | MAPE % |
| --- | --- | --- | --- |
| AMD Ryzen 7 7840HS / NVIDIA RTX 4090 Laptop | 44 | 170.78 | 5.78 |
| AMD Ryzen 9 7940HS / NVIDIA RTX 4090 Laptop | 34 | 155.70 | 4.77 |
| AMD Ryzen 9 7940HS / NVIDIA RTX 4080 Laptop | 21 | 148.62 | 5.58 |
| AMD Ryzen 7 7840HS / NVIDIA RTX 4070 Laptop | 26 | 121.93 | 5.38 |
| Intel Core i9-13900H / NVIDIA RTX 3050 Laptop | 33 | 121.71 | 6.82 |

## Exemples de bonnes et mauvaises predictions

| Selection | CPU | GPU | Etat | Reel HT EUR | Predit HT EUR | Erreur EUR | Erreur % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Meilleure erreur relative | Intel Core i3-1315U | Intel Iris Xe | Neuf | 602.98 | 603.00 | 0.03 | 0.00 |
| Meilleure erreur relative | AMD Ryzen 5 7640U | NVIDIA RTX 4060 Laptop | Neuf | 1,596.33 | 1,596.42 | 0.09 | 0.01 |
| Meilleure erreur relative | AMD Ryzen 5 7640U | NVIDIA RTX 4060 Laptop | Neuf | 1,596.06 | 1,596.17 | 0.11 | 0.01 |
| Plus forte erreur relative | Intel Core i5-13420H | NVIDIA RTX 3050 Laptop | Reconditionne | 668.01 | 833.87 | 165.86 | 24.83 |
| Plus forte erreur relative | Intel Core i5-13420H | NVIDIA RTX 4060 Laptop | Reconditionne | 869.22 | 1,085.66 | 216.44 | 24.90 |
| Plus forte erreur relative | Intel Core i5-13420H | Intel Iris Xe | Reconditionne | 510.23 | 656.07 | 145.84 | 28.58 |

## Test d inference fictif (non evalue)

Trois profils techniques synthetiques derives de caracteristiques du train, avec scores legerement perturbes. Leurs predictions verifient uniquement le chemin d inference; aucun prix reel n existe pour les evaluer.

| Profil | CPU | GPU | Etat_Reconditionne | Score CPU | Score GPU | Prediction HT EUR |
| --- | --- | --- | --- | --- | --- | --- |
| Profil fictif technique bas | Intel Core i3-1315U | Intel Iris Xe | 0 | 8,670.00 | 2,550.00 | 604.36 |
| Profil fictif technique moyen | AMD Ryzen 5 7640U | AMD Radeon 780M | 1 | 16,160.00 | 5,150.00 | 761.96 |
| Profil fictif technique eleve | Apple M3 | Apple M3 GPU (10 cœurs) | 0 | 26,780.00 | 9,690.00 | 2,053.77 |

## Lecture des ecarts

Les plus fortes erreurs relatives de l'echantillon complet concernent des laptops reconditionnes equipes d'un Intel Core i5-13420H : les predictions depassent les prix reels d'environ 24.8 % a 28.6 %. Les erreurs en euros augmentent aussi avec le prix : la MAE des appareils haut de gamme neufs est de 112.23 EUR, contre 187.56 EUR pour les haut de gamme reconditionnes. Les appareils neufs sont mieux calibres dans ces tranches; les reconditionnes restent le segment le plus difficile.

Par configuration, les plus fortes MAE avec au moins 20 observations concernent Ryzen 7 7840HS + RTX 4090 (170.78 EUR, 44 lignes) et Ryzen 9 7940HS + RTX 4090 (155.70 EUR, 34 lignes). Cela n'invalide pas la bonne MAE globale, mais montre que les performances varient selon le materiel et l'etat.

## Conclusion

Sur ce jeu de test independant, la MAE est de 56.84 EUR et 90.33% des predictions ont une erreur relative <= 10%. Le modele fonctionne sans erreur d execution, ne produit pas de prix negatifs ou non finis, et toutes ses predictions restent dans la plage des prix reels observes. Il est suffisamment fiable pour une demonstration avec ces limites visibles, mais ces resultats ne garantissent pas la meme precision sur de nouveaux groupes materiels. Les exemples synthetiques ne constituent pas une preuve de precision.

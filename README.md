# Apprentissage Supervisé en Espace Spectral 11D pour la Cartographie des Incendies (Sentinel-2)
### *Régression Logistique vs Forêts Aléatoires (Random Forest) : Modélisation probabiliste, Validation Spatiale et Importance des Variables*
**Étude de cas : Incendie du Massif des Maures (Var, France — Août 2021)**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Supervised%20ML-Logistic%20Regression%20%7C%20Random%20Forest-orange)
![Rasterio](https://img.shields.io/badge/SIG-Rasterio%20%7C%20Sentinel--2-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 1. Contexte et Objectifs Scientifiques

Ce dépôt constitue le second volet d'une recherche appliquée consacrée à la télédétection de l'incendie du **Massif des Maures (août 2021)**. Après avoir exploré les approches géomatiques standards (USGS) et le clustering non supervisé (*K-Means 1D & 3D*) dans le [premier dépôt du projet](https://github.com/bronislaw-code/sentinel2-burn-severity-analysis-python), cette étude déploie un pipeline d'**Apprentissage Supervisé (*Supervised Machine Learning*)** au sein d'un **espace spectral à 11 dimensions ($\mathbb{R}^{11}$)**.

Les objectifs méthodologiques sont au nombre de quatre :
1. **Modélisation probabiliste binaire par Régression Logistique 11D** : Dépasser le seuillage binaire rigide en estimant la probabilité continue $P(\text{Brûlé} \mid \mathbf{x}) \in [0, 1]$ et l'**incertitude décisionnelle** $U(P) = 4P(1-P)$ sur les lisières du feu.
2. **Interprétation biophysique des poids spectraux ($\beta_j$ vs *Gini Importance*)** : Quantifier mathématiquement le rôle de chaque bande brute Sentinel-2 (avant et après incendie) face aux indices différentiels ($\text{dNBR}, \text{dNDVI}, \text{dNBR2}$).
3. **Validation par Découpage Spatial (*Spatial Block Split : Ouest vs Est*)** : Éviter le biais d'autocorrélation spatiale (loi de Tobler) en entraînant les modèles sur la moitié Ouest du massif et en les évaluant sur la moitié Est totalement indépendante.
4. **Expérience d'ablation du *Feature Engineering* ($\mathbb{R}^8$ Bandes Brutes vs $\mathbb{R}^{11}$ Bandes + Indices)** : Comparer le comportement géométrique des hyperplans obliques (**Régression Logistique Multinomiale**) face aux coupures orthogonales des arbres de décision (**Random Forest**) sur 5 classes de sévérité.

---

## 2. Architecture du Dépôt

```text
sentinel2-burn-severity-analysis-Supervised-ML/
├── data/                                                           # Bandes Sentinel-2 L2A (ignorées par Git)
│   ├── pre_fire/                                                   # Acquisition du 2021-07-28 (B04, B08, B11, B12)
│   └── post_fire/                                                  # Acquisition du 2021-08-27 (B04, B08, B11, B12)
├── notebooks/                                                      # Analyses supervisées reproductibles
│   ├── 01_logistic_regression_11D_burn_probability.ipynb           # Volet 1 : Régression Logistique, Poids β et Incertitude
│   └── 02_random_forest_11D_severity_and_importance.ipynb          # Volet 2 : Benchmark 8D/11D, Random Forest & Gini
├── outputs/                                                        # Cartes et graphiques générés (.png)
│   ├── supervised_roi_ground_truth.png                             # Polygones d'entraînement ROI sur la scène
│   ├── logistic_regression_evaluation_11d.png                      # Matrice de confusion, ROC-AUC et poids βj
│   ├── logistic_regression_probability_maps.png                    # Probabilité continue (0-100%) et incertitude
│   ├── spatial_block_split_protocol.png                            # Protocole de validation spatiale Ouest / Est
│   ├── rf_vs_logreg_benchmark_and_importance.png                   # Matrices 8D et Feature Importance 11D
│   └── supervised_maps_comparison_5classes.png                     # Comparaison cartographique des 5 classes
├── src/                                                            # Modules utilitaires Python
├── requirements.txt                                                # Dépendances logicielles
├── LICENSE                                                         # Licence MIT
└── README.md                                                       # Documentation scientifique
```

---

## 3. L'Espace des Caractéristiques à 11 Dimensions ($\mathbb{R}^{11}$)

Chaque pixel de la scène ($1185 \times 1127\text{ px} = 1\,335\,495\text{ pixels}$, soit **$6\,850,9\text{ ha}$** en projection `EPSG:32632`) est représenté par un vecteur $\mathbf{x}_i \in \mathbb{R}^{11}$ :

| Dim. | Variable | Plage Observée | Moyenne ($\mu$) | Écart-type ($\sigma$) | Rôle Biophysique dans le Modèle Supervisé |
| :---: | :--- | :---: | :---: | :---: | :--- |
| $X_1$ | `B04_pre (Red)` | $[0,016\ ;\ 1,000]$ | $0,093$ | $0,052$ | Absorption chlorophyllienne initiale avant incendie (Juillet). |
| $X_2$ | `B08_pre (NIR)` | $[0,016\ ;\ 1,000]$ | $0,322$ | $0,069$ | Densité initiale de la biomasse foliaire (charge de combustible). |
| $X_3$ | `B11_pre (SWIR1)` | $[0,020\ ;\ 1,000]$ | $0,257$ | $0,068$ | Teneur hydrique initiale du couvert végétal. |
| $X_4$ | `B12_pre (SWIR2)` | $[0,016\ ;\ 1,000]$ | $0,151$ | $0,058$ | Réflectance minérale de référence avant le passage du feu. |
| $X_5$ | `B04_post (Red)` | $[0,012\ ;\ 1,000]$ | $0,094$ | $0,049$ | Réflectance Rouge post-feu (perte d'absorption photosynthétique). |
| $X_6$ | `B08_post (NIR)` | $[0,000\ ;\ 1,000]$ | $0,231$ | $0,094$ | Effondrement post-feu du parenchyme foliaire (marqueur de survie). |
| $X_7$ | `B11_post (SWIR1)` | $[0,000\ ;\ 1,000]$ | $0,234$ | $0,059$ | Assèchement thermique de la végétation résiduelle. |
| $X_8$ | `B12_post (SWIR2)` | $[0,000\ ;\ 1,000]$ | $0,169$ | $0,052$ | Exposition des cendres, du charbon et du substrat minéral calciné. |
| $X_9$ | **`dNBR`** | $[-0,800\ ;\ +1,343]$ | $0,224$ | $0,367$ | Indice différentiel global de sévérité (NIR vs SWIR-2). |
| $X_{10}$ | **`dNDVI`** | $[-1,103\ ;\ +0,836]$ | $0,136$ | $0,247$ | Perte nette de biomasse chlorophyllienne (NIR vs Red). |
| $X_{11}$ | **`dNBR2`** | $[-0,333\ ;\ +0,571]$ | $0,104$ | $0,160$ | Indice intra-SWIR de carbonisation et d'altération du sol. |

---

## 4. Volet 1 — Régression Logistique 11D : Poids Spectraux ($\beta_j$), Probabilité Continue et Incertitude

Notebook associé : [`notebooks/01_logistic_regression_11D_burn_probability.ipynb`](notebooks/01_logistic_regression_11D_burn_probability.ipynb)

### Protocole d'échantillonnage par Régions d'Intérêt (ROI)
Dix polygones de vérité terrain ($5$ en zone intacte/agricole sèche, $5$ au sein de la cicatrice de feu) ont été délimités par photo-interprétation sur le composite fausses couleurs Sentinel-2 ($B12, B08, B04$). Un jeu équilibré de $40\,000\text{ pixels}$ a été divisé en entraînement ($70\ \%$) et test indépendant ($30\ \%$).

![Polygones d'entraînement ROI](outputs/supervised_roi_ground_truth.png)

### Hiérarchie physique des coefficients standardisés ($\beta_j$)
### 4.1 Volet 1 : Interprétabilité Physique des Poids $\beta_j$ (Régression Logistique 11D)

Sur le jeu de test indépendant ($N = 12\,000$ pixels issus des 10 ROIs photo-interprétées), le modèle atteint une **Accuracy de `99.99%`** et un **ROC-AUC de `1.00000`**. L'analyse des coefficients standardisés $\beta_j$ démontre que l'algorithme redécouvre les lois biophysiques de la télédétection des incendies :

| Rang | Variable ($\mathbb{R}^{11}$) | Coefficient $\beta_j$ (Standardisé) | Odds Ratio $\exp(\beta_j)$ | Interprétation Biophysique |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`dNBR`** | **`+7.6159`** | `2030.29` | **Prédicteur positif dominant** : contraste global NIR vs SWIR2 avant/après feu. |
| **2** | **`dNBR2`** | **`+7.0460`** | `1148.22` | **Prédicteur de calcination** : contraste thermique SWIR1/SWIR2 (cendres et sols mis à nu). |
| **3** | **`B12_post (SWIR2)`** | **`+4.0493`** | `57.36` | Hausse brutale de la réflectance SWIR2 sur les surfaces minérales calcinées. |
| **4** | **`dNDVI`** | **`+3.6318`** | `37.78` | Perte nette d'activité chlorophyllienne. |
| **5** | **`B08_pre (NIR)`** | **`+3.5609`** | `35.20` | Biomasse forestière dense initiale (combustible disponible avant l'incendie). |
| **6** | **`B11_post (SWIR1)`** | **`+2.0289`** | `7.61` | Assèchement post-incendie du couvert et du sol. |
| **7** | **`B04_pre (Red)`** | **`+0.9230`** | `2.52` | Réflectance visible pré-feu (poids marginal). |
| **8** | **`B04_post (Red)`** | **`-0.5389`** | `0.58` | Légère baisse d'albédo visible (assombrissement par le charbon). |
| **9** | **`B11_pre (SWIR1)`** | **`-2.3565`** | `0.09` | Contraste d'humidité initiale pré-feu. |
| **10** | **`B12_pre (SWIR2)`** | **`-4.0005`** | `0.02` | Sols déjà secs ou minéraux *avant* le feu (évite les faux positifs agricoles). |
| **11** | **`B08_post (NIR)`** | **`-7.4588`** | `0.0006` | **Prédicteur négatif dominant** : une forte réflectance NIR après le feu garantit la survie de la canopée. |

![Évaluation de la Régression Logistique 11D](outputs/logistic_regression_evaluation_11d.png)

### Cartographie probabiliste et zone d'incertitude ($U = 4P(1-P)$)
* **Surface brûlée prédite ($P \ge 50\ \%$)** : **$2\,303,6\text{ ha}$** ($33,6\ \%$ de la scène), en parfaite cohérence avec la référence USGS ($2\,297,1\text{ ha}$).
* **Cœur brûlé à très haute certitude ($P \ge 80\ \%$)** : **$2\,233,1\text{ ha}$**.
* **Zone de transition et de lisière ($25\ \% \le P \le 75\ \%$)** : **$123,2\text{ ha}$**, localisée précisément sur les fronts d'arrêt du feu et les peuplements partiellement roussis sous canopée.

![Cartes de probabilité et d'incertitude](outputs/logistic_regression_probability_maps.png)

---

## 5. Volet 2 — Classification Multi-Classes (5 Niveaux de Sévérité) : Régression Logistique vs Random Forest

Notebook associé : [`notebooks/02_random_forest_11D_severity_and_importance.ipynb`](notebooks/02_random_forest_11D_severity_and_importance.ipynb)

### Protocole de Validation par Blocs Spatiaux (*Spatial Block Split : Ouest vs Est*)
Afin d'évaluer la capacité de généralisation géographique sur les **5 classes de sévérité** (*0-Unburned, 1-Low, 2-Moderate, 3-High, 4-Very High*), la scène est divisée verticalement :
* **Secteur OUEST ($N = 30\,000\text{ px}$ équilibrés)** : Entraînement des modèles.
* **Secteur EST ($N = 20\,000\text{ px}$ équilibrés)** : Test spatial indépendant.

![Protocole de découpage spatial Ouest / Est](outputs/spatial_block_split_protocol.png)

### Résultats du Benchmark (8 Bandes Brutes $\mathbb{R}^8$ vs Espace Complet $\mathbb{R}^{11}$)

| Modèle Supervisé & Espace Spectral | Accuracy Globale (%) | F1-Score Macro (%) | Indice Kappa de Cohen ($\kappa$) |
| :--- | :---: | :---: | :---: |
| **1. Régression Logistique Multinomiale (`8D` — Bandes brutes seules)** | **$93,20\ \%$** | **$93,22\ \%$** | **$0,9151$** |
| **2. Random Forest (`8D` — Bandes brutes seules, sans indices)** | $85,39\ \%$ | $85,43\ \%$ | $0,8174$ |
| **3. Régression Logistique Multinomiale (`11D` — Bandes + Indices)** | **$98,41\ \%$** | **$98,41\ \%$** | **$0,9801$** |
| **4. Random Forest (`11D` — Bandes + Indices)** | **$97,50\ \%$** | **$97,51\ \%$** | **$0,9688$** |

### Analyse mathématique d'un résultat contre-intuitif : Pourquoi la Régression Logistique bat Random Forest sur les bandes brutes (`93,20 %` vs `85,39 %`) ?
1. **Hyperplans obliques vs Coupures orthogonales « en escalier »** :
   * Physiquement, le changement pré/post-incendie s'exprime par des différences inter-bandes ($B08_{\text{pré}} - B08_{\text{post}}$, $B12_{\text{post}} - B11_{\text{post}}$), ce qui correspond géométriquement à des **hyperplans diagonaux (obliques)** dans $\mathbb{R}^8$.
   * La **Régression Logistique** ($\sum \beta_j B_j$) construit nativement des hyperplans obliques et capture directement ces différences (`93,20 %`).
   * À l'inverse, chaque nœud d'un arbre du **Random Forest** ne peut couper l'espace que **perpendiculairement à un seul axe à la fois** ($B_j < c$). Pour approximer une diagonale dans $\mathbb{R}^8$, la forêt doit multiplier les marches d'escalier orthogonales, perdant près de $8\text{ points}$ de précision (`85,39 %`).
2. **Le rôle décisif du *Feature Engineering* (`+12,1 %` pour Random Forest)** :
   * Dès que l'on ajoute les 3 indices non linéaires ($\text{dNBR}, \text{dNDVI}, \text{dNBR2}$) pour passer en **11D**, les axes de décision s'alignent avec les coupures orthogonales des arbres : la précision du **Random Forest bondit de `85,39 %` à `97,50 %`** !

### Classement d'Importance des Variables (*Feature Importance* de Gini en 11D)

| Rang | Variable (11D) | Catégorie | Importance Gini (%) | Cumul par Catégorie |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **`dNBR`** | Indice Différentiel | **$35,43\ \%$** | |
| **2** | **`dNBR2`** | Indice Différentiel | **$24,88\ \%$** | **Indices Différentiels : $81,95\ \%$** |
| **3** | **`dNDVI`** | Indice Différentiel | **$21,64\ \%$** | |
| **4** | **`B08_post (NIR)`** | Bande Brute Sentinel-2 | **$6,14\ \%$** | |
| 5 | `B12_pre (SWIR2)` | Bande Brute Sentinel-2 | $2,81\ \%$ | |
| 6 | `B12_post (SWIR2)` | Bande Brute Sentinel-2 | $2,51\ \%$ | |
| 7 | `B04_pre (Red)` | Bande Brute Sentinel-2 | $2,38\ \%$ | **Bandes Brutes : $18,05\ \%$** |
| 8 | `B04_post (Red)` | Bande Brute Sentinel-2 | $1,44\ \%$ | |
| 9 | `B11_pre (SWIR1)` | Bande Brute Sentinel-2 | $1,39\ \%$ | |
| 10 | `B08_pre (NIR)` | Bande Brute Sentinel-2 | $0,71\ \%$ | |
| 11 | `B11_post (SWIR1)` | Bande Brute Sentinel-2 | $0,67\ \%$ | |

![Matrices de confusion 8D et Feature Importance 11D](outputs/rf_vs_logreg_benchmark_and_importance.png)

### Comparaison des superficies prédites sur l'ensemble du Massif des Maures

| Code | Classe de Sévérité | Réf. Multi-Indices (ha) | 1. Rég. Logistique [8D Brutes] (ha) | 2. Random Forest [8D Brutes] (ha) | 3. Random Forest [11D Complet] (ha) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | **Unburned** | $4\,589,6$ | $4\,468,9$ | $4\,416,7$ | **$4\,549,6$** |
| **1** | **Low** | $573,9$ | $700,8$ | $762,6$ | **$617,3$** |
| **2** | **Moderate** | $463,5$ | $473,2$ | $477,5$ | **$466,1$** |
| **3** | **High** | $576,6$ | $567,7$ | $579,0$ | **$575,9$** |
| **4** | **Very High** | $647,6$ | $640,6$ | $615,4$ | **$642,4$** |
| **1–4** | **TOTAL BRÛLÉ** | **$2\,261,6\text{ ha}$** | **$2\,382,3\text{ ha}$** | **$2\,434,5\text{ ha}$** | **$2\,301,7\text{ ha}$** |

![Comparaison cartographique supervisée 5 classes](outputs/supervised_maps_comparison_5classes.png)

---

## 6. Installation et Exécution

```bash
git clone https://github.com/bronislaw-code/sentinel2-burn-severity-analysis-Supervised-ML.git
cd sentinel2-burn-severity-analysis-Supervised-ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
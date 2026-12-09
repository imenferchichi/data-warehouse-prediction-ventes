# DW_COSMETICS – Data Warehouse & prédiction des ventes

Ce projet de Business Intelligence et de Machine Learning porte sur la chaîne d'approvisionnement d'une entreprise de cosmétiques. On y trouve les données brutes, un entrepôt de données SQL Server (`DW_COSMETICS`), un rapport Power BI, des notebooks de Machine Learning et un tableau de bord web en Streamlit.

## Contenu du dépôt

| Chemin | Description |
|---|---|
| `Supply chain - PA-BI.pdf` | Énoncé ou cahier des charges du projet |
| `Data/Data/` | Données sources : produits, matières premières, stocks, production, commandes 2022-2024, sauvegarde SQL Server (`supplyChain.bak`) |
| `ML_Cosmetics/dw_cosmetics.pbi.pbix` | Rapport Power BI construit sur l'entrepôt `DW_COSMETICS` |
| `ML_Cosmetics/ML_Cosmetics_corrige.ipynb` | Notebook de Machine Learning (version corrigée) |
| `ML_Cosmetics/ML_Cosmetics.ipynb`, `ML_Cosmetics.ipynb` | Versions précédentes du notebook |
| `ML_Cosmetics/app_ml_cosmetics.py` | Tableau de bord web Streamlit |

## Machine Learning

Le notebook lit les données de `DW_COSMETICS`, entraîne les modèles (scikit-learn et statsmodels), puis écrit ses résultats dans les tables SQL Server suivantes :

- `ML_PREVISIONS` : prévisions mensuelles des ventes
- `ML_METRIQUES_PREVISION` et `ML_METRIQUES_REGRESSION` : performances des modèles
- `ML_SEGMENTS_MAGASINS` : segmentation des magasins (clustering)
- `ML_ANOMALIES` : détection d'anomalies

## Prérequis

- SQL Server avec la base `DW_COSMETICS`, que l'on peut restaurer depuis `Data/Data/supplyChain.bak`
- ODBC Driver 17 for SQL Server
- Python 3.13
- Power BI Desktop, pour ouvrir le fichier `.pbix`

Pour installer les dépendances Python :

```bash
python -m pip install pandas scikit-learn statsmodels sqlalchemy pyodbc streamlit plotly jupyter
```

## Utilisation

1. Restaurer la base `DW_COSMETICS` dans SQL Server.
2. Exécuter `ML_Cosmetics/ML_Cosmetics_corrige.ipynb` pour générer les tables `ML_*`.
3. Lancer le tableau de bord :

   ```bash
   cd ML_Cosmetics
   streamlit run app_ml_cosmetics.py
   ```

   Par défaut, l'application se connecte à `localhost`. Si besoin, modifier la variable `SERVEUR` dans `app_ml_cosmetics.py`.

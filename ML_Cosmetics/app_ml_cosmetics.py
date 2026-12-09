"""
Tableau de bord web ML_Cosmetics (Streamlit)
Lit les 5 tables ML_* écrites par le notebook dans SQL Server (DW_COSMETICS).

Lancer dans cmd, depuis le dossier du projet :
    python -m pip install streamlit plotly
    streamlit run app_ml_cosmetics.py
"""
import os
import urllib

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine

# ----------------------------------------------------------------------------
# Connexion : même serveur et même base que le notebook
# ----------------------------------------------------------------------------
SERVEUR = "localhost"          # ou "THINKPADT14\\MSSQLSERVERR" si localhost ne marche pas
BASE = "DW_COSMETICS"

st.set_page_config(page_title="Prédiction des ventes – DW_COSMETICS", page_icon="📈", layout="wide")


@st.cache_resource
def connexion():
    url = os.environ.get("ML_DB_URL")          # utilisé seulement pour les tests
    if url is None:
        params = urllib.parse.quote_plus(
            f"DRIVER={{ODBC Driver 17 for SQL Server}};SERVER={SERVEUR};"
            f"DATABASE={BASE};Trusted_Connection=yes;TrustServerCertificate=yes;")
        url = f"mssql+pyodbc:///?odbc_connect={params}"
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(ttl=600)
def lire(table):
    schema = "" if os.environ.get("ML_DB_URL") else "dbo."
    return pd.read_sql(f"SELECT * FROM {schema}{table}", connexion())


def fmt(x):
    return f"{x:,.0f}".replace(",", " ")


try:
    prev = lire("ML_PREVISIONS")
    met_prev = lire("ML_METRIQUES_PREVISION")
    met_reg = lire("ML_METRIQUES_REGRESSION")
    seg = lire("ML_SEGMENTS_MAGASINS")
    anom = lire("ML_ANOMALIES")
except Exception as e:
    st.error("Connexion à SQL Server impossible. Vérifie que le serveur est démarré "
             "et que le notebook a bien écrit les tables ML_*.")
    st.exception(e)
    st.stop()

prev["Mois"] = pd.to_datetime(prev["Mois"])
seg["Segment"] = seg["Segment"].astype(str)

# ----------------------------------------------------------------------------
# En-tête
# ----------------------------------------------------------------------------
st.title("📈 Prédiction des ventes – DW_COSMETICS")
st.caption("Talend → SQL Server → Python (Jupyter) → tables ML_* → cette application")

if st.sidebar.button("🔄 Recharger les données"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.markdown("Les données se mettent à jour après chaque exécution du notebook.")

page1, page2, page3, page4, page5 = st.tabs(
    ["Prévision 2025", "Qualité des modèles", "Segmentation K-means", "Anomalies",
     "🔮 Simuler une prédiction"])

# ----------------------------------------------------------------------------
# Page 1 : prévision
# ----------------------------------------------------------------------------
with page1:
    series = sorted(prev["Serie"].unique(), key=lambda s: (s != "TOTAL", s))
    choix = st.selectbox("Série", series, index=0)
    d = prev[prev["Serie"] == choix].sort_values("Mois")
    reel = d[d["Reel"].notna()]
    fut = d[d["Prevision"].notna()]

    c1, c2, c3 = st.columns(3)
    c1.metric("Prévision mensuelle 2025", fmt(fut["Prevision"].mean()))
    c2.metric("Borne basse (80 %)", fmt(fut["Bas"].min()))
    c3.metric("Borne haute (80 %)", fmt(fut["Haut"].max()))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fut["Mois"], y=fut["Haut"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut["Mois"], y=fut["Bas"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(255,127,14,0.2)", name="Intervalle 80 %"))
    fig.add_trace(go.Scatter(x=reel["Mois"], y=reel["Reel"], name="Réel",
                             line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fut["Mois"], y=fut["Prevision"], mode="lines", name="Prévision 2025",
                             line=dict(color="#ff7f0e")))
    fig.update_layout(title=f"Prévision du CA mensuel 2025 – {choix} – Modèle : moyenne historique (intervalle 80 %)",
                      yaxis_title="CA", hovermode="x unified", height=450)
    st.plotly_chart(fig, width="stretch")

    st.info("Prévision par la moyenne historique : aucune méthode testée ne fait mieux. "
            "Erreur de 6,4 % au total et 13,5 % par ville ; la prévision par magasin "
            "(32,9 %) ne doit pas servir à décider.")

    with st.expander("Prévision 2025 de chaque série"):
        tab = (prev[prev["Prevision"].notna()].groupby("Serie")[["Prevision", "Bas", "Haut"]]
               .first().round(0))
        st.dataframe(tab, width="stretch")

# ----------------------------------------------------------------------------
# Page 2 : qualité des modèles
# ----------------------------------------------------------------------------
with page2:
    g, dr = st.columns(2)

    hold = met_prev[met_prev["Validation"] == "Hold-out 6 mois"].sort_values("WAPE")
    couleurs = ["#1f77b4" if m == "Moyenne" else "#b0b0b0" for m in hold["Modele"]]
    fig = go.Figure(go.Bar(x=hold["WAPE"], y=hold["Modele"], orientation="h",
                           marker_color=couleurs, text=hold["WAPE"].round(1).astype(str) + " %",
                           textposition="outside"))
    fig.update_layout(title="Comparaison des modèles de prévision – Erreur WAPE % (plus bas = meilleur)",
                      yaxis=dict(autorange="reversed"), height=380,
                      xaxis=dict(range=[0, hold["WAPE"].max() * 1.2]))
    g.plotly_chart(fig, width="stretch")

    r2 = met_reg.melt(id_vars="Modele", value_vars=["R2_entrainement", "R2_test"],
                      var_name="Jeu", value_name="R2")
    r2["Jeu"] = r2["Jeu"].map({"R2_entrainement": "Entraînement", "R2_test": "Test"})
    fig = px.bar(r2, x="Modele", y="R2", color="Jeu", barmode="group",
                 title="Régression du montant d'une vente – R² entraînement vs test",
                 color_discrete_map={"Entraînement": "#9ecae1", "Test": "#1f77b4"})
    fig.update_layout(height=380)
    dr.plotly_chart(fig, width="stretch")

    st.info("La moyenne a la plus petite erreur : c'est le modèle de prévision retenu. "
            "La régression linéaire a le même R² en entraînement et en test : pas d'overfitting. "
            "Le Boosting perd en test : il apprend par cœur.")
    st.subheader("Métriques de la régression")
    st.dataframe(met_reg.set_index("Modele").round(3), width="stretch")

    cv = met_prev[met_prev["Validation"] != "Hold-out 6 mois"]
    if not cv.empty:
        st.subheader("Validation croisée temporelle (WAPE %)")
        st.dataframe(cv.pivot(index="Validation", columns="Modele", values="WAPE").round(1),
                     width="stretch")

# ----------------------------------------------------------------------------
# Page 3 : magasins
# ----------------------------------------------------------------------------
with page3:
    villes = st.multiselect("Villes", sorted(seg["Ville"].unique()),
                            default=sorted(seg["Ville"].unique()))
    s = seg[seg["Ville"].isin(villes)]

    fig = px.scatter(s, x="PanierMoyen", y="CA", color="Segment", hover_name="ShopID",
                     hover_data=["Ville", "NbVentes"], size="NbVentes",
                     color_discrete_map={"0": "#59a14f", "1": "#4e79a7"},
                     category_orders={"Segment": ["0", "1"]},
                     title="Segmentation des magasins – Modèle : K-means (2 segments)")
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")

    st.info("Silhouette d'environ 0,15 : les magasins sont homogènes. "
            "Les segments décrivent surtout le niveau de CA, pas des groupes nets.")
    st.dataframe(s[["ShopID", "Ville", "Segment", "NbVentes", "CA", "PanierMoyen", "Variabilite"]]
                 .sort_values("CA", ascending=False).round(2),
                 width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# Page 4 : anomalies
# ----------------------------------------------------------------------------
with page4:
    c1, c2, c3 = st.columns(3)
    c1.metric("Ventes signalées", len(anom))
    c2.metric("Quantité moyenne", f"{anom['Quantite'].mean():.1f}")
    c3.metric("Prix unitaire moyen", f"{anom['PrixUnitaireCalc'].mean():.1f}")

    fig = px.scatter(anom, x="PrixUnitaireCalc", y="MontantVente", color="ScoreAnomalie",
                     hover_name="OrderID",
                     hover_data=["ShopID", "ProductID", "Quantite", "DateComplete"],
                     labels={"PrixUnitaireCalc": "Prix unitaire", "MontantVente": "Montant de la vente",
                             "ScoreAnomalie": "Score"},
                     title="Ventes inhabituelles – Modèle : Isolation Forest (1 % des ventes)",
                     color_continuous_scale="Oranges")
    fig.update_traces(marker=dict(size=11, line=dict(width=0.5, color="#333")))
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")

    st.info("Ce sont les plus grosses ventes (quantité et prix élevés), pas des erreurs : "
            "aucune incohérence de prix n'a été détectée.")
    st.dataframe(anom.sort_values("ScoreAnomalie", ascending=False).round(2),
                 width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# Page 5 : simuler une prédiction
# ----------------------------------------------------------------------------
@st.cache_resource
def modele_regression():
    """Même régression linéaire que le notebook : appris sur 2022-2023, en logarithme."""
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    # Lecture avec conversion des types directement dans SQL Server (CAST)
    schema = "" if os.environ.get("ML_DB_URL") else "dbo."
    requete = f"""
        SELECT CAST(Annee AS INT)              AS Annee,
               CAST(Mois AS INT)               AS Mois,
               CAST(JourSemaineNum AS INT)     AS JourSemaineNum,
               CAST(Ville AS VARCHAR(100))     AS Ville,
               CAST(CategoryID AS VARCHAR(50)) AS CategoryID,
               CAST(BrandName AS VARCHAR(200)) AS BrandName,
               CAST(Quantite AS FLOAT)         AS Quantite,
               CAST(MontantVente AS FLOAT)     AS MontantVente,
               CAST(PrixUnitaireCalc AS FLOAT) AS PrixUnitaireCalc
        FROM {schema}VW_ML_VENTES"""
    brut = pd.read_sql(requete, connexion())
    n_brut = len(brut)

    cat, num = ["Ville", "CategoryID", "BrandName"], ["Quantite", "Mois", "JourSemaineNum"]
    v = brut.copy()
    for c in ["Annee", "Mois", "JourSemaineNum", "Quantite", "MontantVente", "PrixUnitaireCalc"]:
        v[c] = pd.to_numeric(v[c], errors="coerce")
    for c in cat:
        v[c] = v[c].astype(str).str.strip()
    manquants = v[num + ["MontantVente"]].isna().sum().to_dict()
    v = v.dropna(subset=num + ["MontantVente"])
    v = v[(v["MontantVente"] > 0) & (v["Quantite"] > 0)]
    tr = v[v["Annee"] <= 2023]
    if tr.empty:                      # années non reconnues : on apprend sur toutes les ventes
        tr = v
    if tr.empty:
        raise ValueError(f"Aucune vente exploitable. Lignes lues : {n_brut}. "
                         f"Valeurs manquantes par colonne : {manquants}. "
                         f"Exemple de ligne lue : {brut.head(1).to_dict('records')}")
    tr = tr.copy()
    tr["Quantite"] = np.log(tr["Quantite"])
    ohe = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough")
    m = make_pipeline(ohe, LinearRegression()).fit(tr[cat + num], np.log(tr["MontantVente"]))
    return m, v


with page5:
    st.subheader("Prédire le montant d'une vente")
    st.caption("Modèle : régression linéaire (appris sur 2022-2023, MAE ≈ 434 sur 2024)")

    try:
        import numpy as np
        modele, ventes = modele_regression()
    except Exception as e:
        st.error("Impossible de charger la vue VW_ML_VENTES pour entraîner le modèle.")
        st.exception(e)
        st.stop()

    jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    mois_noms = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
                 "août", "septembre", "octobre", "novembre", "décembre"]

    c1, c2, c3 = st.columns(3)
    quantite = c1.slider("Quantité", 1, 20, 10)
    marque = c2.selectbox("Marque", sorted(ventes["BrandName"].unique()))
    categorie = c3.selectbox("Catégorie", sorted(ventes["CategoryID"].unique(), key=lambda x: int(x)
                                                 if str(x).isdigit() else str(x)))
    c4, c5, c6 = st.columns(3)
    ville_choisie = c4.selectbox("Ville", sorted(ventes["Ville"].unique()))
    mois_choisi = c5.selectbox("Mois", range(1, 13), format_func=lambda m: mois_noms[m - 1])
    jour_choisi = c6.selectbox("Jour de la semaine", range(1, 8), format_func=lambda j: jours[j - 1])

    x = pd.DataFrame([{"Ville": ville_choisie, "CategoryID": str(categorie), "BrandName": marque,
                       "Quantite": np.log(quantite), "Mois": mois_choisi, "JourSemaineNum": jour_choisi}])
    montant = float(np.exp(modele.predict(x)[0]))

    ref = ventes[ventes["BrandName"] == marque]
    prix_marque = ref["PrixUnitaireCalc"].mean()

    r1, r2, r3 = st.columns(3)
    r1.metric("Montant prédit", fmt(montant))
    r2.metric("Prix unitaire moyen de la marque", f"{prix_marque:,.1f}".replace(",", " "))
    r3.metric("Calcul simple : quantité × prix moyen", fmt(quantite * prix_marque))

    st.info("Le modèle prédit le montant à partir de la quantité et de la marque surtout ; "
            "la ville, le mois et le jour ne changent presque rien. Son erreur moyenne est "
            "d'environ 434 : la prédiction donne un ordre de grandeur, pas le montant exact, "
            "car le prix exact du produit n'est pas connu.")

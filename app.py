import re
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

st.set_page_config(page_title="Facteurs des loyers à Dakar", layout="wide")



@st.cache_data
def charger():
    df = pd.read_csv("logements_powerbi.csv")
    titre = df["titre"].str.lower()          

    # "non meublé", "sans meuble", "semi meublé" ne sont pas des meublés
    non_meuble = titre.str.contains(r"non[ -]?meubl|sans meubl|semi[ -]?meubl")

 
    df["Meublé"] = titre.str.contains("meubl") & ~non_meuble
    df["Piscine"] = titre.str.contains("piscine")
    df["Vue mer"] = titre.str.contains(
        r"vue (?:sur )?(?:la )?mer|front de mer|pieds dans")
    df["Standing"] = titre.str.contains("standing|luxe|haut de gamme")
    return df


def fmt(n):
    if pd.isna(n):
        return "–"
    return f"{n:,.0f}".replace(",", " ")


df = charger()
apps = df[df["type"] == "Appartement"]                 # tous les appartements
studios = df[df["type"] == "Studio"]
# Pour l'analyse des facteurs : appartements dont la zone est connue
d = apps[apps["zone"] != "Autres / non précisé"].copy()

FACTEURS = ["Meublé", "Piscine", "Vue mer", "Standing"]

NOMS_F = {
    "F3": "F3 (2 chambres + salon)",
    "F4": "F4 (3 chambres + salon)",
    "F5": "F5 (4 chambres + salon)",
}
d["Taille"] = d["f"].map(NOMS_F)         


d["taille_modele"] = d["f"].fillna("Non précisée")

X = pd.get_dummies(d[["zone", "source", "taille_modele"]]).astype(float)
X = X.drop(columns=["zone_Mermoz / Ouakam / Mamelles",
                    "source_Expat-Dakar", "taille_modele_F3"])
for f in FACTEURS:
    X[f] = d[f].astype(float)
X.insert(0, "const", 1.0)
y = np.log(d["prix_cfa"])


def ajuster(M):
    coef, *_ = np.linalg.lstsq(M.values, y.values, rcond=None)
    pred = M.values @ coef
    r2_ = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return coef, r2_


coef, r2 = ajuster(X)

# Écart-type de chaque coefficient -> statistique t (|t| >= 2 : effet net)
n_obs, n_par = X.shape
residus = y.values - X.values @ coef
sigma2 = (residus ** 2).sum() / (n_obs - n_par)
se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.values.T @ X.values)))
tstat = pd.Series(coef / se, index=X.columns)

effets = pd.Series((np.exp(coef) - 1) * 100, index=X.columns).drop("const")


# Importance d'un groupe de facteurs = ce que le modèle perd en précision
# quand on le retire (perte de R², en points).
def r2_sans(colonnes_retirees):
    gardees = [c for c in X.columns if c not in colonnes_retirees]
    return ajuster(X[gardees])[1]


groupes = {
    "Zone": [c for c in X.columns if c.startswith("zone_")],
    "Taille du logement (F3, F4, F5)": [c for c in X.columns
                                        if c.startswith("taille_modele_")],
    "Mots-clés du titre (meublé, piscine, vue mer, standing)": FACTEURS,
    "Source de l'annonce": ["source_Seneweb"],
}
importance = pd.Series(
    {nom: (r2 - r2_sans(cols)) * 100 for nom, cols in groupes.items()}
).sort_values()

noms = {
    "zone_Almadies / Ngor": "Zone : Almadies / Ngor",
    "zone_Banlieue": "Zone : Banlieue",
    "zone_Keur Gorgui": "Zone : Keur Gorgui",
    "zone_Point E / Fann / Centre": "Zone : Point E / Fann / Centre",
    "zone_Sicap / Liberté / Sacré-Cœur": "Zone : Sicap / Liberté",
    "zone_Yoff / Virage / Foire": "Zone : Yoff / Virage",
    "taille_modele_F4": "Taille : F4 (vs F3)",
    "taille_modele_F5": "Taille : F5 (vs F3)",
    "source_Seneweb": "Source : Seneweb (vs Expat-Dakar)",
    "Meublé": "Meublé", "Piscine": "Piscine",
    "Vue mer": "Vue mer", "Standing": "Standing / luxe",
}

tstat = tstat.drop("const").rename(index=noms)
effets = effets.rename(index=noms)
effets = effets.drop(labels=[c for c in effets.index if c not in noms.values()])
effets = effets.sort_values()


def fiabilite(nb, t):
    if nb < 20:
        return f"Faible ({nb} annonces)"
    if abs(t) >= 4 and nb >= 50:
        return "Forte"
    if abs(t) >= 2:
        return "Moyenne"
    return "Non significative"


# =====================================================================
# FILTRES (menu de gauche) : ils s'appliquent aux onglets « Trouver mon
# logement » et « Vue d'ensemble »
# =====================================================================
BUDGET_MAX = 3_000_000                 # au-delà de cette valeur : pas de maximum
LIBELLES = {"Vue mer": "Vue sur mer", "Meublé": "Meublé",
            "Piscine": "Piscine", "Standing": "Standing / luxe"}
TAILLES = ["F3", "F4", "F5", "Non précisée"]
liste_zones = sorted(d["zone"].unique())

st.sidebar.header("Mes critères")
bmin, bmax = st.sidebar.slider("Loyer mensuel (FCFA)", 0, BUDGET_MAX,
                               (0, BUDGET_MAX), step=50_000)
st.sidebar.caption(
    f"De {fmt(bmin)} à "
    + (f"{fmt(bmax)} FCFA" if bmax < BUDGET_MAX else f"{fmt(BUDGET_MAX)} FCFA et plus"))
zones_choisies = st.sidebar.multiselect(
    "Zones", liste_zones, placeholder="Toutes les zones")
tailles_choisies = st.sidebar.multiselect(
    "Taille", TAILLES, placeholder="Toutes les tailles",
    format_func=lambda t: NOMS_F.get(t, t),   # F3 -> « F3 (2 chambres + salon) »
    help="F3 = 2 chambres + salon, F4 = 3 chambres + salon, F5 = 4 chambres + salon.")
# Rien de choisi = pas de filtre (on garde toutes les zones / toutes les tailles)
if not zones_choisies:
    zones_choisies = liste_zones
if not tailles_choisies:
    tailles_choisies = TAILLES
st.sidebar.markdown("**Seulement les annonces avec :**")
exigences = [f for f in LIBELLES if st.sidebar.checkbox(LIBELLES[f])]

masque = ((d["prix_cfa"] >= bmin) & d["zone"].isin(zones_choisies)
          & d["taille_modele"].isin(tailles_choisies))
if bmax < BUDGET_MAX:
    masque &= d["prix_cfa"] <= bmax
for f in exigences:
    masque &= d[f]
df_f = d[masque]              # annonces qui correspondent aux critères

st.sidebar.info(f"Annonces qui correspondent : {len(df_f)} sur {len(d)}.")
st.sidebar.caption(
    "Ces critères s'appliquent aux onglets « Trouver mon logement » et "
    "« Vue d'ensemble ». Les autres onglets utilisent toutes les annonces.")

st.title("Quels facteurs influencent le loyer à Dakar ?")
st.caption(
    f"{len(df)} annonces de location (Seneweb + Expat-Dakar) : {len(apps)} appartements "
    f"et {len(studios)} studios. Les chiffres clés portent sur les appartements ; "
    f"l'analyse des facteurs porte sur les {len(d)} appartements dont la zone est connue.")

# ---------- Chiffres clés : appartements ----------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Nombre d'appartements", fmt(len(apps)))
k2.metric("Loyer médian (FCFA/mois)", fmt(apps["prix_cfa"].median()))
k3.metric("Loyer moyen (FCFA/mois)", fmt(apps["prix_cfa"].mean()))
k4.metric("Part à moins de 300 000 FCFA",
          f"{(apps['prix_cfa'] < 300000).mean() * 100:.1f} %".replace(".", ","))
k5.metric("Loyer médian des studios", fmt(studios["prix_cfa"].median()))

tab0, tab1, tab3, tab6, tab5 = st.tabs([
    "Trouver mon logement", "Vue d'ensemble", "Effets et limites",
    "Enquête 2011 (ANSD)", "Synthèse"])
# Onglets fusionnés : « Zone et taille » s'affiche dans « Vue d'ensemble »,
# « Limites des données » s'affiche dans « Effets et limites »
tab2 = tab1
tab4 = tab3

# ---------------------------------------------------------------------
# ONGLET 0 : trouver où chercher selon son budget (utilise les filtres)
# ---------------------------------------------------------------------
with tab0:
    st.subheader("Trouver où chercher selon mon budget")
    st.markdown(
        "**Comment faire ?**\n\n"
        "1. Dans le menu de gauche, règle ton **budget** : le minimum et le maximum "
        "que tu veux payer par mois (sur téléphone, ouvre le menu avec la flèche en "
        "haut à gauche).\n"
        "2. Si tu veux, choisis une taille, des zones, ou coche « Vue sur mer », "
        "« Meublé »...\n"
        "3. Cette page te montre **dans quelles zones** se trouvent les logements "
        "qui correspondent.")

    if df_f.empty:
        st.warning("Aucune annonce ne correspond à ces critères. Essaie d'augmenter "
                   "le budget maximum ou de retirer un critère.")
    else:
        par_zone = (df_f.groupby("zone")["prix_cfa"]
                    .agg(["count", "median", "min", "max"]).reset_index())
        plus_choix = par_zone.sort_values("count").iloc[-1]
        fiables = par_zone[par_zone["count"] >= 5]

        m_a, m_b = st.columns(2)
        m_a.metric("Annonces qui correspondent", fmt(len(df_f)))
        m_b.metric("Loyer médian de ces annonces (FCFA/mois)",
                   fmt(df_f["prix_cfa"].median()))

        phrase = (f"Nombre d'annonces qui correspondent à tes critères : **{len(df_f)}**. "
                  f"C'est dans la zone **{plus_choix['zone']}** que tu as le plus "
                  f"de choix ({int(plus_choix['count'])} annonces).")
        if not fiables.empty:
            moins = fiables.sort_values("median").iloc[0]
            phrase += (f" Parmi les zones qui ont au moins 5 annonces, la moins chère "
                       f"est **{moins['zone']}** (loyer médian : "
                       f"{fmt(moins['median'])} FCFA par mois).")
        st.markdown(phrase)

        ordre_z = par_zone.sort_values("count")
        fz = px.bar(x=ordre_z["count"], y=ordre_z["zone"], orientation="h",
                    text=ordre_z["count"], title="Nombre d'annonces par zone")
        fz.update_traces(marker_color="#2E75B6", textposition="outside")
        fz.update_xaxes(range=[0, ordre_z["count"].max() * 1.2])
        fz.update_layout(xaxis_title="Annonces", yaxis_title=None)
        st.plotly_chart(fz, width="stretch")

        tableau = pd.DataFrame({
            "Zone": par_zone["zone"], "Annonces": par_zone["count"],
            "Loyer médian": par_zone["median"].map(fmt),
            "Le moins cher": par_zone["min"].map(fmt),
            "Le plus cher": par_zone["max"].map(fmt),
        }).sort_values("Annonces", ascending=False)
        st.dataframe(tableau, hide_index=True, width="stretch")
        st.caption("Ce sont des prix demandés dans les annonces, pas des loyers "
                   "réellement payés. Une zone avec peu d'annonces donne un chiffre "
                   "moins fiable.")

# ---------------------------------------------------------------------
# ONGLET 1 : comparaison simple "avec" / "sans" pour chaque facteur
# ---------------------------------------------------------------------
with tab1:
    if df_f.empty:
        st.info("Aucune annonce ne correspond à tes critères (menu de gauche).")
    else:
        st.subheader("Loyer médian avec / sans chaque caractéristique")

        lignes = []
        for f in FACTEURS:
            for val, lib in [(False, "Sans"), (True, "Avec")]:
                sous = df_f[df_f[f] == val]["prix_cfa"]
                lignes.append({"Facteur": f, "Cas": lib,
                               "Loyer médian": sous.median(), "Annonces": len(sous)})
        comp = pd.DataFrame(lignes)

        fig = px.bar(comp, x="Facteur", y="Loyer médian", color="Cas",
                     barmode="group", text=comp["Loyer médian"].map(fmt),
                     hover_data={"Annonces": True},
                     color_discrete_map={"Sans": "#A6A6A6", "Avec": "#2E75B6"})
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[0, comp["Loyer médian"].max() * 1.2])
        fig.update_layout(yaxis_title="FCFA par mois", xaxis_title=None,
                          legend_title_text=None)
        st.plotly_chart(fig, width="stretch")

        n = df_f[FACTEURS].sum()
        st.caption("Annonces avec le facteur : " +
                   ", ".join(f"{k} = {int(v)}" for k, v in n.items()) + ".")

        st.subheader("Loyer médian par zone et par taille de logement")
        c1, c2 = st.columns(2)

        z = df_f.groupby("zone")["prix_cfa"].median().sort_values()
        figz = px.bar(x=z.values, y=z.index, orientation="h",
                      text=[fmt(v) for v in z.values], title="Par zone")
        figz.update_traces(marker_color="#2E75B6", textposition="outside")
        figz.update_xaxes(range=[0, z.max() * 1.2])
        figz.update_layout(xaxis_title=None, yaxis_title=None)
        c1.plotly_chart(figz, width="stretch")

        t = df_f.groupby("Taille")["prix_cfa"].median().sort_index()
        if t.empty:
            c2.info("La taille (F3, F4, F5) n'est pas précisée dans ces annonces.")
        else:
            figt = px.bar(x=t.index, y=t.values, text=[fmt(v) for v in t.values],
                          title="Par taille du logement")
            figt.update_traces(marker_color="#ED7D31", textposition="outside")
            figt.update_yaxes(range=[0, t.max() * 1.2])
            figt.update_layout(xaxis_title=None, yaxis_title=None)
            c2.plotly_chart(figt, width="stretch")
        c2.caption(f"Taille connue pour {int(df_f['Taille'].notna().sum())} appartements "
                   f"sur {len(df_f)}.")

# ---------------------------------------------------------------------
# ONGLET 2 : zone x taille (les facteurs se combinent)
# ---------------------------------------------------------------------
with tab2:
    st.divider()
    st.subheader("Un même type de logement coûte-t-il pareil partout ?")
    if df_f.empty:
        st.info("Aucune annonce ne correspond à tes critères (menu de gauche).")
    else:
        zt = (df_f.groupby(["zone", "Taille"])["prix_cfa"]
              .agg(["median", "count"]).reset_index())
        zt = zt[zt["count"] >= 5]        # on garde les groupes avec au moins 5 annonces

        if zt.empty:
            st.info("Pas assez d'annonces (au moins 5 par groupe) pour ce graphique avec ces critères.")
        else:
            figzt = px.bar(zt, x="zone", y="median", color="Taille", barmode="group",
                           text=zt["median"].map(fmt), hover_data={"count": True},
                           category_orders={"Taille": list(NOMS_F.values())},
                           labels={"Taille": "Taille", "median": "Loyer médian (FCFA)",
                                   "count": "Annonces"})
            figzt.update_traces(textposition="outside")
            figzt.update_yaxes(range=[0, zt["median"].max() * 1.2])
            figzt.update_layout(xaxis_title=None)
            st.plotly_chart(figzt, width="stretch")
            st.caption("Seuls les groupes avec au moins 5 annonces sont affichés. "
                       "À taille égale, le loyer change fortement selon la zone : "
                       "les deux facteurs s'ajoutent.")

# ---------------------------------------------------------------------
# ONGLET 3 : effets "toutes choses égales par ailleurs", PAR FAMILLE
# ---------------------------------------------------------------------
with tab3:
    st.subheader("Effet de chaque facteur, les autres étant fixés")

    # Même échelle sur tous les graphiques pour pouvoir les comparer
    bornes = [effets.min() - 25, effets.max() + 30]

    # Familles de facteurs
    noms_zone = [i for i in effets.index if i.startswith("Zone : ")]
    noms_taille = [i for i in effets.index if i.startswith("Taille : ")]
    noms_carac = ["Meublé", "Piscine", "Vue mer", "Standing / luxe"]
    nom_source = "Source : Seneweb (vs Expat-Dakar)"
    nb_carac = {"Meublé": int(d["Meublé"].sum()), "Piscine": int(d["Piscine"].sum()),
                "Vue mer": int(d["Vue mer"].sum()),
                "Standing / luxe": int(d["Standing"].sum())}

    def barres(liste, titre, hauteur, avec_nb=False):
        sel = effets[liste].sort_values()
        # une étoile * quand l'effet n'est pas net (|t| < 2)
        textes = [f"{v:+.0f} %" + (" *" if abs(tstat[n]) < 2 else "")
                  for n, v in sel.items()]
        if avec_nb:
            etiq = [f"{n} ({nb_carac[n]} annonces)" for n in sel.index]
        else:
            etiq = [n.split(" : ")[-1] for n in sel.index]
        fig_ = px.bar(x=sel.values, y=etiq, orientation="h", text=textes,
                      color=sel.values > 0,
                      color_discrete_map={True: "#70AD47", False: "#C00000"},
                      title=titre)
        fig_.update_traces(textposition="outside")
        fig_.update_layout(showlegend=False, xaxis_title="Écart de loyer en %",
                           yaxis_title=None, height=hauteur, title_font_size=16)
        fig_.update_xaxes(range=bornes)
        st.plotly_chart(fig_, width="stretch")

    # ----- Ligne 1 : l'endroit et la taille -----
    g1, g2 = st.columns([3, 2])
    with g1:
        barres(noms_zone, "1. L'endroit : la zone", 340)
        st.caption("Référence : Mermoz / Ouakam / Mamelles.")
    with g2:
        barres(noms_taille, "2. La taille du logement", 340)
        st.caption("Référence : F3 (2 chambres + salon). "
                   "F4 = 3 chambres + salon, F5 = 4 chambres + salon.")

    # ----- Ligne 2 : caractéristiques de l'annonce et source -----
    g3, g4 = st.columns([3, 2])
    with g3:
        barres(noms_carac, "3. Les caractéristiques de l'annonce", 320, avec_nb=True)
        st.caption("Référence : même logement sans cette mention dans le titre. "
                   "La piscine repose sur très peu d'annonces.")
    with g4:
        st.markdown("##### 4. La source de l'annonce")
        st.metric("Seneweb par rapport à Expat-Dakar",
                  f"{effets[nom_source]:+.0f} %".replace("+", "+"))
# ---------------------------------------------------------------------
# ONGLET 4 : limites
# ---------------------------------------------------------------------
with tab4:
    st.divider()
    st.subheader("Ce que les données ne permettent pas de dire")
    manque = pd.DataFrame({
        "Variable": ["Surface (m²)", "Nombre de pièces",
                     "Taille : F3, F4 ou F5 lue dans le titre"],
        "Appartements renseignés": [int(apps["surface_m2"].notna().sum()),
                                    int(apps["pieces"].notna().sum()),
                                    int(apps["f"].notna().sum())],
    })
    manque["Part des appartements"] = (
        manque["Appartements renseignés"] / len(apps) * 100
    ).round(1).astype(str).str.replace(".", ",", regex=False) + " %"
    st.dataframe(manque, hide_index=True, width="stretch")
    st.markdown(
        "- La **surface** est trop peu renseignée pour être un facteur central.\n"
        "- Vue mer, piscine, standing et meublé sont lus dans le **titre** de "
        "l'annonce, donc seulement quand l'annonceur les mentionne. « Standing » "
        "est un mot de vendeur : il peut aussi refléter un loyer déjà élevé.\n"
        "- Les meublés à très bas prix (probablement des prix à la nuit) ont été "
        "retirés au nettoyage, ce qui peut gonfler l'effet « meublé ».\n"
        "- Ce sont des **prix demandés**, pas des loyers réellement payés.\n"
        "- Une corrélation n'est pas une preuve de cause : le modèle montre des "
        "écarts, pas des relations de cause à effet."
    )

# ---------------------------------------------------------------------
# ONGLET 6 : enquête EMSILD 2011 (ANSD) - loyers PAYÉS par les locataires
# ---------------------------------------------------------------------
@st.cache_data
def charger_2010():
    return pd.read_csv("emsild_locataires.csv")


def modele_2010(e):
    """Même méthode que pour les annonces : log(loyer) expliqué par tous les facteurs."""
    X2 = pd.get_dummies(e[["departement", "type", "carrelage", "etat"]]).astype(float)
    X2 = X2.drop(columns=["departement_Pikine", "type_Chambre(s)",
                          "carrelage_aucun", "etat_assez bon"])
    X2["nb_chambres"] = e["nb_chambres"].astype(float)
    X2["premier_occupant"] = e["premier_occupant"].astype(float)
    X2["agence"] = e["agence"].astype(float)
    X2["anciennete"] = e["anciennete"].astype(float)
    X2.insert(0, "const", 1.0)
    y2 = np.log(e["loyer"])

    def aj(M):
        c, *_ = np.linalg.lstsq(M.values, y2.values, rcond=None)
        p = M.values @ c
        return c, 1 - ((y2 - p) ** 2).sum() / ((y2 - y2.mean()) ** 2).sum()

    c, r2_ = aj(X2)
    res = y2.values - X2.values @ c
    s2 = (res ** 2).sum() / (len(y2) - X2.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X2.values.T @ X2.values)))
    eff = pd.Series((np.exp(c) - 1) * 100, index=X2.columns).drop("const")
    t = pd.Series(c / se, index=X2.columns).drop("const")
    grp = {
        "Nombre de chambres": ["nb_chambres"],
        "Type de logement": [k for k in X2 if k.startswith("type_")],
        "Département": [k for k in X2 if k.startswith("departement_")],
        "Carrelage": [k for k in X2 if k.startswith("carrelage_")],
        "Ancienneté dans le logement": ["anciennete"],
        "État du logement": [k for k in X2 if k.startswith("etat_")],
        "Passage par une agence": ["agence"],
        "Premier occupant": ["premier_occupant"],
    }
    imp_ = pd.Series({n: (r2_ - aj(X2[[k for k in X2 if k not in cols]])[1]) * 100
                      for n, cols in grp.items()}).sort_values()
    return eff, t, r2_, imp_


with tab6:
    st.subheader("Et en 2011 ? L'enquête EMSILD de l'ANSD : des loyers réellement payés")
    try:
        loc = charger_2010()
    except FileNotFoundError:
        st.warning("Fichier « emsild_locataires.csv » introuvable : place-le dans le "
                   "même dossier que l'application.")
        loc = None

    if loc is not None:
        e10 = loc.dropna(subset=["etat", "departement"])
        e10 = e10[e10["nb_chambres"] > 0].copy()
        eff10, t10, r2_10, imp10 = modele_2010(e10)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ménages locataires interrogés", fmt(len(loc)))
        m2.metric("Loyer médian payé (FCFA/mois)", fmt(loc["loyer"].median()))
        m3.metric("Louent une ou plusieurs chambres",
                  f"{(loc['type'] == 'Chambre(s)').mean() * 100:.0f} %")
        m4.metric("Constatent une hausse en 10 ans",
                  f"{(loc['hausse'] == 'hausse').mean() * 100:.0f} %")
        st.caption("Enquête de 2011, loyers payés (et non demandés), échantillon "
                   "réparti à peu près également entre Dakar, Pikine, Guédiawaye et "
                   "Rufisque : il ne représente donc pas la région dans son ensemble.")

        # --- loyers médians ---
        c1, c2 = st.columns(2)
        dep = e10.groupby("departement")["loyer"].median().sort_values()
        fd = px.bar(x=dep.values, y=dep.index, orientation="h",
                    text=[fmt(v) for v in dep.values], title="Loyer médian par département")
        fd.update_traces(marker_color="#2E75B6", textposition="outside")
        fd.update_xaxes(range=[0, dep.max() * 1.25])
        fd.update_layout(xaxis_title="FCFA par mois", yaxis_title=None, height=320)
        c1.plotly_chart(fd, width="stretch")

        typ = e10.groupby("type")["loyer"].agg(["median", "count"]).sort_values("median")
        ft = px.bar(x=typ["median"], y=typ.index, orientation="h",
                    text=[f"{fmt(m)}  ({n} ménages)" for m, n in zip(typ["median"], typ["count"])],
                    title="Loyer médian par type de logement")
        ft.update_traces(marker_color="#ED7D31", textposition="outside")
        ft.update_xaxes(range=[0, typ["median"].max() * 1.5])
        ft.update_layout(xaxis_title="FCFA par mois", yaxis_title=None, height=320)
        c2.plotly_chart(ft, width="stretch")

        # --- effets par famille ---
        st.markdown(f"#### Effet de chaque facteur, les autres étant fixés "
                    f"(le modèle explique environ **{r2_10 * 100:.0f} %** des écarts)")
        noms10 = {
            "departement_Dakar": "Dakar (vs Pikine)", "departement_Guédiawaye": "Guédiawaye (vs Pikine)",
            "departement_Rufisque": "Rufisque (vs Pikine)",
            "type_maison basse": "Maison basse (vs chambre)",
            "type_studio/appart": "Studio / appart. (vs chambre)",
            "type_R+1 / autre": "R+1 / autre (vs chambre)", "nb_chambres": "Par chambre en plus",
            "carrelage_complet/marbre": "Carrelage complet (vs aucun)",
            "carrelage_partiel": "Carrelage partiel (vs aucun)",
            "etat_bon état ou +": "Bon état ou mieux", "etat_mauvais": "Mauvais état",
            "agence": "Loué par une agence", "premier_occupant": "Premier occupant",
            "anciennete": "Par année dans le logement",
        }
        fam10 = {
            "1. Le lieu : le département": ["departement_Dakar", "departement_Guédiawaye", "departement_Rufisque"],
            "2. Le logement : type et chambres": ["type_maison basse", "type_studio/appart", "type_R+1 / autre", "nb_chambres"],
            "3. Les finitions et l'état": ["carrelage_complet/marbre", "carrelage_partiel", "etat_bon état ou +", "etat_mauvais"],
            "4. Les conditions de location": ["agence", "premier_occupant", "anciennete"],
        }
        bornes10 = [eff10.min() - 30, eff10.max() + 35]

        def barres10(liste, titre):
            sel = eff10[liste].sort_values()
            textes = [f"{v:+.0f} %" + (" *" if abs(t10[n]) < 2 else "") for n, v in sel.items()]
            fg = px.bar(x=sel.values, y=[noms10[n] for n in sel.index], orientation="h",
                        text=textes, color=sel.values > 0,
                        color_discrete_map={True: "#70AD47", False: "#C00000"}, title=titre)
            fg.update_traces(textposition="outside")
            fg.update_layout(showlegend=False, xaxis_title="Écart de loyer en %",
                             yaxis_title=None, height=320, title_font_size=16)
            fg.update_xaxes(range=bornes10)
            return fg

        (a1, a2), (a3, a4) = st.columns(2), st.columns(2)
        for col, (titre, liste) in zip([a1, a2, a3, a4], fam10.items()):
            col.plotly_chart(barres10(liste, titre), width="stretch")
        st.caption("* Effet non net statistiquement : à ne pas interpréter.")

        # --- importance ---
        fi = px.bar(x=imp10.values, y=imp10.index, orientation="h",
                    text=[f"{v:.1f} pts" for v in imp10.values],
                    title="Part des écarts de loyer expliquée par chaque facteur")
        fi.update_traces(marker_color="#ED7D31", textposition="outside")
        fi.update_xaxes(range=[0, imp10.max() * 1.25])
        fi.update_layout(xaxis_title="Points d'explication perdus si on retire le facteur",
                         yaxis_title=None, height=420)
        st.plotly_chart(fi, width="stretch")

        # --- causes perçues ---
        st.markdown("#### Ce que pensent les locataires : première cause de la hausse des loyers")
        cs = (loc["cause1"].dropna().value_counts(normalize=True) * 100).head(6).sort_values()
        fc = px.bar(x=cs.values, y=cs.index, orientation="h",
                    text=[f"{v:.0f} %" for v in cs.values])
        fc.update_traces(marker_color="#2E75B6", textposition="outside")
        fc.update_xaxes(range=[0, cs.max() * 1.25])
        fc.update_layout(xaxis_title="Part des locataires (%)", yaxis_title=None, height=340)
        st.plotly_chart(fc, width="stretch")
        st.info("Les deux sources (annonces 2026 et enquête 2011) montrent que le lieu et la "
                "taille du logement pèsent lourd. Mais les chiffres ne sont pas comparables "
                "en valeur : loyers payés (2011, souvent une chambre) contre prix demandés "
                "(2026, surtout des appartements).")


# ---------------------------------------------------------------------
# ONGLET 5 : synthèse
# ---------------------------------------------------------------------
with tab5:
    st.subheader("Synthèse : qu'est-ce qui fait varier le loyer à Dakar ?")

    e = effets
    ordre = importance.sort_values(ascending=False)
    QUOI = {
        "Zone": "le quartier",
        "Taille du logement (F3, F4, F5)": "la taille du logement",
        "Mots-clés du titre (meublé, piscine, vue mer, standing)":
            "les « plus » mentionnés dans l'annonce (vue sur mer, meublé, standing)",
        "Source de l'annonce": "le site où l'annonce est publiée",
    }
    zones_nettes = effets[[i for i in effets.index
                           if i.startswith("Zone : ") and abs(tstat[i]) >= 2]]
    z_chere = zones_nettes.idxmax().split(" : ")[-1]
    z_basses = [i.split(" : ")[-1] for i in zones_nettes.sort_values().index[:2]]

    # --- 1. L'essentiel, en une phrase ---
    essentiel_txt = (
        f"**L'essentiel :** à Dakar, ce qui pèse le plus sur le loyer, c'est "
        f"**{QUOI[ordre.index[0]]}**. Viennent ensuite **{QUOI[ordre.index[1]]}** "
        f"puis **{QUOI[ordre.index[2]]}**. Ce qui compte le moins : "
        f"**{QUOI[ordre.index[3]]}**.")
    st.success(essentiel_txt)

    # --- 2. Ce qui fait varier le loyer, expliqué sans graphique ---
    DETAIL = {
        "Zone": (
            f"**Le quartier.** Un appartement à **{z_chere}** coûte environ "
            f"{zones_nettes.max():.0f} % de plus qu'un appartement de même taille à "
            f"Mermoz / Ouakam / Mamelles, alors que dans la zone **{z_basses[0]}** "
            f"il coûte environ {abs(zones_nettes.min()):.0f} % de moins."),
        "Taille du logement (F3, F4, F5)": (
            f"**La taille.** Par rapport à un F3 (2 chambres + salon), un F4 "
            f"(3 chambres + salon) coûte environ {e['Taille : F4 (vs F3)']:.0f} % de "
            f"plus et un F5 (4 chambres + salon) environ "
            f"{e['Taille : F5 (vs F3)']:.0f} % de plus."),
        "Mots-clés du titre (meublé, piscine, vue mer, standing)": (
            f"**Les « plus » de l'annonce.** Quand l'annonce parle d'une vue sur mer, "
            f"le loyer est environ {e['Vue mer']:.0f} % plus élevé ; pour « meublé » "
            f"c'est environ {e['Meublé']:.0f} % et pour « standing / luxe » environ "
            f"{e['Standing / luxe']:.0f} %. Pour la piscine, il y a trop peu "
            f"d'annonces pour conclure."),
        "Source de l'annonce": (
            f"**Le site.** À quartier et taille égaux, les annonces de Seneweb sont "
            f"environ {abs(e['Source : Seneweb (vs Expat-Dakar)']):.0f} % moins chères "
            f"que celles d'Expat-Dakar. On ne sait pas pourquoi (public différent, "
            f"type de logements publiés...)."),
    }
    st.markdown("#### Ce qui fait varier le loyer, du plus important au moins important")
    st.markdown("\n".join(f"{i}. {DETAIL[n]}" for i, n in enumerate(ordre.index, 1)))
    # --- 2 bis. Ce que dit l'enquête de 2011 (un appui pour les résultats) ---
    points_enquete = []
    if loc is not None:
        med_dep = e10.groupby("departement")["loyer"].median()
        med_type = e10.groupby("type")["loyer"].median()
        causes = (loc["cause1"].dropna().value_counts(normalize=True) * 100).head(3)

        def ecart_dep(nom):
            """Écart d'un département avec Pikine, en mots (ou « pas de différence »)."""
            v = eff10[f"departement_{nom}"]
            if abs(t10[f"departement_{nom}"]) < 2:
                return f"{nom} ne se distingue pas nettement de Pikine"
            return f"{nom} est environ {abs(v):.0f} % {'plus' if v > 0 else 'moins'} cher"

        points_enquete = [
            f"**Combien paient les locataires ?** Le loyer médian payé est de "
            f"**{fmt(loc['loyer'].median())} FCFA** par mois, et "
            f"{(loc['type'] == 'Chambre(s)').mean() * 100:.0f} % des ménages louent une "
            f"ou plusieurs chambres.",
            f"**Le lieu compte beaucoup.** Le loyer médian est de "
            f"{fmt(med_dep['Dakar'])} FCFA à Dakar, contre {fmt(med_dep['Pikine'])} à "
            f"Pikine, {fmt(med_dep['Guédiawaye'])} à Guédiawaye et "
            f"{fmt(med_dep['Rufisque'])} à Rufisque. À logement comparable, Dakar est "
            f"environ {eff10['departement_Dakar']:.0f} % plus cher que Pikine ; "
            f"{ecart_dep('Guédiawaye')} ; {ecart_dep('Rufisque')}.",
            f"**La taille du logement pèse lourd.** Chaque chambre en plus ajoute "
            f"environ {eff10['nb_chambres']:.0f} % au loyer. Le loyer médian est de "
            f"{fmt(med_type['Chambre(s)'])} FCFA pour une chambre, contre "
            f"{fmt(med_type['studio/appart'])} FCFA pour un studio ou un appartement.",
            f"**Les finitions et l'état comptent aussi.** Un logement entièrement "
            f"carrelé (ou en marbre) coûte environ {eff10['carrelage_complet/marbre']:.0f} "
            f"% de plus qu'un logement sans carrelage, et un logement en mauvais état "
            f"environ {abs(eff10['etat_mauvais']):.0f} % de moins qu'un logement en assez "
            f"bon état.",
            f"**Les conditions de location.** Passer par une agence va avec un loyer "
            f"environ {eff10['agence']:.0f} % plus élevé. Plus on reste longtemps dans le "
            f"même logement, plus le loyer est bas (environ "
            f"{abs(eff10['anciennete']):.0f} % de moins par année passée dans le "
            f"logement).",
            f"**Ce qu'en pensent les locataires.** "
            f"{(loc['hausse'] == 'hausse').mean() * 100:.0f} % trouvent que les loyers "
            f"ont augmenté en 10 ans. Les causes les plus citées : « {causes.index[0]} » "
            f"({causes.iloc[0]:.0f} %), « {causes.index[1]} » ({causes.iloc[1]:.0f} %) et "
            f"« {causes.index[2]} » ({causes.iloc[2]:.0f} %).",
        ]
        intro_enquete = (
            "Pour vérifier ces résultats, voici ce que dit l'enquête de l'ANSD "
            f"(EMSILD) : {fmt(len(loc))} ménages locataires ont déclaré le loyer qu'ils "
            "paient réellement.")
        conclusion_enquete = (
            "**Ce que ça confirme :** comme dans les annonces, le lieu et la taille du "
            "logement sont les facteurs qui pèsent le plus. Les montants ne sont pas "
            "comparables : loyers payés en 2011, souvent pour une chambre, contre prix "
            "demandés aujourd'hui, surtout pour des appartements.")
        st.markdown("#### Ce que dit l'enquête de 2011 (loyers réellement payés)")
        st.markdown(intro_enquete)
        st.markdown("\n".join("- " + p for p in points_enquete))
        st.markdown(conclusion_enquete)

    # --- 3. Recommandations ---
    reco = [
        f"**Ton budget est serré ?** Commence par les zones les moins chères : "
        f"**{z_basses[0]}** et **{z_basses[1]}**. Choisis la plus petite taille qui te "
        f"convient : chaque taille en plus ajoute beaucoup au loyer.",
        "**Tu cherches un grand logement (famille) ?** À taille égale, l'écart entre "
        "les quartiers est très grand : compare plusieurs zones avant de choisir.",
        f"**Tu veux une vue sur mer, du standing ou un meublé ?** Prévois un budget "
        f"nettement plus élevé (la vue sur mer va avec environ {e['Vue mer']:.0f} % de "
        f"loyer en plus). Si ce n'est pas indispensable, ne les cherche pas.",
        "**Tu ne sais pas par où commencer ?** Va dans l'onglet « Trouver mon "
        "logement », règle ton budget dans le menu de gauche et regarde dans quelles "
        "zones il y a le plus d'annonces.",
        "**Avant de décider :** compare plusieurs annonces et plusieurs sites. Ce sont "
        "des prix demandés, le prix final peut être différent.",
    ]
    st.markdown("#### Nos recommandations")
    st.markdown("\n".join("- " + r for r in reco))
    zone_telechargement = st.container()     # le bouton du rapport s'affiche ici

    # --- Tableau récapitulatif (calculé pour le rapport PDF) ---
    nb = {
        "Zone": int((d["zone"] == "Point E / Fann / Centre").sum()),
        "Taille": int((d["f"] == "F5").sum()),
        "Vue mer": int(d["Vue mer"].sum()),
        "Piscine": int(d["Piscine"].sum()),
        "Standing / luxe": int(d["Standing"].sum()),
        "Meublé": int(d["Meublé"].sum()),
        "Source": int((d["source"] == "Seneweb").sum()),
    }
    e = effets
    recap = pd.DataFrame({
        "Facteur": ["Zone", "Taille du logement", "Vue mer", "Piscine",
                    "Standing / luxe", "Meublé", "Source de l'annonce"],
        "Effet sur le loyer": [
            f"Centre {e['Zone : Point E / Fann / Centre']:+.0f} %, "
            f"Banlieue {e['Zone : Banlieue']:+.0f} % (vs Mermoz / Ouakam)",
            f"F4 {e['Taille : F4 (vs F3)']:+.0f} %, F5 {e['Taille : F5 (vs F3)']:+.0f} % (vs F3)",
            f"{e['Vue mer']:+.0f} %",
            f"{e['Piscine']:+.0f} %",
            f"{e['Standing / luxe']:+.0f} %",
            f"{e['Meublé']:+.0f} %",
            f"Seneweb {e['Source : Seneweb (vs Expat-Dakar)']:+.0f} %"],
        "Annonces concernées": [nb["Zone"], nb["Taille"], nb["Vue mer"], nb["Piscine"],
                                nb["Standing / luxe"], nb["Meublé"], nb["Source"]],
        "Fiabilité": [
            fiabilite(nb["Zone"], tstat["Zone : Point E / Fann / Centre"]),
            fiabilite(nb["Taille"], tstat["Taille : F5 (vs F3)"]),
            fiabilite(nb["Vue mer"], tstat["Vue mer"]),
            fiabilite(nb["Piscine"], tstat["Piscine"]),
            fiabilite(nb["Standing / luxe"], tstat["Standing / luxe"]),
            fiabilite(nb["Meublé"], tstat["Meublé"]),
            fiabilite(nb["Source"], tstat["Source : Seneweb (vs Expat-Dakar)"])],
    })

    # --- Rapport à télécharger (fichier PDF) ---
    def gras(txt):
        """Transforme **gras** en balise PDF, en protégeant les caractères spéciaux."""
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(txt))

    def fabriquer_pdf():
        styles = getSampleStyleSheet()
        normal = ParagraphStyle("normal", parent=styles["Normal"], fontSize=10, leading=14)
        petit = ParagraphStyle("petit", parent=normal, fontSize=8.5, leading=11)
        titre1 = ParagraphStyle("titre1", parent=styles["Heading1"],
                                textColor=colors.HexColor("#1F4E79"))
        titre2 = ParagraphStyle("titre2", parent=styles["Heading2"],
                                textColor=colors.HexColor("#2E75B6"), spaceBefore=14)

        def liste(textes, numerotee=False):
            return ListFlowable(
                [ListItem(Paragraph(gras(t), normal), leftIndent=14) for t in textes],
                bulletType="1" if numerotee else "bullet", leftIndent=14)

        # Encadré « L'essentiel »
        encadre = Table([[Paragraph(gras(essentiel_txt), normal)]], colWidths=[17 * cm])
        encadre.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E8F5E9")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#70AD47")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))

        # Tableau « facteur par facteur »
        lignes = [[Paragraph(f"<b>{escape(c)}</b>", petit) for c in recap.columns]]
        for _, ligne in recap.iterrows():
            lignes.append([Paragraph(escape(str(v)), petit) for v in ligne])
        tableau_pdf = Table(lignes, colWidths=[3.2 * cm, 7.3 * cm, 2.5 * cm, 4.0 * cm],
                            repeatRows=1)
        tableau_pdf.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F4F8")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP")]))

        limites = [
            "Ce sont des prix demandés dans les annonces, pas des loyers réellement payés.",
            "Vue mer, piscine, standing et meublé sont lus dans le titre de l'annonce, "
            "donc seulement quand l'annonceur les mentionne.",
            f"Le modèle explique environ {r2 * 100:.0f} % des écarts de loyer : le reste "
            "vient de ce que les données ne contiennent pas.",
            "Ce sont des écarts observés, pas des relations de cause à effet.",
        ]
        intro = (f"{len(df)} annonces de location (Seneweb + Expat-Dakar) : "
                 f"{len(apps)} appartements et {len(studios)} studios. Loyer médian des "
                 f"appartements : {fmt(apps['prix_cfa'].median())} FCFA par mois "
                 f"(moyenne : {fmt(apps['prix_cfa'].mean())} FCFA).")
        note_fiab = ("Fiabilité : « Forte » = effet net et beaucoup d'annonces ; "
                     "« Moyenne » = effet net mais moins d'annonces ou effet plus "
                     "discret ; « Faible » = moins de 20 annonces.")

        bloc_enquete = []
        if points_enquete:
            bloc_enquete = [
                Paragraph("Ce que dit l'enquête de 2011 : les loyers réellement payés",
                          titre2),
                Paragraph(gras(intro_enquete), normal), Spacer(1, 4),
                liste(points_enquete), Spacer(1, 4),
                Paragraph(gras(conclusion_enquete), normal)]

        contenu = [
            Paragraph("Quels facteurs influencent le loyer à Dakar ?", titre1),
            Paragraph(escape(intro), normal), Spacer(1, 10), encadre,
            Paragraph("Ce qui fait varier le loyer, du plus important au moins "
                      "important", titre2),
            liste([DETAIL[n] for n in ordre.index], numerotee=True),
            *bloc_enquete,
            Paragraph("Nos recommandations", titre2), liste(reco),
            Paragraph("Facteur par facteur", titre2), tableau_pdf, Spacer(1, 4),
            Paragraph(escape(note_fiab), petit),
            Paragraph("Limites", titre2), liste(limites),
        ]
        tampon = BytesIO()
        SimpleDocTemplate(tampon, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                          topMargin=2 * cm, bottomMargin=2 * cm,
                          title="Quels facteurs influencent le loyer à Dakar ?"
                          ).build(contenu)
        return tampon.getvalue()

    rapport_pdf = fabriquer_pdf()
    zone_telechargement.download_button(
        "Télécharger le rapport (PDF)", data=rapport_pdf,
        file_name="rapport_loyers_dakar.pdf", mime="application/pdf")
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Vue d'ensemble", "Zone et taille",
    "Effet réel de chaque facteur", "Limites des données", "Synthèse",
    "Enquête 2011 (ANSD)"])

# ---------------------------------------------------------------------
# ONGLET 1 : comparaison simple "avec" / "sans" pour chaque facteur
# ---------------------------------------------------------------------
with tab1:
    st.subheader("Loyer médian avec / sans chaque caractéristique")

    lignes = []
    for f in FACTEURS:
        for val, lib in [(False, "Sans"), (True, "Avec")]:
            sous = d[d[f] == val]["prix_cfa"]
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

    n = d[FACTEURS].sum()
    st.caption("Annonces avec le facteur : " +
               ", ".join(f"{k} = {int(v)}" for k, v in n.items()) + ".")

    st.subheader("Loyer médian par zone et par taille de logement")
    c1, c2 = st.columns(2)

    z = d.groupby("zone")["prix_cfa"].median().sort_values()
    figz = px.bar(x=z.values, y=z.index, orientation="h",
                  text=[fmt(v) for v in z.values], title="Par zone")
    figz.update_traces(marker_color="#2E75B6", textposition="outside")
    figz.update_xaxes(range=[0, z.max() * 1.2])
    figz.update_layout(xaxis_title=None, yaxis_title=None)
    c1.plotly_chart(figz, width="stretch")

    t = d.groupby("Taille")["prix_cfa"].median().sort_index()
    figt = px.bar(x=t.index, y=t.values, text=[fmt(v) for v in t.values],
                  title="Par taille du logement")
    figt.update_traces(marker_color="#ED7D31", textposition="outside")
    figt.update_yaxes(range=[0, t.max() * 1.2])
    figt.update_layout(xaxis_title=None, yaxis_title=None)
    c2.plotly_chart(figt, width="stretch")
    c2.caption(f"Taille connue pour {int(d['Taille'].notna().sum())} appartements "
               f"sur {len(d)}.")

# ---------------------------------------------------------------------
# ONGLET 2 : zone x taille (les facteurs se combinent)
# ---------------------------------------------------------------------
with tab2:
    st.subheader("Un même type de logement coûte-t-il pareil partout ?")
    zt = (d.groupby(["zone", "Taille"])["prix_cfa"]
          .agg(["median", "count"]).reset_index())
    zt = zt[zt["count"] >= 5]        # on garde les groupes avec au moins 5 annonces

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
# ONGLET 5 : synthèse
# ---------------------------------------------------------------------
with tab5:
    st.subheader("Synthèse : qu'est-ce qui fait varier le loyer à Dakar ?")

    # --- Graphique : importance de chaque groupe de facteurs ---
    figi = px.bar(x=importance.values, y=importance.index, orientation="h",
                  text=[f"{v:.0f} pts" for v in importance.values],
                  title="Part des écarts de loyer expliquée par chaque facteur")
    figi.update_traces(marker_color="#2E75B6", textposition="outside")
    figi.update_xaxes(range=[0, importance.max() * 1.25])
    figi.update_layout(xaxis_title="Points d'explication perdus si on retire le facteur",
                       yaxis_title=None, height=380)
    st.plotly_chart(figi, width="stretch")
    st.caption(f"Le modèle complet explique environ {r2 * 100:.0f} % des écarts de loyer.")

    # --- Tableau récapitulatif (tout est calculé à partir des données) ---
    st.markdown("#### Ce qu'il faut retenir, facteur par facteur")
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
    st.dataframe(recap, hide_index=True, width="stretch")
    st.caption("Fiabilité : « Forte » = effet net et beaucoup d'annonces ; "
               "« Moyenne » = effet net mais moins d'annonces ou effet plus discret ; "
               "« Faible » = moins de 20 annonces.")

    # --- Conclusion (les chiffres sont calculés, pas écrits à la main) ---
    ordre = importance.sort_values(ascending=False)
    imp_source = importance["Source de l'annonce"]
    st.markdown("#### Conclusion")
    liste = [f"**{nom.split(' (')[0].lower()}** ({val:.0f} points)"
             for nom, val in ordre.items() if nom != "Source de l'annonce"]
    st.markdown(
        f"Par ordre d'importance, les facteurs sont : {', '.join(liste)}. "
        f"Dans le détail, la **vue mer** fait varier le loyer de {e['Vue mer']:+.0f} %, "
        f"la piscine de {e['Piscine']:+.0f} % (très peu d'annonces), le standing de "
        f"{e['Standing / luxe']:+.0f} % et le meublé de {e['Meublé']:+.0f} %. "
        f"La source de l'annonce n'explique que {imp_source:.1f} point d'écart, mais "
        f"les annonces Seneweb restent {abs(e['Source : Seneweb (vs Expat-Dakar)']):.0f} % "
        f"moins chères à zone, taille et caractéristiques égales : l'écart entre les "
        f"deux sites ne s'explique pas seulement par la zone, et nous ne savons pas "
        f"pourquoi (public différent, type de biens publiés...)."
    )
    st.info(
        f"**Limites :** le modèle explique environ {r2 * 100:.0f} % des écarts. "
        "Le reste vient de ce que les données ne contiennent pas (état, étage, "
        "surface renseignée dans très peu d'annonces). Ce sont des prix "
        "demandés, et des écarts observés, pas des relations de cause à effet."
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
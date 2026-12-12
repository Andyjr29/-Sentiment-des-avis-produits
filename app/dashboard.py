"""Dashboard Streamlit : analyse de sentiment des avis produits et flux de publications.

Les données sont lues dans le dossier `reports/` du dépôt (ou dans le dossier indiqué par la
variable d'environnement DASHBOARD_RAPPORTS). Aucune donnée brute n'est nécessaire.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

RAPPORTS = Path(os.environ.get("DASHBOARD_RAPPORTS", Path(__file__).resolve().parents[1] / "reports"))
SEUIL_VOLUME = 30            # volume minimal pour afficher un sentiment net fiable
CLASSES = ["négatif", "neutre", "positif"]

st.set_page_config(page_title="Sentiment des avis produits", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ lecture des données
@st.cache_data(ttl=3600)
def lire_csv(dossier, nom):
    chemin = Path(dossier) / nom
    return pd.read_csv(chemin) if chemin.exists() else None


@st.cache_data(ttl=3600)
def lire_json(dossier, nom):
    chemin = Path(dossier) / nom
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None


def pourcent(serie):
    return (serie * 100).round(1)


# ------------------------------------------------------------------ en-tête
st.title("Analyse de sentiment des avis produits")
st.caption("Avis Amazon Fine Food Reviews (1999-2012) et flux quotidien de publications publiques.")

onglets = st.tabs(["Synthèse", "Produits", "Topics", "Flux quotidien", "Méthode et limites"])

resume = lire_csv(str(RAPPORTS), "produits_resume.csv")
points = lire_csv(str(RAPPORTS), "produits_topics.csv")
topics_json = lire_json(str(RAPPORTS), "topics_par_classe.json")
types_topics = lire_csv(str(RAPPORTS), "topics_types.csv")
m_base = lire_json(str(RAPPORTS), "metrics_baseline_tfidf.json")
m_transf = lire_json(str(RAPPORTS), "metrics_transformers.json")
flux_q = lire_csv(str(RAPPORTS), "flux_quotidien.csv")
flux_t = lire_csv(str(RAPPORTS), "flux_topics.csv")
flux_meta = lire_json(str(RAPPORTS), "flux_meta.json")

# ------------------------------------------------------------------ synthèse
with onglets[0]:
    st.subheader("Performances des modèles (jeu de test, cible ternaire)")
    if m_transf and m_base:
        t, b = m_transf["ternaire"], m_base["ternaire"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy · transformers", f"{t['accuracy_test']:.2%}",
                  delta=f"{(t['accuracy_test'] - b['accuracy_test']) * 100:+.2f} pt vs TF-IDF")
        c2.metric("F1 macro · transformers", f"{t['f1_macro_test']:.3f}",
                  delta=f"{t['f1_macro_test'] - b['f1_macro_test']:+.3f} vs TF-IDF")
        c3.metric("Accuracy · niveau de référence", f"{t['baseline_test']:.2%}")
        if "binaire_derive" in m_transf:
            c4.metric("Accuracy binaire (dérivée)", f"{m_transf['binaire_derive']['accuracy_test']:.2%}")
        comparaison = pd.DataFrame({
            "Baseline TF-IDF": {"Accuracy (test)": b["accuracy_test"], "F1 macro (test)": b["f1_macro_test"]},
            "Transformers": {"Accuracy (test)": t["accuracy_test"], "F1 macro (test)": t["f1_macro_test"]},
        }).round(4)
        st.dataframe(comparaison)
    else:
        st.info("Métriques des modèles indisponibles (fichiers metrics_*.json absents).")

    st.subheader("Couverture des avis")
    if resume is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Produits analysés (≥ 10 avis)", f"{len(resume):,}")
        c2.metric("Profils d'avis distincts", f"{resume['groupe_variantes'].nunique():,}")
        c3.metric("Avis couverts", f"{int(resume['nb_avis'].sum()):,}")
    else:
        st.info("Résumé par produit indisponible (produits_resume.csv absent).")

    st.subheader("Flux quotidien")
    if flux_meta:
        st.write(f"Dernière mise à jour : **{flux_meta.get('derniere_mise_a_jour_utc', 'inconnue')}** · "
                 f"sources : {', '.join(flux_meta.get('sources_utilisees', [])) or 'aucune'} · "
                 f"publications analysées lors de la dernière exécution : {flux_meta.get('publications_analysees', 0):,}")
    else:
        st.info("Aucune exécution du flux enregistrée.")

# ------------------------------------------------------------------ produits
with onglets[1]:
    st.subheader("Points positifs et négatifs par produit")
    if resume is None:
        st.info("Résumé par produit indisponible.")
    else:
        min_avis = st.slider("Nombre minimal d'avis", 10, 500, 50, step=10, key="min_avis_produit")
        representants = (resume.sort_values("nb_avis", ascending=False)
                               .drop_duplicates("groupe_variantes"))
        candidats = representants[representants["nb_avis"] >= min_avis]
        if candidats.empty:
            st.warning("Aucun produit ne satisfait ce seuil.")
        else:
            etiquettes = {
                pid: f"{pid} · {int(nb)} avis" + (f" · +{int(n) - 1} identifiant(s) équivalent(s)" if n > 1 else "")
                for pid, nb, n in zip(candidats["ProductId"], candidats["nb_avis"], candidats["nb_produits_groupe"])
            }
            choix = st.selectbox("Produit", list(etiquettes), format_func=etiquettes.get, key="produit")
            ligne = candidats.set_index("ProductId").loc[choix]
            equivalents = resume[(resume["groupe_variantes"] == ligne["groupe_variantes"]) & (resume["ProductId"] != choix)]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avis", f"{int(ligne['nb_avis'])}")
            c2.metric("Note moyenne", f"{ligne['score_moyen']:.2f}")
            c3.metric("Avis positifs", f"{ligne['part_positif']:.0%}")
            c4.metric("Avis négatifs", f"{ligne['part_negatif']:.0%}")
            if not equivalents.empty:
                st.caption("Identifiants aux avis identiques : " + ", ".join(equivalents["ProductId"]))

            st.bar_chart(pd.DataFrame({"part des avis (%)": [ligne["part_negatif"] * 100, ligne["part_neutre"] * 100,
                                                            ligne["part_positif"] * 100]}, index=CLASSES))

            colonne_pos, colonne_neg = st.columns(2)
            for colonne, classe, titre in ((colonne_pos, "positif", "Points positifs"), (colonne_neg, "négatif", "Points négatifs")):
                with colonne:
                    st.markdown(f"**{titre}**")
                    if points is None:
                        st.info("Données indisponibles.")
                        continue
                    t = points[(points["ProductId"] == choix) & (points["classe"] == classe)].sort_values("rang")
                    if t.empty:
                        st.info("Aucun aspect distinctif retenu (effectifs insuffisants ou topics exclus).")
                    else:
                        affichage = pd.DataFrame({
                            "Topic": t["topic_etiquette"], "Avis": t["nb_avis"],
                            f"Part des avis {classe}s (%)": pourcent(t["part"]),
                        })
                        st.dataframe(affichage, hide_index=True)
                        st.caption(f"Base : {int(t['total_classe'].iloc[0])} avis {classe}s pour ce produit.")

        st.subheader("Produits les plus critiqués")
        min_classement = st.slider("Nombre minimal d'avis pour le classement", 50, 500, 100, step=10, key="min_classement")
        classement = (resume.sort_values("nb_avis", ascending=False).drop_duplicates("groupe_variantes"))
        classement = classement[classement["nb_avis"] >= min_classement].sort_values("part_negatif", ascending=False).head(20)
        if classement.empty:
            st.info("Aucun produit ne satisfait ce seuil.")
        else:
            st.dataframe(pd.DataFrame({
                "Produit": classement["ProductId"], "Avis": classement["nb_avis"],
                "Note moyenne": classement["score_moyen"].round(2),
                "Avis négatifs (%)": pourcent(classement["part_negatif"]),
                "Avis positifs (%)": pourcent(classement["part_positif"]),
            }), hide_index=True)

# ------------------------------------------------------------------ topics
with onglets[2]:
    st.subheader("Topics par classe de sentiment")
    if not topics_json:
        st.info("Topics indisponibles (topics_par_classe.json absent).")
    else:
        classe = st.selectbox("Classe de sentiment prédite", CLASSES, index=0, key="classe_topics")
        bloc = topics_json["classes"][classe]
        table = pd.DataFrame(bloc["topics"])[["topic", "etiquette", "part_classe_pct"]]
        if types_topics is not None:
            types_classe = types_topics[types_topics["classe"] == classe][["topic", "type_topic"]]
            table = table.merge(types_classe, on="topic", how="left")
        table = table.sort_values("part_classe_pct", ascending=False)
        st.caption(f"{bloc['k']} topics · types : « aspect » (retenu dans les points positifs et négatifs), "
                   "« catégorie » ou « générique » (exclus des points par produit).")
        st.bar_chart(table.set_index("etiquette")["part_classe_pct"])
        st.dataframe(table.rename(columns={"topic": "Id", "etiquette": "Termes principaux",
                                           "part_classe_pct": "Part de la classe (%)", "type_topic": "Type"}),
                     hide_index=True)

# ------------------------------------------------------------------ flux
def agreger_periode(df, granularite):
    df = df.copy()
    df["periode"] = df["date"] if granularite == "Jour" else df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    g = df.groupby(["periode", "categorie"], as_index=False)[["nb_posts", "nb_negatif", "nb_neutre", "nb_positif"]].sum()
    for c in ("negatif", "neutre", "positif"):
        g[f"part_{c}"] = g[f"nb_{c}"] / g["nb_posts"]
    g["sentiment_net"] = g["part_positif"] - g["part_negatif"]
    return g


with onglets[3]:
    st.subheader("Flux de publications par catégorie")
    if flux_q is None or flux_q.empty:
        st.info("Aucune donnée de flux disponible (flux_quotidien.csv absent ou vide).")
    else:
        flux_q = flux_q.copy()
        flux_q["date"] = pd.to_datetime(flux_q["date"])

        if flux_meta and flux_meta.get("derniere_mise_a_jour_utc"):
            maj = datetime.strptime(flux_meta["derniere_mise_a_jour_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - maj).days
            if age > 2:
                st.warning(f"Les données du flux datent de {age} jours (mise à jour : {flux_meta['derniere_mise_a_jour_utc']}).")
            else:
                st.caption(f"Dernière mise à jour : {flux_meta['derniere_mise_a_jour_utc']}")

        c1, c2, c3 = st.columns(3)
        categories = sorted(flux_q["categorie"].unique())
        sources = sorted(flux_q["source"].unique())
        choix_categories = c1.multiselect("Catégories", categories, default=categories, key="flux_categories")
        choix_sources = c2.multiselect("Sources", sources, default=sources, key="flux_sources")
        granularite = c3.radio("Granularité", ["Semaine", "Jour"], horizontal=True, key="flux_granularite")

        filtre = flux_q[flux_q["categorie"].isin(choix_categories) & flux_q["source"].isin(choix_sources)]
        if filtre.empty:
            st.warning("Aucune donnée pour cette sélection.")
        else:
            g = agreger_periode(filtre, granularite)

            st.markdown("**Sentiment net** (part de positifs moins part de négatifs)")
            net = g.assign(valeur=g["sentiment_net"].where(g["nb_posts"] >= SEUIL_VOLUME)).pivot(
                index="periode", columns="categorie", values="valeur")
            if net.notna().sum().sum() == 0:
                st.info(f"Aucun point n'atteint le volume minimal de {SEUIL_VOLUME} publications : sentiment net non affiché.")
            else:
                st.line_chart(net)
            st.caption(f"Les valeurs reposant sur moins de {SEUIL_VOLUME} publications ne sont pas tracées.")

            st.markdown("**Volume de publications analysées**")
            st.bar_chart(g.pivot(index="periode", columns="categorie", values="nb_posts").fillna(0))

            st.markdown("**Synthèse par catégorie sur la période**")
            totaux = filtre.groupby("categorie", as_index=False)[["nb_posts", "nb_negatif", "nb_neutre", "nb_positif"]].sum()
            totaux["Sentiment net"] = ((totaux["nb_positif"] - totaux["nb_negatif"]) / totaux["nb_posts"]).round(3)
            totaux["Fiabilité"] = totaux["nb_posts"].map(lambda n: "volume insuffisant" if n < SEUIL_VOLUME else "ok")
            st.dataframe(totaux.rename(columns={"categorie": "Catégorie", "nb_posts": "Publications",
                                                "nb_negatif": "Négatives", "nb_neutre": "Neutres",
                                                "nb_positif": "Positives"}), hide_index=True)

            if flux_t is not None and not flux_t.empty:
                st.markdown("**Aspects les plus fréquents**")
                ft = flux_t[(flux_t["type_topic"] == "aspect") & flux_t["categorie"].isin(choix_categories)
                            & flux_t["source"].isin(choix_sources)]
                cn, cp = st.columns(2)
                for colonne, classe in ((cp, "positif"), (cn, "négatif")):
                    top = (ft[ft["sentiment_predit"] == classe].groupby("topic_etiquette")["nb_posts"].sum()
                           .sort_values(ascending=False).head(8))
                    with colonne:
                        st.markdown(f"Publications {classe}s")
                        if top.empty:
                            st.info("Aucun aspect retenu.")
                        else:
                            st.dataframe(top.rename("Publications").reset_index().rename(columns={"topic_etiquette": "Topic"}),
                                         hide_index=True)

# ------------------------------------------------------------------ méthode et limites
with onglets[4]:
    st.subheader("Méthode")
    st.markdown("""
- **Données** : 567 249 avis Amazon Fine Food Reviews dédoublonnés (1999-2012) ; flux quotidien de publications publiques de sources ouvertes.
- **Sentiment** : modèle `roberta-base` affiné sur la cible ternaire (négatif, neutre, positif ; neutre = note 3), découpage chronologique 80 / 10 / 10.
- **Topics** : factorisation en matrices non négatives (NMF) sur TF-IDF, ajustée séparément pour chaque classe de sentiment. Chaque topic est qualifié d'**aspect**, de **catégorie** de produit ou de **générique** ; seuls les aspects sont retenus dans les points positifs et négatifs par produit.
- **Flux** : collecte quotidienne de jours complets (UTC), agrégée par catégorie ; le texte des publications n'est pas conservé, seuls des agrégats le sont.
""")
    st.subheader("Limites")
    st.markdown(f"""
- **Produits** : le jeu d'avis ne fournit pas de nom de produit, seulement un identifiant. Près de 30 % des produits partagent exactement les mêmes avis qu'un autre identifiant (variantes) : ils sont regroupés.
- **Points positifs** : les avis positifs sont peu discriminants entre aspects ; après exclusion des topics de catégorie et génériques, peu d'aspects positifs subsistent.
- **Flux** : source unique à ce jour (l'accès à une seconde source a été refusé), volumes faibles et requêtes par catégorie bruitées. Les indicateurs reposant sur moins de {SEUIL_VOLUME} publications ne sont pas tracés.
- **Changement de domaine** : les modèles sont entraînés sur des avis Amazon ; leurs prédictions sur des publications sociales sont des **indicateurs** non validés (aucune étiquette disponible).
""")

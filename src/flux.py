"""Analyse du flux de publications : prétraitement, sentiment, topics et agrégation quotidienne.

Seuls des agrégats sont conservés (par jour, source et catégorie) : le texte des publications
n'est pas enregistré, conformément à un principe de minimisation des données.
"""
import numpy as np
import pandas as pd

from . import preprocessing as pp

CLASSES = ["négatif", "neutre", "positif"]
CLES_QUOTIDIEN = ["date", "source", "categorie"]
CLES_TOPICS = ["date", "source", "categorie", "sentiment_predit", "topic", "topic_etiquette"]


def preparer_publications(publications, mots_a_retirer, longueur_min_mots=5):
    """Nettoie les textes, écarte les publications trop courtes et les doublons (par jour), normalise pour les topics."""
    df = publications.copy()
    df["texte_nettoye"] = pp.nettoyer_texte(df["texte"])
    df = df[df["texte_nettoye"].str.split().str.len() >= longueur_min_mots]
    dates = pd.to_datetime(df["date_utc"], utc=True, errors="coerce")
    df = df.assign(date=dates.dt.strftime("%Y-%m-%d")).dropna(subset=["date"])
    # Doublons écartés au sein d'un même jour : le résultat ne dépend pas du nombre de jours traités ensemble
    df = df.drop_duplicates(subset=["date", "categorie", "texte_nettoye"])
    df["texte_tfidf"] = pp.normaliser_tfidf(df["texte_nettoye"], mots_a_retirer)
    return df.drop(columns=["texte"]).reset_index(drop=True)


def affecter_topics(df, modeles_topics, types_topics=None):
    """Affecte à chaque publication le topic dominant du modèle de sa classe de sentiment prédite.

    types_topics : DataFrame (colonnes classe, topic, type_topic) ; à défaut, tous les topics sont des aspects.
    """
    df = df.copy()
    df["topic"] = -1
    df["topic_etiquette"] = None
    df["type_topic"] = None
    for classe, bloc in modeles_topics.items():
        masque = (df["sentiment_predit"] == classe).to_numpy()
        if not masque.any():
            continue
        W = bloc["nmf"].transform(bloc["vectoriseur"].transform(df.loc[masque, "texte_tfidf"]))
        topics = np.where(W.max(axis=1) > 0, W.argmax(axis=1), -1)
        types = {}
        if types_topics is not None:
            sous = types_topics[types_topics["classe"] == classe]
            types = dict(zip(sous["topic"].astype(int), sous["type_topic"]))
        df.loc[masque, "topic"] = topics
        df.loc[masque, "topic_etiquette"] = [bloc["etiquettes"][t] if t >= 0 else None for t in topics]
        df.loc[masque, "type_topic"] = [types.get(int(t), "aspect") if t >= 0 else None for t in topics]
    return df


def agreger(df):
    """Agrège par jour, source et catégorie (sentiment) et par topic."""
    if df.empty:
        return pd.DataFrame(columns=CLES_QUOTIDIEN), pd.DataFrame(columns=CLES_TOPICS)
    quotidien = (df.groupby(CLES_QUOTIDIEN)
                   .agg(nb_posts=("id_publication", "size"), score_social_moyen=("score_social", "mean"),
                        confiance_moyenne=("confiance", "mean"))
                   .reset_index())
    comptes = (df.groupby(CLES_QUOTIDIEN + ["sentiment_predit"]).size().unstack(fill_value=0)
                 .reindex(columns=CLASSES, fill_value=0).reset_index()
                 .rename(columns={"négatif": "nb_negatif", "neutre": "nb_neutre", "positif": "nb_positif"}))
    quotidien = quotidien.merge(comptes, on=CLES_QUOTIDIEN)
    for c in ("negatif", "neutre", "positif"):
        quotidien[f"part_{c}"] = (quotidien[f"nb_{c}"] / quotidien["nb_posts"]).round(4)
    quotidien["sentiment_net"] = (quotidien["part_positif"] - quotidien["part_negatif"]).round(4)
    quotidien = quotidien.round({"score_social_moyen": 2, "confiance_moyenne": 4})

    topics = (df[df["topic"] >= 0]
              .groupby(CLES_TOPICS + ["type_topic"]).size().rename("nb_posts").reset_index())
    return quotidien, topics


def mettre_a_jour(chemin, nouveau, cles):
    """Fusionne de nouvelles lignes dans un CSV existant ; en cas de clé identique, la plus récente l'emporte."""
    if chemin.exists():
        ancien = pd.read_csv(chemin)
        fusion = pd.concat([ancien, nouveau], ignore_index=True)
    else:
        fusion = nouveau
    fusion = fusion.drop_duplicates(subset=cles, keep="last").sort_values(cles).reset_index(drop=True)
    fusion.to_csv(chemin, index=False)
    return fusion

"""Prétraitement des avis Amazon Fine Food Reviews.

Fonctions réutilisables par les notebooks du projet :
- suppression des doublons de contenu ;
- construction des cibles ternaire et binaire ;
- nettoyage du texte (entités HTML, balises HTML, URL) ;
- normalisation du texte pour TF-IDF ;
- découpage chronologique train / validation / test.
"""
import html
import re

import pandas as pd

# Colonnes conservées à la lecture du fichier brut
COLONNES_UTILES = ["Id", "ProductId", "UserId", "Score", "Time", "Text"]

# Définition d'un doublon de contenu (identifiée lors de l'EDA)
CLES_DOUBLONS = ["UserId", "ProductId", "Time", "Text"]

# Correspondance note -> classe de sentiment
CORRESPONDANCE_TERNAIRE = {1: "négatif", 2: "négatif", 3: "neutre", 4: "positif", 5: "positif"}
CORRESPONDANCE_BINAIRE = {1: "négatif", 2: "négatif", 4: "positif", 5: "positif"}  # note 3 exclue

# Motifs de nettoyage
MOTIF_HTML = r"<[^>]+>"
MOTIF_URL = r"http\S+"
MOTIF_MOT = re.compile(r"[a-z']+")


def mots_vides_sans_negations(mots_vides):
    """Sépare les mots vides à retirer des négations à conserver.

    Les négations (no, nor, not et les formes en n't) portent l'information
    de polarité : elles sont conservées dans le texte normalisé.
    """
    negations = {m for m in mots_vides if m in {"no", "nor", "not"} or m.endswith("n't")}
    return set(mots_vides) - negations, negations


def creer_cibles(df):
    """Ajoute les colonnes cible_ternaire et cible_binaire (NaN pour la note 3)."""
    df = df.copy()
    df["cible_ternaire"] = df["Score"].map(CORRESPONDANCE_TERNAIRE)
    df["cible_binaire"] = df["Score"].map(CORRESPONDANCE_BINAIRE)
    return df


def nettoyer_texte(serie):
    """Décode les entités HTML puis supprime balises HTML et URL."""
    s = serie.fillna("").map(html.unescape)
    s = s.str.replace(MOTIF_HTML, " ", regex=True)
    s = s.str.replace(MOTIF_URL, " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def normaliser_tfidf(serie, mots_a_retirer):
    """Normalisation pour TF-IDF : minuscules, lettres uniquement, mots vides retirés."""
    def _normaliser(texte):
        mots = (m.strip("'") for m in MOTIF_MOT.findall(texte.lower()))
        return " ".join(m for m in mots if m and m not in mots_a_retirer)
    return serie.map(_normaliser)


def decouper_chronologique(df, part_train=0.8, part_val=0.1):
    """Découpe chronologique : entraînement sur le passé, test sur le plus récent."""
    borne_train = df["Time"].quantile(part_train)
    borne_val = df["Time"].quantile(part_train + part_val)
    train = df[df["Time"] <= borne_train]
    val = df[(df["Time"] > borne_train) & (df["Time"] <= borne_val)]
    test = df[df["Time"] > borne_val]
    return train, val, test, (borne_train, borne_val)


def preparer_donnees(chemin_csv, mots_a_retirer, part_train=0.8, part_val=0.1):
    """Pipeline complet : lecture, dédoublonnage, cibles, nettoyage, découpage."""
    df = pd.read_csv(chemin_csv, usecols=COLONNES_UTILES)
    nb_initial = len(df)

    df = df.drop_duplicates(subset=CLES_DOUBLONS, keep="first")
    nb_final = len(df)

    df = creer_cibles(df)
    df["texte_nettoye"] = nettoyer_texte(df["Text"])
    df["texte_tfidf"] = normaliser_tfidf(df["texte_nettoye"], mots_a_retirer)
    df = df.drop(columns=["Text"])

    train, val, test, (borne_train, borne_val) = decouper_chronologique(df, part_train, part_val)
    info = {
        "nb_initial": nb_initial,
        "nb_doublons_supprimes": nb_initial - nb_final,
        "nb_final": nb_final,
        "borne_train": borne_train,
        "borne_val": borne_val,
    }
    return train, val, test, info

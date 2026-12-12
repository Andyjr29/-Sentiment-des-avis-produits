"""Collecte de publications publiques sur des sources ouvertes.

Sources interchangeables, alternatives à l'API Reddit (accès soumis à approbation) :
- Bluesky : recherche de publications via l'AppView public (lecture sans authentification) ;
- Lemmy : recherche de publications via l'API publique v3 d'une instance.

Données minimales : aucun identifiant d'auteur n'est collecté.
"""
import time

import pandas as pd
import requests

COLONNES = ["source", "id_publication", "date_utc", "texte", "langue", "requete", "score_social"]

URL_BLUESKY = "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts"
ENTETES = {"User-Agent": "sentiment-avis-produits/1.0 (projet pedagogique de data science)"}
PAUSE_SECONDES = 0.5
DELAI_ATTENTE = 30
MAX_PAGES_LEMMY = 10


class AccesRefuse(Exception):
    """Levée lorsqu'une source refuse l'accès anonyme (HTTP 401 ou 403)."""


def _get(url, params, tentatives=3):
    """GET avec nouvelles tentatives sur erreurs réseau, limitation (429) et erreurs serveur (5xx)."""
    derniere_erreur = "inconnue"
    for essai in range(tentatives):
        try:
            rep = requests.get(url, params=params, headers=ENTETES, timeout=DELAI_ATTENTE)
        except requests.RequestException as erreur:
            derniere_erreur = f"{type(erreur).__name__}: {erreur}"
            time.sleep(2 ** essai)
            continue
        if rep.status_code in (401, 403):
            raise AccesRefuse(f"HTTP {rep.status_code} sur {url}")
        if rep.status_code == 429 or rep.status_code >= 500:
            derniere_erreur = f"HTTP {rep.status_code}"
            time.sleep(2 ** (essai + 1))
            continue
        rep.raise_for_status()
        return rep
    raise RuntimeError(f"Échec de la requête {url} : {derniere_erreur}")


def _format_iso(instant):
    return instant.strftime("%Y-%m-%dT%H:%M:%SZ")


def collecter_bluesky(requete, debut, fin, langue="en", maximum=300):
    """Publications Bluesky contenant la requête, publiées entre debut (inclus) et fin (exclu)."""
    lignes, curseur = [], None
    while len(lignes) < maximum:
        params = {"q": requete, "sort": "latest", "since": _format_iso(debut), "until": _format_iso(fin),
                  "limit": min(100, maximum - len(lignes)), "lang": langue}
        if curseur:
            params["cursor"] = curseur
        donnees = _get(URL_BLUESKY, params).json()
        publications = donnees.get("posts", [])
        for p in publications:
            enreg = p.get("record") or {}
            langues = enreg.get("langs") or [None]
            lignes.append({
                "source": "bluesky", "id_publication": p.get("uri"),
                "date_utc": enreg.get("createdAt") or p.get("indexedAt"),
                "texte": enreg.get("text", ""), "langue": langues[0],
                "requete": requete, "score_social": p.get("likeCount", 0),
            })
        curseur = donnees.get("cursor")
        if not curseur or not publications:
            break
        time.sleep(PAUSE_SECONDES)
    return pd.DataFrame(lignes, columns=COLONNES)


def collecter_lemmy(requete, debut, fin, instance="lemmy.world", maximum=200):
    """Publications Lemmy contenant la requête, publiées entre debut (inclus) et fin (exclu).

    Le tri se fait du plus récent au plus ancien ; la lecture s'arrête dès qu'une publication
    antérieure à debut est rencontrée, ou après MAX_PAGES_LEMMY pages.
    """
    url = f"https://{instance}/api/v3/search"
    lignes, page, termine = [], 1, False
    while len(lignes) < maximum and page <= MAX_PAGES_LEMMY and not termine:
        params = {"q": requete, "type_": "Posts", "sort": "New", "limit": 50, "page": page}
        publications = _get(url, params).json().get("posts", [])
        if not publications:
            break
        for p in publications:
            post = p.get("post") or {}
            date = pd.to_datetime(post.get("published"), utc=True, errors="coerce")
            if pd.isna(date):
                continue
            if date < debut:
                termine = True
                continue
            if date >= fin:
                continue
            texte = (post.get("name") or "") + ". " + (post.get("body") or "")
            lignes.append({
                "source": "lemmy", "id_publication": f"{instance}/{post.get('id')}",
                "date_utc": date.isoformat(), "texte": texte.strip(), "langue": None,
                "requete": requete, "score_social": (p.get("counts") or {}).get("score", 0),
            })
        page += 1
        time.sleep(PAUSE_SECONDES)
    return pd.DataFrame(lignes[:maximum], columns=COLONNES)


def collecter_flux(sources, requetes_par_categorie, debut, fin, langue="en",
                   maximum_par_requete=300, instance_lemmy="lemmy.world"):
    """Collecte les publications de chaque source pour chaque requête de chaque catégorie.

    Retourne (publications, rapport). Une source en échec n'interrompt pas la collecte :
    son statut est consigné dans le rapport.
    """
    blocs, rapport = [], []
    for source in sources:
        if source not in ("bluesky", "lemmy"):
            raise ValueError(f"Source inconnue : {source}")
        for categorie, requetes in requetes_par_categorie.items():
            for requete in requetes:
                try:
                    if source == "bluesky":
                        df = collecter_bluesky(requete, debut, fin, langue, maximum_par_requete)
                    else:
                        df = collecter_lemmy(requete, debut, fin, instance_lemmy, maximum_par_requete)
                    df["categorie"] = categorie
                    blocs.append(df)
                    rapport.append({"source": source, "categorie": categorie, "requete": requete,
                                    "nb_publications": len(df), "statut": "ok", "detail": ""})
                except AccesRefuse as erreur:
                    rapport.append({"source": source, "categorie": categorie, "requete": requete,
                                    "nb_publications": 0, "statut": "accès refusé", "detail": str(erreur)})
                except Exception as erreur:
                    rapport.append({"source": source, "categorie": categorie, "requete": requete,
                                    "nb_publications": 0, "statut": "erreur",
                                    "detail": f"{type(erreur).__name__}: {erreur}"})
    colonnes = COLONNES + ["categorie"]
    publications = pd.concat(blocs, ignore_index=True) if blocs else pd.DataFrame(columns=colonnes)
    publications = publications.drop_duplicates(subset=["source", "id_publication", "categorie"])
    return publications.reset_index(drop=True), pd.DataFrame(rapport)

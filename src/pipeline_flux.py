"""Pipeline quotidien du flux : collecte, analyse et mise à jour des agrégats.

Exécution : python -m src.pipeline_flux --jours 1

Le texte des publications n'est jamais enregistré ; seuls les agrégats de `reports/` sont mis à jour.
Le traitement est idempotent : relancer un même jour remplace ses lignes.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd

from . import collecte, flux
from . import inference as inf
from . import preprocessing as pp

RACINE = Path(__file__).resolve().parents[1]
CLASSES = ["négatif", "neutre", "positif"]
NOM_FICHIER = {"négatif": "negatif", "neutre": "neutre", "positif": "positif"}


def charger_config(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def charger_topics(racine):
    """Charge les modèles de topics (app/artefacts) et la typologie (reports/topics_types.csv, si présente)."""
    modeles = {c: joblib.load(Path(racine) / "app" / "artefacts" / f"topics_{NOM_FICHIER[c]}.joblib") for c in CLASSES}
    chemin_types = Path(racine) / "reports" / "topics_types.csv"
    types = pd.read_csv(chemin_types) if chemin_types.exists() else None
    return modeles, types


def mots_vides_anglais():
    """Mots vides anglais de NLTK, négations retirées de la liste (conservées dans les textes)."""
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    a_retirer, _ = pp.mots_vides_sans_negations(set(stopwords.words("english")))
    return a_retirer


def jours_a_collecter(fin, nb_jours):
    """Débuts de jours (UTC) des nb_jours jours complets précédant la date `fin` (non incluse)."""
    return [fin - timedelta(days=i) for i in range(nb_jours, 0, -1)]


def executer(racine, config, nb_jours, fin, predire, mots_a_retirer, ecrire=True):
    """Collecte, analyse et agrège le flux ; retourne un résumé.

    predire : fonction (textes) -> scores (tableau n x 3) du modèle de sentiment.
    """
    racine = Path(racine)
    jours = jours_a_collecter(fin, nb_jours)
    blocs, rapports = [], []
    for jour in jours:
        posts, rapport = collecte.collecter_flux(
            config["sources"], config["requetes_par_categorie"], jour, jour + timedelta(days=1),
            langue=config["langue"], maximum_par_requete=config["maximum_par_requete"],
            instance_lemmy=config["instance_lemmy"])
        rapport["jour"] = jour.strftime("%Y-%m-%d")
        blocs.append(posts)
        rapports.append(rapport)
    rapport_collecte = pd.concat(rapports, ignore_index=True)

    if not (rapport_collecte["statut"] == "ok").any():
        detail = rapport_collecte.groupby(["source", "statut"]).size().to_dict()
        raise RuntimeError(f"Aucune requête de collecte n'a abouti : {detail}")

    publications = pd.concat(blocs, ignore_index=True)
    sources_ok = sorted(rapport_collecte.loc[rapport_collecte["statut"] == "ok", "source"].unique())
    resume = {"jours": [j.strftime("%Y-%m-%d") for j in jours], "sources_ok": sources_ok,
              "publications_brutes": int(len(publications)), "publications_analysees": 0,
              "lignes_quotidien": 0, "ecriture": bool(ecrire)}
    if publications.empty:
        return resume

    df = flux.preparer_publications(publications, mots_a_retirer, longueur_min_mots=config["longueur_min_mots"])
    del publications
    if df.empty:
        return resume

    logits = predire(df["texte_nettoye"])
    df["sentiment_predit"] = inf.predire_classes(logits)
    df["confiance"] = inf.probabilites(logits).max(axis=1)

    modeles, types = charger_topics(racine)
    df = flux.affecter_topics(df, modeles, types)
    quotidien, topics = flux.agreger(df)
    resume.update({"publications_analysees": int(len(df)), "lignes_quotidien": int(len(quotidien))})

    if ecrire:
        dossier = racine / "reports"
        dossier.mkdir(exist_ok=True)
        flux.mettre_a_jour(dossier / "flux_quotidien.csv", quotidien, flux.CLES_QUOTIDIEN)
        flux.mettre_a_jour(dossier / "flux_topics.csv", topics, flux.CLES_TOPICS)
        rapport_collecte.to_csv(dossier / "flux_rapport_collecte.csv", index=False)
        meta = {
            "derniere_mise_a_jour_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sources_utilisees": sources_ok, "jours_collectes": resume["jours"],
            "publications_analysees": resume["publications_analysees"],
            "categories": list(config["requetes_par_categorie"]),
            "modele_sentiment": "roberta-base fine-tuné (notebook 05)",
        }
        (dossier / "flux_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return resume


def construire_predicteur(dossier_modele, config):
    """Charge le modèle de sentiment (GPU si disponible, sinon CPU) et retourne la fonction de prédiction."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modele, tokenizer = inf.charger_modele(dossier_modele, device)

    def predire(textes):
        return inf.predire_logits(modele, tokenizer, textes, device, max_length=config["max_length"],
                                  taille_lot=config["taille_lot_inference"])
    return predire


def main(argv=None):
    parseur = argparse.ArgumentParser(description="Pipeline quotidien du flux de publications.")
    parseur.add_argument("--jours", type=int, default=1, help="nombre de jours complets à collecter (défaut : 1)")
    parseur.add_argument("--fin", help="date UTC (AAAA-MM-JJ) du lendemain du dernier jour collecté ; défaut : aujourd'hui")
    parseur.add_argument("--modele", default=str(RACINE / "models" / "transformers_ternaire"))
    parseur.add_argument("--config", default=str(RACINE / "config" / "flux.json"))
    parseur.add_argument("--simulation", action="store_true", help="n'écrit aucun fichier")
    args = parseur.parse_args(argv)

    config = charger_config(args.config)
    if args.fin:
        fin = datetime.strptime(args.fin, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    else:
        fin = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    try:
        resume = executer(RACINE, config, args.jours, fin, construire_predicteur(args.modele, config),
                          mots_vides_anglais(), ecrire=not args.simulation)
    except RuntimeError as erreur:
        print(f"ÉCHEC : {erreur}", file=sys.stderr)
        return 1
    print(json.dumps(resume, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tests du pipeline quotidien du flux (sources et modèle de sentiment simulés)."""
import json
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src import collecte, pipeline_flux

CLASSES = ["négatif", "neutre", "positif"]
FIN = datetime(2026, 12, 11, tzinfo=timezone.utc)
CONFIG = {
    "sources": ["bluesky", "lemmy"], "instance_lemmy": "lemmy.world", "langue": "en",
    "maximum_par_requete": 50, "longueur_min_mots": 3, "max_length": 256, "taille_lot_inference": 8,
    "requetes_par_categorie": {"café": ["coffee"], "thé": ["tea"]},
}


class Reponse:
    def __init__(self, code, donnees=None):
        self.status_code, self._donnees = code, donnees or {}

    def json(self):
        return self._donnees

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def faux_get_factory(refuser_tout=False):
    textes = ["this coffee tastes great and fresh", "terrible stale coffee not worth the money", "okay average coffee nothing special"]

    def faux_get(url, params=None, headers=None, timeout=None):
        if refuser_tout:
            return Reponse(403)
        if "bsky" in url:
            debut = datetime.strptime(params["since"], "%Y-%m-%dT%H:%M:%SZ")
            posts = [{"uri": f"at://{params['q']}/{debut.date()}/{i}", "likeCount": i,
                      "record": {"text": f"{textes[i % 3]} number {i}", "createdAt": (debut + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "langs": ["en"]}} for i in range(9)]
            return Reponse(200, {"posts": posts})
        return Reponse(200, {"posts": []})
    return faux_get


@pytest.fixture
def racine(tmp_path):
    (tmp_path / "app" / "artefacts").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    corpus = ["great fresh coffee", "terrible stale coffee", "okay average coffee nothing special"] * 20
    for c, nom in zip(CLASSES, ["negatif", "neutre", "positif"]):
        vec = TfidfVectorizer(token_pattern=r"[a-z][a-z']+").fit(corpus)
        nmf = NMF(n_components=2, init="nndsvd", random_state=0).fit(vec.transform(corpus))
        joblib.dump({"vectoriseur": vec, "nmf": nmf, "k": 2, "etiquettes": ["a, b", "c, d"]},
                    tmp_path / "app" / "artefacts" / f"topics_{nom}.joblib")
    return tmp_path


def predire_factice(textes):
    logits = np.zeros((len(textes), 3), dtype=np.float32)
    for i, t in enumerate(textes):
        logits[i, 2 if "great" in t else 0 if "terrible" in t else 1] = 3
    return logits


MOTS_VIDES = {"the", "is", "and", "a", "this"}


def test_execution_complete_ecrit_les_agregats(racine, monkeypatch):
    monkeypatch.setattr(collecte, "PAUSE_SECONDES", 0)
    monkeypatch.setattr(collecte.requests, "get", faux_get_factory())
    resume = pipeline_flux.executer(racine, CONFIG, 2, FIN, predire_factice, MOTS_VIDES)
    assert resume["publications_analysees"] > 0
    assert resume["sources_ok"] == ["bluesky", "lemmy"]
    for fichier in ("flux_quotidien.csv", "flux_topics.csv", "flux_rapport_collecte.csv", "flux_meta.json"):
        assert (racine / "reports" / fichier).exists()
    q = pd.read_csv(racine / "reports" / "flux_quotidien.csv")
    assert set(q["date"]) == {"2026-12-09", "2026-12-10"}
    assert (q["nb_negatif"] + q["nb_neutre"] + q["nb_positif"] == q["nb_posts"]).all()
    meta = json.loads((racine / "reports" / "flux_meta.json").read_text(encoding="utf-8"))
    assert meta["jours_collectes"] == ["2026-12-09", "2026-12-10"]


def test_execution_idempotente(racine, monkeypatch):
    monkeypatch.setattr(collecte, "PAUSE_SECONDES", 0)
    monkeypatch.setattr(collecte.requests, "get", faux_get_factory())
    pipeline_flux.executer(racine, CONFIG, 1, FIN, predire_factice, MOTS_VIDES)
    avant = pd.read_csv(racine / "reports" / "flux_quotidien.csv")
    pipeline_flux.executer(racine, CONFIG, 1, FIN, predire_factice, MOTS_VIDES)
    apres = pd.read_csv(racine / "reports" / "flux_quotidien.csv")
    assert len(avant) == len(apres) and avant["nb_posts"].tolist() == apres["nb_posts"].tolist()


def test_aucune_source_accessible_echoue(racine, monkeypatch):
    monkeypatch.setattr(collecte, "PAUSE_SECONDES", 0)
    monkeypatch.setattr(collecte.requests, "get", faux_get_factory(refuser_tout=True))
    with pytest.raises(RuntimeError, match="Aucune requête"):
        pipeline_flux.executer(racine, CONFIG, 1, FIN, predire_factice, MOTS_VIDES)
    assert not (racine / "reports" / "flux_quotidien.csv").exists()


def test_simulation_n_ecrit_rien(racine, monkeypatch):
    monkeypatch.setattr(collecte, "PAUSE_SECONDES", 0)
    monkeypatch.setattr(collecte.requests, "get", faux_get_factory())
    resume = pipeline_flux.executer(racine, CONFIG, 1, FIN, predire_factice, MOTS_VIDES, ecrire=False)
    assert resume["publications_analysees"] > 0 and resume["ecriture"] is False
    assert not (racine / "reports" / "flux_quotidien.csv").exists()


def test_jours_a_collecter():
    jours = pipeline_flux.jours_a_collecter(FIN, 3)
    assert [j.strftime("%Y-%m-%d") for j in jours] == ["2026-12-08", "2026-12-09", "2026-12-10"]


def test_resultat_independant_du_nombre_de_jours_traites(racine, monkeypatch):
    monkeypatch.setattr(collecte, "PAUSE_SECONDES", 0)
    monkeypatch.setattr(collecte.requests, "get", faux_get_factory())
    pipeline_flux.executer(racine, CONFIG, 2, FIN, predire_factice, MOTS_VIDES)
    ensemble = pd.read_csv(racine / "reports" / "flux_quotidien.csv")
    (racine / "reports" / "flux_quotidien.csv").unlink()
    pipeline_flux.executer(racine, CONFIG, 1, FIN, predire_factice, MOTS_VIDES)
    seul = pd.read_csv(racine / "reports" / "flux_quotidien.csv")
    jour = ensemble[ensemble["date"] == "2026-12-10"].reset_index(drop=True)
    assert jour["nb_posts"].tolist() == seul["nb_posts"].tolist()

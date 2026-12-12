"""Tests du dashboard Streamlit (cadre de test intégré AppTest, sans navigateur)."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
CLASSES = ["négatif", "neutre", "positif"]


@pytest.fixture
def rapports(tmp_path):
    """Jeu de rapports synthétiques reproduisant la structure des fichiers de `reports/`."""
    produits = [f"P{i:03d}" for i in range(40)]
    resume = pd.DataFrame({
        "ProductId": produits, "nb_avis": [600 - 10 * i for i in range(40)],
        "score_moyen": 4.3, "part_negatif": 0.10, "part_neutre": 0.08, "part_positif": 0.82,
        "groupe_variantes": [i // 2 for i in range(40)], "nb_produits_groupe": 2,
    })
    resume.to_csv(tmp_path / "produits_resume.csv", index=False)

    lignes = []
    for pid in produits[:10]:
        for classe in ("positif", "négatif"):
            for rang in (1, 2):
                lignes.append({"ProductId": pid, "classe": classe, "rang": rang, "topic": rang,
                               "topic_etiquette": f"aspect {classe} {rang}", "nb_avis": 12 - rang,
                               "total_classe": 40, "part": 0.25})
    pd.DataFrame(lignes).to_csv(tmp_path / "produits_topics.csv", index=False)

    topics = {c: {"k": 3, "coherence_npmi": [], "convergence": {},
                  "topics": [{"topic": t, "etiquette": f"{c} t{t}", "termes": "a, b", "part_classe_pct": 30.0 - 5 * t}
                             for t in range(3)]} for c in CLASSES}
    (tmp_path / "topics_par_classe.json").write_text(json.dumps({"version": 2, "classes": topics}), encoding="utf-8")
    pd.DataFrame([{"classe": c, "topic": t, "type_topic": "aspect" if t < 2 else "catégorie"}
                  for c in CLASSES for t in range(3)]).to_csv(tmp_path / "topics_types.csv", index=False)

    (tmp_path / "metrics_baseline_tfidf.json").write_text(json.dumps(
        {"ternaire": {"accuracy_test": 0.8779, "f1_macro_test": 0.6571, "baseline_test": 0.7688}}), encoding="utf-8")
    (tmp_path / "metrics_transformers.json").write_text(json.dumps(
        {"ternaire": {"accuracy_test": 0.9113, "f1_macro_test": 0.7611, "baseline_test": 0.7688},
         "binaire_derive": {"accuracy_test": 0.9744}}), encoding="utf-8")
    return tmp_path


def ajouter_flux(dossier, volume):
    dates = pd.date_range("2026-12-01", periods=14).strftime("%Y-%m-%d")
    lignes = [{"date": d, "source": "lemmy", "categorie": c, "nb_posts": volume,
               "nb_negatif": volume // 5, "nb_neutre": 0, "nb_positif": volume - volume // 5}
              for d in dates for c in ("café", "thé")]
    pd.DataFrame(lignes).to_csv(dossier / "flux_quotidien.csv", index=False)
    pd.DataFrame([{"date": "2026-12-01", "source": "lemmy", "categorie": "café", "sentiment_predit": "positif",
                   "topic": 0, "topic_etiquette": "flux aspect", "type_topic": "aspect", "nb_posts": 5}]
                 ).to_csv(dossier / "flux_topics.csv", index=False)
    (dossier / "flux_meta.json").write_text(json.dumps(
        {"derniere_mise_a_jour_utc": "2020-01-01T00:00:00Z", "sources_utilisees": ["lemmy"], "publications_analysees": 10}),
        encoding="utf-8")


def lancer(dossier, monkeypatch):
    monkeypatch.setenv("DASHBOARD_RAPPORTS", str(dossier))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    return at


def test_demarrage_avec_donnees(rapports, monkeypatch):
    at = lancer(rapports, monkeypatch)
    assert not at.exception
    assert len(at.tabs) == 5
    assert len(at.metric) >= 7


def test_selection_d_un_produit(rapports, monkeypatch):
    at = lancer(rapports, monkeypatch)
    at.selectbox(key="produit").select("P000").run()
    assert not at.exception
    assert any("Points positifs" in m.value for m in at.markdown)
    assert len(at.dataframe) >= 2


def test_seuil_minimal_d_avis(rapports, monkeypatch):
    at = lancer(rapports, monkeypatch)
    at.slider(key="min_avis_produit").set_value(500).run()
    assert not at.exception
    assert not at.selectbox(key="produit").options == []


def test_application_sans_donnees(tmp_path, monkeypatch):
    at = lancer(tmp_path, monkeypatch)
    assert not at.exception
    assert len(at.info) >= 3


def test_flux_volume_insuffisant_et_donnees_anciennes(rapports, monkeypatch):
    ajouter_flux(rapports, volume=2)
    at = lancer(rapports, monkeypatch)
    assert not at.exception
    assert any("volume minimal" in i.value for i in at.info)
    assert any("datent de" in w.value for w in at.warning)


def test_flux_volume_suffisant(rapports, monkeypatch):
    ajouter_flux(rapports, volume=100)
    at = lancer(rapports, monkeypatch)
    assert not at.exception
    assert not any("volume minimal" in i.value for i in at.info)

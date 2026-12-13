# Analyse de sentiment des avis produits

[![CI](https://github.com/Andyjr29/-Sentiment-des-avis-produits/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyjr29/-Sentiment-des-avis-produits/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://analyse-des-sentiments-bymsja.streamlit.app/)

Pipeline NLP de bout en bout qui extrait automatiquement le sentiment, les topics et les **points positifs et négatifs par produit** à partir de plus de 560 000 avis clients, avec un dashboard Streamlit, un déploiement Docker et une actualisation quotidienne par GitHub Actions.

**Démo en ligne : <https://analyse-des-sentiments-bymsja.streamlit.app/>**

---

## Objectif et critère de succès

**Contexte** : l'entreprise reçoit des milliers d'avis clients mais n'a pas le temps de les analyser.

**Objectif** : extraire automatiquement le sentiment et les points positifs et négatifs par produit.

**Critère principal de réussite : accuracy > 85 % sur la classification du sentiment.**

| Critère | Seuil | Résultat | Statut |
|---|---|---|---|
| Accuracy de sentiment (cible ternaire, jeu de test chronologique) | > 85 % | **91,50 %** | Dépassé (baseline TF-IDF : 87,79 %) |
| Extraction automatique des topics principaux | Réalisée | NMF par classe de sentiment, typologie aspect / catégorie / générique | Atteint |
| Dashboard actualisé quotidiennement | Réalisé | Workflow GitHub Actions planifié (02:30 UTC) | Atteint, avec les limites du flux (voir plus bas) |

---

## Résultats clés

| Modèle | Accuracy test (ternaire) | F1 macro test | Rappel classe neutre | Accuracy binaire |
|---|---|---|---|---|
| Niveau de référence (toujours « positif ») | 76,88 % | n.d. | n.d. | 83,05 % |
| Baseline TF-IDF + régression logistique (NB 04) | 87,79 % | 0,6571 | 18,94 % | 93,83 % |
| **RoBERTa-base affiné (NB 05, modèle retenu)** | **91,50 %** | **0,770** | 45,59 % (1ᵉʳ entraînement) | 97,51 % (dérivée du modèle ternaire) |

La cible ternaire est la cible principale (négatif : notes 1-2, neutre : note 3, positif : notes 4-5). Les résultats binaires (note 3 exclue) sont fournis en complément.

---

## Architecture

```mermaid
flowchart LR
    A["Amazon Fine Food Reviews<br/>568 454 avis (Kaggle)"] --> B["Prétraitement et découpage<br/>chronologique (NB 02-03)"]
    B --> C["Baseline TF-IDF + LR<br/>(NB 04)"]
    B --> D["RoBERTa-base affiné<br/>(NB 05)"]
    D --> E["Topics NMF par classe<br/>(NB 06, 06b, 06c)"]
    F["Flux de publications<br/>Lemmy / Bluesky (NB 07)"] --> G["Pipeline quotidien<br/>src/pipeline_flux.py"]
    D --> G
    E --> G
    E --> H["reports/"]
    G --> H
    H --> I["Dashboard Streamlit<br/>(NB 08)"]
    I --> J["Docker + GitHub Actions<br/>(NB 09)"]
```

---

## Pipeline, étape par étape

### NB 01 · Setup de l'environnement (`01_setup_colab.ipynb`)

- Chargement sécurisé des secrets Colab (`GITHUB_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`), clonage du dépôt, arborescence du projet, `.gitignore` (données et modèles exclus du versionnement).
- Téléchargement du jeu `snap/amazon-fine-food-reviews` : **568 454 avis × 10 colonnes**, volume conforme au README d'origine.

### NB 02 · Analyse exploratoire (`02_eda_avis_amazon.ipynb`)

| Constat | Valeur |
|---|---|
| Période couverte | 8 octobre 1999 → 26 octobre 2012 |
| Doublons de contenu (utilisateur, produit, date, texte) | 1 205 (0,21 %) |
| Valeurs manquantes | `Summary` : 27 ; `ProfileName` : 26 |
| Note 5 | 63,88 % des avis ; note moyenne 4,18 |
| Classes réelles (ternaire) | négatif 14,43 % · neutre 7,50 % · positif 78,07 % |
| Texte | médiane 56 mots, 99ᵉ centile 388 ; balises HTML dans 25,92 % des avis, URL dans 2,05 % |
| Produits | 74 258 ; médiane de 2 avis par produit ; 14,30 % des produits (≥ 10 avis) couvrent 72,43 % des avis |
| Utilisateurs | 256 059, dont 68,5 % n'ont rédigé qu'un avis |

**Choix éclairés par l'EDA** : un classifieur trivial « toujours positif » atteint déjà 78,07 % en ternaire (84,4 % en binaire) ; l'accuracy seule étant trompeuse, le **F1 macro** et les métriques par classe sont systématiquement rapportés.

### NB 03 · Prétraitement, cibles et découpage (`03_pretraitement_cibles_decoupage.ipynb`)

- Suppression des 1 205 doublons → **567 249 avis**.
- Texte d'entrée : `Text` seul. Nettoyage commun (entités HTML, balises, URL) ; normalisation TF-IDF réservée à la baseline (minuscules, lettres uniquement, mots vides retirés). Sur 198 mots vides NLTK, **177 sont retirés et 21 négations sont conservées** (`not`, `no`, formes en `n't`), car elles portent la polarité. Le texte reste quasi brut pour les transformers.
- **Découpage chronologique 80 / 10 / 10** (entraînement sur le passé, test sur les avis les plus récents), plus proche d'un usage réel qu'un découpage aléatoire.

| Jeu | Avis | Période | Niveau de référence (ternaire) |
|---|---|---|---|
| Entraînement | 454 173 | → 10/05/2012 | n.d. |
| Validation | 56 902 | → 09/08/2012 | 76,27 % |
| Test | 56 174 | → 26/10/2012 | 76,88 % |

La part de positifs recule de 78,47 % (entraînement) à 76,27 % (validation) et 76,88 % (test) : dérive modérée prise en compte dans l'évaluation.

### NB 04 · Baseline TF-IDF (`04_baseline_tfidf.ipynb`)

- 16 configurations comparées : TF-IDF unigrammes ou unigrammes + bigrammes, `LinearSVC` ou `LogisticRegression`, avec ou sans pondération des classes. **Critère de sélection : accuracy de validation maximale** (F1 macro rapporté).
- **Configuration retenue** : unigrammes + bigrammes (`min_df=5`, 500 000 termes, `sublinear_tf`), régression logistique `C=1`, sans pondération : validation **87,36 %**, test **87,79 %**, F1 macro **0,6571**, binaire **93,83 %**.
- **Justifications** : les bigrammes apportent +1,79 point par rapport aux unigrammes (85,57 %) ; la pondération des classes améliore le F1 macro (jusqu'à 0,6926) mais dégrade l'accuracy (87,36 % → 83,48 % pour `C=1`), donc écartée ; `LinearSVC` (`C=0,5`) atteint 87,29 % en 24 s contre 248 s.
- **Point faible identifié** : seuls 18,94 % des avis neutres sont reconnus.

### NB 05 · Fine-tuning transformers (`05_transformers_finetuning.ipynb`)

- **Approche** : fine-tuning de `roberta-base` plutôt qu'évaluation directe d'un modèle de sentiment générique. La classe neutre correspond à la note 3 : un modèle générique n'a aucune raison de reproduire cette frontière.
- **Hyperparamètres** (valeurs standards, sans recherche) : 150 000 avis d'entraînement (environ 33 % du jeu), 2 époques, AdamW, taux d'apprentissage 2e-5, lots de 32, échauffement de 6 %, précision mixte fp16, `max_length = 256` (5,33 % d'avis tronqués), graine 42. Texte d'entrée : `texte_nettoye`. Sélection de l'époque par accuracy de validation. Entraînement sur GPU T4, environ 15 minutes par époque.
- **Mode essai** : chaîne complète validée sur de petits échantillons avant l'exécution complète.

| Exécution | Validation | Test | F1 macro test | Binaire dérivé |
|---|---|---|---|---|
| 1ᵉʳ entraînement | 91,46 % | 91,13 % | 0,7611 | 97,44 % |
| **2ᵉ entraînement (modèle retenu)** | 91,45 % (mesurée au NB 06) | **91,50 %** | **0,770** | **97,51 %** |

- **Réentraînement** : un second run du notebook 05 a produit le modèle utilisé **de l'étape 06 jusqu'à la production** ; `reports/metrics_transformers.json` en provient. L'écart de +0,37 point entre les deux exécutions n'a pas fait l'objet d'une analyse causale. L'accuracy de test de 91,50 % est identique à celle mesurée indépendamment au NB 06 sur le modèle chargé depuis Google Drive.
- **Détail du 1ᵉʳ entraînement** (par classe, test) : négatif F1 0,8359 (rappel 83,93 %), neutre F1 0,4817 (rappel **45,59 %** contre 18,94 % pour la baseline), positif F1 0,9658.
- **Choix du modèle final** : RoBERTa dépasse la baseline de **+3,71 points d'accuracy** (91,50 % contre 87,79 %) et de +0,113 de F1 macro, malgré un entraînement sur un tiers des données. Il est retenu comme modèle de production ; la baseline reste le niveau de comparaison.

### NB 06, 06b, 06c · Extraction des topics

**NB 06** : sentiment prédit pour les 567 249 avis (15,2 minutes, 620 avis/s) ; répartition prédite négatif 14,74 % · neutre 6,51 % · positif 78,74 %. Accord avec les classes réelles : 91,45 % (validation) et 91,50 % (test).

**Méthode** : factorisation en matrices non négatives (NMF, initialisation `nndsvd`) sur TF-IDF, **ajustée séparément pour chaque classe de sentiment prédite**, afin d'obtenir directement des points positifs et négatifs. Le nombre de topics est choisi par **cohérence NPMI** sur une grille (5 à 15).

**NB 06b** (corrections) :

- **30,62 % des avis sont des copies** (173 667) ; modèles ajustés sur les 393 582 avis uniques.
- **877 groupes de produits aux avis strictement identiques**, concernant 3 129 produits (29,49 %) : 8 360 profils distincts. Le dashboard regroupe ces variantes.
- Motif de découpage conservant les formes en `n't`, convergence de la NMF vérifiée (500 itérations maximum).

**NB 06c** (version finale) :

- 13 mots vides propres au domaine (sans aspect ni sentiment) ; effectif minimal de 2 avis par topic et par produit.
- **K retenu : 15 (négatif), 15 (neutre), 8 (positif)**, tous les ajustements convergés.
- **Typologie des topics** : *aspect*, *catégorie* de produit (café, thé, chiens…) ou *générique*. Seuls les aspects alimentent les points positifs et négatifs par produit, car un topic de catégorie est commun à tous les avis d'un produit. Un indice de dispersion entre produits contrôle la typologie (médiane 2,14 pour les aspects, 5,36 pour les catégories) ; une 3ᵉ passe de corrections manuelles (`TYPE_FORCE`) a été appliquée aux topics mal typés.
- Accuracy mesurée sur les seuls **avis uniques** : 91,18 % (validation), 91,41 % (test) : les copies ne gonflent pas les performances.
- **10 612 produits** (≥ 10 avis, 14,29 % des produits) couvrant **410 532 avis** (72,37 %).

### NB 07 · Collecteur de flux (`07_collecteur_flux.ipynb`)

- **Reddit (PRAW) remplacé** : l'accès à l'API Reddit étant soumis à approbation, le collecteur repose sur des sources ouvertes interchangeables : **Lemmy** (API publique) et **Bluesky** (recherche anonyme).
- **Conception** : micro-batch quotidien sur jours complets (UTC), traitement idempotent, aucun identifiant d'auteur collecté, **texte des publications non conservé** (seuls des agrégats par jour, source et catégorie sont enregistrés).
- **Résultats de l'exécution complète** : Bluesky refuse l'accès anonyme (HTTP 403) ; Lemmy répond (70 requêtes réussies). 638 publications brutes sur 7 jours, 597 conservées (93,6 %). Sentiment prédit : négatif 16,92 % · neutre 0,50 % · positif 82,58 %.

### NB 08 · Dashboard Streamlit (`08_dashboard_streamlit.ipynb`)

- Application `app/dashboard.py` en lecture seule de `reports/` : synthèse des performances, produits (points positifs et négatifs, classement des plus critiqués), topics, flux quotidien, méthode et limites.
- Règles de prudence intégrées : sentiment net du flux tracé seulement à partir de 30 publications, présentation hebdomadaire par défaut, avertissement si les données ont plus de 2 jours.
- **6 tests automatisés** (`AppTest`, sans navigateur) ; produits regroupés par profil d'avis.

### NB 09 · Déploiement (`09_deploiement_docker_actions.ipynb`)

- **Docker** : image légère du dashboard (application et résultats, sans modèle), `docker-compose.yml`, contrôle de santé.
- **GitHub Actions** : `ci.yml` (tests, construction de l'image, vérification de son démarrage à chaque `push`) et `flux-quotidien.yml` (chaque jour à 02:30 UTC : collecte, analyse, mise à jour de `reports/`, republication de l'image sur GHCR).
- **Modèle hébergé en asset de release GitHub** (`modele-v1`, moins de 2 Gio) : aucun compte supplémentaire nécessaire ; le workflow vérifie l'empreinte **SHA-256** et met le modèle en cache. L'inférence quotidienne s'exécute sur CPU.
- **12 tests Python** (6 pour le dashboard, 6 pour le pipeline du flux, sources et modèle simulés).
- Versions figées : scikit-learn aligné sur la version des modèles de topics, Python et autres dépendances identiques à celles de Colab.

---

## Stack technique

| Domaine | Outils |
|---|---|
| Données et NLP classique | pandas, NumPy, scikit-learn (TF-IDF, régression logistique, SVM linéaire, NMF), NLTK |
| Transformers | Hugging Face `transformers`, PyTorch, `roberta-base` |
| Collecte | `requests` (Lemmy, Bluesky) |
| Visualisation | matplotlib, seaborn, Streamlit |
| Déploiement | Docker, docker-compose, GitHub Actions, GitHub Container Registry, releases GitHub |
| Environnement de travail | Google Colab (GPU T4), Kaggle API |

---

## Structure du dépôt

```text
.
├── notebooks/                 # NB 01 à 09 (exécutés sur Google Colab)
├── src/
│   ├── preprocessing.py       # nettoyage, cibles, découpage chronologique
│   ├── inference.py           # chargement et prédiction du modèle de sentiment
│   ├── collecte.py            # sources Lemmy et Bluesky
│   ├── flux.py                # préparation, topics, agrégation du flux
│   └── pipeline_flux.py       # pipeline quotidien (python -m src.pipeline_flux)
├── app/
│   ├── dashboard.py           # application Streamlit
│   ├── requirements.txt
│   └── artefacts/             # modèles de topics (NMF) par classe
├── reports/                   # résultats consommés par le dashboard
├── tests/                     # tests du dashboard et du pipeline
├── config/                    # configuration du flux, modèle (release), version de Python
├── .github/workflows/         # ci.yml, flux-quotidien.yml
├── Dockerfile
├── docker-compose.yml
├── requirements-pipeline.txt
├── requirements-test.txt
└── DEPLOIEMENT.md
```

Les dossiers `data/` et `models/` ne sont pas versionnés.

---

## Installation et utilisation

### Dashboard

```bash
# Image publiée par le workflow quotidien
docker run -p 8501:8501 ghcr.io/andyjr29/sentiment-avis-produits:latest

# Construction locale (reports/ monté en lecture seule)
docker compose up --build

# Sans Docker
pip install -r app/requirements.txt
streamlit run app/dashboard.py
```

Le dashboard est alors disponible sur <http://localhost:8501>.

### Tests

```bash
pip install -r requirements-test.txt
python -m pytest tests -q
```

### Pipeline quotidien du flux

```bash
pip install -r requirements-pipeline.txt
python -m src.pipeline_flux --jours 1 --simulation   # sans écriture
python -m src.pipeline_flux --jours 7                # historique d'une semaine
```

Le modèle doit être présent dans `models/transformers_ternaire/` (archive de la release `modele-v1`, empreinte dans `config/modele.json`).

### Reproduire l'ensemble du projet

Exécuter les notebooks dans l'ordre (01 → 09) sur Google Colab, avec les secrets `GITHUB_TOKEN`, `KAGGLE_USERNAME` et `KAGGLE_KEY`. Les notebooks 05, 06 et 07 nécessitent un GPU. Détails de la mise en production : [`DEPLOIEMENT.md`](DEPLOIEMENT.md).

---

## Limites 

- **Flux de publications** : source unique accessible (Lemmy), faibles volumes (31 lignes jour × catégorie sur 33 comptent moins de 30 publications), requêtes bruitées pour au moins une catégorie, textes plus longs (médiane de 273 mots contre 56 pour les avis) et **changement de domaine** : les modèles sont entraînés sur des avis Amazon, la classe neutre est quasi absente des prédictions (0,50 %). Les résultats du flux sont des **indicateurs non validés**, aucune étiquette n'étant disponible.
- **Produits** : le jeu ne fournit que des identifiants (aucun nom de produit) ; près de 30 % des produits partagent exactement les mêmes avis qu'un autre identifiant.
- **Points positifs** : les avis positifs sont peu discriminants entre aspects ; après exclusion des topics de catégorie et génériques, peu d'aspects positifs subsistent. Un nombre de topics plus élevé pour cette classe n'a pas été exploré.
- **Classe neutre** : la plus difficile à prédire (rappel de 45,59 % pour le 1ᵉʳ entraînement, contre 18,94 % pour la baseline).
- **Modèle** : entraîné sur environ un tiers des données avec des hyperparamètres standards non optimisés ; l'effet d'un entraînement complet, d'une longueur maximale supérieure à 256 tokens ou d'une recherche d'hyperparamètres n'a pas été mesuré.
- **Données** : avis de 1999 à 2012, avec une dérive temporelle modérée de la distribution des notes.

---

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT

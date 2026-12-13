# Déploiement : Docker et GitHub Actions

## Architecture

| Élément | Rôle |
|---|---|
| `Dockerfile`, `docker-compose.yml` | Image du dashboard Streamlit (lecture seule du dossier `reports/`) |
| `.github/workflows/ci.yml` | À chaque `push` : tests automatisés, construction de l'image et vérification de son démarrage |
| `.github/workflows/flux-quotidien.yml` | Chaque jour à 02:30 UTC : collecte du flux, analyse, mise à jour de `reports/`, puis publication de l'image sur GHCR |
| `src/pipeline_flux.py` | Pipeline exécuté par le workflow quotidien (`python -m src.pipeline_flux`) |
| Release GitHub `config/modele.json` | Le modèle `roberta-base` fine-tuné (environ 500 Mo) est hébergé comme **asset de release** ; le workflow le télécharge et vérifie son empreinte SHA-256 |

Le texte des publications du flux n'est jamais enregistré : seuls des agrégats sont versionnés.

## Mise en route (une seule fois)

1. **Droits d'écriture du workflow** : dans le dépôt GitHub, *Settings → Actions → General → Workflow permissions* : choisir **Read and write permissions**. Sans cela, le workflow ne peut pas enregistrer les résultats.
2. **Jeton d'envoi** : pour pousser des fichiers de `.github/workflows/`, le jeton personnel utilisé (`GITHUB_TOKEN` des secrets Colab) doit disposer du droit **workflow** (jeton classique) ou de l'autorisation *Workflows* en écriture (jeton à portée fine).
3. **Premier lancement** : onglet *Actions → Flux quotidien → Run workflow* ; renseigner `7` pour constituer un historique d'une semaine.
4. **Image publiée** : l'image est disponible sur `ghcr.io/<propriétaire en minuscules>/sentiment-avis-produits`. Pour la tirer sans authentification, rendre le paquet public (*Packages → Package settings → Change visibility*).

## Utilisation

```bash
# Image publiée par le workflow quotidien
docker run -p 8501:8501 ghcr.io/<propriétaire>/sentiment-avis-produits:latest

# Construction locale, avec montage de reports/ (mise à jour visible après un simple git pull)
docker compose up --build
```

Le dashboard est alors disponible sur http://localhost:8501.

## Maintenance

- **Nouveau modèle** : créer une nouvelle release (par exemple `modele-v2`) avec son archive, puis mettre à jour `config/modele.json` (tag, nom d'archive, empreinte SHA-256). Le cache du workflow est invalidé automatiquement.
- **Dépendances** : `requirements-pipeline.txt` fixe la version de scikit-learn utilisée pour enregistrer les modèles de topics ; elle doit rester identique à celle mentionnée dans `reports/topics_par_classe.json`.
- **Requêtes de collecte** : modifiables dans `config/flux.json`.
- **Planification** : GitHub peut désactiver un workflow planifié d'un dépôt public sans activité depuis 60 jours. Les mises à jour quotidiennes de `reports/` constituent une activité, mais l'état du workflow reste à vérifier dans l'onglet *Actions*.

## Limites connues

- Le flux repose sur une **source unique** (Lemmy) : l'accès anonyme à Bluesky est refusé depuis l'environnement testé. Si une source échoue, le workflow continue avec l'autre ; si aucune requête n'aboutit, il échoue explicitement.
- L'image est reconstruite chaque jour avec les résultats du jour (le dossier `reports/` y est copié).
- L'inférence du modèle s'exécute sur le processeur du runner GitHub, ce qui convient aux volumes actuels (quelques centaines de publications par jour).

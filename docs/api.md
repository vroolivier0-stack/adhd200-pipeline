# Guide de l'API

L'API sert le modèle et pilote le pipeline. Adresse : `http://localhost:8000` (machine locale seulement).
Documentation interactive, générée automatiquement : **`http://localhost:8000/docs`**.

> Outil d'aide à la recherche : un score n'est pas un diagnostic.

## Accès

Chaque requête porte une clé dans l'en-tête `X-API-Key`. Les clés sont créées à l'installation, hors du dépôt,
dans `ADHD200_DATA/secrets/compact_runtime/` : `api_key` (lecture, scores) et `admin_key` (pilotage).
Ne jamais les afficher ni les copier dans un fichier suivi par Git.

```bash
KEY=$(cat "$HOME/ADHD200_DATA/secrets/compact_runtime/api_key")   # lue, jamais affichée
curl -s -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"ids": ["<identifiant de 64 caractères>"]}' http://localhost:8000/predict
```

Une image est désignée par son **identifiant** : l'empreinte SHA-256 de son fichier d'origine (64 caractères),
visible dans le tableau de bord. L'image doit déjà être reçue et préparée par le pipeline.

## Obtenir un score (clé `api_key`)

| Route | Entrée | Sortie |
| --- | --- | --- |
| `POST /predict` | `{"ids": [id]}` : une image | `predictions` : une ligne par image (voir ci-dessous) |
| `POST /predict-batch` | `{"ids": [id, …]}` : 1 à 4 images | idem ; mode utilisé par Airflow |
| `POST /explain` | `{"ids": [id]}` | carte de sensibilité : `anatomy`, `heat` (3 coupes 64 × 64), `method`, `limit` |

Une ligne de `predictions` :

| Champ | Sens |
| --- | --- |
| `score` | entre 0 et 1 ; ressemblance avec les images de patients TDAH |
| `decision` | 1 si le score dépasse le seuil du modèle, sinon 0 |
| `version` | empreinte du modèle qui a répondu |
| `route` | `champion`, ou `canary` si le challenger a répondu (canary ou A/B testing) |
| `out_of_distribution` | `true` si l'image diffère trop de l'entraînement ; un `warning` l'accompagne |
| `research_only` | toujours `true` |

## Consulter (clé `api_key`)

| Route | Sortie |
| --- | --- |
| `GET /health` | le service répond |
| `GET /ready` | base et modèle prêts (sinon 503) |
| `GET /summary` | tout ce qu'affiche le tableau de bord : lots, scores, alertes, modèles, coûts, mesures |
| `GET /model-card` | fiche du modèle en service (Markdown), produite automatiquement |
| `GET /explanations` | cartes de sensibilité automatiques et fiche de risques du champion |

## Piloter (clé `admin_key`) — utilisé par Airflow et la tâche `automate`

| Route | Entrée | Effet |
| --- | --- | --- |
| `POST /jobs` | `{"key", "kind", "payload"}` ; `kind` : `collect`, `prepare`, `predict`, `monitor`, `automate`, `drift_report` | dépose une tâche dans la file (une même clé = une seule tâche) |
| `GET /jobs/{id}` | — | état d'une tâche |
| `POST /labels` | `{"item_id", "target": 0 ou 1, "purpose", "source"}` | enregistre un diagnostic reçu plus tard |
| `POST /deployment` | `{"action", "version", "reason"}` ; `action` : `registry-deploy`, `candidate`, `ab`, `promote`, `rollback` | change le modèle servi ; **refusé si la règle ne l'autorise pas** |
| `POST /watchdog` | — | contrôle les lots en retard et les tâches bloquées |

## Erreurs

| Code | Sens |
| --- | --- |
| 401 | clé absente ou fausse |
| 404 | image non préparée, ou fiche pas encore produite |
| 409 | action refusée par une règle (seuils, canary, A/B), ou image / recette modifiée |
| 413 / 422 | requête trop grande, ou entrée invalide (identifiant, nombre d'images) |
| 429 | capacité dépassée : réessayer un peu plus tard |
| 503 | modèle pas encore prêt, ou registre indisponible (le modèle servi est conservé) |

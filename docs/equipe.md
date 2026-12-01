# Organisation d'équipe et qualité technique

Le projet a été réalisé seul. Cette page décrit comment il serait conduit par une équipe, et ce qui est
**déjà appliqué par le dépôt lui-même** (marqué « en place »).

## Rôles

| Rôle | Responsabilité | Fichiers relus (CODEOWNERS) |
| --- | --- | --- |
| Lead MLOps (responsable technique) | Arbitre l'architecture, valide les fusions, suit les alertes | tout le dépôt par défaut |
| Ingénieur·e données | Collecte, préparation, recette, pseudonymisation (bloc 3) | `adhd/flow.py`, `adhd/data.py`, `adhd/intake/`, `configs/pipeline.yaml` |
| Data scientist / ML | Modèles, entraînement, métriques | `adhd/learning.py`, `adhd/train.py`, `configs/training.yaml` |
| Ingénieur·e MLOps | Cycle de vie automatique, déploiement, CI/CD, infrastructure | `adhd/automation.py`, `adhd/rules.py`, `.github/`, `compose.yaml`, `deploy.py`, `dags/` |
| Référent·e conformité | RGPD, clés, seuils de service | `adhd/identity.py`, `configs/service.yaml` |

## Parcours d'une modification (en place)

1. Une branche par modification, jamais de travail direct sur `main`.
2. Une **pull request** avec le modèle `.github/pull_request_template.md` (liste de contrôle).
3. **Vérification automatique** `test` : porte qualité (`tests/quality_gate.py`), style PEP 8 (ruff),
   construction Docker, tests en base, contrôle des DAG. Une pull request ne déploie jamais.
4. **Relecture** par le responsable des fichiers touchés (`.github/CODEOWNERS`).
5. Fusion dans `main` → **déploiement continu** automatique sur la machine de production,
   seulement si `test` est vert, puis **version étiquetée** automatique (GitHub Releases).

## Règles de la branche `main`

Fichier `.github/branch_protection.json` (à appliquer une fois, par un administrateur du dépôt) :

```bash
gh api -X PUT repos/vroolivier0-stack/adhd200-pipeline/branches/main/protection \
  --input .github/branch_protection.json
```

- pull request obligatoire ; vérification `test` obligatoire et à jour avec `main` ;
- ni réécriture d'historique, ni suppression de `main` ;
- projet seul : 0 relecture exigée (on ne peut pas approuver sa propre pull request).
  **En équipe : 1 relecture, par le responsable CODEOWNERS** (`required_approving_review_count: 1`,
  `require_code_owner_reviews: true`).

## Porte qualité (en place, à chaque push et pull request)

`tests/quality_gate.py` refuse : du Python qui ne compile pas ; un fichier de données patient ou de secret
suivi par Git (IRM, `.npz`, manifeste, clé, `.env`) ; un motif de jeton ou de clé dans le code ;
une dépendance non figée ; l'absence de ces règles d'équipe. Ensuite **ruff** vérifie le style PEP 8
(une instruction par ligne, imports en tête, aucun import ni variable inutile ; règles dans `pyproject.toml`)
et le formatage du code. Puis les 46 tests automatiques
(dont 10 en base dans Docker) et le contrôle des DAG.

## Qui suit quoi en production

| Alerte au tableau de bord | Responsable |
| --- | --- |
| Lot refusé, lot en retard, tâche en échec | Ingénieur·e données |
| Dérive, baisse de performance, rapport Evidently | Data scientist |
| Canary / A/B en échec, déploiement refusé, registre désaligné | Ingénieur·e MLOps |
| Biais par hôpital, envoi Kaggle refusé (contrôle RGPD) | Référent·e conformité |
| Quota GPU ou budget atteint | Lead MLOps |

## Définition de « terminé »

Code relu, tests verts, documentation à jour, aucune donnée ni secret dans le dépôt,
déploiement automatique réussi et visible au tableau de bord.

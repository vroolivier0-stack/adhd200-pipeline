# Architecture — en une page

![Carte du pipeline : blocs 3 et 4](schema_architecture_bloc4.png)

## Où tourne chaque partie

| Partie | Où | Rôle |
| --- | --- | --- |
| Airflow | Machine (Docker) | Lance tout, toutes les 5 minutes |
| API + worker | Machine (Docker) | Collecte, prépare, prédit ; suit le cycle de vie du modèle |
| PostgreSQL | Machine (Docker) | Lots, images, scores, alertes, journal |
| Tableau de bord | Machine (Docker) | Affiche tout, rien ne se règle à la main |
| Evidently | Machine (boîte Docker séparée) | Rapport de dérive, une fois par jour |
| Kaggle | En ligne (GPU loué) | Entraîne les modèles |
| MLflow sur DagsHub | En ligne | Garde les versions et les étiquettes champion / challenger |
| GitHub Actions | En ligne + runner sur la machine | Teste puis déploie le code |

Les IRM restent sur la machine. Seul un paquet pseudonymisé, contrôlé par le code, part vers Kaggle.

**Montée en charge** : les tâches passent par une file d'attente en base, que plusieurs workers peuvent vider en parallèle sans doublon (`docker compose up -d --scale worker=3`) ; l'API traite les IRM par lots de 4 et limite les demandes simultanées.

## Ce qui se déclenche tout seul

| Quand | Quoi | Fichier |
| --- | --- | --- |
| Push sur `main` | Porte qualité, tests, déploiement sur la machine, puis version étiquetée (GitHub Releases, notes automatiques) | `.github/workflows/pipeline.yml` |
| Pull request | Tests + relecture automatique (robot) ; jamais de déploiement | `.github/workflows/review.yml` |
| Toutes les 5 min | Arrivées : collecte → préparation → prédiction | `dags/pipeline.py` (`adhd_arrivals`) |
| Toutes les 5 min | `automate` : premier entraînement, fin d'entraînement, déploiement des étiquettes, canary → A/B → décision, cartes de sensibilité, fiche du modèle, mesures | `adhd/automation.py` |
| Toutes les 5 min | `monitor` : dérive, performance ; dès 20 nouveaux patients diagnostiqués, réentraînement | `adhd/flow.py` |
| Une fois par jour | Rapport Evidently ; rapport de coûts | `adhd/drift_report.py`, `adhd/costs.py` |
| Chaque semaine | Veille : pull requests de mise à jour des outils (Dependabot), testées comme le reste | `.github/dependabot.yml` |
| Fin d'entraînement Kaggle | Choix de la version par une règle, étiquette MLflow | `adhd/registry_deployment.py` |

## Choix d'architecture

| Choix | Pourquoi |
| --- | --- |
| Traitement par lots, sur place | IRM lourdes, arrivées par lots, pas d'urgence ; données de santé gardées à l'hôpital |
| Entraînement loué (Kaggle) | Pas de GPU sur la machine ; coût proche de zéro, plafonné |
| Registre MLflow comme référence | Le modèle servi suit l'étiquette `champion` ; aucun changement de code pour changer de modèle |
| Canary puis A/B testing | Canary : le nouveau modèle ne casse rien ; A/B : il fait au moins aussi bien |
| Garde-fous partout | Seuils, contrôle RGPD, quota et budget, retour arrière automatique |

Détails : [équipe et qualité](equipe.md) · [fiche du modèle](model_card.md) · [exploitation](operations.md).
